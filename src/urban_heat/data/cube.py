"""Phases 3, 4 and 6 (core): from raw downloads to the training cubes that urban_heat.train reads.

Master plan "Exact recipe 1". One cube per city, data/cubes/<city>.npz:
  dates (T,)              start of each official 8-day window (46 a year)
  dyn T,58,H,W float16    channels in urban_heat.channels.DYNAMIC order
  static 13,H,W           channels in urban_heat.channels.STATIC order
  future T,3,8,H,W        GFS per horizon (zeros + f_available 0 until GFS is downloaded)
  wind T,2,2,H,W          day/night u,v near overpass, / 5 m/s (zeros without ERA5-Land)
  damped T,6,H,W          damped-persistence forecast of each target
  y, w T,6,H,W            targets (Aqua anomaly day/night at t+1..t+3, 0 if unseen) and weights
  city                    city code 1..8 (0 for test-only cities)
Index t is the forecast date: inputs use windows t-7..t, targets t+1..t+3.
Missing sources give zero channels with mask 0 (LST) or are simply zero (others); scalers.json lists which.
"""
import datetime as dt
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from ..channels import DYNAMIC, FUTURE, SENSORS, STATIC
from ..config import city_names

TRAIN = (2003, 2019)
CAP = 120.0                    # staleness cap, days
N_HARM = 3                     # yearly harmonics in the normal season
HUBER = 1.5                    # deg C
MIN_CLEAR = 60                 # fewer clear composites -> land-cover class mean curve
MIN_GFS = 46                   # training windows with a GFS forecast needed to use GFS at all (one year)
ANOM_SCALE = 3.0               # anomalies are divided by 3 deg C as inputs


# ---------- 8-day composites ----------

def windows(years):
    out = []
    for y in range(years[0], years[1] + 1):
        out += [np.datetime64(dt.date(y, 1, 1) + dt.timedelta(days=8 * i), "D") for i in range(46)]
    return np.array(out)


def window_end(starts):
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = np.datetime64(f"{starts[-1].astype(object).year + 1}-01-01")
    nxt = starts + np.timedelta64(8, "D")                        # last window of each year is short
    return np.minimum(ends, nxt)


def target_window(start, h):
    """First and last day of the official window h steps after the one starting on `start`.
    Not start + 8h days: the last window of each year is short, so the count restarts on 1 January."""
    year = start.astype("datetime64[Y]").astype(int) + 1970
    starts = windows((year, year + 1)); i = int(np.flatnonzero(starts == start)[0]) + h
    return starts[i], window_end(starts)[i] - np.timedelta64(1, "D")


def load_daily(raw, sensor, city_key):
    """All monthly files of one sensor/period -> dates (D,), lst, q, vt (D,H,W). None if not downloaded."""
    files = sorted(Path(raw).glob(f"lst/{sensor}/{city_key}/*.npz"))
    if not files:
        return None
    parts = [np.load(f) for f in files]
    parts = [p for p in parts if len(p["dates"])]
    return (np.concatenate([p["dates"] for p in parts]),
            *(np.concatenate([p[k].astype("float32") for p in parts]) for k in ("lst", "q", "vt")))


def composite(daily, starts, shape):
    """Recipe 1: mean LST of kept days, mean quality, nclear / 8, staleness, mean view time.
    stale = days from the newest clear day to the window end, capped at 120, / 120; it keeps growing."""
    T = len(starts)
    lst, qual, ncl, vt = (np.full((T, *shape), np.nan, "float32") for _ in range(4))
    stale = np.ones((T, *shape), "float32")
    if daily is None:
        return dict(lst=lst, qual=np.zeros_like(lst), nclear=np.zeros_like(lst), stale=stale, vt=vt)
    dates, L, Q, V = daily
    ends = window_end(starts)
    idx = np.searchsorted(starts, dates, side="right") - 1      # window of each day
    ok_day = (idx >= 0) & (dates < ends[np.clip(idx, 0, T - 1)])
    last_seen = np.full(shape, np.datetime64("NaT", "D"), "datetime64[D]")
    for t in range(T):
        sel = np.flatnonzero(ok_day & (idx == t))
        if len(sel):
            l = L[sel]; seen = np.isfinite(l)
            n = seen.sum(0)
            with np.errstate(invalid="ignore"):
                lst[t] = np.where(n > 0, np.nansum(l, 0) / np.maximum(n, 1), np.nan)
                qual[t] = np.where(n > 0, np.nansum(np.where(seen, Q[sel], 0), 0) / np.maximum(n, 1), 0)
                vt[t] = np.where(n > 0, np.nansum(np.where(seen, V[sel], 0), 0) / np.maximum(n, 1), np.nan)
            ncl[t] = n / 8.0
            for k, d in enumerate(dates[sel]):                      # days are in date order
                last_seen = np.where(seen[k], d, last_seen)
        else:
            qual[t] = 0; ncl[t] = 0
        age = (ends[t] - last_seen).astype("timedelta64[D]").astype("float64")
        stale[t] = np.where(np.isnat(last_seen), 1.0, np.minimum(age, CAP) / CAP)
    return dict(lst=lst, qual=np.nan_to_num(qual), nclear=ncl, stale=stale, vt=vt)


# ---------- normal season (climatology) ----------

def harmonics(doy):
    w = 2 * np.pi * np.asarray(doy, "float64") / 365.25
    cols = [np.ones_like(w)]
    for k in range(1, N_HARM + 1):
        cols += [np.cos(k * w), np.sin(k * w)]
    return np.stack(cols, -1)                                   # (n, 7)


def fit_climatology(lst, doy, train, class_map=None, iters=10):
    """Per pixel Huber fit (threshold 1.5 deg C) of 3 yearly harmonics on training windows only.
    Pixels with < 60 clear values take the mean coefficients of their class (or of the city)."""
    X = harmonics(doy[train])                                   # (n, 7)
    Y = lst[train].reshape(train.sum(), -1)                     # (n, P)
    seen = np.isfinite(Y); Yz = np.where(seen, Y, 0.0)
    P = Y.shape[1]
    beta = np.zeros((P, X.shape[1]))
    w = seen.astype("float64")
    for _ in range(iters):
        A = np.einsum("nk,np,nl->pkl", X, w, X) + 1e-6 * np.eye(X.shape[1])
        b = np.einsum("nk,np->pk", X, w * Yz)
        beta = np.linalg.solve(A, b[..., None])[..., 0]
        r = np.abs(Yz - X @ beta.T)
        w = seen * np.where(r <= HUBER, 1.0, HUBER / np.maximum(r, 1e-9))
    nclear = seen.sum(0)
    good = nclear >= MIN_CLEAR
    if good.any():
        fallback = beta[good].mean(0)
        cls = class_map.reshape(-1) if class_map is not None else np.zeros(P, int)
        for c in np.unique(cls):
            m = (cls == c)
            src = m & good
            beta[m & ~good] = beta[src].mean(0) if src.any() else fallback
    return beta.reshape(*lst.shape[1:], -1), nclear.reshape(lst.shape[1:])


def season(beta, doy):
    """Normal-season LST for each window: (T, H, W)."""
    return np.einsum("tk,hwk->thw", harmonics(doy), beta).astype("float32")


def season_lst(dyn, sc, per):
    """Normal-season LST in deg C from a scaled cube, (..., C, H, W) -> (..., H, W); per = day/night."""
    mu, sd = sc[f"season_{per}"]
    return dyn[..., DYNAMIC.index(f"season_{per}"), :, :] * sd + mu


def city_lst_quantiles(dyn, starts, land, sc, per):
    """Percentiles 0..100 of a city's own observed Aqua LST (deg C, clear land cells, training years, per = day/night).

    Gives each city its own sense of hot and cold: 38 deg C may be the 95th percentile in Mumbai but the 60th in Jaipur.
    dyn is the scaled cube (T, C, H, W); LST = season * sd + mu + anomaly * ANOM_SCALE, as in run_update.
    """
    starts = np.asarray(starts)
    tr = np.flatnonzero((starts >= np.datetime64(f"{TRAIN[0]}-01-01")) & (starts < np.datetime64(f"{TRAIN[1] + 1}-01-01")))
    lst = season_lst(dyn, sc, per)[tr] + dyn[tr, DYNAMIC.index(f"anom_aqua_{per}")] * ANOM_SCALE
    seen = (dyn[tr, DYNAMIC.index(f"mask_aqua_{per}")] > 0) & land[None]
    return np.percentile(lst[seen], np.arange(101)).astype("float32")


# ---------- damped persistence ----------

def last_seen_anomaly(anom):
    """For each window: the newest seen anomaly up to t, and steps since it was seen (inf if never)."""
    T = len(anom)
    last = np.zeros(anom.shape, "float32"); steps = np.full(anom.shape, np.inf, "float32")
    cur = np.zeros(anom.shape[1:], "float32"); age = np.full(anom.shape[1:], np.inf, "float32")
    for t in range(T):
        seen = np.isfinite(anom[t])
        cur = np.where(seen, anom[t], cur); age = np.where(seen, 0, age + 1)
        last[t], steps[t] = cur, age
    return last, steps


def damped(last, steps, phi, h):
    """Last seen anomaly fading toward zero: phi ** (steps + h) * last."""
    with np.errstate(over="ignore"):
        return np.where(np.isfinite(steps), last * phi ** (steps + h), 0.0).astype("float32")


def fit_phi(anom, last, steps, train):
    """One phi in [0, 1] per city and day/night: least squares over training windows, horizons 1-3."""
    grid = np.linspace(0, 1, 101)
    err = np.zeros_like(grid)
    T = len(anom)
    for h in (1, 2, 3):
        t = np.flatnonzero(train[:T - h])
        tgt = anom[t + h]; ok = np.isfinite(tgt) & np.isfinite(steps[t])
        if not ok.any():
            continue
        a, s, y = last[t][ok], steps[t][ok], tgt[ok]
        err += np.array([((a * g ** (s + h) - y) ** 2).mean() for g in grid])
    return float(grid[np.argmin(err)])


# ---------- weather from ERA5-Land box tables ----------

def era5_windows(raw, city_key, starts, lon):
    """8-day means of ERA5-Land box tables, plus u,v at the 3 h before each overpass (local solar time)."""
    files = sorted(Path(raw).glob(f"table/era5_land/{city_key}/*.csv.gz"))
    if not files:
        return None
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True).dropna(subset=["t"])
    d = d.reset_index(drop=True)
    t = pd.to_datetime(d["t"])
    T2, TD = d.temperature_2m - 273.15, d.dewpoint_temperature_2m - 273.15
    es = lambda x: 6.112 * np.exp(17.62 * x / (243.12 + x))
    hourly = pd.DataFrame({
        "t2m": T2, "rh": 100 * es(TD) / es(T2),
        "wind_speed": np.hypot(d.u_component_of_wind_10m, d.v_component_of_wind_10m),
        "rain_mm": 1000 * d.total_precipitation_hourly, "soil_moisture": d.volumetric_soil_water_layer_1,
        "solar": d.surface_solar_radiation_downwards_hourly / 3600.0,
        "u": d.u_component_of_wind_10m, "v": d.v_component_of_wind_10m})   # same row index as d (no re-alignment)
    hourly.index = t
    hourly["w"] = np.searchsorted(starts.astype("datetime64[ns]"), t.values, side="right") - 1
    solar_hour = (t.dt.hour + t.dt.minute / 60 + lon / 15) % 24
    g = hourly[hourly.w >= 0].groupby("w")
    out = g[["t2m", "rh", "wind_speed", "soil_moisture", "solar"]].mean()
    out["rain_log1p"] = np.log1p(g["rain_mm"].sum() / 8)          # mm per day
    for tag, lo, hi in (("day", 10.5, 13.5), ("night", 22.5, 25.5)):
        sh = solar_hour.values; m = ((sh >= lo) & (sh < hi)) | ((sh + 24 >= lo) & (sh + 24 < hi))
        gw = hourly[m & (hourly.w >= 0).values].groupby("w")
        out[f"u_{tag}"], out[f"v_{tag}"] = gw["u"].mean(), gw["v"].mean()
    return out.reindex(range(len(starts)))


# ---------- surface layers, extra weather, sea temperature, GFS ----------

def carry_forward(a):
    """Newest finite value up to each window (never a later one) and windows since it was seen (inf if never)."""
    out = np.full(a.shape, np.nan, "float32"); age = np.full(a.shape, np.inf, "float32")
    cur = np.full(a.shape[1:], np.nan, "float32"); ag = np.full(a.shape[1:], np.inf, "float32")
    for t in range(len(a)):
        ok = np.isfinite(a[t])
        cur = np.where(ok, a[t], cur); ag = np.where(ok, 0, ag + 1)
        out[t], age[t] = cur, ag
    return out, age


def fill_with_train_mean(a, train):
    """Fill missing values with the mean over training windows, so later years never leak into earlier inputs."""
    v = a[train]; v = v[np.isfinite(v)]
    return np.where(np.isfinite(a), a, v.mean() if v.size else 0.0)


def stack_series(raw, name, key, band, starts, shape):
    """8-day stack files (one per year, already on the official windows) -> (T, H, W), NaN where missing."""
    out = np.full((len(starts), *shape), np.nan, "float32")
    for f in sorted(Path(raw).glob(f"stack/{name}/{key}/*.npz")):
        z = np.load(f)
        if band not in z.files:
            continue
        i = np.searchsorted(starts, z["start"].astype("datetime64[D]"))
        ok = (i < len(starts)) & (starts[np.minimum(i, len(starts) - 1)] == z["start"])
        out[i[ok]] = z[band][ok]
    return out


def surface(raw, key, starts, shape, train):
    """ndvi (MODIS, 16-day), ndbi/ndwi (Landsat 8/9, 2013 on), albedo, aod: carried forward from the past only.
    landsat_age = days since the last clear Landsat value, capped at 120, / 120."""
    out, found = {}, {}
    ndvi, _ = carry_forward(stack_series(raw, "vegetation", key, "NDVI", starts, shape))
    out["ndvi"] = np.clip(np.nan_to_num(ndvi), -1, 1); found["vegetation"] = bool(np.isfinite(ndvi).any())
    l8 = {b: stack_series(raw, "landsat8", key, b, starts, shape) for b in ("ndbi", "ndwi")}
    l9 = {b: stack_series(raw, "landsat9", key, b, starts, shape) for b in ("ndbi", "ndwi")}
    age = None
    for b in ("ndbi", "ndwi"):
        with np.errstate(all="ignore"):
            both = np.where(np.isfinite(l8[b]) & np.isfinite(l9[b]), (l8[b] + l9[b]) / 2, np.where(np.isfinite(l8[b]), l8[b], l9[b]))
        v, a = carry_forward(np.clip(both, -1, 1))
        out[b] = np.nan_to_num(v); age = a if age is None else age
    out["landsat_age"] = np.minimum(np.where(np.isfinite(age), age * 8, CAP), CAP) / CAP
    found["landsat"] = bool(np.isfinite(age).any())
    for name, band, ch in (("albedo", "Albedo_WSA_shortwave", "albedo"), ("aerosol", "Optical_Depth_055", "aod")):
        v, _ = carry_forward(stack_series(raw, name, key, band, starts, shape))
        found[name] = bool(np.isfinite(v).any())
        out[ch] = fill_with_train_mean(v, train)                    # before the first value: city mean
    return out, found


def _windowed(raw, table, key, starts):
    files = sorted(Path(raw).glob(f"table/{table}/{key}/*.csv.gz"))
    if not files:
        return None
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True).dropna(subset=["t"])
    t = pd.to_datetime(d.pop("t"))
    d["w"] = np.searchsorted(starts.astype("datetime64[ns]"), t.values, side="right") - 1
    return d[d.w >= 0].groupby("w").mean().reindex(range(len(starts)))


def era5_extra(raw, key, starts):
    """ERA5 cloud cover (0-1) and boundary-layer height (m); OISST sea temperature (deg C, stored x100)."""
    e, o = _windowed(raw, "era5", key, starts), _windowed(raw, "oisst", key, starts)
    out = {}
    if e is not None:
        out["cloud"], out["blh"] = e["total_cloud_cover"].values, e["boundary_layer_height"].values
    if o is not None:
        out["sst"] = o["sst"].values * 0.01
    return out


GFS_COLS = {"t2m": "temperature_2m_above_ground", "rh": "relative_humidity_2m_above_ground",
            "u": "u_component_of_wind_10m_above_ground", "v": "v_component_of_wind_10m_above_ground",
            "rain": "total_precipitation_surface", "cloud": "total_cloud_cover_entire_atmosphere",
            "solar": "downward_shortwave_radiation_flux"}


def gfs_future(raw, key, starts, normal):
    """Track B inputs, (T, 3, 8): for forecast date t, the newest GFS 00 UTC run issued on or before the last
    day of window t. Horizon 1 = forecast days 1-8, horizon 2 = days 9-16; GFS stops at 16 days, so
    horizon 3 keeps f_available = 0. Values are raw units here; build_city scales them like the ERA5 inputs."""
    files = sorted(Path(raw).glob(f"table/gfs/{key}/*.csv.gz"))
    F = np.zeros((len(starts), 3, len(FUTURE)), "float32")
    if not files:
        return F, False
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    run = pd.to_datetime(d["run"]).values.astype("datetime64[D]")
    d = d.iloc[np.argsort(run)]; run = np.sort(run)
    last_day = window_end(starts) - np.timedelta64(1, "D")
    j = np.searchsorted(run, last_day, side="right") - 1               # newest run not after the forecast date
    nx, ny = normal; r = np.hypot(nx, ny) or 1.0
    # steps in a full run: 144 for days 1-8, 28 (64 since June 2019) for days 9-16. Until 23 July 2016 runs had 12, about 36 h
    for h, sfx, steps in ((0, "d1_8", 72), (1, "d9_16", 14)):
        col = lambda n: d[f"{GFS_COLS[n]}_{sfx}"].values
        ok_run = (d[f"n_{sfx}"].values >= steps) & np.isfinite(col("t2m"))
        u, v = col("u"), col("v")
        vals = {"f_t2m": col("t2m"), "f_rh": col("rh"), "f_wind": np.hypot(u, v),
                "f_rain_log1p": np.log1p(np.clip(col("rain"), 0, None)), "f_cloud": col("cloud") / 100,
                "f_solar": col("solar"), "f_onshore": -(u * nx + v * ny) / r / 5.0}
        fresh = (j >= 0) & (last_day - run[np.maximum(j, 0)] <= np.timedelta64(3, "D"))   # no stale runs
        use = fresh & ok_run[np.maximum(j, 0)]
        for n, a in vals.items():
            F[use, h, FUTURE.index(n)] = np.nan_to_num(a[j[use]])
        F[use, h, FUTURE.index("f_available")] = 1.0
    return F, bool(F[..., FUTURE.index("f_available")].any())


# ---------- static maps ----------

def static_maps(raw, key, cells, spec, year=2015):
    """13 fixed maps. Built layers use the GHSL epoch at or before `year`; land cover the year before."""
    H, W = spec.height, spec.width
    grid = lambda col: to_grid(cells, col, H, W)
    out = {n: np.zeros((H, W), "float32") for n in STATIC}
    p = Path(raw) / "static"
    if (f := p / "dem" / key / "0.npz").exists():
        dem = np.nan_to_num(np.load(f)["DEM"]); out["elevation"] = dem
        gy, gx = np.gradient(dem, spec.cell); out["slope"] = np.degrees(np.arctan(np.hypot(gx, gy)))
    epoch = lambda name: max([int(f.stem) for f in (p / name / key).glob("*.npz") if int(f.stem) <= year] or [0])
    if (e := epoch("ghsl_built_s")):
        out["built_frac"] = np.nan_to_num(np.load(p / "ghsl_built_s" / key / f"{e}.npz")["built_surface"]) / 1e6 * 1e2
    if (f := p / "ghsl_built_h" / key / "2018.npz").exists():
        out["built_height"] = np.nan_to_num(np.load(f)["built_height"])
    if (e := epoch("ghsl_pop")):
        out["log_population"] = np.log1p(np.clip(np.nan_to_num(np.load(p / "ghsl_pop" / key / f"{e}.npz")["population_count"]), 0, None))
    dw = sorted((p / "dynamic_world" / key).glob("*.npz"))
    if dw:
        z = np.load(dw[0])                                         # earliest year: least use of the future
        for n in ("water", "trees", "crops", "grass", "bare"):
            out[f"lc_{n}"] = np.nan_to_num(z[n])
    out["near_sea"] = np.exp(-grid("d_sea_km") / 20)
    out["near_tidal"] = np.exp(-grid("d_tidal_km") / 5)
    out["land"] = grid("land").astype("float32")
    return np.nan_to_num(np.stack([out[n] for n in STATIC])).astype("float32")     # no-data never reaches the model


def to_grid(cells, col, H, W, fill=0.0):
    a = np.full((H, W), fill, "float32")
    a[cells["row"].values, cells["col"].values] = cells[col].astype("float32").values
    return a


# ---------- one city ----------

def merged_view(raw_dirs, city, tmp):
    """Return a folder whose lst/, table/, static/ trees list every download folder's files for `city`."""
    view = tmp / city
    if view.exists():
        shutil.rmtree(view)
    for d in raw_dirs:
        for f in d.glob(f"*/*/{city}/*"):
            dst = view / f.relative_to(d)
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                try:
                    dst.hardlink_to(f)
                except OSError:
                    shutil.copy2(f, dst)
    return view


def build_city(raw, key, cells, spec, years=(2003, 2026), code=0, weather=True, log=None, train_years=TRAIN):
    """Unscaled cube for one city (scaling needs all cities, see scalers). Everything fitted uses train_years only."""
    H, W = spec.height, spec.width
    starts = windows(years)
    T = len(starts)
    doy = np.array([(s - s.astype("datetime64[Y]")).astype(int) + 4 for s in starts])   # window middle
    train = (starts >= np.datetime64(f"{train_years[0]}-01-01")) & (starts < np.datetime64(f"{train_years[1] + 1}-01-01"))
    land = to_grid(cells, "land", H, W) > 0.5
    dw = sorted((Path(raw) / "static" / "dynamic_world" / key).glob("*.npz"))
    cls = None
    if dw:
        z = np.load(dw[0]); names = [n for n in z.files]
        cls = np.nan_to_num(np.stack([z[n] for n in names])).argmax(0)

    dyn = {n: np.zeros((T, H, W), "float32") for n in DYNAMIC}
    meta = {"sources": {}, "phi": {}}
    seasons, anoms = {}, {}
    for s in SENSORS:
        sat, period = s.split("_")
        if log:
            log(f"  {key}: {s} composites and normal season")
        folder = f"{s}_{period}" if sat == "viirs" else s      # VIIRS downloads sit in viirs_day_day/, viirs_night_night/
        c = composite(load_daily(raw, folder, key), starts, (H, W))
        meta["sources"][s] = bool(np.isfinite(c["lst"]).any())
        if not meta["sources"][s]:
            dyn[f"stale_{s}"][:] = 1.0
            continue
        tr = train if sat != "viirs" else train & (starts >= np.datetime64("2012-01-01"))
        beta, _ = fit_climatology(c["lst"], doy, tr, cls)
        clim = season(beta, doy)
        a = c["lst"] - clim
        seen = np.isfinite(a) & land
        anoms[s], seasons[s] = np.where(seen, a, np.nan), clim
        dyn[f"anom_{s}"] = np.where(seen, a, 0) / ANOM_SCALE
        dyn[f"mask_{s}"] = seen.astype("float32")
        dyn[f"stale_{s}"] = c["stale"]
        dyn[f"qual_{s}"] = np.where(seen, c["qual"], 0)
        dyn[f"nclear_{s}"] = c["nclear"]
        vt_mean = np.nanmean(c["vt"][train]) if np.isfinite(c["vt"][train]).any() else 0.0
        dyn[f"dview_{s}"] = np.where(seen, np.nan_to_num(c["vt"] - vt_mean), 0)

    # weather (ERA5-Land box means, the same value over the whole grid)
    lon = float(cells["lon"].mean()) if "lon" in cells else 75.0
    wx = era5_windows(raw, key, starts, lon) if weather else None
    wind = np.zeros((T, 2, 2, H, W), "float32")
    meta["sources"]["era5_land"] = wx is not None
    if wx is not None:
        ins = cells[cells["inside_city"].astype(bool)]
        nx, ny = float(ins["nx"].mean()), float(ins["ny"].mean()); r = np.hypot(nx, ny) or 1.0
        near_sea = np.exp(-to_grid(cells, "d_sea_km", H, W) / 20)
        for n in ("t2m", "rh", "wind_speed", "rain_log1p", "soil_moisture", "solar"):
            dyn[n][:] = np.nan_to_num(wx[n].values)[:, None, None]
        for p, tag in enumerate(("day", "night")):
            u, v = np.nan_to_num(wx[f"u_{tag}"].values), np.nan_to_num(wx[f"v_{tag}"].values)
            onshore = -(u * nx + v * ny) / r                   # > 0: wind from the sea
            dyn[f"onshore_{tag}"][:] = (onshore / 5.0)[:, None, None]
            wind[:, p, 0], wind[:, p, 1] = (u / 5.0)[:, None, None], (v / 5.0)[:, None, None]
        dyn["sea_breeze"] = np.maximum(dyn["onshore_day"], 0) * near_sea          # fades inland, 0 far from sea
        ex = era5_extra(raw, key, starts)
        for n in ("cloud", "blh"):
            if n in ex:
                dyn[n][:] = fill_with_train_mean(ex[n], train)[:, None, None]
        if "sst" in ex:
            dt_ls = wx["t2m"].values - ex["sst"]
            dyn["land_sea_dt"][:] = fill_with_train_mean(dt_ls, train)[:, None, None]
        meta["sources"]["era5"], meta["sources"]["oisst"] = "cloud" in ex, "sst" in ex

    surf, found = surface(raw, key, starts, (H, W), train)
    for n, a in surf.items():
        dyn[n] = np.where(land, a, 0).astype("float32")
    meta["sources"].update(found)

    dyn["doy_sin"][:] = np.sin(2 * np.pi * doy / 365.25)[:, None, None]
    dyn["doy_cos"][:] = np.cos(2 * np.pi * doy / 365.25)[:, None, None]
    if "aqua_day" in seasons:
        dyn["season_day"], dyn["season_night"] = seasons["aqua_day"], seasons.get("aqua_night", seasons["aqua_day"])

    # targets and damped persistence (Aqua, the plan's target sensor)
    y = np.zeros((T, 6, H, W), "float32"); w = np.zeros_like(y); dp = np.zeros_like(y)
    for p, s in enumerate(("aqua_day", "aqua_night")):
        if s not in anoms:
            continue
        a = anoms[s]
        last, steps = last_seen_anomaly(a)
        phi = fit_phi(a, last, steps, train); meta["phi"][s] = phi
        q = dyn[f"qual_{s}"]
        for h in (1, 2, 3):
            k = 3 * p + h - 1
            y[:T - h, k] = np.nan_to_num(a[h:])
            w[:T - h, k] = (np.isfinite(a[h:]) & land) * q[h:]           # land x seen x quality
            dp[:, k] = damped(last, steps, phi, h)
    ins = cells[cells["inside_city"].astype(bool)]
    F, meta["sources"]["gfs"] = gfs_future(raw, key, starts, (float(ins["nx"].mean()), float(ins["ny"].mean())))
    if F[train, 0, FUTURE.index("f_available")].sum() < MIN_GFS:       # too little to learn from: do not show it later either
        F[:] = 0; meta["sources"]["gfs"] = False
    future = np.broadcast_to(F[..., None, None], (T, 3, len(FUTURE), H, W)).copy()
    return dict(dates=starts, dyn=dyn, static=static_maps(raw, key, cells, spec), future=future, wind=wind,
                damped=dp, y=y, w=w, city=code, meta=meta, train=train)


# ---------- scaling across cities, saving ----------

STANDARDISE = ["albedo", "aod", "t2m", "rh", "wind_speed", "rain_log1p",
               "soil_moisture", "solar", "cloud", "blh", "land_sea_dt", "season_day", "season_night"]
STANDARDISE_STATIC = ["elevation", "slope", "built_frac", "built_height", "log_population"]


def scalers(cubes):
    """Mean and spread per channel, pooled over all cities' training windows and land cells."""
    out = {}
    for n in STANDARDISE:
        v = np.concatenate([c["dyn"][n][c["train"]][:, c["static"][-1] > 0.5].ravel() for c in cubes.values()])
        v = v[np.isfinite(v)]
        out[n] = (float(v.mean()), float(v.std() or 1.0)) if v.size and v.std() > 0 else (0.0, 1.0)
    for n in STANDARDISE_STATIC:
        i = STATIC.index(n)
        v = np.concatenate([c["static"][i][c["static"][-1] > 0.5] for c in cubes.values()])
        out["static_" + n] = (float(v.mean()), float(v.std() or 1.0)) if v.size and v.std() > 0 else (0.0, 1.0)
    return out


def apply_and_save(c, sc, path):
    dyn = c["dyn"]
    for n in STANDARDISE:
        m, s = sc[n]
        dyn[n] = np.clip((dyn[n] - m) / s, -5, 5)
        if n in ("albedo", "aod"):                                   # per-cell maps: sea cells stay 0
            dyn[n] = np.where(c["static"][-1] > 0.5, dyn[n], 0)
    fut = c["future"]
    avail = fut[:, :, FUTURE.index("f_available")] > 0
    for f, n in (("f_t2m", "t2m"), ("f_rh", "rh"), ("f_wind", "wind_speed"), ("f_solar", "solar")):
        m, s = sc[n]; i = FUTURE.index(f)
        fut[:, :, i] = np.where(avail, np.clip((fut[:, :, i] - m) / s, -5, 5), 0)
    static = c["static"].copy()
    for n in STANDARDISE_STATIC:
        m, s = sc["static_" + n]; i = STATIC.index(n)
        static[i] = np.clip((static[i] - m) / s, -5, 5)
    D = np.stack([dyn[n] for n in DYNAMIC], 1).astype("float16")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, dates=c["dates"], dyn=D, static=static, future=c["future"].astype("float16"),
             wind=c["wind"].astype("float16"), damped=c["damped"], y=c["y"], w=c["w"], city=np.int64(c["city"]))
    return {"T": len(c["dates"]), "shape": list(D.shape[2:]), **c["meta"],
            "seen_share_train": float(c["w"][c["train"], 0].mean())}


def city_code(key):
    names = city_names()
    return names.index(key) + 1 if key in names else 0      # test-only cities use the unseen-city code
