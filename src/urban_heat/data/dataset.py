"""Cubes in memory: loading, made-up cubes for tests, the train/validation/test split, tracks and the wind control."""
import json
from pathlib import Path

import numpy as np

from ..channels import DYNAMIC, FUTURE, STATIC, T_IN
from ..config import DATA, city_names
from .cube import harmonics

KEYS = ("dyn", "static", "future", "wind", "damped", "y", "w")
# city-mean weather and, where GFS forecasts it, the forecast channel. Wind direction stays as it is: it is physical
WEATHER = {"t2m": "f_t2m", "rh": "f_rh", "wind_speed": "f_wind", "rain_log1p": "f_rain_log1p", "cloud": "f_cloud",
           "solar": "f_solar", "soil_moisture": None, "blh": None, "land_sea_dt": None}


def load(cfg, float32=False, cubes=None):
    """The cubes of an experiment (cubes: read them from another folder), weather converted if data.weather asks for it."""
    data = cfg["data"]; weather = data.get("weather", "raw")
    out, dates = load_cubes(cubes or data["cubes"], data.get("cities") or city_names(), float32)
    if weather == "departures":
        weather_departures(out, dates, data["train_years"])
    elif weather != "raw":
        raise ValueError(f"data.weather must be raw or departures, not {weather!r}")
    return out, dates


def weather_departures(cubes, dates, train_years):
    """Replace weather by its departure from the normal of the city and time of year, in place, in units of its usual
    spread. Fitted on training windows only. ERA5: 3 yearly harmonics. GFS has few training years, so its normal is a
    straight line (offset and slope) on the ERA5 normal of the window it forecasts."""
    train, normal = {}, {}
    for n, d in dates.items():
        year = d.astype("datetime64[Y]").astype(int) + 1970
        train[n] = (year >= train_years[0]) & (year <= train_years[1])
    doy = lambda d: (d - d.astype("datetime64[Y]")).astype(int) + 1
    for name, f_name in WEATHER.items():
        k, dep = DYNAMIC.index(name), {}
        for n, c in cubes.items():
            v = c["dyn"][:, k, 0, 0].astype("float64")             # one value for the whole grid
            X = harmonics(doy(dates[n]))
            normal[n] = np.linalg.lstsq(X[train[n]], v[train[n]], rcond=None)[0]
            dep[n] = v - X @ normal[n]
        spread = np.concatenate([dep[n][train[n]] for n in cubes]).std() or 1.0
        for n, c in cubes.items():
            c["dyn"][:, k] = np.clip(dep[n] / spread, -5, 5)[:, None, None]
        if f_name is None:
            continue
        k, dep = FUTURE.index(f_name), {}
        for n, c in cubes.items():
            for h in range(c["future"].shape[1]):
                on = c["future"][:, h, FUTURE.index("f_available"), 0, 0] > 0
                fit = on & train[n]
                if fit.any():                                      # else the channel is all zero in training
                    v = c["future"][:, h, k, 0, 0].astype("float64")
                    base = harmonics(doy(dates[n] + 8 * (h + 1))) @ normal[n]
                    A = np.stack([np.ones_like(base), base], 1)
                    dep[n, h] = v - A @ np.linalg.lstsq(A[fit], v[fit], rcond=None)[0], on, fit
        if dep:
            spread = np.concatenate([d[fit] for d, _, fit in dep.values()]).std() or 1.0
            for (n, h), (d, on, _) in dep.items():
                cubes[n]["future"][:, h, k] = np.where(on, np.clip(d / spread, -5, 5), 0)[:, None, None]


def load_cubes(cubes_dir, cities, float32=False):
    """city -> arrays, city -> dates. float32: unpack the float16 arrays (faster to use, twice the memory)."""
    cubes, dates = {}, {}
    for i, n in enumerate(city_names(), start=1):
        if n not in cities:
            continue
        z = np.load(Path(cubes_dir) / f"{n}.npz")
        cubes[n] = {k: z[k].astype("float32") if float32 else z[k] for k in KEYS} | {"city": i}
        dates[n] = z["dates"].astype("datetime64[D]")
    return cubes, dates


def synthetic_cubes(cities, T=1100, seed=0):
    """Made-up cubes with real grid sizes, for timing and pipeline checks. Not for results."""
    sizes = json.loads((DATA / "grids" / "specs.json").read_text())
    r = np.random.default_rng(seed)
    cubes, dates = {}, {}
    for i, n in enumerate(city_names(), start=1):
        if n not in cities:
            continue
        H, W = sizes[n]["height"], sizes[n]["width"]
        a = r.normal(size=(T + 3, H, W)).astype("float16").cumsum(0).astype("float32") * 0.1
        seen = (r.random((T + 3, H, W)) > 0.4).astype("float32")
        dyn = r.normal(size=(T, len(DYNAMIC), H, W)).astype("float32")
        dyn[:, 0] = a[:T] * seen[:T]
        y = np.stack([a[1 + h:T + 1 + h] * seen[1 + h:T + 1 + h] for h in (0, 1, 2)] * 2, 1)
        w = np.stack([seen[1 + h:T + 1 + h] for h in (0, 1, 2)] * 2, 1)
        cubes[n] = dict(dyn=dyn, static=np.ones((len(STATIC), H, W), "float32"),
                        future=r.normal(size=(T, 3, len(FUTURE), H, W)).astype("float32"),
                        wind=r.normal(size=(T, 2, 2, H, W)).astype("float32"),
                        damped=0.5 * np.repeat(dyn[:, :1], 6, 1), y=y, w=w, city=i)
        dates[n] = np.datetime64("2003-01-01") + 8 * np.arange(T)
    return cubes, dates


def split_times(dates, years):
    """Indices t whose 8 inputs and 3 targets (8-day steps) all fall inside `years`.
    That leaves the 11-step gap between sets that PROTOCOL.md asks for."""
    first, last = (np.datetime64(f"{years[0]}-01-01"), np.datetime64(f"{years[1] + 1}-01-01"))
    t = np.arange(T_IN - 1, len(dates) - 3)
    start, end = dates[t - T_IN + 1], dates[t] + np.timedelta64(24, "D")
    return t[(start >= first) & (end < last)]


def prepare(cubes, dates, cfg, seed):
    track, variant = cfg["track"], cfg["model"]["variant"]
    rng = np.random.default_rng(1000 + seed)
    for n, c in cubes.items():
        if track == "A":                                   # past data only
            c["future"] = np.zeros_like(c["future"])
        if variant == "M5":                                # control: wind swapped between dates of the same month
            month = dates[n].astype("datetime64[M]").astype(int) % 12
            perm = np.arange(len(month))
            for m in range(12):
                idx = np.flatnonzero(month == m)
                perm[idx] = rng.permutation(idx)
            c["wind"] = c["wind"][perm]
    return cubes
