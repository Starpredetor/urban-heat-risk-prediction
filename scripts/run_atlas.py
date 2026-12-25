"""Phase 5: historical UHI atlas, plus notebook 00 checks 2 and 3 (clear-sky share, onshore wind by hour).

    python -u scripts/run_atlas.py                       # every city with complete Aqua downloads, in parallel
    python -u scripts/run_atlas.py --cities mumbai kochi kolkata

Statistics use 2003-2020 (trends "to 2020"); hotspot epochs 2003-2010, 2011-2018, 2019-2021. Test years 2022+ unused.
Seasons: hot = Mar-May, monsoon = the city's months in config/cities.yaml, post-monsoon = the 2 months after,
winter = the rest (for Chennai this "winter" holds Jun-Sep, its dry south-west-monsoon period).
SUHI: urban = built > 50% inside the city (top 10% built inside the city if < 10 cells reach 50% at 1 km); reference = built < 10%, not water, outside the city, elevation within
+-50 m of the urban mean, distance to sea within the urban range +-5 km (dropped if < 10 cells qualify).
Writes runs/atlas/: suhi.csv, trends.csv, drivers.csv, clear_share.csv, wind_hours.csv, hotspot_classes.csv,
<city>_atlas.npz (maps for the dashboard) and figures.
"""
import argparse
import json
import shutil
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from run_phase3 import _merged_view
from src import cube
from src.channels import STATIC
from src.config import DATA, city, city_names
from src.grid import GridSpec
from src.hotspots import gi_star

warnings.filterwarnings("ignore", category=RuntimeWarning)
YEARS = (2003, 2020)
EPOCHS = {"2003-2010": (2003, 2010), "2011-2018": (2011, 2018), "2019-2021": (2019, 2021)}
SEASONS = ["hot", "monsoon", "post_monsoon", "winter"]
OUT = ROOT / "runs" / "atlas"


def season_of(months, monsoon):
    mon = set(monsoon); post = {(max(monsoon) % 12) + 1, (max(monsoon) + 1) % 12 + 1} - mon
    return np.array(["monsoon" if m in mon else "hot" if m in (3, 4, 5) else "post_monsoon" if m in post else "winter"
                     for m in months])


def mann_kendall(x):
    """x (Y, P) yearly values with NaN. Returns Sen slope per year, z, p (two-sided), per column."""
    from scipy.stats import norm
    Y = len(x); i, j = np.triu_indices(Y, 1)
    d = x[j] - x[i]; ok = np.isfinite(d)
    S = np.where(ok, np.sign(d), 0).sum(0); n = np.isfinite(x).sum(0).astype(float)
    var = n * (n - 1) * (2 * n + 5) / 18
    z = np.where(S > 0, (S - 1) / np.sqrt(np.maximum(var, 1e-9)), np.where(S < 0, (S + 1) / np.sqrt(np.maximum(var, 1e-9)), 0))
    slope = np.nanmedian(np.where(ok, d / (j - i)[:, None], np.nan), 0)
    p = 2 * norm.sf(np.abs(z))
    return np.where(n >= 8, slope, np.nan), z, np.where(n >= 8, p, np.nan)


LINKS = ROOT / "runs" / "_atlas_links"          # temporary: one folder view of every download folder


def one_city(c):
    t0 = time.time(); log = lambda m: print(f"  {c}: {m} ({time.time() - t0:.0f}s)", flush=True)
    raw_dirs = [p for p in (DATA / "raw").iterdir() if p.is_dir()]
    view = _merged_view(raw_dirs, c, LINKS)
    spec = GridSpec(**json.loads((DATA / "grids" / "specs.json").read_text())[c])
    cells = gpd.read_file(DATA / "grids" / f"{c}.gpkg")
    H, W = spec.height, spec.width
    grid = lambda col: cube._to_grid(cells, col, H, W)
    land = grid("land") > 0.5; inside = (grid("inside_city") > 0.5) & land; d_sea = grid("d_sea_km")
    st = cube.static_maps(view, c, cells, spec, year=2015)
    built, elev, water = st[STATIC.index("built_frac")], st[STATIC.index("elevation")], st[STATIC.index("lc_water")]
    # built_frac is a fraction of the 1 km cell (GHSL m2 per 100 m pixel, averaged)
    urban, urban_rule = inside & (built > 0.5), "built>50%"
    if urban.sum() < 10 and inside.any():                         # few 1 km cells exceed 50%: top decile instead
        urban, urban_rule = inside & (built >= np.quantile(built[inside], 0.9)), "top 10% built inside city"
    ref = land & ~inside & (built < 0.1) & (water < 0.5)
    if urban.any():
        ref_e = ref & (np.abs(elev - elev[urban].mean()) <= 50)
        ref_s = ref_e & (d_sea >= d_sea[urban].min() - 5) & (d_sea <= d_sea[urban].max() + 5)
        ref, ref_rule = (ref_s, "elevation+sea") if ref_s.sum() >= 10 else (ref_e, "elevation") if ref_e.sum() >= 10 else (ref, "built<10%")
    else:
        ref_rule = "no urban cells"
    monsoon = city(c)["monsoon"]
    res = {"city": c, "suhi": [], "trend": [], "drivers": [], "clear": [], "wind": [], "classes": [], "maps": {}}
    starts = cube.windows((2003, 2021))
    yr = starts.astype("datetime64[Y]").astype(int) + 1970
    mo = starts.astype("datetime64[M]").astype(int) % 12 + 1
    sea = season_of(mo, monsoon)
    in_stats = yr <= YEARS[1]
    log(f"urban {int(urban.sum())} cells ({urban_rule}), reference {int(ref.sum())} ({ref_rule})")

    for sensor in ("aqua_day", "aqua_night", "terra_day", "terra_night"):
        daily = cube.load_daily(view, sensor, c)
        if daily is None:
            continue
        comp = cube.composite(daily, starts, (H, W))["lst"]
        comp[:, ~land] = np.nan
        period = sensor.split("_")[1]
        # clear-sky share per month (notebook 00, check 2), Aqua only, daily data, 2003-2021
        if sensor.startswith("aqua"):
            d, L = daily[0], daily[1]
            m_ = d.astype("datetime64[M]").astype(int) % 12 + 1; y_ = d.astype("datetime64[Y]").astype(int) + 1970
            share = np.isfinite(L[:, land]).mean(1)
            for m in range(1, 13):
                sel = (m_ == m) & (y_ <= 2021)
                res["clear"].append({"city": c, "period": period, "month": m, "clear_share": float(share[sel].mean())})
        # trends 2003-2020: yearly means (years with >= 10 clear composites per cell)
        Y = np.arange(YEARS[0], YEARS[1] + 1)
        ann = np.full((len(Y), H * W), np.nan)
        for k, y in enumerate(Y):
            v = comp[yr == y].reshape((yr == y).sum(), -1)
            nok = np.isfinite(v).sum(0); ann[k] = np.where(nok >= 10, np.nanmean(v, 0), np.nan)
        slope, z, p = mann_kendall(ann)
        cm = np.nanmean(np.where(inside.ravel()[None], ann, np.nan), 1)          # city-mean series
        cs, cz, cp = mann_kendall(cm[:, None])
        res["trend"].append({"city": c, "sensor": sensor, "city_slope_c_per_decade": round(float(cs[0]) * 10, 3),
                             "city_p": round(float(cp[0]), 4), "share_cells_sig_warming": float(np.nanmean((p < 0.05) & (slope > 0), where=inside.ravel()))})
        if not sensor.startswith("aqua"):
            continue
        res["maps"][f"trend_{period}"] = (slope * 10).reshape(H, W).astype("float32")
        res["maps"][f"trend_sig_{period}"] = (p < 0.05).reshape(H, W)
        # seasonal maps and SUHI (2003-2020)
        for s in SEASONS:
            sel = in_stats & (sea == s)
            res["maps"][f"lst_{period}_{s}"] = np.nanmean(comp[sel], 0).astype("float32")
        ok_t = (np.isfinite(comp[:, urban]).mean(1) >= 0.3) & (np.isfinite(comp[:, ref]).mean(1) >= 0.3) if urban.any() and ref.any() else np.zeros(len(starts), bool)
        suhi = np.where(ok_t, np.nanmean(comp[:, urban], 1) - np.nanmean(comp[:, ref], 1), np.nan) if ok_t.any() else np.full(len(starts), np.nan)
        for s in SEASONS + ["all"]:
            sel = in_stats & ((sea == s) if s != "all" else True)
            res["suhi"].append({"city": c, "period": period, "season": s, "suhi_c": round(float(np.nanmean(suhi[sel])), 3),
                                "sd": round(float(np.nanstd(suhi[sel])), 3), "n_composites": int(np.isfinite(suhi[sel]).sum()),
                                "urban_cells": int(urban.sum()), "urban_rule": urban_rule, "ref_cells": int(ref.sum()), "ref_rule": ref_rule})
        # spatial drivers: Spearman across land cells of seasonal mean LST, per season (season held fixed)
        ndvi = np.nanmean(cube.stack_series(view, "vegetation", c, "NDVI", starts, (H, W))[in_stats], 0)
        ndbi = np.nanmean(cube.stack_series(view, "landsat8", c, "ndbi", starts, (H, W))[in_stats], 0)
        from scipy.stats import spearmanr
        for s in SEASONS:
            lst = res["maps"][f"lst_{period}_{s}"]
            for nm, v in (("ndvi", ndvi), ("ndbi", ndbi), ("built_frac", built), ("distance_to_sea", d_sea), ("elevation", elev)):
                m = land & np.isfinite(lst) & np.isfinite(v)
                r = spearmanr(lst[m], v[m]).statistic if m.sum() > 20 else np.nan
                res["drivers"].append({"city": c, "period": period, "season": s, "driver": nm, "spearman": round(float(r), 3)})
        # historical hotspots: Gi* on season-year mean maps; class per epoch (hot in >= half of its season-years)
        hot_ep = []
        for e, (a0, a1) in EPOCHS.items():
            maps, uses = [], []
            for y in range(a0, a1 + 1):
                for s in SEASONS:
                    sel = (yr == y) & (sea == s)
                    v = comp[sel]; n_ok = np.isfinite(v).sum(0)
                    mmap = np.where(n_ok >= 2, np.nanmean(v, 0), np.nan); use = land & np.isfinite(mmap)
                    if use.sum() >= 0.5 * land.sum():
                        maps.append(np.nan_to_num(mmap)); uses.append(use)
            hot, _ = gi_star(np.array(maps), np.array(uses))
            hot_ep.append(hot.sum(0) / np.maximum(np.array(uses).sum(0), 1) >= 0.5)
        h1, h2, h3 = hot_ep
        cls = np.full((H, W), "never", object)
        cls[h1 | h2 | h3] = "intermittent"; cls[~h1 & h3] = "emerging"; cls[h1 & ~h3] = "declining"; cls[h1 & h2 & h3] = "persistent"
        cls[~land] = ""
        codes = {"never": 0, "intermittent": 1, "emerging": 2, "declining": 3, "persistent": 4}
        res["maps"][f"hotspot_class_{period}"] = np.vectorize(lambda k: codes.get(k, -1))(cls).astype("int8")
        for k in codes:
            res["classes"].append({"city": c, "period": period, "class": k, "share_of_land": round(float((cls[land] == k).mean()), 4)})
        log(f"{sensor} done")

    # onshore wind by local solar hour (notebook 00, check 3), ERA5-Land hourly, 2003-2021
    files = sorted(view.glob(f"table/era5_land/{c}/*.csv.gz"))
    if files:
        d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        t = pd.to_datetime(d["t"]); d = d[t.dt.year <= 2021]; t = t[t.dt.year <= 2021]
        ins = cells[cells["inside_city"].astype(bool)]
        nx, ny = float(ins["nx"].mean()), float(ins["ny"].mean()); r = np.hypot(nx, ny) or 1.0
        onshore = -(d.u_component_of_wind_10m * nx + d.v_component_of_wind_10m * ny) / r
        lon = float(cells["lon"].mean()) if "lon" in cells else 75.0
        hour = ((t.dt.hour + lon / 15) % 24).round().astype(int) % 24
        for h, v in onshore.groupby(hour.values).mean().items():
            res["wind"].append({"city": c, "solar_hour": int(h), "onshore_ms": round(float(v), 3)})
        res["wind"].append({"city": c, "solar_hour": -1, "onshore_ms": round(float(onshore.mean()), 3)})   # -1 = daily mean
    log("done")
    return res


def figures(tables, maps, out):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    cs = tables["clear_share"]
    if len(cs):
        for per in ("day", "night"):
            pv = cs[cs.period == per].pivot(index="city", columns="month", values="clear_share")
            fig, ax = plt.subplots(figsize=(8, 0.5 * len(pv) + 1.5))
            im = ax.imshow(pv.values, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
            ax.set_xticks(range(12), ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]); ax.set_yticks(range(len(pv)), pv.index)
            for (i, j), v in np.ndenumerate(pv.values):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v > 0.6 else "black")
            fig.colorbar(im, ax=ax, label="share of land cells clear"); ax.set_title(f"Aqua {per}: clear-sky share by month, 2003-2021")
            fig.tight_layout(); fig.savefig(out / f"clear_share_{per}.png", dpi=200); plt.close(fig)
    wh = tables["wind_hours"]
    if len(wh):
        fig, ax = plt.subplots(figsize=(7, 4))
        for c, g in wh[wh.solar_hour >= 0].groupby("city"):
            g = g.sort_values("solar_hour"); ax.plot(g.solar_hour, g.onshore_ms, marker=".", label=c)
        ax.axhline(0, color="0.5", lw=0.8); ax.axvline(13, color="0.7", ls=":"); ax.axvline(1, color="0.7", ls=":")
        ax.set_xlabel("local solar hour"); ax.set_ylabel("onshore wind (m/s, + = from the sea)"); ax.legend(frameon=False)
        ax.set_title("ERA5-Land onshore wind by hour, 2003-2021"); fig.tight_layout(); fig.savefig(out / "wind_hours.png", dpi=200); plt.close(fig)
    su = tables["suhi"]
    if len(su):
        a = su[su.season == "all"].pivot(index="city", columns="period", values="suhi_c")
        ax = a.plot.bar(figsize=(7, 4), color={"day": "#d35400", "night": "#2c3e50"})
        ax.axhline(0, color="0.4", lw=0.8); ax.set_ylabel("SUHI (deg C), urban minus reference"); ax.set_title("Surface urban heat island, 2003-2020 (Aqua)")
        plt.tight_layout(); plt.savefig(out / "suhi_day_night.png", dpi=200); plt.close()
    for c, m in maps.items():
        fig, axs = plt.subplots(2, 4, figsize=(14, 7))
        for i, per in enumerate(("day", "night")):
            vals = [m.get(f"lst_{per}_{s}") for s in SEASONS]
            vals_ok = [v for v in vals if v is not None and np.isfinite(v).any()]
            if not vals_ok:
                continue
            lo, hi = np.nanpercentile(np.concatenate([v[np.isfinite(v)] for v in vals_ok]), [2, 98])
            for j, (s, v) in enumerate(zip(SEASONS, vals)):
                ax = axs[i, j]; ax.axis("off")
                if v is None:
                    continue
                im = ax.imshow(v, cmap="inferno", vmin=lo, vmax=hi); ax.set_title(f"{per}, {s.replace('_', '-')}", fontsize=9)
            fig.colorbar(im, ax=axs[i].tolist(), shrink=0.8, label="mean LST (deg C)")
        fig.suptitle(f"{c}: seasonal mean LST, Aqua 2003-2020"); fig.savefig(out / f"{c}_seasons.png", dpi=150); plt.close(fig)
        fig, axs = plt.subplots(1, 4, figsize=(15, 5))
        from matplotlib.colors import ListedColormap
        cmap = ListedColormap(["#ecf0f1", "#f5b041", "#e74c3c", "#5dade2", "#7b241c"])
        for j, per in enumerate(("day", "night")):
            t, sig, k = m.get(f"trend_{per}"), m.get(f"trend_sig_{per}"), m.get(f"hotspot_class_{per}")
            if t is not None:
                im = axs[2 * j].imshow(np.where(sig, t, np.nan), cmap="RdBu_r", vmin=-1, vmax=1)
                axs[2 * j].set_title(f"{per} trend (deg C/decade, p<0.05 only)", fontsize=9); fig.colorbar(im, ax=axs[2 * j], shrink=0.7)
            if k is not None:
                im = axs[2 * j + 1].imshow(np.where(k >= 0, k, np.nan), cmap=cmap, vmin=-0.5, vmax=4.5)
                cb = fig.colorbar(im, ax=axs[2 * j + 1], shrink=0.7, ticks=range(5))
                cb.ax.set_yticklabels(["never", "intermittent", "emerging", "declining", "persistent"])
                axs[2 * j + 1].set_title(f"{per} hotspot class (3 epochs)", fontsize=9)
            axs[2 * j].axis("off"); axs[2 * j + 1].axis("off")
        fig.suptitle(f"{c}: trends 2003-2020 and hotspot classes 2003-2021 (Aqua)"); fig.tight_layout()
        fig.savefig(out / f"{c}_trends_hotspots.png", dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cities", nargs="+")
    ap.add_argument("--workers", type=int)
    a = ap.parse_args()
    complete = lambda c: len(list((DATA / "raw").glob(f"*/lst/aqua_day/{c}/*.npz"))) >= 288
    cities = a.cities or [c for c in city_names() if complete(c)]
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"atlas for {len(cities)} cities: {', '.join(cities)}", flush=True)
    results = []
    with ProcessPoolExecutor(max(1, min(a.workers or len(cities), len(cities)))) as pool:
        futs = {pool.submit(one_city, c): c for c in cities}
        for i, f in enumerate(as_completed(futs), 1):
            results.append(f.result())
            print(f"[{i}/{len(cities)}] {100 * i / len(cities):.0f}% of cities done: {futs[f]} after {time.time() - t0:.0f}s", flush=True)
    shutil.rmtree(LINKS, ignore_errors=True)
    tables = {k: pd.DataFrame([r for res in results for r in res[k2]])
              for k, k2 in (("suhi", "suhi"), ("trends", "trend"), ("drivers", "drivers"), ("clear_share", "clear"),
                            ("wind_hours", "wind"), ("hotspot_classes", "classes"))}
    for k, df in tables.items():
        df.to_csv(OUT / f"{k}.csv", index=False)
    maps = {res["city"]: res["maps"] for res in results}
    for c, m in maps.items():
        np.savez_compressed(OUT / f"{c}_atlas.npz", **m)
    print("making figures", flush=True)
    figures(tables, maps, OUT)

    su = tables["suhi"]
    print("\nSUHI (deg C, urban minus reference, 2003-2020, Aqua), all seasons:")
    print(su[su.season == "all"].pivot(index="city", columns="period", values="suhi_c").round(2).to_string())
    print("\ntrend of city-mean LST (deg C per decade, 2003-2020; Terra vs Aqua flags orbit drift):")
    print(tables["trends"].pivot(index="city", columns="sensor", values="city_slope_c_per_decade").to_string())
    cs = tables["clear_share"]
    if len(cs):
        print("\nclear-sky share, Aqua day, by month:")
        print(cs[cs.period == "day"].pivot(index="city", columns="month", values="clear_share").round(2).to_string())
    wh = tables["wind_hours"]
    if len(wh):
        print("\nonshore wind (m/s): 13:00, 01:00, daily mean (local solar time):")
        print(wh[wh.solar_hour.isin([13, 1, -1])].pivot(index="city", columns="solar_hour", values="onshore_ms")
              .rename(columns={13: "13:00", 1: "01:00", -1: "daily"}).to_string())
    hc = tables["hotspot_classes"]
    print("\nhotspot classes, share of land cells (day):")
    print(hc[hc.period == "day"].pivot(index="city", columns="class", values="share_of_land").round(3).to_string())
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min; tables and figures in {OUT}", flush=True)


if __name__ == "__main__":
    main()
