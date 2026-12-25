"""Phase 13: what drives the forecasts. Uses the calibration year 2021 only (never the test years).

    python -u scripts/run_explain.py --config config/experiments/main3.yaml --cubes data/cubes

1. SHAP (TreeSHAP) on the LightGBM baseline that run_baselines.py saved (trained now if there is none); mean |SHAP| per input group.
2. HeatNet permutation importance: skill drop when one input group is shuffled across the 2021 dates (all seeds).
Both per city, day/night and horizon. Writes runs/explain/: shap_groups.csv, heatnet_importance.csv, figures.
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch

from urban_heat.channels import DYNAMIC, SENSORS, STATIC, TARGETS, T_IN
from urban_heat.config import ROOT, experiment
from urban_heat.data.dataset import load_cubes, prepare, split_times
from urban_heat.evaluation.metrics import skill as skill_score
from urban_heat.evaluation.metrics import squared_errors
from urban_heat.models import gbm
from urban_heat.models.ensemble import forward, load_ensemble, window

OUT = ROOT / "runs" / "explain"
# input groups, by channel name (dynamic, static, future); "wind" is the separate wind tensor used by N2 attention
GROUPS = {
    "recent LST (persistence)": {"dyn": [f"anom_{s}" for s in SENSORS] + [f"mask_{s}" for s in SENSORS], "damped": True},
    "gaps and quality (N1)": {"dyn": [f"{k}_{s}" for k in ("stale", "qual", "nclear", "dview") for s in SENSORS]},
    "weather (ERA5)": {"dyn": ["t2m", "rh", "wind_speed", "rain_log1p", "soil_moisture", "solar", "cloud", "blh"]},
    "forecast weather (GFS)": {"future": True},
    "sea breeze and coast (N2)": {"dyn": ["onshore_day", "onshore_night", "sea_breeze", "land_sea_dt"],
                                  "static": ["near_sea", "near_tidal"], "wind": True},
    "vegetation and surface": {"dyn": ["ndvi", "ndbi", "ndwi", "albedo", "aod", "landsat_age"]},
    "urban form and land cover": {"static": ["elevation", "slope", "built_frac", "built_height", "log_population",
                                             "lc_water", "lc_trees", "lc_crops", "lc_grass", "lc_bare"]},
    "season": {"dyn": ["doy_sin", "doy_cos", "season_day", "season_night"]},
}


def group_of_feature(name):
    base = name.rsplit("_lag", 1)[0]
    if name.startswith("damped_"):
        return "recent LST (persistence)"
    if name.startswith("f_"):
        return "forecast weather (GFS)"
    for g, spec in GROUPS.items():
        if base in spec.get("dyn", []) or base in spec.get("static", []):
            return g
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--cubes"); ap.add_argument("--runs", default="runs")
    ap.add_argument("--years", nargs=2, type=int, default=[2021, 2021])
    ap.add_argument("--repeats", type=int, default=3, help="shuffles per group for HeatNet")
    a = ap.parse_args()
    cfg = experiment(a.config, a.cubes)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); say = lambda m: print(f"[{time.time() - t0:5.0f}s] {m}", flush=True)
    cubes, dates = load_cubes(cfg["data"]["cubes"], cfg["data"]["cities"], float32=True)
    cubes = prepare(cubes, dates, cfg, 0)
    ev = {n: split_times(dates[n], a.years) for n in cubes}
    tr = {n: split_times(dates[n], cfg["data"]["train_years"]) for n in cubes}

    # ---- 1. SHAP on LightGBM
    import shap
    groups = [group_of_feature(n) for n in gbm.feature_names(cfg["track"])]
    say("step 1/2: SHAP on the LightGBM baseline")
    models = gbm.load_or_fit(cfg, a.runs, cubes, tr, say)
    Xe, _, We, Ce = gbm.table(cubes, ev, 0, None, cfg["track"])
    rng = np.random.default_rng(1); rows = []
    for k, tgt in enumerate(TARGETS):
        say(f"  SHAP target {k + 1}/6 ({tgt}) - {100 * k / 6:.0f}% of step 1")
        ex = shap.TreeExplainer(models[k])
        for city in np.unique(Ce):
            idx = np.flatnonzero((Ce == city) & (We[:, k] > 0))
            idx = rng.choice(idx, min(3000, len(idx)), replace=False)
            sv = np.abs(ex.shap_values(Xe[idx])).mean(0)
            for gname in GROUPS:
                rows.append({"city": city, "target": tgt, "period": tgt.split("_")[0], "horizon_days": int(tgt.split("_")[1][:-1]),
                             "group": gname, "mean_abs_shap_c": float(sv[[i for i, gg in enumerate(groups) if gg == gname]].sum())})
    shp = pd.DataFrame(rows); shp.to_csv(OUT / "shap_groups.csv", index=False)

    # ---- 2. HeatNet permutation importance
    say("step 2/2: HeatNet permutation importance (2021, all seeds)")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    nets = load_ensemble(cfg, a.runs, device)

    def skill(c, T, perm=None, spec=None):
        se = np.zeros(6); s0 = np.zeros(6)
        di = [DYNAMIC.index(n) for n in (spec or {}).get("dyn", [])]
        si = [STATIC.index(n) for n in (spec or {}).get("static", [])]
        for i, t in enumerate(T):
            dyn, st, fut, wind, dmp = window(c, t); dyn, st = dyn.copy(), st.copy()
            if perm is not None:
                u = T[perm[i]]                                   # inputs of another 2021 date for this group
                if di: dyn[:, di] = c["dyn"][u - T_IN + 1:u + 1][:, di]
                if si: st[si] = st[si][:, perm_cells[0], perm_cells[1]].reshape(st[si].shape)
                if spec.get("future"): fut = c["future"][u]
                if spec.get("wind"): wind = c["wind"][u]
                if spec.get("damped"): dmp = c["damped"][u]
            p = forward(nets, [dyn, st, fut, wind, dmp], c["city"], device)[0].mean(0)
            e = squared_errors(p, c["y"][t], c["w"][t]); se += e[0]; s0 += e[1]
        return skill_score(se, s0)

    rows = []; jobs = len(cubes) * len(GROUPS) * a.repeats; done = 0
    for n, c in cubes.items():
        T = ev[n]; base = skill(c, T)
        for gname, spec in GROUPS.items():
            drops = []
            for r in range(a.repeats):
                rr = np.random.default_rng(100 + r)
                perm = rr.permutation(len(T))
                H, W = c["static"].shape[1:]; flat = rr.permutation(H * W)
                perm_cells = (np.unravel_index(flat, (H, W)))
                drops.append(base - skill(c, T, perm, spec))
                done += 1
            say(f"  {n}: {gname} | {100 * done / jobs:.0f}% of step 2")
            d = np.mean(drops, 0)
            for k, tgt in enumerate(TARGETS):
                rows.append({"city": n, "target": tgt, "period": tgt.split("_")[0], "horizon_days": int(tgt.split("_")[1][:-1]),
                             "group": gname, "skill_drop": round(float(d[k]), 4), "base_skill": round(float(base[k]), 4)})
    imp = pd.DataFrame(rows); imp.to_csv(OUT / "heatnet_importance.csv", index=False)

    # ---- figures and summary
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    for df, val, fname, label in ((shp, "mean_abs_shap_c", "shap", "mean |SHAP| (deg C)"), (imp, "skill_drop", "heatnet_importance", "skill lost when shuffled")):
        fig, axs = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
        for ax, per in zip(axs, ("day", "night")):
            pv = df[df.period == per].groupby(["group", "city"])[val].mean().unstack()
            pv.loc[list(GROUPS)].plot.barh(ax=ax); ax.set_title(f"{per}"); ax.set_xlabel(label); ax.axvline(0, color="0.5", lw=0.8)
        fig.tight_layout(); fig.savefig(OUT / f"{fname}_by_city.png", dpi=200); plt.close(fig)
    pd.set_option("display.width", 200)
    print("\nLightGBM mean |SHAP| (deg C) by group, day vs night (all cities, horizons):")
    print(shp.groupby(["group", "period"]).mean_abs_shap_c.mean().unstack().round(3).loc[list(GROUPS)].to_string())
    print("\nLightGBM: horizon 8 vs 24 days:")
    print(shp.groupby(["group", "horizon_days"]).mean_abs_shap_c.mean().unstack().round(3).loc[list(GROUPS)].to_string())
    print("\nHeatNet skill drop when shuffled, by city (mean of targets; bigger = more important):")
    print(imp.groupby(["group", "city"]).skill_drop.mean().unstack().round(4).loc[list(GROUPS)].to_string())
    print("\nHeatNet skill drop, day vs night:")
    print(imp.groupby(["group", "period"]).skill_drop.mean().unstack().round(4).loc[list(GROUPS)].to_string())
    say(f"saved {OUT}")


if __name__ == "__main__":
    main()
