"""Phase 13: what drives the forecasts. Uses the calibration year 2021 only (never the test years).

    python -u scripts/run_explain.py --config config/experiments/main3.yaml --cubes data/cubes

1. SHAP (TreeSHAP) on LightGBM trained on 2003-2019 with the same inputs as the baseline; mean |SHAP| per input group.
2. HeatNet permutation importance: skill drop when one input group is shuffled across the 2021 dates (all seeds).
Both per city, day/night and horizon. Writes runs/explain/: shap_groups.csv, heatnet_importance.csv, figures.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import run_baselines as rb
from run_train import load_cubes, prepare, split_times
from src.channels import DYNAMIC, FUTURE, SENSORS, STATIC, T_IN
from src.models.heatnet import VARIANTS, HeatNet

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
    cfg = yaml.safe_load(Path(a.config).read_text())
    if a.cubes: cfg["data"]["cubes"] = a.cubes
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); say = lambda m: print(f"[{time.time() - t0:5.0f}s] {m}", flush=True)
    cubes, dates = load_cubes(cfg["data"]["cubes"], cfg["data"]["cities"])
    cubes = prepare(cubes, dates, cfg, 0)
    for c in cubes.values():
        for k in ("dyn", "future", "static", "wind", "damped", "y", "w"):
            c[k] = c[k].astype("float32")
    ev = {n: split_times(dates[n], a.years) for n in cubes}
    tr = {n: split_times(dates[n], cfg["data"]["train_years"]) for n in cubes}

    # ---- 1. SHAP on LightGBM
    import lightgbm as lgb, shap
    rb.TRACK = cfg["track"]; names = rb.feature_names(cfg["track"]); groups = [group_of_feature(n) for n in names]
    say("step 1/2: LightGBM + SHAP: building tables")
    Xt, Yt, Wt, _ = rb.table(cubes, tr, 600_000, np.random.default_rng(0))
    Xe, Ye, We, Ce = rb.table(cubes, ev, 0, np.random.default_rng(0))
    rng = np.random.default_rng(1); rows = []
    for k, tgt in enumerate(rb.TARGETS):
        say(f"  SHAP target {k + 1}/6 ({tgt}) - {100 * k / 6:.0f}% of step 1")
        m = Wt[:, k] > 0
        g = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=63, min_child_samples=50, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.8, objective="huber", alpha=1.5, verbose=-1)
        g.fit(Xt[m], Yt[m, k], sample_weight=Wt[m, k])
        ex = shap.TreeExplainer(g)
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
    mc = cfg["model"]; name = f"{cfg['name']}_{mc['variant']}_track{cfg['track']}"; nets = []
    for f in sorted((Path(a.runs) / name).glob("seed*/best.pt")):
        net = HeatNet(ch=mc.get("channels", 48), drop=mc.get("dropout", 0.15), future=cfg["track"] == "B", **VARIANTS[mc["variant"]])
        net.load_state_dict(torch.load(f, map_location=device, weights_only=False)["model"]); nets.append(net.to(device).eval())

    @torch.no_grad()
    def skill(c, T, perm=None, spec=None):
        se = np.zeros(6); s0 = np.zeros(6)
        di = [DYNAMIC.index(n) for n in (spec or {}).get("dyn", [])]
        si = [STATIC.index(n) for n in (spec or {}).get("static", [])]
        for i, t in enumerate(T):
            dyn = c["dyn"][t - T_IN + 1:t + 1].copy(); st = c["static"].copy(); fut = c["future"][t]; wind = c["wind"][t]; dmp = c["damped"][t]
            if perm is not None:
                u = T[perm[i]]                                   # inputs of another 2021 date for this group
                if di: dyn[:, di] = c["dyn"][u - T_IN + 1:u + 1][:, di]
                if si: st[si] = st[si][:, perm_cells[0], perm_cells[1]].reshape(st[si].shape)
                if spec.get("future"): fut = c["future"][u]
                if spec.get("wind"): wind = c["wind"][u]
                if spec.get("damped"): dmp = c["damped"][u]
            a_ = [torch.from_numpy(np.ascontiguousarray(v))[None].to(device) for v in (dyn, st, fut, wind, dmp)]
            city = torch.tensor([c["city"]], device=device)
            p = np.mean([net(*a_[:4], city, a_[4])[0][0].float().cpu().numpy() for net in nets], 0)
            seen = c["w"][t] > 0
            se += (((p - c["y"][t]) ** 2) * seen).sum((1, 2)); s0 += ((c["y"][t] ** 2) * seen).sum((1, 2))
        return 1 - np.sqrt(se / np.maximum(s0, 1e-9))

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
            el = time.time() - t0
            say(f"  {n}: {gname} | {100 * done / jobs:.0f}% of step 2")
            d = np.mean(drops, 0)
            for k, tgt in enumerate(rb.TARGETS):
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
