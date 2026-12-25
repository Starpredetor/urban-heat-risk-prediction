"""Phase 7 baselines on the training cubes, scored like HeatNet's `val skill` (src/train.evaluate):
skill = 1 - RMSE(model) / RMSE(climatology), per city and target (day/night x 8/16/24 days), then averaged.

    python -u scripts/run_baselines.py --config config/experiments/pilot.yaml

Baselines: climatology (skill 0 by definition), persistence (last seen anomaly), damped persistence,
LightGBM (one model per target, per-cell features from the last 8 windows). Train 2003-2019, score on val years.
Writes runs/baselines_<name>.csv.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from run_train import load_cubes, split_times
from src.channels import DYNAMIC, STATIC, T_IN
from src.cube import ANOM_SCALE, last_seen_anomaly

TARGETS = [f"{p}_{d}d" for p in ("day", "night") for d in (8, 16, 24)]
LAGS = ["anom_aqua_day", "anom_aqua_night", "mask_aqua_day", "mask_aqua_night"]
NOW = ["stale_aqua_day", "stale_aqua_night", "doy_sin", "doy_cos", "season_day", "season_night"]
# same weather, surface and coastal inputs HeatNet gets, so the comparison is fair (Track B also adds GFS)
EXTRA = ["ndvi", "ndbi", "ndwi", "albedo", "aod", "landsat_age", "t2m", "rh", "wind_speed", "rain_log1p",
         "soil_moisture", "solar", "cloud", "blh", "onshore_day", "onshore_night", "sea_breeze", "land_sea_dt"]
TRACK = "B"


def feature_names(track="B"):
    """Column names of features(), in the same order."""
    from src.channels import FUTURE
    names = [f"{n}_lag{lag}" for lag in range(4) for n in LAGS] + NOW + [f"damped_{k}" for k in TARGETS] + list(STATIC) + EXTRA
    if track == "B":
        names += [f"{f}_h{h + 1}" for h in (0, 1) for f in FUTURE]
    return names


def features(c, t):
    """Rows = grid cells, for forecast date t."""
    d = c["dyn"]; cols = []
    for lag in range(4):                                       # last 4 windows of anomaly + mask
        cols += [d[t - lag, DYNAMIC.index(n)] for n in LAGS]
    cols += [d[t, DYNAMIC.index(n)] for n in NOW]
    cols += [c["damped"][t, k] for k in range(6)]
    cols += [c["static"][i] for i in range(len(STATIC))]
    cols += [d[t, DYNAMIC.index(n)] for n in EXTRA]
    if TRACK == "B":                                           # GFS for horizons 1-2 (horizon 3 is never available)
        cols += [np.broadcast_to(c["future"][t, h, k], d.shape[2:]) for h in (0, 1) for k in range(c["future"].shape[2])]
    return np.stack([np.asarray(x, "float32").ravel() for x in cols], 1)


def table(cubes, times, max_rows, rng):
    X, Y, W, C = [], [], [], []
    for n, c in cubes.items():
        land = c["static"][-1].ravel() > 0.5
        for t in times[n]:
            w = c["w"][t].reshape(6, -1)
            keep = land & (w.max(0) > 0)
            X.append(features(c, t)[keep]); Y.append(c["y"][t].reshape(6, -1)[:, keep].T); W.append(w[:, keep].T)
            C.append(np.full(keep.sum(), n))
    X, Y, W, C = (np.concatenate(a) for a in (X, Y, W, C))
    if max_rows and len(X) > max_rows:
        i = rng.choice(len(X), max_rows, replace=False); X, Y, W, C = X[i], Y[i], W[i], C[i]
    return X, Y, W, C


def persistence(c):
    """Last seen Aqua anomaly (deg C) at every date for the six targets, (T, 6, H, W); 0 where never seen."""
    d, out = c["dyn"], []
    for s in ("aqua_day", "aqua_night"):
        a = d[:, DYNAMIC.index(f"anom_{s}")].astype("float32") * ANOM_SCALE
        out += [last_seen_anomaly(np.where(d[:, DYNAMIC.index(f"mask_{s}")] > 0, a, np.nan))[0]] * 3
    return np.stack(out, 1)


def persistence_table(cubes, times):
    """persistence() for the same rows, in the same order, as table() without sampling."""
    out = []
    for n, c in cubes.items():
        land = c["static"][-1].ravel() > 0.5; p = persistence(c)
        out += [p[t].reshape(6, -1)[:, land & (c["w"][t].reshape(6, -1).max(0) > 0)].T for t in times[n]]
    return np.concatenate(out)


def skill(pred, Y, W, C):
    rows = []
    for n in np.unique(C):
        m = C == n
        seen = W[m] > 0
        se = (((pred[m] - Y[m]) ** 2) * seen).sum(0); s0 = ((Y[m] ** 2) * seen).sum(0)
        rows.append(np.where(seen.sum(0) > 0, 1 - np.sqrt(se / np.maximum(s0, 1e-9)), np.nan))
    return dict(zip(np.unique(C), rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--cubes")
    ap.add_argument("--max-rows", type=int, default=1_500_000, help="training rows sampled for LightGBM")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    global TRACK
    TRACK = cfg.get("track", "B")
    cities = cfg["data"]["cities"]
    t0 = time.time(); say = lambda m: print(f"[{time.time() - t0:5.0f}s] {m}", flush=True)
    cubes, dates = load_cubes(a.cubes or cfg["data"]["cubes"], cities)
    for c in cubes.values():
        c["dyn"] = c["dyn"].astype("float32"); c["future"] = c["future"].astype("float32")
    tr = {n: split_times(dates[n], cfg["data"]["train_years"]) for n in cubes}
    va = {n: split_times(dates[n], cfg["data"]["val_years"]) for n in cubes}
    rng = np.random.default_rng(0)
    say(f"step 1/4: building tables for {', '.join(cubes)}")
    Xt, Yt, Wt, _ = table(cubes, tr, a.max_rows, rng)
    Xv, Yv, Wv, Cv = table(cubes, va, 0, rng)
    say(f"  {len(Xt):,} training rows, {len(Xv):,} validation rows, {Xt.shape[1]} features")

    res = {}
    say("step 2/4: climatology, persistence, damped persistence")
    res["climatology"] = skill(np.zeros_like(Yv), Yv, Wv, Cv)
    res["persistence"] = skill(persistence_table(cubes, va), Yv, Wv, Cv)
    i0 = 4 * len(LAGS) + len(NOW)
    res["damped_persistence"] = skill(Xv[:, i0:i0 + 6], Yv, Wv, Cv)

    import lightgbm as lgb
    pred = np.zeros_like(Yv)
    for k in range(6):
        say(f"step 3/4: LightGBM target {k + 1}/6 ({TARGETS[k]}) - {100 * k / 6:.0f}% of LightGBM done")
        m = Wt[:, k] > 0
        model = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=63, min_child_samples=50,
                                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, objective="huber",
                                  alpha=1.5, verbose=-1)
        model.fit(Xt[m], Yt[m, k], sample_weight=Wt[m, k])
        pred[:, k] = model.predict(Xv)
    res["lightgbm"] = skill(pred, Yv, Wv, Cv)

    say("step 4/4: results (skill over climatology on validation years; > 0 beats normal-for-season)")
    rows = [{"model": mdl, "city": n, **dict(zip(TARGETS, np.round(v, 4))), "mean": round(float(np.nanmean(v)), 4)}
            for mdl, r in res.items() for n, v in r.items()]
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    print("\nscore to beat (mean over cities and targets, same as HeatNet 'val skill'):")
    print(df.groupby("model")["mean"].mean().round(4).sort_values().to_string())
    out = ROOT / cfg.get("out", "runs") / f"baselines_{cfg['name']}.csv"
    out.parent.mkdir(parents=True, exist_ok=True); df.to_csv(out, index=False)
    say(f"saved {out}")


if __name__ == "__main__":
    main()
