"""Phase 7 baselines on the training cubes, scored like HeatNet's `val skill` (urban_heat.train.evaluate):
skill = 1 - RMSE(model) / RMSE(climatology), per city and target (day/night x 8/16/24 days), then averaged.

    python -u scripts/run_baselines.py --config config/experiments/pilot.yaml

Baselines: climatology (skill 0 by definition), persistence (last seen anomaly), damped persistence,
LightGBM (one model per target, per-cell features from the last 8 windows). Train 2003-2019, score on val years.
Writes runs/baselines_<name>.csv.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from urban_heat.channels import TARGETS
from urban_heat.config import experiment
from urban_heat.data.dataset import load, split_times
from urban_heat.evaluation.metrics import table_skill
from urban_heat.models import gbm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--cubes"); ap.add_argument("--runs", default="runs", help="where the results and the LightGBM models go")
    ap.add_argument("--fold", type=int, help="rolling fold N (see run_folds.py); results go to runs/folds/<N>")
    ap.add_argument("--max-rows", type=int, default=gbm.MAX_ROWS, help="training rows sampled for LightGBM")
    ap.add_argument("--stopped-only", action="store_true", help="skip the LightGBM version with a fixed 400 trees")
    a = ap.parse_args()
    cfg = experiment(a.config, a.cubes, fold=a.fold)
    t0 = time.time(); say = lambda m: print(f"[{time.time() - t0:5.0f}s] {m}", flush=True)
    cubes, dates = load(cfg, float32=True)
    tr = {n: split_times(dates[n], cfg["data"]["train_years"]) for n in cubes}
    va = {n: split_times(dates[n], cfg["data"]["val_years"]) for n in cubes}
    say(f"step 1/4: building the validation table for {', '.join(cubes)}")
    Xv, Yv, Wv, Cv = gbm.table(cubes, va, 0, None, cfg["track"])
    say(f"  {len(Xv):,} validation rows, {Xv.shape[1]} features")

    say("step 2/4: climatology, persistence, damped persistence")
    i0 = gbm.feature_names(cfg["track"]).index(f"damped_{TARGETS[0]}")
    pred = {"climatology": np.zeros_like(Yv), "persistence": gbm.persistence_table(cubes, va), "damped_persistence": Xv[:, i0:i0 + 6]}
    say("step 3/4: LightGBM")
    runs = Path(cfg["out"] if a.fold else a.runs)
    if not a.stopped_only:
        pred["lightgbm"] = gbm.predict(gbm.load_or_fit(cfg, runs, cubes, tr, say, a.max_rows), Xv)
    say("  and the version that corrects damped persistence and stops on the validation year (its score here is flattering)")
    pred["lightgbm stopped"] = gbm.predict(gbm.load_or_fit(cfg, runs, cubes, tr, say, a.max_rows, va), Xv, stopped=True)
    res = {m: table_skill(p, Yv, Wv, Cv) for m, p in pred.items()}

    say("step 4/4: results (skill over climatology on validation years; > 0 beats normal-for-season)")
    rows = [{"model": mdl, "city": n, **dict(zip(TARGETS, np.round(v, 4))), "mean": round(float(np.nanmean(v)), 4)}
            for mdl, r in res.items() for n, v in r.items()]
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    print("\nscore to beat (mean over cities and targets, same as HeatNet 'val skill'):")
    print(df.groupby("model")["mean"].mean().round(4).sort_values().to_string())
    out = runs / f"baselines_{cfg['name']}.csv"
    out.parent.mkdir(parents=True, exist_ok=True); df.to_csv(out, index=False)
    say(f"saved {out}")


if __name__ == "__main__":
    main()
