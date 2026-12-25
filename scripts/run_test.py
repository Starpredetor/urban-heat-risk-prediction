"""Phase 14: the one-time test on 2022-2026 (PROTOCOL: run once, after every model choice is frozen).

    python -u scripts/run_test.py --config config/experiments/main3.yaml --cubes data/cubes

Scores, per city and target, skill over climatology = 1 - RMSE(model) / RMSE(climatology) on seen land cells:
  HeatNet  - mean forecast of every trained seed (runs/<name>_<variant>_track<X>/seed*/best.pt)
  LightGBM - the models run_baselines.py saved (trained on 2003-2019 now if there are none)
  damped persistence, persistence, climatology
95% intervals: moving-block bootstrap over forecast dates (blocks of 6 windows = 48 days, keeps autocorrelation),
1000 draws, for each model's overall score and for HeatNet minus each baseline.
Writes runs/test_<name>.csv (per city/target) and runs/test_<name>.json (overall with intervals).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from urban_heat.channels import TARGETS
from urban_heat.config import experiment
from urban_heat.data.dataset import load_cubes, prepare, split_times
from urban_heat.evaluation.bootstrap import block_draw
from urban_heat.evaluation.metrics import ci95, mean_skill, skill, squared_errors
from urban_heat.models import gbm
from urban_heat.models.ensemble import checkpoints, load_ensemble, predict

BLOCK, DRAWS = 6, 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--cubes"); ap.add_argument("--runs", default="runs", help="where the trained seeds are")
    ap.add_argument("--out", help="where results go (default: --runs)")
    ap.add_argument("--years", nargs=2, type=int, default=[2022, 2026])
    ap.add_argument("--again", action="store_true", help="rerun although the test was already run (say why in DECISIONS.md)")
    a = ap.parse_args()
    cfg = experiment(a.config, a.cubes)
    runs = Path(a.runs); out = Path(a.out or a.runs); out.mkdir(parents=True, exist_ok=True)
    marker = out / f"test_{cfg['name']}.json"
    if marker.exists() and not a.again:
        sys.exit(f"{marker} exists: the test set is used once. Rerun only with --again and a note in docs/DECISIONS.md")
    t0 = time.time(); say = lambda m: print(f"[{time.time() - t0:5.0f}s] {m}", flush=True)

    say("step 1/5: loading cubes")
    cubes, dates = load_cubes(cfg["data"]["cubes"], cfg["data"]["cities"], float32=True)
    cubes = prepare(cubes, dates, cfg, 0)
    test = {n: split_times(dates[n], a.years) for n in cubes}
    train = {n: split_times(dates[n], cfg["data"]["train_years"]) for n in cubes}
    say(f"  test dates per city: { {n: len(t) for n, t in test.items()} } ({a.years[0]}-{a.years[1]})")

    # per model, city: arrays (dates, 6) of squared error and squared climatology error, summed over seen cells
    stats = {}

    def add(model, n, t_idx, pred_fn):
        c = cubes[n]; e = np.zeros((2, len(t_idx), 6))
        for i, t in enumerate(t_idx):
            e[:, i] = squared_errors(pred_fn(t), c["y"][t], c["w"][t])
        stats.setdefault(model, {})[n] = tuple(e)

    say("step 2/5: HeatNet (mean of all seeds)")
    seeds = [f.parent.name for f in checkpoints(cfg, runs)]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    nets = load_ensemble(cfg, runs, device)
    say(f"  {len(nets)} seeds: {seeds}")
    for n, c in cubes.items():
        maps = dict(zip(test[n], predict(nets, c, test[n], device)[0].mean(0)))
        add("heatnet", n, test[n], lambda t, maps=maps: maps[t])

    say("step 3/5: climatology, persistence, damped persistence")
    for n, c in cubes.items():
        add("climatology", n, test[n], lambda t: np.zeros((6, *c["y"].shape[2:]), "float32"))
        add("damped_persistence", n, test[n], lambda t, c=c: c["damped"][t])
        last = gbm.persistence(c)
        add("persistence", n, test[n], lambda t, last=last: last[t])

    say("step 4/5: LightGBM")
    gbms = gbm.load_or_fit(cfg, runs, cubes, train, say)
    for n, c in cubes.items():
        add("lightgbm", n, test[n], lambda t, c=c: gbm.predict(gbms, gbm.features(c, t, cfg["track"])).T.reshape(c["y"].shape[1:]))

    say(f"step 5/5: scores and 95% intervals ({DRAWS} block-bootstrap draws)")
    rng = np.random.default_rng(0)
    cities = list(cubes)

    def draw():
        return {n: block_draw(rng, len(test[n]), BLOCK) for n in cities}
    models = list(stats)
    boot = {mdl: [] for mdl in models}; diff = {mdl: [] for mdl in models if mdl != "heatnet"}
    for i in range(DRAWS):
        idx = draw(); h = mean_skill(stats["heatnet"], idx)
        for mdl in models:
            v = h if mdl == "heatnet" else mean_skill(stats[mdl], idx); boot[mdl].append(v)
            if mdl != "heatnet":
                diff[mdl].append(h - v)
        if (i + 1) % 250 == 0:
            say(f"  bootstrap {i + 1}/{DRAWS}")
    res = {"years": a.years, "seeds": seeds, "test_dates": {n: len(t) for n, t in test.items()},
           "skill": {mdl: {"value": round(mean_skill(stats[mdl]), 4), "ci95": ci95(boot[mdl])} for mdl in models},
           "heatnet_minus": {mdl: {"value": round(mean_skill(stats["heatnet"]) - mean_skill(stats[mdl]), 4), "ci95": ci95(v)}
                             for mdl, v in diff.items()}}
    rows = []
    for mdl in models:
        for n in cities:
            se, s0 = stats[mdl][n]
            rows.append({"model": mdl, "city": n, **dict(zip(TARGETS, np.round(skill(se.sum(0), s0.sum(0)), 4)))})
    df = pd.DataFrame(rows); df.to_csv(out / f"test_{cfg['name']}.csv", index=False)
    marker.write_text(json.dumps(res, indent=1))
    print("\nper city and target (skill over climatology, test years):"); print(df.to_string(index=False))
    print("\noverall skill, 95% interval:")
    for mdl in sorted(models, key=lambda k: -res["skill"][k]["value"]):
        print(f"  {mdl:20s} {res['skill'][mdl]['value']:+.4f}  [{res['skill'][mdl]['ci95'][0]:+.4f}, {res['skill'][mdl]['ci95'][1]:+.4f}]")
    print("\nHeatNet minus baseline (interval above 0 = HeatNet is better beyond chance):")
    for mdl, r in res["heatnet_minus"].items():
        print(f"  vs {mdl:18s} {r['value']:+.4f}  [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]")
    say(f"saved {out / ('test_' + cfg['name'] + '.csv')} and {marker}")


if __name__ == "__main__":
    main()
