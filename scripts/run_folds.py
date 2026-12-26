"""Rolling folds: how models are chosen (docs/PROTOCOL.md). Fold N trains to year N, stops on N+1 and is scored on N+2, so
folds 2016-2019 score 2018-2021. The test years are never read. Trains nothing: scores whatever is already trained.

    python scripts/build_cubes.py --fold N --cities mumbai kochi kolkata                          # once per fold
    python -u scripts/run_baselines.py --config config/experiments/main3.yaml --fold N            # LightGBM, once per fold
    python -u scripts/run_ablation.py --config config/experiments/main3.yaml --variants M4 --folds 2016 2017 2018 2019
    python -u scripts/run_folds.py --config config/experiments/main3.yaml

Two configs (--config main3.yaml other.yaml) are scored on the same dates and compared model by model.
Every model is scored as it is and with the running drift correction ("+ drift"). Skill = 1 - RMSE / RMSE(climatology),
averaged over folds, cities and targets. 95% intervals: paired moving-block bootstrap over dates.
Writes runs/folds/summary_<name>.json.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from urban_heat.config import experiment
from urban_heat.data.dataset import load, prepare, split_times
from urban_heat.evaluation import drift
from urban_heat.evaluation.bootstrap import shared_draw
from urban_heat.evaluation.metrics import ci95, mean_skill, squared_errors
from urban_heat.models import gbm
from urban_heat.models.ensemble import checkpoints, load_ensemble, predict

BLOCK, DRAWS = 6, 1000


def fold_forecasts(cfgs, runs, device, say):
    """model -> city -> forecasts for LEAD dates before the scored year and the scored dates; plus cubes and dates."""
    cfg = next(iter(cfgs.values())); year = cfg["data"]["val_years"][1] + 1
    cubes, dates = load(cfg, float32=True)
    scored = {n: split_times(dates[n], [year, year]) for n in cubes}
    times = {n: np.arange(t[0] - drift.LEAD, t[-1] + 1) for n, t in scored.items()}
    out = {"climatology": {n: np.zeros_like(c["y"][times[n]]) for n, c in cubes.items()},
           "damped persistence": {n: c["damped"][times[n]] for n, c in cubes.items()}}
    tr, stop = ({n: split_times(dates[n], cfg["data"][k]) for n in cubes} for k in ("train_years", "val_years"))
    trees = []
    for name, st in (("lightgbm", None), ("lightgbm stopped", stop)):
        if boosters := gbm.load(cfg, runs, cubes, tr, stop_times=st):
            trees.append(name)
            out[name] = {n: np.stack([gbm.predict(boosters, gbm.features(c, t, cfg["track"]), stopped=st is not None).T.reshape(c["y"].shape[1:])
                                      for t in times[n]]) for n, c in cubes.items()}
    for v, cf in cfgs.items():
        if checkpoints(cf, runs):
            nets = load_ensemble(cf, runs, device); own = prepare({n: dict(c) for n, c in cubes.items()}, dates, cf, 0)
            out[f"heatnet {v}"] = {n: predict(nets, c, times[n], device)[0].mean(0) for n, c in own.items()}
            for g in trees:                                        # equal weights: nothing to tune
                out[f"blend {v} + {g}"] = {n: (out[f"heatnet {v}"][n] + out[g][n]) / 2 for n in cubes}
            say(f"  heatnet {v}: {len(nets)} seeds")
    return out, cubes, times, len(next(iter(scored.values())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", required=True, help="more than one: the others are compared with the first")
    ap.add_argument("--folds", nargs="+", type=int, default=[2016, 2017, 2018, 2019])
    ap.add_argument("--variants", nargs="+", default=["M4"])
    a = ap.parse_args()
    if max(a.folds) > 2019:
        ap.error("folds after 2019 would score test years")
    t0 = time.time(); say = lambda m: print(f"[{time.time() - t0:5.0f}s] {m}", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    stats = {}                                                     # model -> (fold, city) -> (se, s0), each (dates, 6)
    for N in a.folds:
        say(f"fold {N}: scoring {N + 2}")
        for config in a.config:
            cfgs = {v: experiment(config, variant=v, fold=N) for v in a.variants}; name = cfgs[a.variants[0]]["name"]
            out, cubes, times, last = fold_forecasts(cfgs, Path(cfgs[a.variants[0]]["out"]), device, say)
            for m, by_city in out.items():
                if config != a.config[0]:
                    if m in ("climatology", "damped persistence"):
                        continue                                   # the same in every config
                    m = f"{m} [{name}]"
                for n, p in by_city.items():
                    y, w = cubes[n]["y"][times[n]], cubes[n]["w"][times[n]]
                    for tag, q in (("", p), (" + drift", p + drift.offsets(p, y, w)[:, :, None, None])):
                        e = np.array([squared_errors(q[i], y[i], w[i]) for i in range(len(p) - last, len(p))])
                        stats.setdefault(m + tag, {})[N, n] = (e[:, 0], e[:, 1])
            del out, cubes                                         # free the memory before the next config is loaded
    full = [m for m in stats if len(stats[m]) == max(map(len, stats.values()))]
    for m in set(stats) - set(full):
        say(f"left out: {m} is not trained in every fold")
    keys = list(stats["climatology"]); rng = np.random.default_rng(0)
    size = {N: {k: len(stats["climatology"][k][0]) for k in keys if k[0] == N} for N in a.folds}
    draws = [{k: d for N in a.folds for k, d in shared_draw(rng, size[N], BLOCK).items()} for _ in range(DRAWS)]
    boot = {m: np.array([mean_skill(stats[m], d) for d in draws]) for m in full}
    part = lambda m, f: mean_skill({k: v for k, v in stats[m].items() if f in k})
    rows = [{"model": m, "skill": mean_skill(stats[m]), "ci95": ci95(boot[m]), **{str(N + 2): part(m, N) for N in a.folds},
             **{n: part(m, n) for n in dict.fromkeys(k[1] for k in keys)}} for m in full]
    rows.sort(key=lambda r: -r["skill"])
    raw = [m for m in full if not m.endswith(" + drift")]; plain = "damped persistence"; first = f"heatnet {a.variants[0]}"
    pairs = [(m + " + drift", m) for m in raw]
    for tag in ("", " + drift"):
        pairs += [(first + tag, g + tag) for g in ("lightgbm", "lightgbm stopped") if {first, g} <= set(raw)]
        pairs += [(m + tag, plain + tag) for m in raw if m not in (plain, "climatology")]
        pairs += [(first + tag, f"heatnet {v}{tag}") for v in a.variants[1:] if first in raw and f"heatnet {v}" in raw]
        pairs += [("lightgbm stopped" + tag, "lightgbm" + tag)] if {"lightgbm", "lightgbm stopped"} <= set(raw) else []
        pairs += [(m + tag, part + tag) for m in raw if m.startswith("blend ") for part in ("heatnet " + m.split(" ")[1], m.split(" + ", 1)[1])]
    if len(a.config) > 1:                                          # only what the other configs change
        pairs = [(m, m.split(" [")[0] + (" + drift" if m.endswith(" + drift") else "")) for m in full if "[" in m]
        pairs = [(x, y) for x, y in pairs if y in full]
    diff = [{"compare": f"{x} - {y}", "difference": mean_skill(stats[x]) - mean_skill(stats[y]), "ci95": ci95(boot[x] - boot[y])} for x, y in pairs]
    pd.set_option("display.width", 220)
    print("\nskill over climatology (mean of folds, cities, targets), by scored year and by city:")
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print("\npaired differences (interval above 0 = better beyond chance):")
    print(pd.DataFrame(diff).round(4).to_string(index=False))
    path = Path("runs/folds") / f"summary_{'_vs_'.join(Path(c).stem for c in a.config)}.json"; path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"folds": a.folds, "models": rows, "differences": diff}, indent=1))
    say(f"saved {path}")


if __name__ == "__main__":
    main()
