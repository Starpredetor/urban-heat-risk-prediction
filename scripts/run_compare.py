"""Phases 9-10 scoring: N1 and N2 comparisons on the test period, paired across variants.

    python -u scripts/run_compare.py --config config/experiments/main3.yaml --cubes data/cubes

For each variant with trained seeds (runs/main3_<variant>_trackB/seed*/best.pt): skill over climatology of the
seed-mean forecast on 2022-2026, plus the mean and spread of the single seeds. Differences between variants use the
same moving-block bootstrap draws for every variant (paired), 48-day blocks, 1000 draws.
Pre-registered comparisons (PROTOCOL, Phases 9-10); no model is chosen from these results.
Writes runs/compare_<name>.csv and .json.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from urban_heat.config import experiment
from urban_heat.data.dataset import load_cubes, prepare, split_times
from urban_heat.evaluation.bootstrap import block_draw
from urban_heat.evaluation.metrics import ci95, mean_skill, squared_errors
from urban_heat.models.ensemble import checkpoints, load_ensemble, predict

LABEL = {"D": "no gate (N1 off)", "E": "gate, no N2 (= M0)", "M1": "+ coastal inputs", "M2": "+ ordinary attention",
         "M3": "+ upwind attention", "M4": "proposed: gate + upwind + coastal", "M5": "M4 with wind shuffled in time"}
PAIRS = [("E", "D", "N1: staleness gate"),
         ("M1", "E", "N2: coastal inputs"),
         ("M3", "E", "N2: upwind attention"),
         ("M4", "E", "N2: both together"),
         ("M4", "M2", "N2: upwind vs ordinary attention"),
         ("M4", "M5", "N2: real vs shuffled wind (control)"),
         ("M4", "D", "N1 + N2 together")]
BLOCK, DRAWS = 6, 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--cubes"); ap.add_argument("--runs", default="runs", help="where the trained seeds are")
    ap.add_argument("--out", help="where results go (default: --runs)")
    ap.add_argument("--years", nargs=2, type=int, default=[2022, 2026])
    ap.add_argument("--variants", nargs="+", default=["D", "E", "M1", "M2", "M3", "M4", "M5"])
    a = ap.parse_args()
    cfg = experiment(a.config, a.cubes)
    t0 = time.time(); say = lambda m: print(f"[{time.time() - t0:5.0f}s] {m}", flush=True)
    runs = Path(a.runs); device = "cuda" if torch.cuda.is_available() else "cpu"
    exp = {v: dict(cfg, model=dict(cfg["model"], variant=v)) for v in a.variants}
    have = {v: s for v in a.variants if (s := checkpoints(exp[v], runs))}
    say(f"variants with trained seeds: { {v: len(s) for v, s in have.items()} }")
    stats = {}                                                 # variant -> member (0 = seed mean, then each seed) -> city -> (se, s0)
    loaded, dates = load_cubes(cfg["data"]["cubes"], cfg["data"]["cities"])
    for i, v in enumerate(have, 1):
        cubes = prepare({n: dict(c) for n, c in loaded.items()}, dates, exp[v], 0)               # M5 shuffles wind here, exactly as in training
        nets = load_ensemble(exp[v], runs, device)
        stats[v] = [{} for _ in range(len(nets) + 1)]
        for n, c in cubes.items():
            T = split_times(dates[n], a.years)
            err = np.zeros((len(nets) + 1, 2, len(T), 6))
            every = predict(nets, c, T, device)[0]
            for j, t in enumerate(T):
                ps = every[:, j]
                for m_, p in enumerate([ps.mean(0), *ps]):
                    err[m_, :, j] = squared_errors(p, c["y"][t], c["w"][t])
            for m_, e in enumerate(err):
                stats[v][m_][n] = tuple(e)
        say(f"[{i}/{len(have)}] scored {v} ({LABEL.get(v, v)}), {len(nets)} seeds")

    first = next(iter(stats.values()))[0]; cities = list(first)
    L = {n: len(se) for n, (se, _) in first.items()}
    rng = np.random.default_rng(0); draws = []
    for _ in range(DRAWS):
        draws.append({n: block_draw(rng, L[n], BLOCK) for n in cities})
    boot = {v: np.array([mean_skill(st[0], d) for d in draws]) for v, st in stats.items()}
    rows = []
    for v in stats:
        seeds_sk = [mean_skill(st) for st in stats[v][1:]]
        rows.append({"variant": v, "description": LABEL.get(v, v), "seeds": len(seeds_sk), "skill_seed_mean": round(mean_skill(stats[v][0]), 4),
                     "ci95": ci95(boot[v]), "single_seed_mean": round(float(np.mean(seeds_sk)), 4),
                     "single_seed_sd": round(float(np.std(seeds_sk)), 4)})
    pairs = []
    for x, y_, q in PAIRS:
        if x in stats and y_ in stats:
            d = boot[x] - boot[y_]
            pairs.append({"question": q, "compare": f"{x} - {y_}", "difference": round(mean_skill(stats[x][0]) - mean_skill(stats[y_][0]), 4),
                          "ci95": ci95(d), "beyond_chance": bool(np.percentile(d, 2.5) > 0 or np.percentile(d, 97.5) < 0)})
    out = Path(a.out or a.runs) / f"compare_{cfg['name']}"; out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(f"{out}.csv", index=False)
    Path(f"{out}.json").write_text(json.dumps({"years": a.years, "variants": rows, "pairs": pairs}, indent=1))
    pd.set_option("display.width", 200)
    print(f"\nskill over climatology, {a.years[0]}-{a.years[1]} (seed-mean forecast, 95% interval; single seeds mean +- sd):")
    for r in rows:
        print(f"  {r['variant']:3s} {r['description']:36s} {r['skill_seed_mean']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]"
              f"   seeds {r['single_seed_mean']:+.4f} +- {r['single_seed_sd']:.4f} (n={r['seeds']})")
    print("\npaired differences (interval excluding 0 = difference beyond chance):")
    for p in pairs:
        print(f"  {p['question']:38s} {p['compare']:8s} {p['difference']:+.4f} [{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}]"
              f"  {'YES' if p['beyond_chance'] else 'no'}")
    say(f"saved {out}.csv and .json")


if __name__ == "__main__":
    main()
