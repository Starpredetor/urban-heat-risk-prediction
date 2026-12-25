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
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from run_train import load_cubes, prepare, split_times
from src.bootstrap import block_draw
from src.channels import T_IN
from src.models.heatnet import VARIANTS, HeatNet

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
    cfg = yaml.safe_load(Path(a.config).read_text())
    if a.cubes: cfg["data"]["cubes"] = a.cubes
    t0 = time.time(); say = lambda m: print(f"[{time.time() - t0:5.0f}s] {m}", flush=True)
    runs = Path(a.runs); device = "cuda" if torch.cuda.is_available() else "cpu"
    have = {v: sorted((runs / f"{cfg['name']}_{v}_track{cfg['track']}").glob("seed*/best.pt")) for v in a.variants}
    have = {v: s for v, s in have.items() if s}
    say(f"variants with trained seeds: { {v: len(s) for v, s in have.items()} }")
    stats = {}                                                 # variant -> member ('mean' or seed) -> city -> (se, s0)
    for i, (v, seeds) in enumerate(have.items(), 1):
        c2 = dict(cfg, model=dict(cfg["model"], variant=v))
        cubes, dates = load_cubes(cfg["data"]["cubes"], cfg["data"]["cities"])
        cubes = prepare(cubes, dates, c2, 0)                   # M5 shuffles wind here, exactly as in training
        nets = []
        for f in seeds:
            net = HeatNet(ch=cfg["model"].get("channels", 48), drop=cfg["model"].get("dropout", 0.15),
                          future=cfg["track"] == "B", **VARIANTS[v])
            net.load_state_dict(torch.load(f, map_location=device, weights_only=False)["model"]); nets.append(net.to(device).eval())
        st = {}
        for n, c in cubes.items():
            T = split_times(dates[n], a.years)
            se = np.zeros((len(nets) + 1, len(T), 6)); s0 = np.zeros((len(T), 6))
            for j, t in enumerate(T):
                args = [torch.from_numpy(np.ascontiguousarray(c[k][t - T_IN + 1:t + 1] if k == "dyn" else c[k] if k == "static" else c[k][t], dtype="float32"))[None].to(device)
                        for k in ("dyn", "static", "future", "wind", "damped")]
                with torch.no_grad():
                    ps = np.stack([net(*args[:4], torch.tensor([c["city"]], device=device), args[4])[0][0].float().cpu().numpy() for net in nets])
                y = c["y"][t].astype("float32"); seen = c["w"][t] > 0
                for m_, p in enumerate([ps.mean(0), *ps]):
                    se[m_, j] = (((p - y) ** 2) * seen).sum((1, 2))
                s0[j] = ((y ** 2) * seen).sum((1, 2))
            st[n] = (se, s0)
        stats[v] = st
        say(f"[{i}/{len(have)}] scored {v} ({LABEL.get(v, v)}), {len(nets)} seeds")

    cities = list(next(iter(stats.values())))
    def score(v, idx, m_=0):
        return float(np.mean([1 - np.sqrt(stats[v][n][0][m_][idx[n]].sum(0) / np.maximum(stats[v][n][1][idx[n]].sum(0), 1e-9)) for n in cities]))
    L = {n: len(stats[next(iter(stats))][n][1]) for n in cities}
    full = {n: np.arange(L[n]) for n in cities}
    rng = np.random.default_rng(0); draws = []
    for _ in range(DRAWS):
        draws.append({n: block_draw(rng, L[n], BLOCK) for n in cities})
    boot = {v: np.array([score(v, d) for d in draws]) for v in stats}
    ci = lambda x: [round(float(np.percentile(x, 2.5)), 4), round(float(np.percentile(x, 97.5)), 4)]
    rows = []
    for v in stats:
        seeds_sk = [score(v, full, m_) for m_ in range(1, len(have[v]) + 1)]
        rows.append({"variant": v, "description": LABEL.get(v, v), "seeds": len(seeds_sk), "skill_seed_mean": round(score(v, full), 4),
                     "ci95": ci(boot[v]), "single_seed_mean": round(float(np.mean(seeds_sk)), 4),
                     "single_seed_sd": round(float(np.std(seeds_sk)), 4)})
    pairs = []
    for x, y_, q in PAIRS:
        if x in stats and y_ in stats:
            d = boot[x] - boot[y_]
            pairs.append({"question": q, "compare": f"{x} - {y_}", "difference": round(score(x, full) - score(y_, full), 4),
                          "ci95": ci(d), "beyond_chance": bool(np.percentile(d, 2.5) > 0 or np.percentile(d, 97.5) < 0)})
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
