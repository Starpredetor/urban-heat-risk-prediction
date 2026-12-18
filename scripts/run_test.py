"""Phase 14: the one-time test on 2022-2026 (PROTOCOL: run once, after every model choice is frozen).

    python -u scripts/run_test.py --config config/experiments/main3.yaml --cubes data/cubes

Scores, per city and target, skill over climatology = 1 - RMSE(model) / RMSE(climatology) on seen land cells:
  HeatNet  - mean forecast of every trained seed (runs/<name>_<variant>_track<X>/seed*/best.pt)
  LightGBM - retrained on 2003-2019 with the same inputs as in run_baselines.py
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
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import run_baselines as rb
from run_train import load_cubes, prepare, split_times
from run_baselines import TARGETS
from src.channels import T_IN
from src.models.heatnet import VARIANTS, HeatNet

BLOCK, DRAWS = 6, 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--cubes"); ap.add_argument("--runs", default="runs", help="where the trained seeds are")
    ap.add_argument("--out", help="where results go (default: --runs)")
    ap.add_argument("--years", nargs=2, type=int, default=[2022, 2026])
    ap.add_argument("--again", action="store_true", help="rerun although the test was already run (say why in DECISIONS.md)")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    if a.cubes: cfg["data"]["cubes"] = a.cubes
    name = f"{cfg['name']}_{cfg['model']['variant']}_track{cfg['track']}"
    runs = Path(a.runs); out = Path(a.out or a.runs); out.mkdir(parents=True, exist_ok=True)
    marker = out / f"test_{cfg['name']}.json"
    if marker.exists() and not a.again:
        sys.exit(f"{marker} exists: the test set is used once. Rerun only with --again and a note in docs/DECISIONS.md")
    t0 = time.time(); say = lambda m: print(f"[{time.time() - t0:5.0f}s] {m}", flush=True)

    say("step 1/5: loading cubes")
    cubes, dates = load_cubes(cfg["data"]["cubes"], cfg["data"]["cities"])
    cubes = prepare(cubes, dates, cfg, 0)
    for c in cubes.values():
        for k in ("dyn", "future", "static", "wind", "damped", "y", "w"):
            c[k] = c[k].astype("float32")
    test = {n: split_times(dates[n], a.years) for n in cubes}
    train = {n: split_times(dates[n], cfg["data"]["train_years"]) for n in cubes}
    say(f"  test dates per city: { {n: len(t) for n, t in test.items()} } ({a.years[0]}-{a.years[1]})")

    # per model, city: arrays (dates, 6) of squared error and squared climatology error, summed over seen cells
    stats = {}

    def add(model, n, t_idx, pred_fn):
        c = cubes[n]; se = np.zeros((len(t_idx), 6)); s0 = np.zeros_like(se)
        for i, t in enumerate(t_idx):
            p = pred_fn(t); seen = c["w"][t] > 0
            se[i] = (((p - c["y"][t]) ** 2) * seen).sum((1, 2)); s0[i] = ((c["y"][t] ** 2) * seen).sum((1, 2))
        stats.setdefault(model, {})[n] = (se, s0)

    say("step 2/5: HeatNet (mean of all seeds)")
    seeds = sorted((runs / name).glob("seed*/best.pt"))
    if not seeds:
        sys.exit(f"no trained seeds in {runs / name}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m = cfg["model"]; models = []
    for f in seeds:
        net = HeatNet(ch=m.get("channels", 48), drop=m.get("dropout", 0.15), future=cfg["track"] == "B", **VARIANTS[m["variant"]])
        net.load_state_dict(torch.load(f, map_location=device, weights_only=False)["model"]); models.append(net.to(device).eval())  # own checkpoints (hold numpy scores)
    say(f"  {len(models)} seeds: {[f.parent.name for f in seeds]}")

    def heatnet(c):
        @torch.no_grad()
        def f(t):
            a_ = [torch.from_numpy(np.ascontiguousarray(v))[None].to(device) for v in
                  (c["dyn"][t - T_IN + 1:t + 1], c["static"], c["future"][t], c["wind"][t], c["damped"][t])]
            city = torch.tensor([c["city"]], device=device)
            return np.mean([net(*a_[:4], city, a_[4])[0][0].float().cpu().numpy() for net in models], 0)
        return f
    for n, c in cubes.items():
        add("heatnet", n, test[n], heatnet(c))

    say("step 3/5: climatology, persistence, damped persistence")
    for n, c in cubes.items():
        add("climatology", n, test[n], lambda t: np.zeros((6, *c["y"].shape[2:]), "float32"))
        add("damped_persistence", n, test[n], lambda t, c=c: c["damped"][t])
        ia, ib = rb.DYNAMIC.index("anom_aqua_day"), rb.DYNAMIC.index("anom_aqua_night")
        add("persistence", n, test[n], lambda t, c=c: np.repeat(c["dyn"][t, [ia, ib]] * 3, 3, 0))

    rb.TRACK = cfg["track"]
    Xt, Yt, Wt, _ = rb.table(cubes, train, 1_500_000, np.random.default_rng(0))
    import lightgbm as lgb
    gbms = []
    for k in range(6):
        say(f"step 4/5: LightGBM target {k + 1}/6 ({TARGETS[k]}) - {100 * k / 6:.0f}% done")
        msk = Wt[:, k] > 0
        g = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=63, min_child_samples=50, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.8, objective="huber", alpha=1.5, verbose=-1)
        gbms.append(g.fit(Xt[msk], Yt[msk, k], sample_weight=Wt[msk, k]))
    for n, c in cubes.items():
        HW = c["y"].shape[2:]
        def f(t, c=c, HW=HW):
            X = rb.features(c, t)
            return np.stack([g.predict(X).reshape(HW) for g in gbms]).astype("float32")
        add("lightgbm", n, test[n], f)

    say(f"step 5/5: scores and 95% intervals ({DRAWS} block-bootstrap draws)")
    rng = np.random.default_rng(0)
    cities = list(cubes)

    def overall(model, idx):
        sk = [1 - np.sqrt(stats[model][n][0][idx[n]].sum(0) / np.maximum(stats[model][n][1][idx[n]].sum(0), 1e-9)) for n in cities]
        return float(np.mean(sk))                                    # every city and target counts equally

    def draw():
        idx = {}
        for n in cities:
            L = len(test[n]); starts = rng.integers(0, max(L - BLOCK, 1), int(np.ceil(L / BLOCK)))
            idx[n] = np.concatenate([np.arange(s, min(s + BLOCK, L)) for s in starts])[:L]
        return idx
    full = {n: np.arange(len(test[n])) for n in cities}
    models = list(stats)
    boot = {mdl: [] for mdl in models}; diff = {mdl: [] for mdl in models if mdl != "heatnet"}
    for i in range(DRAWS):
        idx = draw(); h = overall("heatnet", idx)
        for mdl in models:
            v = h if mdl == "heatnet" else overall(mdl, idx); boot[mdl].append(v)
            if mdl != "heatnet":
                diff[mdl].append(h - v)
        if (i + 1) % 250 == 0:
            say(f"  bootstrap {i + 1}/{DRAWS}")
    ci = lambda v: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
    res = {"years": a.years, "seeds": [f.parent.name for f in seeds], "test_dates": {n: len(t) for n, t in test.items()},
           "skill": {mdl: {"value": round(overall(mdl, full), 4), "ci95": ci(boot[mdl])} for mdl in models},
           "heatnet_minus": {mdl: {"value": round(overall("heatnet", full) - overall(mdl, full), 4), "ci95": ci(v)}
                             for mdl, v in diff.items()}}
    rows = []
    for mdl in models:
        for n in cities:
            se, s0 = stats[mdl][n]
            rows.append({"model": mdl, "city": n, **dict(zip(TARGETS, np.round(1 - np.sqrt(se.sum(0) / np.maximum(s0.sum(0), 1e-9)), 4)))})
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
