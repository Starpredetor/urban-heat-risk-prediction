"""Train HeatNet for one seed. Same command on a laptop, Kaggle T4 or any CUDA machine.

    python scripts/run_train.py --config config/experiments/final.yaml --seed 0
    python scripts/run_train.py --config config/experiments/smoke.yaml --synthetic     # Phase 8 speed test

Two seeds on Kaggle T4 x2 (one per GPU), as in the plan's "Running it on Kaggle":
    CUDA_VISIBLE_DEVICES=0 python scripts/run_train.py --config ... --seed 0 &
    CUDA_VISIBLE_DEVICES=1 python scripts/run_train.py --config ... --seed 1 & wait

Re-running the same command resumes from <out>/<name>/seed<k>/last.pt (Kaggle stops sessions at 12 h).

Cube files (written by Phase 6, notebook 07) are <cubes>/<city>.npz with the arrays documented in
src/train.py plus `dates` (T,) as datetime64[D] = forecast date of each index t.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.channels import DYNAMIC, FUTURE, STATIC, T_IN
from src.config import city_names
from src.models.heatnet import VARIANTS, HeatNet
from src.train import TrainConfig, fit

KEYS = ("dyn", "static", "future", "wind", "damped", "y", "w")
NEEDS_FILLED_CUBES = {"A", "B", "C"}   # their gap filling / loss is built into the cube in Phase 6


def load_cubes(cubes_dir, cities):
    cubes, dates = {}, {}
    for i, n in enumerate(city_names(), start=1):
        if n not in cities:
            continue
        z = np.load(Path(cubes_dir) / f"{n}.npz")
        cubes[n] = {k: z[k] for k in KEYS} | {"city": i}
        dates[n] = z["dates"].astype("datetime64[D]")
    return cubes, dates


def synthetic_cubes(cities, T=1100, seed=0):
    """Made-up cubes with real grid sizes, for timing and pipeline checks. Not for results."""
    sizes = json.loads((ROOT / "data" / "grids" / "specs.json").read_text())
    r = np.random.default_rng(seed)
    cubes, dates = {}, {}
    for i, n in enumerate(city_names(), start=1):
        if n not in cities:
            continue
        H, W = sizes[n]["height"], sizes[n]["width"]
        a = r.normal(size=(T + 3, H, W)).astype("float16").cumsum(0).astype("float32") * 0.1
        seen = (r.random((T + 3, H, W)) > 0.4).astype("float32")
        dyn = r.normal(size=(T, len(DYNAMIC), H, W)).astype("float32")
        dyn[:, 0] = a[:T] * seen[:T]
        y = np.stack([a[1 + h:T + 1 + h] * seen[1 + h:T + 1 + h] for h in (0, 1, 2)] * 2, 1)
        w = np.stack([seen[1 + h:T + 1 + h] for h in (0, 1, 2)] * 2, 1)
        cubes[n] = dict(dyn=dyn, static=np.ones((len(STATIC), H, W), "float32"),
                        future=r.normal(size=(T, 3, len(FUTURE), H, W)).astype("float32"),
                        wind=r.normal(size=(T, 2, 2, H, W)).astype("float32"),
                        damped=0.5 * np.repeat(dyn[:, :1], 6, 1), y=y, w=w, city=i)
        dates[n] = np.datetime64("2003-01-01") + 8 * np.arange(T)
    return cubes, dates


def split_times(dates, years):
    """Indices t whose 8 inputs and 3 targets (8-day steps) all fall inside `years`.
    That leaves the 11-step gap between sets that PROTOCOL.md asks for."""
    first, last = (np.datetime64(f"{years[0]}-01-01"), np.datetime64(f"{years[1] + 1}-01-01"))
    t = np.arange(T_IN - 1, len(dates) - 3)
    start, end = dates[t - T_IN + 1], dates[t] + np.timedelta64(24, "D")
    return t[(start >= first) & (end < last)]


def prepare(cubes, dates, cfg, seed):
    track, variant = cfg["track"], cfg["model"]["variant"]
    rng = np.random.default_rng(1000 + seed)
    for n, c in cubes.items():
        if track == "A":                                   # past data only
            c["future"] = np.zeros_like(c["future"])
        if variant == "M5":                                # control: wind swapped between dates of the same month
            month = dates[n].astype("datetime64[M]").astype(int) % 12
            perm = np.arange(len(month))
            for m in range(12):
                idx = np.flatnonzero(month == m)
                perm[idx] = rng.permutation(idx)
            c["wind"] = c["wind"][perm]
    return cubes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variant", help="override model.variant (A-E, M1-M5)")
    ap.add_argument("--track", choices=["A", "B"], help="override track")
    ap.add_argument("--cubes", help="override data.cubes directory")
    ap.add_argument("--out", help="override out directory")
    ap.add_argument("--synthetic", action="store_true", help="made-up cubes for speed tests")
    ap.add_argument("--wandb", action="store_true", help="log to Weights & Biases (key in WANDB_API_KEY)")
    a = ap.parse_args()

    cfg = yaml.safe_load(Path(a.config).read_text())
    if a.variant: cfg["model"]["variant"] = a.variant
    if a.track: cfg["track"] = a.track
    if a.cubes: cfg["data"]["cubes"] = a.cubes
    if a.out: cfg["out"] = a.out
    variant = cfg["model"]["variant"]
    if variant not in VARIANTS:
        sys.exit(f"unknown variant {variant}; choose from {list(VARIANTS)}")
    if variant in NEEDS_FILLED_CUBES and not a.synthetic:
        sys.exit(f"variant {variant} needs causally filled cubes from Phase 6 (data.cubes must point at them)")

    cities = cfg["data"].get("cities") or city_names()
    cubes, dates = synthetic_cubes(cities) if a.synthetic else load_cubes(cfg["data"]["cubes"], cities)
    cubes = prepare(cubes, dates, cfg, a.seed)
    train_t = {n: split_times(d, cfg["data"]["train_years"]) for n, d in dates.items()}
    val_t = {n: split_times(d, cfg["data"]["val_years"]) for n, d in dates.items()}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    m = cfg["model"]
    model = HeatNet(ch=m.get("channels", 48), drop=m.get("dropout", 0.15),
                    future=cfg["track"] == "B", **VARIANTS[variant])
    tcfg = TrainConfig(seed=a.seed, **cfg.get("train", {}))
    name = f"{cfg['name']}_{variant}_track{cfg['track']}"
    out = Path(cfg.get("out", "runs")) / name / f"seed{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({"config": cfg, "seed": a.seed, "synthetic": a.synthetic}, indent=1))

    log_file = (out / "log.txt").open("a")
    run = None
    if a.wandb:
        import wandb
        run = wandb.init(project="urban-heat-india", name=f"{name}_s{a.seed}", config=cfg, resume="allow",
                         id=f"{name}_s{a.seed}".replace(".", "-"))

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True); log_file.write(line + "\n"); log_file.flush()
        if run is not None and msg.startswith("epoch"):
            p = msg.split()
            run.log({"epoch": int(p[1]), "loss": float(p[3]), "val_skill": float(p[6])})

    n_par = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"{name} seed {a.seed} on {device}: {n_par:,} parameters, "
        f"{sum(map(len, train_t.values()))} train / {sum(map(len, val_t.values()))} val dates")
    best = fit(model, cubes, train_t, val_t, tcfg, out, device=device, log=log)
    log(f"done: best validation skill {best:+.4f}; weights in {out / 'best.pt'}")
    if run is not None:
        run.finish()


if __name__ == "__main__":
    main()
