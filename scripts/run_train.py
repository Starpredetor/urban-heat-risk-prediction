"""Train HeatNet for one seed. Same command on a laptop, Kaggle T4 or any CUDA machine.

    python scripts/run_train.py --config config/experiments/final.yaml --seed 0
    python scripts/run_train.py --config config/experiments/smoke.yaml --synthetic     # Phase 8 speed test

Two seeds on Kaggle T4 x2 (one per GPU), as in the plan's "Running it on Kaggle":
    CUDA_VISIBLE_DEVICES=0 python scripts/run_train.py --config ... --seed 0 &
    CUDA_VISIBLE_DEVICES=1 python scripts/run_train.py --config ... --seed 1 & wait

Re-running the same command resumes from <out>/<name>/seed<k>/last.pt (Kaggle stops sessions at 12 h).

Cube files (written by Phase 6, notebook 07) are <cubes>/<city>.npz with the arrays documented in
urban_heat/train.py plus `dates` (T,) as datetime64[D] = forecast date of each index t.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

from urban_heat.config import city_names, experiment, run_name
from urban_heat.data.dataset import load, prepare, split_times, synthetic_cubes
from urban_heat.models.ensemble import build_model
from urban_heat.models.heatnet import VARIANTS
from urban_heat.train import TrainConfig, fit

NEEDS_FILLED_CUBES = {"A", "B", "C"}   # their gap filling / loss is built into the cube in Phase 6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variant", help="override model.variant (A-E, M1-M5)")
    ap.add_argument("--track", choices=["A", "B"], help="override track")
    ap.add_argument("--cubes", help="override data.cubes directory")
    ap.add_argument("--fold", type=int, help="rolling fold N: train to N, stop on N+1 (cubes from build_cubes.py --fold N)")
    ap.add_argument("--out", help="override out directory")
    ap.add_argument("--synthetic", action="store_true", help="made-up cubes for speed tests")
    ap.add_argument("--wandb", action="store_true", help="log to Weights & Biases (key in WANDB_API_KEY)")
    a = ap.parse_args()

    cfg = experiment(a.config, a.cubes, a.variant, a.track, a.fold)
    if a.out: cfg["out"] = a.out
    variant = cfg["model"]["variant"]
    if variant not in VARIANTS:
        sys.exit(f"unknown variant {variant}; choose from {list(VARIANTS)}")
    if variant in NEEDS_FILLED_CUBES and not a.synthetic:
        sys.exit(f"variant {variant} needs causally filled cubes from Phase 6 (data.cubes must point at them)")

    cities = cfg["data"].get("cities") or city_names()
    cubes, dates = synthetic_cubes(cities) if a.synthetic else load(cfg)
    cubes = prepare(cubes, dates, cfg, a.seed)
    train_t = {n: split_times(d, cfg["data"]["train_years"]) for n, d in dates.items()}
    val_t = {n: split_times(d, cfg["data"]["val_years"]) for n, d in dates.items()}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(cfg, a.seed)
    tcfg = TrainConfig(seed=a.seed, **cfg.get("train", {}))
    name = run_name(cfg)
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
