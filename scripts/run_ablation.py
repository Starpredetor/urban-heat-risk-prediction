"""Phases 9-10 on the laptop: train the N1 and N2 variants, then score them. Resumable: finished seeds are skipped.

    python -u scripts/run_ablation.py --config config/experiments/main3.yaml --cubes data/cubes

Default: variants D E M1 M2 M3 M5 x seeds 0 1 2 (M4, the proposed model, is already trained) = 18 runs,
about 12 min each on an RTX 4060. Ends by running scripts/run_compare.py.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def finished(out):
    log = out / "log.txt"
    return (out / "best.pt").exists() and log.exists() and "done: best validation skill" in log.read_text(errors="ignore")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--cubes", default="data/cubes"); ap.add_argument("--out", default="runs")
    ap.add_argument("--variants", nargs="+", default=["D", "E", "M1", "M2", "M3", "M5"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--no-compare", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    jobs = [(v, s) for s in a.seeds for v in a.variants]        # seed-major: after one pass every variant has a seed
    todo = [(v, s) for v, s in jobs if not finished(ROOT / a.out / f"{cfg['name']}_{v}_track{cfg['track']}" / f"seed{s}")]
    print(f"{len(jobs)} runs planned, {len(jobs) - len(todo)} already finished, {len(todo)} to train", flush=True)
    t0 = time.time()
    for i, (v, s) in enumerate(todo, 1):
        el = time.time() - t0
        eta = f"about {el / (i - 1) * (len(todo) - i + 1) / 60:.0f} min left" if i > 1 else "about 12 min per run"
        print(f"\n===== run {i}/{len(todo)} ({100 * (i - 1) / len(todo):.0f}% done, {eta}): variant {v}, seed {s} =====", flush=True)
        r = subprocess.run([sys.executable, "-u", "scripts/run_train.py", "--config", a.config, "--variant", v, "--seed", str(s),
                            "--cubes", a.cubes, "--out", a.out], cwd=ROOT)
        if r.returncode:
            print(f"run {v} seed {s} failed (exit {r.returncode}); continuing with the next one", flush=True)
    print(f"\ntraining finished in {(time.time() - t0) / 60:.0f} min", flush=True)
    if not a.no_compare:
        subprocess.run([sys.executable, "-u", "scripts/run_compare.py", "--config", a.config, "--cubes", a.cubes, "--runs", a.out], cwd=ROOT)


if __name__ == "__main__":
    main()
