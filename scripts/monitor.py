# /// script
# requires-python = ">=3.12"
# dependencies = ["tensorboard"]
# ///
"""Live training curves in the browser with TensorBoard. Runs on this computer only; nothing is uploaded.

    uv run scripts/monitor.py                 # then open http://localhost:6006
    uv run scripts/monitor.py --runs runs/folds

Only reads the log.txt files that run_train.py writes, so it can be started and stopped at any time without touching a
run, and it shows finished runs too. uv keeps TensorBoard in its own environment, apart from the training one.
"""
import argparse
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from tensorboard.summary import Writer

EPOCH = re.compile(r"epoch\s+(\d+) loss (\S+) val skill (\S+) best (\S+) (\d+)s")
GPU = {"use_percent": "utilization.gpu", "memory_MB": "memory.used", "power_W": "power.draw", "temperature_C": "temperature.gpu"}


def epochs(log):
    """epoch -> (loss, validation skill, best so far, seconds). A resumed run may repeat an epoch: the last one counts."""
    found = EPOCH.findall(log.read_text(encoding="utf-8", errors="ignore"))
    return {int(e): tuple(map(float, v)) for e, *v in found}


def gpu():
    if not shutil.which("nvidia-smi"):
        return {}
    r = subprocess.run(["nvidia-smi", f"--query-gpu={','.join(GPU.values())}", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    out = {}
    for name, value in zip(GPU, r.stdout.split("\n")[0].split(",")):
        try:
            out[name] = float(value)
        except ValueError:                                         # some laptops do not report every value
            pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs", help="folder searched for log.txt files")
    ap.add_argument("--port", type=int, default=6006)
    ap.add_argument("--every", type=int, default=15, help="seconds between updates")
    a = ap.parse_args()
    root = Path(a.runs)
    if not root.is_dir():
        sys.exit(f"{root} not found: start this from the project folder")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        writers, sent, t0 = {}, {}, time.time()

        def writer(name):
            if name not in writers:
                writers[name] = Writer(str(Path(tmp) / name))
            return writers[name]

        board = subprocess.Popen([sys.executable, "-m", "tensorboard.main", "--logdir", tmp, "--port", str(a.port),
                                  "--reload_interval", str(a.every)], stderr=subprocess.DEVNULL)
        print(f"open http://localhost:{a.port} (Ctrl+C here stops only this monitor, never the training)", flush=True)
        try:
            while board.poll() is None:
                for log in sorted(root.rglob("log.txt")):
                    name = log.parent.relative_to(root).as_posix()
                    for e, row in sorted(epochs(log).items()):
                        if e > sent.get(name, 0):
                            for tag, v in zip(("training loss", "validation skill", "best validation skill", "seconds per epoch"), row):
                                writer(name).add_scalar(tag, v, e)
                            writers[name].flush(); sent[name] = e
                for tag, v in gpu().items():
                    writer("gpu").add_scalar(f"gpu/{tag}", v, int(time.time() - t0))
                if "gpu" in writers:
                    writers["gpu"].flush()
                time.sleep(a.every)
            sys.exit(f"TensorBoard stopped: port {a.port} may be in use, try --port {a.port + 1}")
        except KeyboardInterrupt:
            pass
        finally:
            board.terminate(); board.wait()
            for w in writers.values():
                w.close()


if __name__ == "__main__":
    main()
