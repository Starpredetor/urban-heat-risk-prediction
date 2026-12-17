"""Run the small-scale New SRS prototype on local data (no downloads). See src/urban_heat/prototype.py."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from urban_heat import logs, prototype  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--passes", type=int, default=20)
    ap.add_argument("--permutations", type=int, default=199)
    a = ap.parse_args()
    logs.setup("prototype")
    print(prototype.run(a.seed, a.epochs, a.passes, a.permutations))
