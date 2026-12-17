"""Phase 15: fetch the latest MODIS + ERA5 for every city, run the ensemble, write data/live/.

    python scripts/run_update.py --key key.json --cities all

Needs trained TorchScript members in models/heatnet/{seed}.pt and per-city inputs; until the
multi-city models are trained this exits with a clear message.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from urban_heat import cities, live  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", help="GEE service-account JSON key")
    ap.add_argument("--cities", default="all")
    ap.add_argument("--passes", type=int, default=10, help="MC-dropout passes per seed")
    a = ap.parse_args()
    members = sorted(live.MODEL_DIR.glob("*.pt"))
    if not members:
        print(f"No trained ensemble in {live.MODEL_DIR}; train HeatNet M3 (Phase 10-12) first.")
        return 2
    import ee
    import torch
    if a.key:
        import json
        creds = ee.ServiceAccountCredentials(json.load(open(a.key))["client_email"], a.key)
        ee.Initialize(creds)
    else:
        ee.Initialize()
    models = [torch.jit.load(str(p)) for p in members]
    for c in cities.names(a.cities):
        raise NotImplementedError(
            "Per-city live input building needs the Phase 3 cube builder on fresh composites; "
            f"wire fetch/predict for {c} once cubes and models exist.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
