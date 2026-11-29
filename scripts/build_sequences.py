"""Phase 7, step 1: build the ConvLSTM sequences (same code as notebooks/07_sequence_preparation.ipynb).

    .venv\\Scripts\\python.exe scripts\\build_sequences.py

Writes data/sequences/sequences.npz and stats.json from the Phase 3-4 outputs.
Logs to outputs/logs/phase7_sequences_<timestamp>.log.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from urban_heat import config, logs, sequences  # noqa: E402

if __name__ == "__main__":
    log = logs.setup("phase7_sequences")
    config.ensure_dirs()
    try:
        sequences.build()
    except Exception:
        log.exception("Phase 7 sequence preparation failed")
        raise
