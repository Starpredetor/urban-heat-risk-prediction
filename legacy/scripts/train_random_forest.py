"""Phase 6: Random Forest baseline (same code as notebooks/06_random_forest.ipynb).

    .venv\\Scripts\\python.exe scripts\\train_random_forest.py

Builds the sample table from the Phase 3-4 outputs, chooses hyper-parameters on the
validation years, fits the final model and scores it on the test years. Writes the
model to models/random_forest/ and the evaluation report and tables to
outputs/evaluation/. Logs to outputs/logs/phase6_random_forest_<timestamp>.log.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from urban_heat import baseline, config, logs  # noqa: E402

if __name__ == "__main__":
    log = logs.setup("phase6_random_forest")
    config.ensure_dirs()
    try:
        baseline.run_all()
    except Exception:
        log.exception("Phase 6 failed")
        raise
