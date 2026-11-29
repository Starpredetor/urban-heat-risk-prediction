"""Phase 8: two-city research experiments (same code as notebooks/10_city_comparison.ipynb).

    .venv\\Scripts\\python.exe scripts\\city_experiments.py                  # train the 3 models, then evaluate
    .venv\\Scripts\\python.exe scripts\\city_experiments.py --evaluate-only  # evaluate saved models

Needs data/sequences/ (scripts/build_sequences.py). Trains on the CUDA GPU when available.
Writes models/convlstm/experiments/<mumbai|navi_mumbai|both>/ and
outputs/evaluation/city_experiments.csv + city_experiments_report.md.
Logs to outputs/logs/phase8_experiments_<timestamp>.log.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from urban_heat import config, experiments, logs  # noqa: E402

if __name__ == "__main__":
    log = logs.setup("phase8_experiments")
    config.ensure_dirs()
    try:
        if "--evaluate-only" not in sys.argv[1:]:
            experiments.run_train()
        experiments.run_evaluate()
    except Exception:
        log.exception("Phase 8 failed")
        raise
