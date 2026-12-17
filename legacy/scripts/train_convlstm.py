"""Phase 7, steps 2-3: train and evaluate the ConvLSTM
(same code as notebooks/08_convlstm_training.ipynb and 09_prediction_evaluation.ipynb).

    .venv\\Scripts\\python.exe scripts\\train_convlstm.py                  # train, then evaluate
    .venv\\Scripts\\python.exe scripts\\train_convlstm.py --evaluate-only  # evaluate the saved model

Needs data/sequences/ (scripts/build_sequences.py). Trains on the CUDA GPU when available.
Writes models/convlstm/ and outputs/evaluation/convlstm_*; an example predicted map goes to
outputs/predicted_maps/. Logs to outputs/logs/phase7_convlstm_<timestamp>.log.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from urban_heat import config, convlstm, logs  # noqa: E402

if __name__ == "__main__":
    log = logs.setup("phase7_convlstm")
    config.ensure_dirs()
    try:
        if "--evaluate-only" not in sys.argv[1:]:
            convlstm.run_train()
        convlstm.run_evaluate()
    except Exception:
        log.exception("Phase 7 failed")
        raise
