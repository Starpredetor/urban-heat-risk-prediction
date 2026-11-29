"""Phase 7: ConvLSTM prediction model (SRS FR-7.1 to FR-7.7).

Plan requirement                                   Where
FR-7.1 previous 12 composites at 1 km; channels    sequences.py (CHANNELS); ConvLSTMForecaster (PyTorch)
FR-7.2 outputs: the next 1-3 observations          ConvLSTMForecaster head: one map per horizon
FR-7.3 / 7.4 aggregation, sliding windows          sequences.py
FR-7.5 chronological split                         sequences.SPLITS
FR-7.6 MAE, RMSE, R2, error maps, city, season     evaluate(): outputs/evaluation/convlstm_*.csv / .tif
FR-7.7 compare with Random Forest and persistence  evaluate(): convlstm_vs_baselines.csv
Output: trained model producing future maps        models/convlstm/convlstm.pt; outputs/predicted_maps/

Model: stacked ConvLSTM layers read the 12 input composites in order; a 1 x 1 convolution
on the last hidden state gives the standardised LST of the next HORIZONS composites.
Loss: mean squared error over city cells whose target LST was observed (cloudy cells
carry no target, nothing is gap-filled). Training on the GPU (device.get_device), AdamW,
early stopping on validation RMSE; the best validation state is kept.

Persistence = each cell's most recent valid LST in the 12 input composites (SRS 1.5).
The Random Forest comparison uses its saved test predictions (Phase 6); it estimates a
composite from the preceding ones plus same-period weather, so it is compared at horizon 1
only, on the cell-composites both models predicted.
"""

from __future__ import annotations

import csv
import json
import logging
import time
from datetime import date
from pathlib import Path

import numpy as np

from urban_heat import acquisition as acq, baseline as bl, config, preprocessing as pp, sequences as sq
from urban_heat.logs import progress

log = logging.getLogger("phase7")
MODEL_DIR = config.MODELS / "convlstm"
MODEL_FILE = MODEL_DIR / "convlstm.pt"
EVAL = config.OUTPUTS / "evaluation"
PRED_MAPS = config.OUTPUTS / "predicted_maps"

HIDDEN = (32, 32)
KERNEL = 3
EPOCHS, BATCH, LR, WEIGHT_DECAY, PATIENCE = 100, 8, 1e-3, 1e-4, 12
SEED = 42


# --- model ------------------------------------------------------------------------------------------

def _torch():
    import torch
    return torch


def build_model(in_channels: int, hidden=HIDDEN, horizons: int = sq.HORIZONS, kernel: int = KERNEL):
    import torch
    from torch import nn

    class ConvLSTMCell(nn.Module):
        def __init__(self, cin: int, ch: int):
            super().__init__()
            self.ch = ch
            self.gates = nn.Conv2d(cin + ch, 4 * ch, kernel, padding=kernel // 2)

        def forward(self, x, h, c):
            i, f, o, g = torch.split(self.gates(torch.cat([x, h], dim=1)), self.ch, dim=1)
            c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
            return torch.sigmoid(o) * torch.tanh(c), c

    class ConvLSTMForecaster(nn.Module):
        """(B, T, C, H, W) -> (B, horizons, H, W)."""

        def __init__(self):
            super().__init__()
            sizes = (in_channels, *hidden)
            self.cells = nn.ModuleList(ConvLSTMCell(a, b) for a, b in zip(sizes[:-1], sizes[1:]))
            self.head = nn.Conv2d(hidden[-1], horizons, 1)

        def forward(self, x):
            B, T, _, H, W = x.shape
            state = [(x.new_zeros(B, cell.ch, H, W), x.new_zeros(B, cell.ch, H, W)) for cell in self.cells]
            for t in range(T):
                inp = x[:, t]
                for k, cell in enumerate(self.cells):
                    h, c = cell(inp, *state[k])
                    state[k] = (h, c)
                    inp = h
            return self.head(inp)

    return ConvLSTMForecaster()


def masked_mse(pred, target, mask):
    """Mean squared error over cells where mask is true (0 if there are none)."""
    m = mask.to(pred.dtype)
    return ((pred - target) ** 2 * m).sum() / m.sum().clamp_min(1.0)


def batch_of(x, y, m, ts, n_in: int = sq.N_IN, horizons: int = sq.HORIZONS):
    """Inputs x[t-n_in .. t-1] and targets y/m[t .. t+horizons-1] for every t in `ts` (a long tensor)."""
    torch = _torch()
    inp = x[ts[:, None] + torch.arange(-n_in, 0, device=ts.device)]
    out = ts[:, None] + torch.arange(0, horizons, device=ts.device)
    return inp, y[out], m[out]


def _tensors(data: dict, device):
    """Inputs, standardised targets (0 where missing) and target mask on `device`."""
    torch = _torch()
    s = data["meta"]["stats"]["lst"]
    y = np.nan_to_num((data["lst"] - s["mean"]) / s["std"], nan=0.0).astype(np.float32)
    return (torch.from_numpy(data["x"]).to(device), torch.from_numpy(y).to(device),
            torch.from_numpy(data["target_valid"]).to(device))


# --- training -------------------------------------------------------------------------------------------

def _rmse_c(model, x, y, m, ts, std: float, batch: int = BATCH) -> float:
    """Validation RMSE in degrees C over all valid target cells of the windows `ts`."""
    torch = _torch()
    sse, n = 0.0, 0.0
    model.eval()
    with torch.no_grad():
        for i in range(0, len(ts), batch):
            inp, yb, mb = batch_of(x, y, m, ts[i:i + batch])
            sse += float((((model(inp) - yb) ** 2) * mb).sum())
            n += float(mb.sum())
    return float(np.sqrt(sse / max(n, 1.0)) * std)


def train(data: dict, *, epochs: int = EPOCHS, batch: int = BATCH, lr: float = LR, patience: int = PATIENCE,
          device=None) -> tuple[object, list[dict]]:
    """Fit on the training windows with early stopping on validation RMSE; returns (best model, history)."""
    torch = _torch()
    from urban_heat.device import get_device
    dev = device or get_device()
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    x, y, m = _tensors(data, dev)
    std = data["meta"]["stats"]["lst"]["std"]
    tr = torch.as_tensor(data["windows"]["train"], device=dev)
    va = torch.as_tensor(data["windows"]["validation"], device=dev)
    model = build_model(x.shape[1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    log.info("ConvLSTM: %d parameters, %d train / %d validation windows, device %s",
             sum(p.numel() for p in model.parameters()), len(tr), len(va), dev)
    best, best_state, wait, history = float("inf"), None, 0, []
    for epoch in progress(range(1, epochs + 1), desc="ConvLSTM training", unit="epoch"):
        t0 = time.monotonic()
        model.train()
        order = tr[torch.as_tensor(rng.permutation(len(tr)), device=dev)]
        total, nb = 0.0, 0
        for i in range(0, len(order), batch):
            inp, yb, mb = batch_of(x, y, m, order[i:i + batch])
            loss = masked_mse(model(inp), yb, mb)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total, nb = total + float(loss), nb + 1
        val = _rmse_c(model, x, y, m, va, std)
        history.append({"epoch": epoch, "train_rmse_c": round(float(np.sqrt(total / nb)) * std, 4),
                        "validation_rmse_c": round(val, 4), "seconds": round(time.monotonic() - t0, 1)})
        log.info("epoch %d: train RMSE %.3f C, validation RMSE %.3f C", epoch, history[-1]["train_rmse_c"], val)
        if val < best:
            best, wait = val, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                log.info("early stop: no validation improvement for %d epochs", patience)
                break
    model.load_state_dict(best_state)
    log.info("best validation RMSE %.3f C", best)
    return model, history


def save(model, data: dict, history: list[dict], directory: Path = MODEL_DIR) -> Path:
    """Write convlstm.pt, model_config.json and training_history.csv into `directory`."""
    torch = _torch()
    directory.mkdir(parents=True, exist_ok=True)
    cfg = {"in_channels": len(data["meta"]["channels"]), "channels": data["meta"]["channels"], "hidden": list(HIDDEN),
           "kernel": KERNEL, "horizons": sq.HORIZONS, "n_in": sq.N_IN, "lst_stats": data["meta"]["stats"]["lst"],
           "splits": data["meta"]["splits"], "epochs_run": len(history), "batch": BATCH, "lr": LR,
           "weight_decay": WEIGHT_DECAY, "patience": PATIENCE, "seed": SEED,
           "best_validation_rmse_c": min(h["validation_rmse_c"] for h in history)}
    path = directory / MODEL_FILE.name
    torch.save({"state_dict": model.state_dict(), "config": cfg}, path)
    (directory / "model_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    bl._csv(directory / "training_history.csv", history)
    return path


def load_model(device=None, path: Path = MODEL_FILE):
    torch = _torch()
    from urban_heat.device import get_device
    dev = device or get_device()
    ck = torch.load(path, map_location=dev)
    cfg = ck["config"]
    model = build_model(cfg["in_channels"], tuple(cfg["hidden"]), cfg["horizons"], cfg["kernel"]).to(dev)
    model.load_state_dict(ck["state_dict"])
    return model.eval(), cfg


# --- prediction and evaluation ----------------------------------------------------------------------------

def predict(model, data: dict, ts, device=None, batch: int = BATCH) -> np.ndarray:
    """LST (degrees C) for windows `ts`: array (len(ts), horizons, H, W)."""
    torch = _torch()
    dev = device or next(model.parameters()).device
    x = torch.from_numpy(data["x"]).to(dev)
    s = data["meta"]["stats"]["lst"]
    out = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(ts), batch):
            t = torch.as_tensor(ts[i:i + batch], device=dev)
            inp = x[t[:, None] + torch.arange(-sq.N_IN, 0, device=dev)]
            out.append(model(inp).float().cpu().numpy())
    return np.concatenate(out) * s["std"] + s["mean"]


def persistence(lst: np.ndarray, t: int, n_in: int = sq.N_IN) -> np.ndarray:
    """Each cell's latest valid LST among the n_in composites before t (NaN if none)."""
    return bl.lag_features(lst, t, n_lags=0, lookback=n_in)["lst_last_valid"]


def prediction_table(data: dict, ts, pred: np.ndarray):
    """Long table: one row per (window, horizon, valid city cell) with observed, ConvLSTM and persistence LST."""
    import pandas as pd
    parts = []
    for k, t in enumerate(ts):
        pers = persistence(data["lst"], int(t))
        for h in range(pred.shape[1]):
            r, c = np.nonzero(data["target_valid"][t + h])
            d = data["dates"][t + h]
            parts.append(pd.DataFrame({"date": d.isoformat(), "year": d.year, "month": d.month, "horizon": h + 1,
                                       "row": r, "col": c, "city_id": data["ids"][r, c],
                                       bl.TARGET: data["lst"][t + h][r, c], "convlstm_c": pred[k, h][r, c],
                                       "persistence_c": pers[r, c]}))
    return pd.concat(parts, ignore_index=True)


def compare_baselines(table, rf_predictions) -> list[dict]:
    """Metrics of ConvLSTM, persistence and (horizon 1) Random Forest on the samples all compared models share."""
    rows = []
    for h, g in table.groupby("horizon"):
        g = g[np.isfinite(g.persistence_c)]
        models = {"ConvLSTM": "convlstm_c", "persistence": "persistence_c"}
        if h == 1 and rf_predictions is not None:
            g = g.merge(rf_predictions[["date", "row", "col", "predicted_c"]].rename(columns={"predicted_c": "rf_c"}),
                        on=["date", "row", "col"], how="inner")
            models["Random Forest"] = "rf_c"
        for name, col in models.items():
            rows.append({"horizon": int(h), "model": name, **bl.metrics(g[bl.TARGET], g[col])})
    return rows


def evaluate(model, data: dict, grid) -> dict:
    """FR-7.6 / FR-7.7 on the test windows. Writes tables, error maps and an example predicted map."""
    import pandas as pd
    EVAL.mkdir(parents=True, exist_ok=True)
    ts = data["windows"]["test"]
    pred = predict(model, data, ts)
    table = prediction_table(data, ts, pred)
    metric_rows = []
    for h, g in table.groupby("horizon"):
        metric_rows += bl.grouped_metrics(g, g.convlstm_c.to_numpy(), f"test horizon {h}")
        maps = bl.error_maps(g, g.convlstm_c.to_numpy(), data["ids"].shape)
        acq.write_tif(EVAL / f"convlstm_test_error_by_cell_h{h}.tif", maps, grid, "float32",
                      {"horizon": f"{h} composite(s) ahead ({8 * h} days)", "mean_error": "predicted minus observed"})
    bl._csv(EVAL / "convlstm_metrics.csv", [{k: bl._r(v, 4) for k, v in r.items()} for r in metric_rows])
    rf_path = EVAL / "rf_test_predictions.csv"
    rf = pd.read_csv(rf_path) if rf_path.exists() else None
    if rf is None:
        log.warning("Random Forest test predictions not found (%s); comparing with persistence only", rf_path.name)
    comparison = compare_baselines(table, rf)
    bl._csv(EVAL / "convlstm_vs_baselines.csv", [{k: bl._r(v, 4) for k, v in r.items()} for r in comparison])
    table.to_csv(EVAL / "convlstm_test_predictions.csv", index=False, float_format="%.3f")
    example = write_predicted_maps(pred[-1], data, int(ts[-1]), grid)
    write_report(EVAL / "convlstm_report.md", data=data, metric_rows=metric_rows, comparison=comparison, example=example)
    for r in comparison:
        log.info("horizon %d %-13s MAE %.3f C, RMSE %.3f C, R2 %.3f, mean error %+.3f C (n=%d)", r["horizon"],
                 r["model"], r["mae_c"], r["rmse_c"], r["r2"], r["mean_error_c"], r["n"])
    return {"metrics": metric_rows, "comparison": comparison}


def write_predicted_maps(pred_window: np.ndarray, data: dict, t: int, grid) -> Path:
    """GeoTIFF of one window's predicted maps (one band per horizon), city cells only."""
    city = data["ids"] > 0
    first = data["dates"][t]
    bands = {f"predicted_lst_c_{data['dates'][t + h]:%Y%m%d}": np.where(city, pred_window[h], np.nan)
             for h in range(pred_window.shape[0])}
    return acq.write_tif(PRED_MAPS / f"convlstm_test_example_{first:%Y%m%d}.tif", bands, grid, "float32",
                         {"model": "ConvLSTM (Phase 7)", "inputs_end": f"{data['dates'][t - 1]}",
                          "note": "model output for a test window, not a confirmed observation"})


def write_report(path: Path, *, data, metric_rows, comparison, example: Path) -> Path:
    def table(rows, cols, heads):
        out = ["| " + " | ".join(heads) + " |", "|" + "---|" * len(heads)]
        return "\n".join(out + ["| " + " | ".join(str(bl._r(r[c])) for c in cols) + " |" for r in rows])

    mcols, mheads = ["value", "n", "mae_c", "rmse_c", "r2", "mean_error_c"], ["", "samples", "MAE (C)", "RMSE (C)", "R2", "mean error (C)"]
    pick = lambda split, group: [r for r in metric_rows if r["split"] == split and r["group"] == group]  # noqa: E731
    cfg = json.loads((MODEL_DIR / "model_config.json").read_text(encoding="utf-8"))
    lines = ["# Phase 7: ConvLSTM - evaluation report", "",
             f"Generated {date.today().isoformat()} by `scripts/evaluate_convlstm.py` (SRS FR-7.1 to FR-7.7).", "",
             "## Set-up",
             f"- Inputs: the previous {sq.N_IN} MODIS 8-day composites of the whole 1 km grid; channels "
             + ", ".join(f"`{c}`" for c in data["meta"]["channels"]) + ".",
             f"- Outputs: LST of the next {sq.HORIZONS} composites (8, 16, 24 days).",
             f"- Windows per split: {data['meta']['windows']} (train/validation/test years {data['meta']['splits']}).",
             f"- Model: ConvLSTM, hidden {cfg['hidden']}, kernel {cfg['kernel']}; {cfg['epochs_run']} epochs, best "
             f"validation RMSE {cfg['best_validation_rmse_c']:.3f} C.", "",
             "## Comparison with the baselines (FR-7.7)",
             "Same samples for every model in a row group. Random Forest only at horizon 1 (it estimates a composite "
             "from the preceding ones plus same-period weather).", "",
             table(comparison, ["horizon", "model", "n", "mae_c", "rmse_c", "r2", "mean_error_c"],
                   ["horizon", "model", "samples", "MAE (C)", "RMSE (C)", "R2", "mean error (C)"]), ""]
    for h in range(1, sq.HORIZONS + 1):
        split = f"test horizon {h}"
        lines += [f"## Horizon {h} ({8 * h} days)", table(pick(split, "all") + pick(split, "city"), mcols, mheads), "",
                  "By year:", table(pick(split, "year"), mcols, mheads), "",
                  "By season:", table(pick(split, "season"), mcols, mheads), ""]
    lines += ["## Notes",
              "- **MODIS Terra orbit drift (SRS section 6, A15):** the test years 2023-2025 are in the drift period, so the "
              "observed LST is biased low by the satellite. The model is trained on observed LST unchanged; the per-year "
              "mean error above shows the effect, and persistence is affected in the same way.",
              f"- Error maps: `outputs/evaluation/convlstm_test_error_by_cell_h<1-3>.tif`. Example predicted maps: "
              f"`{example.relative_to(config.ROOT).as_posix()}` (model output, not a confirmed observation).",
              "- LST is satellite land-surface (skin) temperature, not air temperature or personal heat exposure."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# --- pipelines ------------------------------------------------------------------------------------------

def run_train() -> Path:
    data = sq.load()
    model, history = train(data)
    path = save(model, data, history)
    log.info("model saved: %s", path.relative_to(config.ROOT))
    return path


def run_evaluate() -> dict:
    from urban_heat.grid import load_grids
    model, _ = load_model()
    grid = load_grids(config.DATA / "grids.json")["modis_1km"]
    return evaluate(model, sq.load(), grid)
