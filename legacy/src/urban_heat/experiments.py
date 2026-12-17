"""Phase 8: two-city research experiments (SRS FR-8.1 to FR-8.4, assumption A16).

Three ConvLSTMs are trained with the Phase 7 set-up (same channels, windows, split,
hyper-parameters, early stopping), differing only in which city they learn from:
    mumbai        Mumbai cells only
    navi_mumbai   Navi Mumbai cells only
    both          both cities
Each is then scored on each city's test windows (2023-2025):
    Experiment A (FR-8.1)  trained and tested on the same city
    Experiment B (FR-8.2)  one model trained on both cities, tested on each
    Experiment C (FR-8.3)  trained on one city, tested on the other (both directions)

"Learns from a city" means the other city is invisible to the model: every input channel
is set to 0 outside the chosen cities and only their cells count in the loss. Without this
the transfer test would leak, because the two cities face each other across the harbour,
well within the ConvLSTM's view. Testing on a city uses the same restriction, so all three
models of a test city are scored on identical cell-composites. Standardisation constants
come from Phase 7 (training years, both cities); they are fixed scale factors, not data the
models learn from. Persistence on the same samples is reported as a reference.
All results, positive or negative, are reported (FR-8.4).
"""

from __future__ import annotations

import logging
import time
from datetime import date
from pathlib import Path

import numpy as np

from urban_heat import baseline as bl, config, convlstm as cl, preprocessing as pp, sequences as sq

log = logging.getLogger("phase8")
EXP_DIR = cl.MODEL_DIR / "experiments"
RESULTS = cl.EVAL / "city_experiments.csv"
REPORT = cl.EVAL / "city_experiments_report.md"
TRAIN_SETS = {"mumbai": ("mumbai",), "navi_mumbai": ("navi_mumbai",), "both": ("mumbai", "navi_mumbai")}


def restrict(data: dict, cities) -> dict:
    """Copy of the Phase 7 data in which only `cities` exist: inputs 0 elsewhere, targets and
    windows from those cities only."""
    keep = np.isin(data["ids"], [pp.CITY_IDS[c] for c in cities])
    target_valid = data["target_valid"] & keep[None]
    has_target = target_valid.any(axis=(1, 2))
    return {**data, "x": data["x"] * keep[None, None].astype(data["x"].dtype), "target_valid": target_valid,
            "windows": {s: sq.windows(data["dates"], has_target, s) for s in sq.SPLITS}}


def experiment_of(train_set: str, test_city: str) -> str:
    if train_set == "both":
        return "B"
    return "A" if train_set == test_city else "C"


def model_path(train_set: str) -> Path:
    return EXP_DIR / train_set / cl.MODEL_FILE.name


def score(table, train_set: str, test_city: str) -> list[dict]:
    """Per horizon: the model's metrics and, on the same samples, persistence's."""
    rows = []
    for h, g in table.groupby("horizon"):
        g = g[np.isfinite(g.persistence_c)]
        base = {"experiment": experiment_of(train_set, test_city), "trained_on": train_set, "tested_on": test_city,
                "horizon": int(h)}
        rows.append({**base, "model": "ConvLSTM", **bl.metrics(g[bl.TARGET], g.convlstm_c)})
        rows.append({**base, "model": "persistence", **bl.metrics(g[bl.TARGET], g.persistence_c)})
    return rows


def transfer_gaps(rows: list[dict]) -> list[dict]:
    """For each test city and horizon: RMSE of the other-city (C) and both-city (B) models minus
    the same-city model (A). Positive = worse than training on the city itself."""
    conv = {(r["trained_on"], r["tested_on"], r["horizon"]): r["rmse_c"] for r in rows if r["model"] == "ConvLSTM"}
    out = []
    for (tr, te, h), rmse in conv.items():
        other = next(c for c in pp.CITY_IDS if c != te)
        if tr == te and (other, te, h) in conv:
            out.append({"tested_on": te, "horizon": h, "rmse_same_city_c": rmse,
                        "rmse_other_city_c": conv[(other, te, h)], "gap_other_city_c": conv[(other, te, h)] - rmse,
                        "rmse_both_cities_c": conv.get(("both", te, h), float("nan")),
                        "gap_both_cities_c": conv.get(("both", te, h), float("nan")) - rmse})
    return out


# --- pipelines ------------------------------------------------------------------------------------

def run_train() -> None:
    data = sq.load()
    for name, cities in TRAIN_SETS.items():
        t0 = time.monotonic()
        part = restrict(data, cities)
        log.info("training on %s: %s windows", name, {s: len(w) for s, w in part["windows"].items()})
        model, history = cl.train(part)
        path = cl.save(model, part, history, directory=model_path(name).parent)
        log.info("%s model saved: %s (%.0f s)", name, path.relative_to(config.ROOT), time.monotonic() - t0)


def run_evaluate() -> list[dict]:
    data = sq.load()
    rows = []
    for name in TRAIN_SETS:
        model, _ = cl.load_model(path=model_path(name))
        for city in pp.CITY_IDS:
            part = restrict(data, (city,))
            ts = part["windows"]["test"]
            table = cl.prediction_table(part, ts, cl.predict(model, part, ts))
            rows += score(table, name, city)
            for r in rows[-2 * sq.HORIZONS::2]:
                log.info("%s: trained on %s, tested on %s, horizon %d: RMSE %.3f C, MAE %.3f C, R2 %.3f",
                         r["experiment"], name, city, r["horizon"], r["rmse_c"], r["mae_c"], r["r2"])
    bl._csv(RESULTS, [{k: bl._r(v, 4) for k, v in r.items()} for r in rows])
    write_report(rows)
    log.info("results: %s; report: %s", RESULTS.relative_to(config.ROOT), REPORT.relative_to(config.ROOT))
    return rows


def write_report(rows: list[dict]) -> Path:
    def table(rs, cols, heads):
        out = ["| " + " | ".join(heads) + " |", "|" + "---|" * len(heads)]
        return "\n".join(out + ["| " + " | ".join(str(bl._r(r[c])) for c in cols) + " |" for r in rs])

    name = {**config.CITIES, "both": "both cities"}
    gaps = [{**g, "tested": config.CITIES[g["tested_on"]]} for g in transfer_gaps(rows)]
    rows = [{**r, "trained": name[r["trained_on"]]} for r in rows]       # copies: the caller's rows stay as written
    cols = ["experiment", "trained", "model", "n", "mae_c", "rmse_c", "r2", "mean_error_c"]
    heads = ["experiment", "trained on", "model", "samples", "MAE (C)", "RMSE (C)", "R2", "mean error (C)"]
    lines = ["# Phase 8: Two-city research experiments", "",
             f"Generated {date.today().isoformat()} by `scripts/city_experiments.py` (SRS FR-8.1 to FR-8.4).", "",
             "Three ConvLSTMs with the Phase 7 set-up, trained on Mumbai only, Navi Mumbai only, or both cities "
             "(the other city invisible: inputs 0 and no loss there), each scored on each city's test windows "
             "2023-2025. A = same city, B = one model for both cities, C = trained on the other city. Persistence "
             "on the same samples is the reference. Results are reported as found, positive or negative (FR-8.4).", ""]
    for city in pp.CITY_IDS:
        for h in range(1, sq.HORIZONS + 1):
            sel = [r for r in rows if r["tested_on"] == city and r["horizon"] == h
                   and (r["model"] == "ConvLSTM" or r["trained_on"] == city)]
            sel.sort(key=lambda r: (r["model"] != "ConvLSTM", r["experiment"]))
            for r in sel:
                if r["model"] == "persistence":
                    r["experiment"], r["trained"] = "reference", "-"
            lines += [f"## Tested on {config.CITIES[city]}, {8 * h} days ahead", table(sel, cols, heads), ""]
    lines += ["## Transfer gap (RMSE minus the same-city model; positive = worse)",
              table(gaps, ["tested", "horizon", "rmse_same_city_c", "rmse_other_city_c", "gap_other_city_c",
                           "rmse_both_cities_c", "gap_both_cities_c"],
                    ["tested on", "horizon", "same city (C)", "other city (C)", "gap C (C)", "both cities (C)",
                     "gap B (C)"]), "",
              "## Notes",
              "- Navi Mumbai has far fewer cells than Mumbai (about 100 against 470 km2), so its models learn from "
              "less data and its scores are less certain.",
              "- The test years fall in the MODIS Terra drift period (SRS section 6); it affects every model and "
              "persistence alike, so it does not favour one experiment.",
              "- LST is satellite land-surface temperature, not air temperature or personal heat exposure."]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return REPORT
