"""Phase 6: machine-learning baseline (SRS FR-6.1 to FR-6.3).

Plan requirement                                   Where
FR-6.1 Random Forest regression; inputs NDVI,      build_table(), make_model(); model in models/random_forest/
       NDBI, NDWI, land-cover proportions, weather,
       previous temperature observations; target
       observed MODIS daytime LST
FR-6.2 MAE, RMSE and R2                            metrics(); outputs/evaluation/rf_metrics.csv
FR-6.3 split by time; pixels of one observation    split_of(): whole years (so whole composites) per set
       never divided between sets
Output: baseline + evaluation report               outputs/evaluation/random_forest_report.md

One sample = one 1 km city cell in one MODIS 8-day composite whose LST is valid
(cloudy cells are not targets; nothing is gap-filled). Inputs (SRS assumption A14):
- NDVI, NDBI, NDWI: 1 km Landsat March-May features of the latest selected Landsat
  year at or before the composite's year. The first selected year is 2014, so the
  baseline covers 2014-2025.
- Land-cover proportions: share of built-up, vegetation, water and other (WorldCover 2021).
- Weather: ERA5-Land air temperature, dewpoint, skin temperature and wind speed averaged
  over the same 8-day period (Phase 4, A10).
- Previous temperature observations: the cell's LST in each of the 3 preceding
  composites (missing when cloudy), plus its most recent valid LST within the
  preceding 12 composites and how many composites ago that was.
Split: train 2014-2019, validation 2020-2022 (hyper-parameter choice only), test
2023-2025, the same years as the plan's ConvLSTM example (FR-7.5) so the two models
can be compared in Phase 7. The final model is refitted on train + validation and
scored once on the test years.

The forest is XGBoost's random-forest mode (one boosting round of N_TREES parallel
trees, learning rate 1, rows and columns sampled per tree, so the prediction is the
average of independent trees) so that it trains on the CUDA GPU and the same code
runs unchanged on a larger GPU server. scikit-learn computes the permutation importance.
Device: CUDA when available (override with URBAN_HEAT_DEVICE=cpu), see device.py.
"""

from __future__ import annotations

import csv
import json
import logging
import time
from datetime import date
from pathlib import Path

import numpy as np

from urban_heat import acquisition as acq, config, preprocessing as pp
from urban_heat.logs import progress

log = logging.getLogger("phase6")
MODEL_DIR = config.MODELS / "random_forest"
EVAL = config.OUTPUTS / "evaluation"

INDICES = ("ndvi", "ndbi", "ndwi")
SHARES = ("share_built_up", "share_vegetation", "share_water", "share_other")
WEATHER = ("air_temp_2m_c", "dewpoint_2m_c", "skin_temp_c", "wind_speed_10m_ms")
N_LAGS, LOOKBACK = 3, 12
LAGS = tuple(f"lst_prev_{k}" for k in range(1, N_LAGS + 1)) + ("lst_last_valid", "composites_since_last_valid")
FEATURES = INDICES + SHARES + WEATHER + LAGS
TARGET = "lst_c"

SPLITS = {"train": (2014, 2019), "validation": (2020, 2022), "test": (2023, 2025)}
FIRST_YEAR, LAST_YEAR = SPLITS["train"][0], SPLITS["test"][1]
SEASONS = {"March-May": (3, 4, 5), "June-September": (6, 7, 8, 9), "October-February": (10, 11, 12, 1, 2)}

N_TREES = 200
ROW_SAMPLE = 0.632              # share of samples per tree, the expected unique share of a bootstrap
MIN_LEAF = 5                    # minimum samples per leaf (min_child_weight; hessian = 1 for squared error)
PARAM_GRID = [{"max_depth": d, "colsample_bynode": c} for d in (10, 14, 18) for c in (0.33, 0.66, 1.0)]
SEED = 42


# --- inputs ---------------------------------------------------------------------------------

def index_year(year: int, landsat_years=config.LANDSAT_YEARS) -> int | None:
    """Latest selected Landsat year at or before `year` (None before the first)."""
    earlier = [y for y in landsat_years if y <= year]
    return max(earlier) if earlier else None


def split_of(year: int) -> str | None:
    for name, (a, b) in SPLITS.items():
        if a <= year <= b:
            return name
    return None


def lag_features(stack: np.ndarray, t: int, n_lags: int = N_LAGS, lookback: int = LOOKBACK) -> dict[str, np.ndarray]:
    """Previous LST observations of every cell for composite index `t` of a (T, H, W) stack.
    Only composites before `t` are used."""
    shape = stack.shape[1:]
    out = {}
    for k in range(1, n_lags + 1):
        out[f"lst_prev_{k}"] = stack[t - k].astype(np.float32) if t - k >= 0 else np.full(shape, np.nan, np.float32)
    last = np.full(shape, np.nan, np.float32)
    age = np.full(shape, np.nan, np.float32)
    for k in range(1, lookback + 1):
        if t - k < 0:
            break
        fill = np.isnan(last) & np.isfinite(stack[t - k])
        last[fill] = stack[t - k][fill]
        age[fill] = k
    out["lst_last_valid"], out["composites_since_last_valid"] = last, age
    return out


def build_table(stack: np.ndarray, dates: list[date], ids: np.ndarray, static: dict, landsat: dict, era5: dict,
                years=range(FIRST_YEAR, LAST_YEAR + 1)):
    """One row per (city cell, composite) with a valid target. `landsat` maps a selected
    year to its 1 km features; `era5` maps a composite date to its 8-day weather layers."""
    import pandas as pd
    city = ids > 0
    rows, cols = np.nonzero(city)
    parts = []
    for t, d in enumerate(dates):
        if d.year not in years:
            continue
        target = stack[t][city]
        ok = np.isfinite(target)
        if not ok.any():
            continue
        ly = index_year(d.year)
        cols_ = {"date": np.full(ok.sum(), d.isoformat()), "year": d.year, "month": d.month,
                 "city_id": ids[city][ok], "row": rows[ok], "col": cols[ok]}
        for k in INDICES:
            cols_[k] = landsat[ly][k][city][ok]
        for k in SHARES:
            cols_[k] = static[k][city][ok]
        for k in WEATHER:
            cols_[k] = era5[d][k][city][ok]
        for k, a in lag_features(stack, t).items():
            cols_[k] = a[city][ok]
        cols_[TARGET] = target[ok]
        parts.append(pd.DataFrame(cols_))
    df = pd.concat(parts, ignore_index=True)
    df["split"] = df.year.map(split_of)
    return df


def load_inputs():
    """Read every input layer for the baseline period from Phases 3-4."""
    from urban_heat.analysis import load_modis_stack
    stack, dates = load_modis_stack()
    ids = pp.read(pp.P_MASKS / "city_id_1km.tif")["city_id"]
    static = pp.read(config.FEATURES / "static_1km.tif")
    landsat = {y: pp.read(config.FEATURES / f"landsat_{y}_1km.tif") for y in config.LANDSAT_YEARS}
    era5 = {}
    for y in progress(list(range(FIRST_YEAR, LAST_YEAR + 1)), desc="Load ERA5-Land 8-day weather", unit="year"):
        bands = pp.read(config.FEATURES / f"era5_8day_{y}_1km.tif")
        for d in acq.modis_dates(y, y):
            era5[d] = {k: bands[f"{k}_{d:%Y%m%d}"] for k in WEATHER}
    return stack, dates, ids, static, landsat, era5


# --- model and metrics --------------------------------------------------------------------

def resolve_device(device=None) -> str:
    """'cuda' or 'cpu' for XGBoost, from device.get_device() unless given."""
    if device is None:
        from urban_heat.device import get_device
        device = get_device()
    return getattr(device, "type", str(device))


def make_model(max_depth: int = 14, colsample_bynode: float = 0.33, n_trees: int = N_TREES, device=None):
    """Random Forest regression in XGBoost: n_trees independent trees in one round, averaged."""
    from xgboost import XGBRegressor
    return XGBRegressor(n_estimators=1, num_parallel_tree=n_trees, learning_rate=1.0, max_depth=max_depth,
                        subsample=ROW_SAMPLE, colsample_bynode=colsample_bynode, min_child_weight=MIN_LEAF,
                        reg_lambda=0.0, tree_method="hist", device=resolve_device(device), random_state=SEED,
                        objective="reg:squarederror")


def metrics(y, yhat) -> dict:
    """MAE = mean|y - yhat|, RMSE = sqrt(mean (y - yhat)^2), R2 = 1 - SS_res / SS_tot (FR-6.2).
    mean_error_c = mean(yhat - y) is added to show systematic bias."""
    y, yhat = np.asarray(y, np.float64), np.asarray(yhat, np.float64)
    err = yhat - y
    ss_tot = ((y - y.mean()) ** 2).sum()
    return {"n": int(y.size), "mae_c": float(np.abs(err).mean()), "rmse_c": float(np.sqrt((err ** 2).mean())),
            "r2": float(1 - (err ** 2).sum() / ss_tot) if ss_tot > 0 else float("nan"),
            "mean_error_c": float(err.mean())}


def season_of(month: int) -> str:
    return next(name for name, months in SEASONS.items() if month in months)


def grouped_metrics(df, pred, split: str) -> list[dict]:
    """Metrics for one split: overall, per city, per year and per season."""
    df = df.assign(pred=pred, season=df.month.map(season_of))
    city_name = {i: config.CITIES[k] for k, i in pp.CITY_IDS.items()}
    groups = [("all", "both cities", df)]
    groups += [("city", city_name[i], g) for i, g in df.groupby("city_id")]
    groups += [("year", str(y), g) for y, g in df.groupby("year")]
    groups += [("season", s, df[df.season == s]) for s in SEASONS if (df.season == s).any()]
    groups += [("city_season", f"{city_name[i]}, {s}", g) for (i, s), g in df.groupby(["city_id", "season"])]
    return [{"split": split, "group": kind, "value": name, **metrics(g[TARGET], g.pred)} for kind, name, g in groups]


def tune(train, val, grid=PARAM_GRID, device=None) -> tuple[dict, list[dict]]:
    """Fit each setting on the training years and score it on the validation years."""
    rows = []
    for p in progress(grid, desc="Random Forest: validation search", unit="setting"):
        t = time.monotonic()
        m = make_model(**p, device=device).fit(train[list(FEATURES)], train[TARGET])
        s = metrics(val[TARGET], m.predict(val[list(FEATURES)]))
        rows.append({**p, **{k: s[k] for k in ("mae_c", "rmse_c", "r2")}, "fit_seconds": round(time.monotonic() - t, 1)})
        log.info("max_depth=%s colsample_bynode=%s: validation RMSE %.3f C, MAE %.3f C, R2 %.3f (%.0f s)",
                 p["max_depth"], p["colsample_bynode"], s["rmse_c"], s["mae_c"], s["r2"], rows[-1]["fit_seconds"])
    best = min(rows, key=lambda r: r["rmse_c"])
    return {k: best[k] for k in grid[0]}, rows


def error_maps(test, pred, shape) -> dict[str, np.ndarray]:
    """Per cell over the test composites: MAE, mean error (bias) and number of samples."""
    flat = test.row.to_numpy() * shape[1] + test.col.to_numpy()
    err = np.asarray(pred) - test[TARGET].to_numpy()
    n = np.bincount(flat, minlength=shape[0] * shape[1])
    with np.errstate(invalid="ignore", divide="ignore"):
        mae = np.bincount(flat, np.abs(err), n.size) / n
        bias = np.bincount(flat, err, n.size) / n
    return {"mae_c": mae.reshape(shape).astype(np.float32), "mean_error_c": bias.reshape(shape).astype(np.float32),
            "test_samples": n.reshape(shape).astype(np.float32)}


# --- writing --------------------------------------------------------------------------------

def _csv(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


def _r(v, nd=3):
    return round(v, nd) if isinstance(v, float) else v


def write_report(path: Path, *, counts, params, search, metric_rows, importance, device="cuda") -> Path:
    def table(rows, cols, heads):
        out = ["| " + " | ".join(heads) + " |", "|" + "---|" * len(heads)]
        out += ["| " + " | ".join(str(_r(r[c])) for c in cols) + " |" for r in rows]
        return "\n".join(out)

    pick = lambda split, group: [r for r in metric_rows if r["split"] == split and r["group"] == group]  # noqa: E731
    mcols, mheads = ["value", "n", "mae_c", "rmse_c", "r2", "mean_error_c"], ["", "samples", "MAE (C)", "RMSE (C)", "R2", "mean error (C)"]
    test_all = pick("test", "all")[0]
    lines = [
        "# Phase 6: Random Forest baseline - evaluation report", "",
        f"Generated {date.today().isoformat()} by `scripts/train_random_forest.py` (SRS FR-6.1 to FR-6.3).", "",
        "## Set-up",
        "- **Target:** observed MODIS MOD11A2 daytime LST (C) of a 1 km city cell in one 8-day composite. "
        "Cloudy cells are not targets; nothing is gap-filled.",
        f"- **Inputs ({len(FEATURES)}):** " + ", ".join(f"`{f}`" for f in FEATURES) + ".",
        "  - NDVI/NDBI/NDWI: Landsat March-May features (1 km) of the latest selected Landsat year at or before the composite's year.",
        "  - Land-cover proportions: WorldCover 2021 shares per 1 km cell.",
        "  - Weather: ERA5-Land averaged over the same 8-day period (about 9 km, broad context only).",
        f"  - Previous temperature: the cell's LST in each of the {N_LAGS} preceding composites (empty when cloudy), and its "
        f"latest valid LST within the preceding {LOOKBACK} composites with its age. Only earlier composites are used.",
        "- **Split by time (FR-6.3):** whole years, so all pixels of one composite are in the same set.",
        "", table([{"split": s, "years": f"{a}-{b}", "samples": counts[s]} for s, (a, b) in SPLITS.items()],
                  ["split", "years", "samples"], ["set", "years", "samples"]), "",
        f"- **Model:** Random Forest regression in XGBoost's random-forest mode on the {'CUDA GPU' if device == 'cuda' else 'CPU'}: {N_TREES} independent "
        f"trees averaged (one round, learning rate 1), {ROW_SAMPLE} of the samples per tree, at least {MIN_LEAF} samples "
        f"per leaf, random_state={SEED}. Hyper-parameters chosen by validation RMSE: max_depth={params['max_depth']}, "
        f"colsample_bynode={params['colsample_bynode']} (share of inputs tried at each split); the final model was "
        "refitted on train + validation and scored once on the test years.", "",
        "## Test result (2023-2025)",
        f"**MAE {test_all['mae_c']:.2f} C, RMSE {test_all['rmse_c']:.2f} C, R2 {test_all['r2']:.3f}** over "
        f"{test_all['n']} cell-composites.", "",
        "MAE = (1/n) sum |y - y_hat|; RMSE = sqrt((1/n) sum (y - y_hat)^2); R2 = 1 - SS_res/SS_tot; "
        "mean error = mean(y_hat - y) (positive = model too warm).", "",
        "### By city", table(pick("test", "city"), mcols, mheads), "",
        "### By year", table(pick("test", "year"), mcols, mheads), "",
        "### By season", table(pick("test", "season"), mcols, mheads), "",
        "### Fit on the training years (train + validation, in-sample)", table(pick("train+validation", "all"), mcols, mheads), "",
        "## Validation search (trained 2014-2019, scored 2020-2022)",
        table(search, ["max_depth", "colsample_bynode", "mae_c", "rmse_c", "r2", "fit_seconds"],
              ["max_depth", "colsample_bynode", "MAE (C)", "RMSE (C)", "R2", "fit (s)"]), "",
        "## Feature importance (permutation on the test years)",
        "Rise in test RMSE when one input is shuffled; larger = the model relies on it more.", "",
        table(importance, ["feature", "rmse_increase_c", "rmse_increase_std_c", "gain_share"],
              ["input", "RMSE increase (C)", "std (C)", "share of split gain"]), "",
        "## Notes",
        "- **MODIS Terra orbit drift (SRS section 6):** the test years 2023-2025 fall in the period when Terra passed over "
        "earlier (10:19 in 2023 to 9:40 in 2025 against about 10:40 before 2022), so observed LST there is biased low by the "
        "satellite. The per-year rows above show its effect on this baseline; how to handle it is a Phase 7 decision.",
        "- LST is satellite land-surface (skin) temperature, not air temperature or personal heat exposure.",
        "- Files: model `models/random_forest/random_forest.ubj` (XGBoost format, + `model_config.json`); tables `outputs/evaluation/rf_*.csv`; "
        "per-cell test error `outputs/evaluation/rf_test_error_by_cell.tif`.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# --- pipeline -------------------------------------------------------------------------------

def run_all() -> dict:
    import warnings
    import xgboost
    from sklearn.inspection import permutation_importance
    from urban_heat.grid import load_grids

    t0 = time.monotonic()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    EVAL.mkdir(parents=True, exist_ok=True)
    g1 = load_grids(config.DATA / "grids.json")["modis_1km"]
    device = resolve_device()
    log.info("Random Forest (XGBoost %s) trains on: %s", xgboost.__version__, device.upper())
    # predicting from a pandas frame with a GPU model copies the inputs to the GPU; harmless
    warnings.filterwarnings("ignore", message=".*mismatched devices.*")
    stack, dates, ids, static, landsat, era5 = load_inputs()
    df = build_table(stack, dates, ids, static, landsat, era5)
    counts = df.split.value_counts().to_dict()
    log.info("samples: %s (inputs: %s)", counts, ", ".join(FEATURES))
    train, val, test = (df[df.split == s] for s in SPLITS)
    for name, part in (("train", train), ("validation", val), ("test", test)):
        log.info("%s %d-%d: %d samples from %d composites", name, *SPLITS[name], len(part), part.date.nunique())

    params, search = tune(train, val, device=device)
    log.info("chosen by validation RMSE: %s", params)
    _csv(EVAL / "rf_validation_search.csv", search)

    trval = df[df.split.isin(["train", "validation"])]
    t = time.monotonic()
    model = make_model(**params, device=device).fit(trval[list(FEATURES)], trval[TARGET])
    log.info("final model fitted on %d samples in %.0f s", len(trval), time.monotonic() - t)
    pred_test = model.predict(test[list(FEATURES)])
    metric_rows = grouped_metrics(test, pred_test, "test")
    metric_rows += grouped_metrics(trval, model.predict(trval[list(FEATURES)]), "train+validation")
    _csv(EVAL / "rf_metrics.csv", [{k: _r(v, 4) for k, v in r.items()} for r in metric_rows])
    overall = next(r for r in metric_rows if r["split"] == "test" and r["group"] == "all")
    log.info("TEST 2023-2025: MAE %.3f C, RMSE %.3f C, R2 %.3f (n=%d)", overall["mae_c"], overall["rmse_c"],
             overall["r2"], overall["n"])

    pi = permutation_importance(model, test[list(FEATURES)], test[TARGET], scoring="neg_root_mean_squared_error",
                                n_repeats=5, random_state=SEED, n_jobs=1)       # one process: the model is on the GPU
    importance = sorted(({"feature": f, "rmse_increase_c": round(float(m), 4), "rmse_increase_std_c": round(float(s), 4),
                          "gain_share": round(float(ii), 4)}
                         for f, m, s, ii in zip(FEATURES, pi.importances_mean, pi.importances_std,
                                                model.feature_importances_)),
                        key=lambda r: -r["rmse_increase_c"])
    _csv(EVAL / "rf_feature_importance.csv", importance)

    test.assign(predicted_c=pred_test.astype(np.float32))[
        ["date", "city_id", "row", "col", TARGET, "predicted_c"]].rename(columns={TARGET: "observed_c"}).to_csv(
        EVAL / "rf_test_predictions.csv", index=False, float_format="%.3f")
    acq.write_tif(EVAL / "rf_test_error_by_cell.tif", error_maps(test, pred_test, ids.shape), g1, "float32",
                  {"period": f"test {SPLITS['test'][0]}-{SPLITS['test'][1]}", "mean_error": "predicted minus observed"})

    model.save_model(MODEL_DIR / "random_forest.ubj")
    (MODEL_DIR / "model_config.json").write_text(json.dumps({
        "model": "Random Forest regression, xgboost.XGBRegressor in random-forest mode", "xgboost_version": xgboost.__version__,
        "trained_on": device, "n_trees": N_TREES, "row_sample": ROW_SAMPLE, "min_samples_per_leaf": MIN_LEAF,
        "learning_rate": 1.0, "boosting_rounds": 1, "random_state": SEED, **params, "features": list(FEATURES), "target": TARGET,
        "target_definition": "MODIS MOD11A2 daytime LST (C), 1 km city cell, one 8-day composite",
        "splits": {k: list(v) for k, v in SPLITS.items()}, "fitted_on": "train + validation",
        "previous_lst": {"n_lags": N_LAGS, "lookback_composites": LOOKBACK},
        "landsat_index_year": "latest selected Landsat year at or before the composite's year",
        "samples": counts}, indent=2), encoding="utf-8")
    size_mb = (MODEL_DIR / "random_forest.ubj").stat().st_size / 1e6
    log.info("model saved: models/random_forest/random_forest.ubj (%.1f MB)", size_mb)

    report = write_report(EVAL / "random_forest_report.md", counts=counts, params=params, search=search,
                          metric_rows=metric_rows, importance=importance, device=device)
    log.info("report: %s; Phase 6 finished in %.0f s", report.relative_to(config.ROOT), time.monotonic() - t0)
    return {"params": params, "test": overall, "counts": counts, "device": device}
