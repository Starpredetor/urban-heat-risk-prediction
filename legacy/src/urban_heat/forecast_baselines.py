"""Anomaly-forecast baselines and the skill score (New SRS, Phase 7).

All models predict LST anomalies, so the climatology forecast is 0 and persistence is the last
valid anomaly. Damped persistence: alpha^h * last anomaly, alpha fitted on training data.
"""

from __future__ import annotations

import numpy as np


def last_valid(anom: np.ndarray, t: int, lookback: int = 8) -> np.ndarray:
    """Latest valid anomaly at or before t (within lookback steps), NaN if none."""
    out = np.full(anom.shape[1:], np.nan, np.float32)
    for k in range(t, max(t - lookback, -1), -1):
        out = np.where(np.isnan(out), anom[k], out)
    return out


def persistence(anom, t, horizon):
    return last_valid(anom, t)


def climatology(anom, t, horizon):
    return np.zeros(anom.shape[1:], np.float32)


def fit_damping(anom: np.ndarray, train_ts, horizon: int) -> float:
    """Least-squares alpha^h through the origin: target ~ a * last; alpha = a^(1/h), clipped to [0, 1]."""
    xs, ys = [], []
    for t in train_ts:
        x, y = last_valid(anom, t), anom[t + horizon]
        ok = np.isfinite(x) & np.isfinite(y)
        xs.append(x[ok]); ys.append(y[ok])
    x, y = np.concatenate(xs), np.concatenate(ys)
    a = float((x * y).sum() / max((x * x).sum(), 1e-9))
    return float(np.clip(a, 0, 1) ** (1 / horizon))


def damped_persistence(anom, t, horizon, alpha: float):
    return (alpha ** horizon) * last_valid(anom, t)


def metrics(y, yhat) -> dict:
    y, yhat = np.asarray(y, float).ravel(), np.asarray(yhat, float).ravel()
    ok = np.isfinite(y) & np.isfinite(yhat)
    y, yhat = y[ok], yhat[ok]
    if len(y) == 0:
        return {"n": 0, "mae": np.nan, "rmse": np.nan, "r2": np.nan, "bias": np.nan}
    e = yhat - y
    ss = ((y - y.mean()) ** 2).sum()
    return {"n": int(len(y)), "mae": float(np.abs(e).mean()), "rmse": float(np.sqrt((e ** 2).mean())),
            "r2": float(1 - (e ** 2).sum() / ss) if ss > 0 else np.nan, "bias": float(e.mean())}


def skill(rmse_model: float, rmse_clim: float) -> float:
    """Headline metric: 1 - RMSE_model / RMSE_climatology."""
    return float(1 - rmse_model / rmse_clim) if rmse_clim else np.nan


def make_lightgbm(**kw):
    """LightGBM regressor (optional dependency)."""
    try:
        import lightgbm as lgb
    except ImportError as e:  # pragma: no cover
        raise ImportError("pip install lightgbm to use the LightGBM baseline") from e
    params = dict(n_estimators=600, learning_rate=0.05, num_leaves=63, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.8, verbose=-1)
    params.update(kw)
    return lgb.LGBMRegressor(**params)
