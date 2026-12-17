"""Per-pixel harmonic climatology, anomalies, pooled scalers and weather derivations (Phase 3)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

N_HARMONICS = 3


def design(doy: np.ndarray, n: int = N_HARMONICS) -> np.ndarray:
    w = 2 * np.pi * np.asarray(doy, float) / 365.25
    cols = [np.ones_like(w)]
    for k in range(1, n + 1):
        cols += [np.cos(k * w), np.sin(k * w)]
    return np.stack(cols, 1)


def fit(lst: np.ndarray, doy: np.ndarray, train: np.ndarray, n: int = N_HARMONICS,
        min_obs: int | None = None) -> np.ndarray:
    """Least-squares harmonic coefficients per pixel from TRAINING time steps only.

    lst: (time, y, x); train: boolean (time,). Returns (2n+1, y, x), NaN where too few observations.
    """
    X = design(doy[train], n)
    Y = lst[train].reshape(X.shape[0], -1)
    p = X.shape[1]
    min_obs = min_obs or 3 * p
    coef = np.full((p, Y.shape[1]), np.nan, np.float32)
    ok = np.isfinite(Y)
    counts = ok.sum(0)
    # Group pixels by identical valid-pattern would be faster; per-pixel lstsq is fine at city scale.
    for j in np.flatnonzero(counts >= min_obs):
        m = ok[:, j]
        coef[:, j] = np.linalg.lstsq(X[m], Y[m, j], rcond=None)[0]
    return coef.reshape(p, *lst.shape[1:])


def evaluate(coef: np.ndarray, doy: np.ndarray) -> np.ndarray:
    X = design(doy, (coef.shape[0] - 1) // 2)
    return np.einsum("tp,pyx->tyx", X, coef).astype(np.float32)


def anomaly(lst: np.ndarray, coef: np.ndarray, doy: np.ndarray) -> np.ndarray:
    return lst - evaluate(coef, doy)


# --- weather -------------------------------------------------------------------------------
def relative_humidity(t_c, td_c):
    """Magnus formula, percent."""
    a, b = 17.625, 243.04
    return 100 * np.exp(a * td_c / (b + td_c) - a * t_c / (b + t_c))


def wind_speed(u, v):
    return np.hypot(u, v)


# --- pooled scalers -----------------------------------------------------------------------
def pooled_scalers(per_city: dict[str, dict[str, np.ndarray]]) -> dict[str, dict[str, float]]:
    """Mean/std per variable over all cities' TRAINING values (pass training slices only)."""
    out = {}
    names = set().union(*[set(d) for d in per_city.values()])
    for name in sorted(names):
        vals = np.concatenate([np.ravel(d[name]) for d in per_city.values() if name in d])
        vals = vals[np.isfinite(vals)]
        out[name] = {"mean": float(vals.mean()), "std": float(vals.std() or 1.0)}
    return out


def save_scalers(s: dict, path: Path) -> Path:
    Path(path).write_text(json.dumps(s, indent=2))
    return Path(path)


def standardize(x, name: str, scalers: dict):
    s = scalers[name]
    return (x - s["mean"]) / s["std"]
