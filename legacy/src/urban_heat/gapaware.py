"""N1 quality channels and gap handling (New SRS, Phase 3 step 3-4 and Phase 9 variants).

Arrays are (time, y, x). Missing LST stays NaN in the main cube; the interpolated copy exists
only for gap-handling variant A.
"""

from __future__ import annotations

import numpy as np

DAYS_CAP = 120
STEP_DAYS = 8


def obs_mask(lst: np.ndarray) -> np.ndarray:
    return np.isfinite(lst).astype(np.float32)


def days_since_valid(lst: np.ndarray, step_days: int = STEP_DAYS, cap: int = DAYS_CAP) -> np.ndarray:
    """Days since the last valid observation at or before each time step (0 if valid now, capped)."""
    valid = np.isfinite(lst)
    out = np.empty(lst.shape, np.float32)
    since = np.full(lst.shape[1:], cap, np.float32)
    for t in range(lst.shape[0]):
        since = np.where(valid[t], 0.0, np.minimum(since + step_days, cap))
        out[t] = since
    return out


def qc_weight(err_class: np.ndarray, lst: np.ndarray) -> np.ndarray:
    """1.0 for error <=1 K, 0.6 for <=2 K, 0 where LST is missing."""
    w = np.where(err_class == 0, 1.0, np.where(err_class == 1, 0.6, 0.0))
    return np.where(np.isfinite(lst), w, 0.0).astype(np.float32)


def quality_channels(lst: np.ndarray, err_class: np.ndarray) -> dict[str, np.ndarray]:
    return {"obs_mask": obs_mask(lst), "days_since_valid": days_since_valid(lst),
            "qc_weight": qc_weight(err_class, lst)}


def carry_forward(values: np.ndarray, value_days: np.ndarray, target_days: np.ndarray,
                  max_age: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Most recent valid value at or before each target day, plus its age in days.

    values: (n_scenes, y, x) with NaN where not clear; value_days / target_days: day numbers.
    """
    order = np.argsort(value_days)
    values, value_days = values[order], np.asarray(value_days)[order]
    out = np.full((len(target_days), *values.shape[1:]), np.nan, np.float32)
    age = np.full(out.shape, np.nan, np.float32)
    last = np.full(values.shape[1:], np.nan, np.float32)
    last_day = np.full(values.shape[1:], np.nan)
    i = 0
    for k, td in enumerate(target_days):
        while i < len(value_days) and value_days[i] <= td:
            ok = np.isfinite(values[i])
            last = np.where(ok, values[i], last)
            last_day = np.where(ok, value_days[i], last_day)
            i += 1
        a = td - last_day
        keep = np.isfinite(a) if max_age is None else np.isfinite(a) & (a <= max_age)
        out[k] = np.where(keep, last, np.nan)
        age[k] = np.where(keep, a, np.nan)
    return out, age


def forward_fill(lst: np.ndarray) -> np.ndarray:
    """Causal gap filling: last valid value at or before each step (NaN before the first one).
    Use this, not interpolate_time, for model INPUTS: interpolation would leak future values."""
    out = lst.copy()
    for t in range(1, out.shape[0]):
        out[t] = np.where(np.isfinite(out[t]), out[t], out[t - 1])
    return out


def interpolate_time(lst: np.ndarray) -> np.ndarray:
    """Variant A only: linear interpolation along time per pixel, edges held constant."""
    t = np.arange(lst.shape[0])
    flat = lst.reshape(lst.shape[0], -1).copy()
    for j in range(flat.shape[1]):
        v = flat[:, j]
        ok = np.isfinite(v)
        if ok.sum() >= 2:
            flat[:, j] = np.interp(t, t[ok], v[ok])
        elif ok.sum() == 1:
            flat[:, j] = v[ok][0]
    return flat.reshape(lst.shape)


def hide_inputs(lst: np.ndarray, fraction: float, rng: np.random.Generator) -> np.ndarray:
    """Phase 14 robustness: hide an extra fraction of the valid inputs at random."""
    out = lst.copy()
    valid = np.isfinite(out)
    drop = valid & (rng.random(out.shape) < fraction)
    out[drop] = np.nan
    return out


def monthly_valid_fraction(lst: np.ndarray, months: np.ndarray, land: np.ndarray) -> dict[int, float]:
    """Share of valid land observations per calendar month (the N1 motivation chart)."""
    ok = np.isfinite(lst) & land[None]
    res = {}
    for m in range(1, 13):
        sel = months == m
        if sel.any():
            res[m] = float(ok[sel].sum() / max(land.sum() * sel.sum(), 1))
    return res
