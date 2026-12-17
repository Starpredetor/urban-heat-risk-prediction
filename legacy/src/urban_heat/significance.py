"""Final-evaluation statistics (New SRS, Phase 14): month-block bootstrap and Diebold-Mariano."""

from __future__ import annotations

import numpy as np
from scipy import stats


def block_bootstrap_rmse_diff(err_a, err_b, blocks, n_boot: int = 2000, seed: int = 0, ci: float = 0.95):
    """CI of RMSE(a) - RMSE(b), resampling whole blocks (e.g. months) with replacement."""
    err_a, err_b, blocks = map(np.asarray, (err_a, err_b, blocks))
    ok = np.isfinite(err_a) & np.isfinite(err_b)
    err_a, err_b, blocks = err_a[ok], err_b[ok], blocks[ok]
    ub = np.unique(blocks)
    groups = [np.flatnonzero(blocks == b) for b in ub]
    sa = np.array([(err_a[g] ** 2).sum() for g in groups]); sb = np.array([(err_b[g] ** 2).sum() for g in groups])
    n = np.array([len(g) for g in groups])
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(ub), size=(n_boot, len(ub)))
    d = np.sqrt(sa[pick].sum(1) / n[pick].sum(1)) - np.sqrt(sb[pick].sum(1) / n[pick].sum(1))
    lo, hi = np.quantile(d, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    point = np.sqrt((err_a ** 2).mean()) - np.sqrt((err_b ** 2).mean())
    return {"diff": float(point), "lo": float(lo), "hi": float(hi)}


def diebold_mariano(err_a, err_b, h: int = 1, power: int = 2) -> dict:
    """DM test on a time series of losses (Harvey-Leybourne-Newbold small-sample correction)."""
    d = np.abs(np.asarray(err_a)) ** power - np.abs(np.asarray(err_b)) ** power
    d = d[np.isfinite(d)]
    n = len(d)
    dbar = d.mean()
    gamma = [np.sum((d[k:] - dbar) * (d[:n - k] - dbar)) / n for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    dm = dbar / np.sqrt(var) if var > 0 else np.nan
    corr = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = dm * corr
    p = 2 * stats.t.sf(abs(stat), df=n - 1)
    return {"dm": float(stat), "p": float(p), "n": n, "mean_loss_diff": float(dbar)}
