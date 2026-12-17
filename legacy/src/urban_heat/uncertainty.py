"""Ensemble uncertainty, calibration and probabilistic hotspots (New SRS, Phase 12 / N3)."""

from __future__ import annotations

import numpy as np

from urban_heat import atlas


def interval_coverage(members: np.ndarray, obs: np.ndarray, level: float = 0.8) -> float:
    """Share of observations inside the central `level` ensemble interval. members: (m, ...)."""
    lo, hi = np.nanquantile(members, [(1 - level) / 2, 1 - (1 - level) / 2], axis=0)
    ok = np.isfinite(obs)
    return float(((obs >= lo) & (obs <= hi))[ok].mean())


def crps_ensemble(members: np.ndarray, obs: np.ndarray) -> float:
    """Mean ensemble CRPS: E|X-y| - 0.5 E|X-X'| (fair to small ensembles is not applied)."""
    m = members.reshape(members.shape[0], -1)
    y = obs.ravel()
    ok = np.isfinite(y) & np.isfinite(m).all(0)
    m, y = m[:, ok], y[ok]
    t1 = np.abs(m - y).mean(0)
    s = np.sort(m, 0)
    k = members.shape[0]
    i = np.arange(1, k + 1)[:, None]
    t2 = ((2 * i - k - 1) * s).sum(0) / (k * k)   # = 0.5 E|X-X'|
    return float((t1 - t2).mean())


def spread_scale(members_val: np.ndarray, obs_val: np.ndarray, level: float = 0.8,
                 grid=np.linspace(0.5, 4, 36)) -> float:
    """Factor to inflate ensemble spread about the mean so validation coverage matches `level`."""
    mean = np.nanmean(members_val, 0)
    best, err = 1.0, np.inf
    for f in grid:
        cov = interval_coverage(mean + f * (members_val - mean), obs_val, level)
        if abs(cov - level) < err:
            best, err = float(f), abs(cov - level)
    return best


def reliability(prob: np.ndarray, outcome: np.ndarray, bins: int = 10) -> list[dict]:
    p, o = np.ravel(prob), np.ravel(outcome).astype(float)
    ok = np.isfinite(p) & np.isfinite(o)
    p, o = p[ok], o[ok]
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return [{"bin": b, "p_mean": float(p[idx == b].mean()), "freq": float(o[idx == b].mean()),
             "n": int((idx == b).sum())} for b in range(bins) if (idx == b).any()]


def brier(prob, outcome) -> float:
    p, o = np.ravel(prob), np.ravel(outcome).astype(float)
    ok = np.isfinite(p) & np.isfinite(o)
    return float(((p[ok] - o[ok]) ** 2).mean())


def hotspot_probability(members: np.ndarray, land: np.ndarray, alpha: float = 0.05,
                        permutations: int = 999, seed: int = 0) -> np.ndarray:
    """Share of ensemble members in which each land cell is a significant Gi* hot spot (FDR)."""
    rng = np.random.default_rng(seed)
    nbrs = atlas.queen_neighbours(land)
    hot = []
    for y in members:
        g = atlas.getis_ord(y, land, permutations=permutations, rng=rng, nbrs=nbrs)
        thr = atlas.fdr_threshold(g["p"], alpha)
        hot.append((g["z"] > 0) & (g["p"] <= thr) if thr > 0 else np.zeros(len(g["z"]), bool))
    out = np.full(land.shape, np.nan)
    out[land] = np.mean(hot, axis=0)
    return out


def transition_probabilities(p_hot: np.ndarray, hist_hot: np.ndarray) -> dict[str, np.ndarray]:
    """hist_hot: historical class (hot in the same season over the last 5 years), 0/1."""
    h = hist_hot.astype(float)
    return {"persistent": h * p_hot, "emerging": (1 - h) * p_hot, "declining": h * (1 - p_hot)}
