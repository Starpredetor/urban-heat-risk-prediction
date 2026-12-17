"""Historical UHI atlas statistics (New SRS, Phase 5).

SUHI against buffer reference cells, Mann-Kendall + Sen's slope, local Getis-Ord Gi* with
permutation p-values and Benjamini-Hochberg FDR, hotspot classes over epochs, partial correlation.
Gi* is implemented here on a raster with queen contiguity (no esda dependency).
"""

from __future__ import annotations

import numpy as np
from scipy import stats as st

# --- SUHI ---------------------------------------------------------------------------------
def suhi_masks(built, inside, land, elevation, dist_coast_km, *, urban_built=0.5, ref_built=0.1,
               elev_tol=50.0, coast_tol_km: float | None = 5.0):
    """Urban = built > 50% inside the city. Reference = outside, built < 10%, land, elevation within
    +-50 m of the urban median, and distance to coast within +-tol of the urban median."""
    urban = (built > urban_built) & inside & land
    if not urban.any():
        return urban, np.zeros_like(urban)
    ref = (~inside) & land & (built < ref_built)
    ref &= np.abs(elevation - np.nanmedian(elevation[urban])) <= elev_tol
    if coast_tol_km is not None and np.isfinite(dist_coast_km[urban]).any():
        ref &= np.abs(dist_coast_km - np.nanmedian(dist_coast_km[urban])) <= coast_tol_km
    return urban, ref


def suhi(lst: np.ndarray, urban: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Urban mean - reference mean for each time step of a (time, y, x) stack (or one 2-D map)."""
    a = lst if lst.ndim == 3 else lst[None]
    out = np.array([np.nanmean(m[urban]) - np.nanmean(m[ref]) if np.isfinite(m[urban]).any()
                    and np.isfinite(m[ref]).any() else np.nan for m in a])
    return out if lst.ndim == 3 else out[0]


# --- Trends -------------------------------------------------------------------------------
def mann_kendall(y: np.ndarray, x: np.ndarray | None = None) -> dict:
    """Mann-Kendall test (no tie correction beyond the standard variance term) + Sen's slope."""
    y = np.asarray(y, float)
    x = np.arange(len(y), dtype=float) if x is None else np.asarray(x, float)
    ok = np.isfinite(y)
    y, x = y[ok], x[ok]
    n = len(y)
    if n < 4:
        return {"n": n, "s": np.nan, "z": np.nan, "p": np.nan, "slope": np.nan}
    i, j = np.triu_indices(n, 1)
    s = np.sign(y[j] - y[i]).sum()
    _, counts = np.unique(y, return_counts=True)
    var = (n * (n - 1) * (2 * n + 5) - (counts * (counts - 1) * (2 * counts + 5)).sum()) / 18
    z = 0.0 if s == 0 else (s - np.sign(s)) / np.sqrt(var)
    p = 2 * (1 - st.norm.cdf(abs(z)))
    dx = x[j] - x[i]
    slope = np.median((y[j] - y[i])[dx != 0] / dx[dx != 0])
    return {"n": n, "s": float(s), "z": float(z), "p": float(p), "slope": float(slope)}


def trend_maps(stack: np.ndarray, x: np.ndarray, min_obs: int = 8):
    """Per-pixel Sen slope and MK p-value for a (time, y, x) stack."""
    t, h, w = stack.shape
    slope = np.full((h, w), np.nan, np.float32)
    p = np.full((h, w), np.nan, np.float32)
    for r in range(h):
        for c in range(w):
            v = stack[:, r, c]
            if np.isfinite(v).sum() >= min_obs:
                res = mann_kendall(v, x)
                slope[r, c], p[r, c] = res["slope"], res["p"]
    return slope, p


# --- Getis-Ord Gi* ------------------------------------------------------------------------
def queen_neighbours(valid: np.ndarray) -> list[np.ndarray]:
    """Index lists (into the flattened valid cells) of queen neighbours INCLUDING self (Gi*)."""
    h, w = valid.shape
    idx = -np.ones((h, w), np.int64)
    idx[valid] = np.arange(valid.sum())
    rows, cols = np.nonzero(valid)
    nbrs = []
    for r, c in zip(rows, cols):
        r0, r1, c0, c1 = max(r - 1, 0), min(r + 2, h), max(c - 1, 0), min(c + 2, w)
        k = idx[r0:r1, c0:c1].ravel()
        nbrs.append(k[k >= 0])
    return nbrs


def _gi_star(x: np.ndarray, nbrs: list[np.ndarray]) -> np.ndarray:
    n = len(x)
    xbar, s = x.mean(), x.std()
    out = np.empty(n)
    for i, k in enumerate(nbrs):
        wsum = len(k)
        num = x[k].sum() - xbar * wsum
        den = s * np.sqrt((n * wsum - wsum ** 2) / (n - 1)) if n > 1 else np.nan
        out[i] = num / den if den else 0.0
    return out


def getis_ord(values: np.ndarray, valid: np.ndarray, permutations: int = 999,
              rng: np.random.Generator | None = None, nbrs=None) -> dict[str, np.ndarray]:
    """Gi* z-scores and conditional-permutation pseudo p-values for the cells where `valid`."""
    rng = rng or np.random.default_rng(0)
    x = values[valid].astype(float)
    nbrs = nbrs if nbrs is not None else queen_neighbours(valid)
    z = _gi_star(x, nbrs)
    n = len(x)
    p = np.ones(n)
    if permutations:
        xbar, s = x.mean(), x.std()
        larger = np.zeros(n)
        for i, k in enumerate(nbrs):
            m = len(k) - 1                    # neighbours other than self
            if m == 0 or s == 0:
                continue
            others = np.delete(np.arange(n), i)
            draws = rng.choice(others, size=(permutations, m))
            sums = x[i] + x[draws].sum(1)
            wsum = m + 1
            zz = (sums - xbar * wsum) / (s * np.sqrt((n * wsum - wsum ** 2) / (n - 1)))
            # one-sided in the observed direction, as esda's p_sim
            larger[i] = (zz >= z[i]).sum() if z[i] >= 0 else (zz <= z[i]).sum()
        p = (larger + 1) / (permutations + 1)
    return {"z": z, "p": p}


def fdr_threshold(p: np.ndarray, alpha: float = 0.05) -> float:
    """Benjamini-Hochberg: largest p_(k) with p_(k) <= alpha*k/m (0 when none pass)."""
    ps = np.sort(p)
    k = np.arange(1, len(ps) + 1)
    ok = ps <= alpha * k / len(ps)
    return float(ps[ok].max()) if ok.any() else 0.0


def hot_cold(values, valid, alpha=0.05, **kw) -> np.ndarray:
    """Raster with +1 hot spot, -1 cold spot, 0 not significant, NaN outside `valid`."""
    g = getis_ord(values, valid, **kw)
    thr = fdr_threshold(g["p"], alpha)
    cls = np.where(g["p"] <= thr, np.sign(g["z"]), 0.0) if thr > 0 else np.zeros_like(g["z"])
    out = np.full(valid.shape, np.nan)
    out[valid] = cls
    return out


# --- Hotspot classes over epochs --------------------------------------------------------
CLASSES = ("never", "persistent", "emerging", "declining", "intermittent")


def hotspot_classes(hot_by_epoch: np.ndarray) -> np.ndarray:
    """hot_by_epoch: (n_epochs, y, x) booleans (hot in that epoch). Returns class codes per CLASSES.

    persistent = hot in every epoch; emerging = not hot early, hot in the last (and the prior
    epochs are a non-hot prefix); declining = hot early, not hot in the last (a hot prefix);
    intermittent = any other mix; never = never hot.
    """
    h = np.asarray(hot_by_epoch, bool)
    n = h.shape[0]
    count = h.sum(0)
    out = np.full(h.shape[1:], 4, np.int8)
    out[count == 0] = 0
    out[count == n] = 1
    # monotone switch: emerging = 0..0 1..1 ; declining = 1..1 0..0
    diffs = np.diff(h.astype(np.int8), axis=0)
    rises, falls = (diffs == 1).sum(0), (diffs == -1).sum(0)
    out[(rises == 1) & (falls == 0) & h[-1] & (count < n)] = 2
    out[(falls == 1) & (rises == 0) & h[0] & (count > 0) & (count < n)] = 3
    return out


# --- Drivers ------------------------------------------------------------------------------
def partial_correlation(y, x, controls) -> float:
    """Correlation of y and x after regressing both on the controls (2-D array or list of 1-D)."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    C = np.column_stack([np.ones(len(y))] + [np.asarray(c, float) for c in np.atleast_2d(controls)])
    ok = np.isfinite(y) & np.isfinite(x) & np.isfinite(C).all(1)
    if ok.sum() < C.shape[1] + 3:
        return np.nan
    def resid(v):
        b = np.linalg.lstsq(C[ok], v[ok], rcond=None)[0]
        return v[ok] - C[ok] @ b
    return float(np.corrcoef(resid(y), resid(x))[0, 1])


def season_dummies(months, city) -> np.ndarray:
    """One-hot columns (minus one) of the city's seasons, for partial-correlation controls."""
    names = np.array([city.season(int(m)) for m in months])
    levels = sorted(set(names))[1:]
    return np.array([(names == l).astype(float) for l in levels])
