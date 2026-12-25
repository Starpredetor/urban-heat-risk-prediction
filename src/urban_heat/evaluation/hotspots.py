"""Phase 12 (N3): Getis-Ord Gi* hotspots and ensemble hotspot probability on the 1 km grid.

Gi* uses the analytic z-score (queen contiguity incl. the cell itself, binary weights, among the cells in use)
with a Benjamini-Hochberg FDR correction per map. The plan's 999 permutations would be ~10^5 permutation runs
for the test period; the analytic form gives nearly the same hot cells (see docs/DECISIONS.md, 18 Dec 2026).
"""
import numpy as np
from scipy.ndimage import uniform_filter
from scipy.stats import norm


def gi_star(x, use, alpha=0.05):
    """x (N,H,W) maps, use (N,H,W) or (H,W) bool cells to include. Returns hot (N,H,W) bool and z (N,H,W)."""
    x = np.asarray(x, "float64"); use = np.broadcast_to(use, x.shape)
    xm = np.where(use, x, 0.0)
    box = lambda a: uniform_filter(a, size=(1, 3, 3), mode="constant") * 9       # 3x3 sum per map
    s1 = box(xm); wsum = box(use.astype("float64"))                                # sum of w*x and of w (w=1)
    n = use.sum((1, 2), keepdims=True).astype("float64")
    mean = xm.sum((1, 2), keepdims=True) / np.maximum(n, 1)
    S = np.sqrt(np.maximum((np.where(use, x * x, 0).sum((1, 2), keepdims=True) / np.maximum(n, 1)) - mean ** 2, 1e-12))
    den = S * np.sqrt(np.maximum((n * wsum - wsum ** 2) / np.maximum(n - 1, 1), 1e-12))   # sum w^2 = sum w for binary w
    z = np.where(use, (s1 - mean * wsum) / den, 0.0)
    p = np.where(use, 2 * norm.sf(np.abs(z)), 1.0)
    hot = np.zeros(x.shape, bool)
    for i in range(len(x)):                                                         # BH FDR per map
        pi = p[i][use[i]]
        if pi.size == 0:
            continue
        ps = np.sort(pi); k = np.arange(1, ps.size + 1)
        ok = ps <= alpha * k / ps.size
        thr = ps[ok].max() if ok.any() else -1.0
        hot[i] = use[i] & (z[i] > 0) & (p[i] <= thr)
    return hot, z


def total_sd(mean, sigma):
    """Forecast standard deviation from members' means and sigmas (axis 0): spread between members plus the
    uncertainty each member itself predicts (variance of a mixture)."""
    return np.sqrt(np.var(mean, 0) + np.mean(np.square(sigma), 0))


def reliability(prob, obs, bins=10):
    """Rows of (bin centre, mean forecast probability, observed frequency, count)."""
    edges = np.linspace(0, 1, bins + 1); idx = np.clip(np.digitize(prob, edges) - 1, 0, bins - 1)
    out = []
    for b in range(bins):
        m = idx == b
        if m.any():
            out.append(((edges[b] + edges[b + 1]) / 2, float(prob[m].mean()), float(obs[m].mean()), int(m.sum())))
    return out
