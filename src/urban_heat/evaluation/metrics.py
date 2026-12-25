"""Forecast skill over climatology: 1 - RMSE(model) / RMSE(anomaly = 0), on seen cells only."""
import numpy as np


def squared_errors(pred, y, w):
    """Squared error of the forecast and of climatology for one date, summed over seen cells: two (6,) arrays."""
    seen = w > 0
    return (((pred - y) ** 2) * seen).sum((1, 2)), ((y ** 2) * seen).sum((1, 2))


def skill(se, s0):
    return 1 - np.sqrt(se / np.maximum(s0, 1e-9))


def mean_skill(stats, idx=None):
    """stats: city -> (se, s0), each (dates, 6). Every city and target counts equally. idx: city -> dates to use."""
    pick = lambda n, a: (a if idx is None else a[idx[n]]).sum(0)
    return float(np.mean([skill(pick(n, se), pick(n, s0)) for n, (se, s0) in stats.items()]))


def table_skill(pred, Y, W, C):
    """City -> skill of the six targets, for rows (cells) labelled with their city C."""
    out = {}
    for n in np.unique(C):
        m = C == n; seen = W[m] > 0
        se = (((pred[m] - Y[m]) ** 2) * seen).sum(0); s0 = ((Y[m] ** 2) * seen).sum(0)
        out[n] = np.where(seen.sum(0) > 0, skill(se, s0), np.nan)
    return out


def ci95(x):
    return [round(float(np.percentile(x, 2.5)), 4), round(float(np.percentile(x, 97.5)), 4)]
