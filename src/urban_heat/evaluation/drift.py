"""Running drift correction. The normal season is fixed when training ends, but cities keep warming, cooling and
greening, so forecasts slowly pick up a bias. Each forecast is shifted by its own model's recent average error."""
import numpy as np

WINDOW, SHRINK = 23, 23        # half a year of 8-day windows; chosen on 2008-2017 (docs/DECISIONS.md, 26 Dec 2026)
LEAD = WINDOW + 3              # earlier forecast dates needed before the first corrected one


def offsets(pred, y, w):
    """Shift (deg C) to add to every forecast: (dates, 6), one per target, the same for the whole city.

    pred, y, w: forecast, target and weight for consecutive forecast dates, (dates, 6, H, W). Only errors already known
    on the forecast date are used: a forecast h windows ahead is checked h windows later. Dates count by the share of
    cells seen, and SHRINK pulls the shift toward 0 when little was seen."""
    seen = w > 0
    n = seen.sum((2, 3))
    err = ((y - pred) * seen).sum((2, 3), dtype="float64")                      # summed over cells
    cells = max(int(n.max()), 1)
    total = lambda a: np.concatenate([np.zeros((1, 6)), np.cumsum(a / cells, 0)])
    E, N = total(err), total(n)
    out = np.zeros((len(pred), 6), "float32")
    for k in range(6):
        hi = np.maximum(np.arange(len(pred)) - k % 3, 0)                        # forecasts issued up to t - h, h = k % 3 + 1
        lo = np.maximum(hi - WINDOW, 0)
        out[:, k] = (E[hi, k] - E[lo, k]) / (N[hi, k] - N[lo, k] + SHRINK)
    return out
