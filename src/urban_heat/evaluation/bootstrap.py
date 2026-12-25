"""Moving-block bootstrap over forecast dates: blocks keep neighbouring dates together, so autocorrelation survives."""
import numpy as np


def block_draw(rng, n, block):
    """n date indices (0..n-1) made of runs of `block` consecutive dates; every date, first to last, can be drawn."""
    block = min(block, n)
    starts = rng.integers(0, n - block + 1, int(np.ceil(n / block)))
    return np.concatenate([np.arange(s, s + block) for s in starts])[:n]
