"""Moving-block bootstrap over forecast dates: blocks keep neighbouring dates together, so autocorrelation survives."""
import numpy as np


def block_draw(rng, n, block):
    """n date indices (0..n-1) made of runs of `block` consecutive dates. Runs wrap from the last date to the first, so
    every date is equally likely; without that the first and last dates are rarely drawn and scores are biased."""
    starts = rng.integers(0, n, int(np.ceil(n / block)))
    return ((starts[:, None] + np.arange(block)).ravel() % n)[:n]


def shared_draw(rng, lengths, block):
    """city -> date indices, the same dates in every city: neighbouring cities share weather, so they are not independent."""
    n = set(lengths.values())
    if len(n) != 1:
        raise ValueError(f"cities have different numbers of dates: {lengths}")
    return dict.fromkeys(lengths, block_draw(rng, n.pop(), block))
