"""Leak-free datasets and splits for all cities (New SRS, Phase 6)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

SPLITS_MODIS = {"train": (2003, 2018), "validation": (2019, 2021), "test": (2022, 9999)}
SPLITS_LANDSAT = {"train": (2013, 2020), "validation": (2021, 2022), "test": (2023, 9999)}
SEQ_LEN, HORIZONS, CROP = 8, 3, 16
MIN_TARGET_VALID = 0.30


def split_of(year: int, splits=SPLITS_MODIS) -> str | None:
    for name, (a, b) in splits.items():
        if a <= year <= b:
            return name
    return None


def holdout_blocks(blocks: np.ndarray, land: np.ndarray, frac: float = 0.2, seed: int = 0):
    """Pick 20% of the land blocks as spatial test blocks. Returns (test_mask, buffer_mask, train_mask);
    the 1-cell buffer around test blocks is excluded from both training and testing."""
    rng = np.random.default_rng(seed)
    ids = np.unique(blocks[land])
    test_ids = rng.choice(ids, size=max(1, int(round(frac * len(ids)))), replace=False)
    test = np.isin(blocks, test_ids) & land
    buffer = ndimage.binary_dilation(test, structure=np.ones((3, 3), bool)) & ~test & land
    train = land & ~test & ~buffer
    return test, buffer, train


@dataclass(frozen=True)
class Window:
    city: str
    t: int              # index of the LAST input step; targets are t+1..t+H
    split: str


def windows(city: str, years: np.ndarray, target_valid_frac: np.ndarray, splits=SPLITS_MODIS,
            seq_len: int = SEQ_LEN, horizons: int = HORIZONS, min_valid: float = MIN_TARGET_VALID):
    """Windows assigned to the split of their FIRST target's year; inputs may be earlier, never later.
    A window is kept when its h=1 target has >= min_valid valid land pixels. Windows whose targets
    cross a split boundary are dropped so no target year leaks across splits."""
    out = []
    for t in range(seq_len - 1, len(years) - horizons):
        tgt = years[t + 1: t + 1 + horizons]
        s = {split_of(int(y), splits) for y in tgt}
        if len(s) != 1 or None in s:
            continue
        if target_valid_frac[t + 1] < min_valid:
            continue
        out.append(Window(city, t, s.pop()))
    return out


def assert_no_leakage(input_times, target_times) -> None:
    """Every input timestamp must be <= t (the last input) and every target > t."""
    it, tt = np.asarray(input_times), np.asarray(target_times)
    if it.max() >= tt.min():
        raise AssertionError(f"leakage: input time {it.max()} >= target time {tt.min()}")


def random_crop(shape, size: int, rng: np.random.Generator) -> tuple[slice, slice]:
    h, w = shape
    r = rng.integers(0, max(h - size, 0) + 1)
    c = rng.integers(0, max(w - size, 0) + 1)
    return slice(r, r + size), slice(c, c + size)


class BalancedCitySampler:
    """Draws the same number of (window, crop) samples from every city each epoch."""

    def __init__(self, windows_by_city: dict[str, list], shapes: dict[str, tuple[int, int]],
                 per_city: int, crop: int = CROP, seed: int = 0):
        self.w, self.shapes, self.per_city, self.crop = windows_by_city, shapes, per_city, crop
        self.rng = np.random.default_rng(seed)

    def epoch(self) -> list[tuple[str, object, tuple[slice, slice]]]:
        out = []
        for city, ws in self.w.items():
            if not ws:
                continue
            for k in self.rng.integers(0, len(ws), size=self.per_city):
                out.append((city, ws[k], random_crop(self.shapes[city], self.crop, self.rng)))
        self.rng.shuffle(out)
        return out


def rf_rows(city: str, cell_ids: np.ndarray, dates, features: dict[str, np.ndarray], target: np.ndarray):
    """Long (city, cell, date) table for RF/LightGBM; drops rows with a missing target."""
    import pandas as pd

    t, h, w = target.shape
    ok = np.isfinite(target)
    ti, ri, ci = np.nonzero(ok)
    df = pd.DataFrame({"city": city, "cell_id": cell_ids[ri, ci], "date": np.asarray(dates)[ti],
                       "target": target[ok]})
    for k, v in features.items():
        df[k] = (v[ti, ri, ci] if v.ndim == 3 else v[ri, ci])
    return df
