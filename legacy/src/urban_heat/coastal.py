"""N2 coastal physics features (New SRS, Phase 4).

From a water mask: keep only water connected to the open ocean (touching the grid edge where the
sea is), then per land cell find the nearest sea cell -> distance d_km and unit vector (nx, ny)
pointing from land toward sea. Wind (u eastward, v northward) gives
    onshore    = -(u*nx + v*ny)        (> 0: sea-to-land)
    sea_breeze = onshore * exp(-d_km / L)
Grid convention: row 0 is north, so +y (north) is -row.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

DECAY_KM = (10, 20, 40)


def open_sea(water: np.ndarray, sea_edges: str | None = None, min_cells: int = 1) -> np.ndarray:
    """Water components that touch the grid edge (optionally only the given edges, e.g. 'W' or 'SE')."""
    lab, n = ndimage.label(water)
    if n == 0:
        return np.zeros_like(water, bool)
    edges = sea_edges or "NSEW"
    touch = set()
    if "N" in edges: touch |= set(np.unique(lab[0]))
    if "S" in edges: touch |= set(np.unique(lab[-1]))
    if "W" in edges: touch |= set(np.unique(lab[:, 0]))
    if "E" in edges: touch |= set(np.unique(lab[:, -1]))
    touch.discard(0)
    sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
    keep = [k for k in touch if sizes[k - 1] >= min_cells]
    return np.isin(lab, keep)


def coast_geometry(sea: np.ndarray, res_km: float = 1.0, far_km: float | None = None):
    """Distance to sea (km) and unit vector (nx east, ny north) from each cell toward the nearest sea cell.

    If there is no sea in the grid, distance is `far_km` (default inf) and the vector is 0, so
    sea_breeze is 0, as for inland cities.
    """
    if not sea.any():
        d = np.full(sea.shape, np.inf if far_km is None else far_km, np.float32)
        z = np.zeros(sea.shape, np.float32)
        return d, z, z
    dist, (ir, ic) = ndimage.distance_transform_edt(~sea, return_indices=True)
    r, c = np.indices(sea.shape)
    dx = (ic - c).astype(np.float32)          # east
    dy = -(ir - r).astype(np.float32)         # north
    norm = np.hypot(dx, dy)
    with np.errstate(invalid="ignore", divide="ignore"):
        nx = np.where(norm > 0, dx / norm, 0.0)
        ny = np.where(norm > 0, dy / norm, 0.0)
    return (dist * res_km).astype(np.float32), nx.astype(np.float32), ny.astype(np.float32)


def onshore(u, v, nx, ny):
    return -(u * nx + v * ny)


def sea_breeze(u, v, d_km, nx, ny, decay_km: float = 20.0):
    return onshore(u, v, nx, ny) * np.exp(-np.asarray(d_km) / decay_km)


def coastal_weight(d_km, decay_km: float = 20.0):
    """exp(-d/L): the reference map attention should resemble on onshore days (Phase 10)."""
    return np.exp(-np.asarray(d_km) / decay_km)


def neighbourhood(x: np.ndarray, size: int, stat: str = "mean") -> np.ndarray:
    """NaN-aware size x size mean or max over the last two axes (RF neighbourhood features)."""
    x = np.asarray(x, np.float32)
    ok = np.isfinite(x)
    axes = (0,) * (x.ndim - 2) + (size, size)
    if stat == "mean":
        s = ndimage.uniform_filter(np.where(ok, x, 0.0), size=axes, mode="constant", cval=0.0)
        n = ndimage.uniform_filter(ok.astype(np.float32), size=axes, mode="constant", cval=0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(n > 0, s / n, np.nan)
    if stat == "max":
        m = ndimage.maximum_filter(np.where(ok, x, -np.inf), size=axes, mode="constant", cval=-np.inf)
        return np.where(np.isfinite(m), m, np.nan)
    raise ValueError(stat)
