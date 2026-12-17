"""Per-city 1 km grids, masks and spatial blocks (New SRS, Phase 1).

Each city gets its own UTM grid: boundary + 10 km buffer, origin snapped to whole kilometres.
Cell ids are row-major; blocks are 4x4 km groups for spatial cross-validation.
"""

from __future__ import annotations

import numpy as np

from urban_heat.cities import City
from urban_heat.grid import Grid

BUFFER_M = 10_000
CELL_M = 1000
BLOCK_CELLS = 4
WATER_OCCURRENCE_MAX = 50  # JRC occurrence (%) below which a cell counts as land


def build_grid(city: City, boundary_utm) -> Grid:
    """1 km grid in the city's own UTM zone covering boundary + 10 km buffer."""
    return Grid.covering(boundary_utm, res=CELL_M, margin_m=BUFFER_M, crs=city.crs)


def cell_ids(grid: Grid) -> np.ndarray:
    h, w = grid.shape
    return np.arange(h * w, dtype=np.int64).reshape(h, w)


def block_ids(shape: tuple[int, int], block: int = BLOCK_CELLS) -> np.ndarray:
    """4x4-cell block id of every cell (row-major over blocks)."""
    h, w = shape
    r, c = np.indices(shape)
    nbw = -(-w // block)
    return (r // block) * nbw + (c // block)


def land_mask(water_occurrence: np.ndarray, threshold: float = WATER_OCCURRENCE_MAX) -> np.ndarray:
    """Land = JRC water occurrence below the threshold (missing occurrence = land)."""
    occ = np.nan_to_num(np.asarray(water_occurrence, float), nan=0.0)
    return occ < threshold


def inside_mask(grid: Grid, boundary_utm, min_overlap: float = 0.5) -> np.ndarray:
    return grid.cell_mask(boundary_utm, min_overlap=min_overlap)


def cell_table(city: City, grid: Grid, inside: np.ndarray, land: np.ndarray, ward: np.ndarray | None = None):
    """Long table: cell_id, city, row, col, x, y, inside_city, land, block, ward."""
    import pandas as pd

    h, w = grid.shape
    r, c = np.indices((h, w))
    x = grid.xmin + (c + 0.5) * grid.res
    y = grid.ymax - (r + 0.5) * grid.res
    return pd.DataFrame({
        "cell_id": cell_ids(grid).ravel(), "city": city.key, "row": r.ravel(), "col": c.ravel(),
        "x": x.ravel(), "y": y.ravel(), "inside_city": inside.ravel(), "land": land.ravel(),
        "block": block_ids((h, w)).ravel(),
        "ward": (ward.ravel() if ward is not None else np.full(h * w, -1)),
    })
