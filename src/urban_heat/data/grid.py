"""Identical, comparable 1 km grids for every city.

The grid is the contract of the project: every raster of a city must have exactly
the shape and transform that grid_spec() returns.
"""
import json
import math
from dataclasses import asdict, dataclass

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

from .boundaries import load_boundary, load_wards
from ..config import DATA, city, grid_params


@dataclass(frozen=True)
class GridSpec:
    city: str
    epsg: int
    x0: int      # left edge
    y1: int      # top edge
    width: int
    height: int
    cell: int

    @property
    def transform(self):
        from affine import Affine
        return Affine(self.cell, 0, self.x0, 0, -self.cell, self.y1)

    def ee_grid(self):
        """The `grid` argument of ee.data.computePixels."""
        return {"dimensions": {"width": self.width, "height": self.height},
                "affineTransform": {"scaleX": self.cell, "shearX": 0, "translateX": self.x0,
                                    "shearY": 0, "scaleY": -self.cell, "translateY": self.y1},
                "crsCode": f"EPSG:{self.epsg}"}

    def to_dict(self):
        return asdict(self)


def grid_spec(name):
    p, c = grid_params(), city(name)
    s = p["cell_m"]
    minx, miny, maxx, maxy = load_boundary(name).buffer(p["buffer_m"]).bounds
    x0, y0 = math.floor(minx / s) * s, math.floor(miny / s) * s
    x1, y1 = math.ceil(maxx / s) * s, math.ceil(maxy / s) * s
    return GridSpec(name, c["epsg"], x0, y1, (x1 - x0) // s, (y1 - y0) // s, s)


def _overlap_area(cells, polys, key):
    """Area of each cell covered by each polygon, as rows (cell_id, key, area)."""
    inter = gpd.overlay(cells[["cell_id", "geometry"]], polys[[key, "geometry"]],
                        how="intersection", keep_geom_type=True)
    inter["area"] = inter.area
    return inter.groupby(["cell_id", key], as_index=False)["area"].sum()


def build_grid(name):
    """Return (spec, cells, ward_weights)."""
    p, spec = grid_params(), grid_spec(name)
    s = spec.cell
    row, col = np.mgrid[0:spec.height, 0:spec.width]
    row, col = row.ravel(), col.ravel()
    left, top = spec.x0 + col * s, spec.y1 - row * s
    cells = gpd.GeoDataFrame({
        "cell_id": [f"{name}_{r:03d}_{c:03d}" for r, c in zip(row, col)],
        "city": name, "row": row, "col": col,
        "x": left + s / 2, "y": top - s / 2,
        # the same ground cell has the same geo_id in overlapping city grids
        "geo_id": [f"{spec.epsg}_{int(a)}_{int(b)}" for a, b in zip(left, top)],
    }, geometry=[box(a, b - s, a + s, b) for a, b in zip(left, top)], crs=spec.epsg)

    boundary = gpd.GeoDataFrame({"k": [0]}, geometry=[load_boundary(name)], crs=spec.epsg)
    cov = _overlap_area(cells, boundary, "k").set_index("cell_id")["area"] / s**2
    cells["city_frac"] = cells["cell_id"].map(cov).fillna(0.0).clip(0, 1)
    cells["inside_city"] = cells["city_frac"] >= p["inside_min_frac"]

    b = p["block_m"]
    cells["block_id"] = [f"{spec.epsg}_{int(x // b)}_{int(y // b)}"
                         for x, y in zip(cells["x"], cells["y"])]

    # Wards are often smaller than a cell, so keep every overlap as a weight and
    # use the dominant ward only as a label.
    w = _overlap_area(cells, load_wards(name), "ward")
    w["ward_weight"] = w["area"] / w.groupby("ward")["area"].transform("sum")
    main = w.sort_values("area").drop_duplicates("cell_id", keep="last").set_index("cell_id")["ward"]
    cells["ward"] = cells["cell_id"].map(main).where(cells["inside_city"])
    return spec, cells, w


def build_blocks(cells):
    g = cells[["block_id", "city", "inside_city", "geometry"]].dissolve(
        "block_id", aggfunc={"city": "first", "inside_city": "sum"}).reset_index()
    return g.rename(columns={"inside_city": "n_inside"})


def mark_shared(all_cells):
    """Flag ground cells present in more than one city grid (Mumbai / Navi Mumbai)."""
    allc = pd.concat([c[["city", "geo_id"]] for c in all_cells.values()])
    n = allc.groupby("geo_id")["city"].nunique()
    for c in all_cells.values():
        c["shared"] = c["geo_id"].map(n) > 1
    return all_cells


def to_raster(cells, spec, column, fill=0, dtype="float32"):
    out = np.full((spec.height, spec.width), fill, dtype)
    out[cells["row"], cells["col"]] = cells[column].to_numpy()
    return out


def load_specs():
    """City -> GridSpec, as written by scripts/build_grids.py."""
    return {k: GridSpec(**v) for k, v in json.loads((DATA / "grids" / "specs.json").read_text()).items()}
