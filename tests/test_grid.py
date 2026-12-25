"""Phase 1 contract tests. Run: pytest -q"""
import json

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio

from urban_heat.config import DATA, city, city_names
from urban_heat.data.grid import GridSpec

CITIES = city_names()


@pytest.fixture(scope="module")
def specs():
    raw = json.loads((DATA / "grids" / "specs.json").read_text())
    return {k: GridSpec(**v) for k, v in raw.items()}


@pytest.fixture(scope="module")
def grids():
    return {n: gpd.read_file(DATA / "grids" / f"{n}.gpkg") for n in CITIES}


def test_eight_cities():
    assert len(CITIES) == 8


@pytest.mark.parametrize("n", CITIES)
def test_snapped_and_complete(n, specs, grids):
    s, g = specs[n], grids[n]
    assert s.x0 % 1000 == 0 and s.y1 % 1000 == 0
    assert len(g) == s.width * s.height and g.cell_id.is_unique
    assert g.crs.to_epsg() == city(n)["epsg"]
    assert np.allclose(g.area, 1e6)


@pytest.mark.parametrize("n", CITIES)
def test_raster_matches_vector(n, specs, grids):
    with rasterio.open(DATA / "masks" / f"{n}.tif") as f:
        assert (f.height, f.width) == (specs[n].height, specs[n].width)
        assert f.transform == specs[n].transform
        a = f.read(f.descriptions.index("inside_city") + 1)
        g = grids[n]
        got = [v[0] for v in f.sample(zip(g.x, g.y), indexes=f.descriptions.index("inside_city") + 1)]
    assert a.sum() == g.inside_city.sum()
    assert np.array_equal(np.array(got, bool), g.inside_city.to_numpy(bool))


@pytest.mark.parametrize("n", CITIES)
def test_area_is_plausible(n, grids):
    lo, hi = city(n)["area_km2"]
    assert lo <= grids[n].city_frac.sum() <= hi


@pytest.mark.parametrize("n", CITIES)
def test_buffer_surrounds_city(n, specs, grids):
    g = grids[n][grids[n].city_frac > 0]
    assert g.row.min() >= 9 and g.col.min() >= 9
    assert g.row.max() <= specs[n].height - 10 and g.col.max() <= specs[n].width - 10


@pytest.mark.parametrize("n", CITIES)
def test_ward_weights(n):
    w = pd.read_csv(DATA / "wards" / f"{n}_weights.csv")
    assert np.allclose(w.groupby("ward").ward_weight.sum(), 1)


@pytest.mark.parametrize("n", CITIES)
def test_sea_vector(n, grids):
    g = grids[n]
    r = np.hypot(g.nx, g.ny)
    assert np.allclose(r[~g.open_sea & (g.d_sea_km > 0.01)], 1, atol=1e-6)
    assert (g.d_sea_km[g.open_sea] == 0).all()


def test_sea_direction_is_physical(grids):
    """The open sea lies west of Mumbai, Navi Mumbai and Kochi, east of Chennai."""
    for n, sign in {"mumbai": -1, "navi_mumbai": -1, "kochi": -1, "chennai": 1}.items():
        g = grids[n][grids[n].inside_city & (grids[n].d_sea_km > 1)]
        assert (sign * g.nx > 0).mean() > 0.95, n


def test_shared_cells_are_only_mumbai_pair(grids):
    for n, g in grids.items():
        assert (g.shared.sum() > 0) == (n in {"mumbai", "navi_mumbai"})
    both = set(grids["mumbai"].geo_id) & set(grids["navi_mumbai"].geo_id)
    assert len(both) == grids["mumbai"].shared.sum() == grids["navi_mumbai"].shared.sum()


def test_no_cell_inside_two_cities(grids):
    a = grids["mumbai"].query("inside_city").geo_id
    assert not set(a) & set(grids["navi_mumbai"].query("inside_city").geo_id)


def test_shared_blocks_have_one_id(grids):
    """A block is held out in both grids or neither, so ids must agree on shared cells."""
    a = grids["mumbai"].set_index("geo_id").block_id
    b = grids["navi_mumbai"].set_index("geo_id").block_id
    i = a.index.intersection(b.index)
    assert (a.loc[i] == b.loc[i]).all()
