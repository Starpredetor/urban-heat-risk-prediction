"""Checks of the Earth Engine layer that need no account."""
import json

import geopandas as gpd
import numpy as np
import pytest

ee = pytest.importorskip("ee")

from urban_heat.data import ee_io
from urban_heat.config import DATA
from urban_heat.data.grid import GridSpec


@pytest.fixture()
def spec():
    return GridSpec(**json.loads((DATA / "grids" / "specs.json").read_text())["kochi"])


class FakeImage:
    def toFloat(self): return self
    def unmask(self, *_): return self


def test_read_image_uses_the_grid_and_nan(monkeypatch, spec):
    seen = {}

    def fake(req):
        seen.update(req)
        d = req["grid"]["dimensions"]
        a = np.zeros((d["height"], d["width"]), dtype=[("lst", "f4")])
        a["lst"][0, 0] = ee_io.FILL
        return a

    monkeypatch.setattr(ee.data, "computePixels", fake)
    out = ee_io.read_image(FakeImage(), spec)["lst"]
    assert out.shape == (spec.height, spec.width)
    assert np.isnan(out[0, 0]) and out[1, 1] == 0
    assert seen["grid"]["affineTransform"]["translateY"] == spec.y1


def test_read_image_rejects_wrong_shape(monkeypatch, spec):
    monkeypatch.setattr(ee.data, "computePixels", lambda r: np.zeros((3, 3), dtype=[("a", "f4")]))
    with pytest.raises(ValueError):
        ee_io.read_image(FakeImage(), spec)


def test_refine_land(spec):
    g = gpd.read_file(DATA / "grids" / "kochi.gpkg")
    w = np.zeros((spec.height, spec.width), "float32")
    i = g[g.inside_city].iloc[0]
    w[i.row, i.col] = 0.9
    out = ee_io.refine_land(g, w)
    assert not out.loc[i.name, "land"]
    assert not out[out.open_sea & (out.sea_frac == 1)].land.any()
    assert out[out.inside_city].land.sum() == out.inside_city.sum() - 1
