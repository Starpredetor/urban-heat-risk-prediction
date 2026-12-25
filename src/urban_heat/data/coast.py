"""Distance and direction from each cell to the open sea (static geometry for N2).

Uses Natural Earth 1:10m. Its shoreline can be off by about a kilometre, so it fixes
distance and direction; the land mask is refined with JRC water in src/ee_io.py.
"""
import geopandas as gpd
import numpy as np
import shapely
from pyproj import Geod, Transformer
from shapely.geometry import box

from .boundaries import load_boundary
from ..config import DATA, city


def _load(fname, epsg, bounds=(66, 5, 96, 33)):
    g = gpd.read_file(DATA / "coast" / fname)
    return g.clip(box(*bounds)).to_crs(epsg)


def _nearest(cells, line, to_ll):
    """Geodesic distance (km) and unit vector from each cell centre to a line."""
    pts = shapely.points(cells["x"], cells["y"])
    near = shapely.get_point(shapely.shortest_line(pts, line), 1)
    qx, qy = shapely.get_x(near), shapely.get_y(near)
    dx, dy = qx - cells["x"].values, qy - cells["y"].values
    r = np.maximum(np.hypot(dx, dy), 1e-9)
    lon, lat = to_ll.transform(cells["x"].values, cells["y"].values)
    lon2, lat2 = to_ll.transform(qx, qy)
    return Geod(ellps="WGS84").inv(lon, lat, lon2, lat2)[2] / 1000, dx / r, dy / r


def add_coast(cells, name, open_radius_m=6000):
    """Add sea_frac, d_tidal_km, d_sea_km and the unit vector (nx, ny) toward the open sea.

    The sea breeze comes from the open sea, not from Thane Creek or the Kochi
    backwaters. A morphological opening removes every inlet narrower than
    2 * open_radius_m; what is left is open sea. d_tidal_km keeps the distance to
    any tidal water as a separate feature.
    """
    epsg = city(name)["epsg"]
    ne_land = _load("ne_10m_land_india.geojson", epsg).geometry.union_all()
    boundary = load_boundary(name)
    land = ne_land.union(boundary)      # municipal area is land even if the coarse shore misses it
    cells = cells.copy()
    cells["sea_frac"] = 1 - shapely.area(shapely.intersection(cells.geometry.values, land)) / cells.area.values
    to_ll = Transformer.from_crs(epsg, 4326, always_xy=True)
    cells["lon"], cells["lat"] = to_ll.transform(cells["x"].values, cells["y"].values)

    coast = _load("ne_10m_coastline_india.geojson", epsg).geometry.union_all()
    d_tidal, _, _ = _nearest(cells, coast, to_ll)
    cells["d_tidal_km"] = np.where(cells["sea_frac"] >= 0.5, 0.0, d_tidal)

    region = gpd.GeoSeries([box(67, 6, 95, 32)], crs=4326).to_crs(epsg).iloc[0]
    sea = region.difference(land.simplify(100))
    open_sea = sea.buffer(-open_radius_m).buffer(open_radius_m)
    shapely.prepare(open_sea)
    at_sea = shapely.contains_xy(open_sea, cells["x"], cells["y"])
    d, nx, ny = _nearest(cells, open_sea.boundary, to_ll)
    cells["open_sea"] = at_sea
    cells["d_sea_km"] = np.where(at_sea, 0.0, d)
    cells["nx"], cells["ny"] = np.where(at_sea, 0, nx), np.where(at_sea, 0, ny)
    return cells
