"""Load, repair and project municipal boundaries and wards."""
import geopandas as gpd
from shapely import make_valid
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import unary_union

from ..config import DATA, city


def _polygons(geom):
    """make_valid, then keep only the polygonal parts."""
    geom = make_valid(geom)
    if isinstance(geom, (Polygon, MultiPolygon)):
        return geom
    return unary_union([g for g in getattr(geom, "geoms", [])
                        if isinstance(g, (Polygon, MultiPolygon))])


def load_wards(name):
    c = city(name)
    g = gpd.read_file(DATA / "boundaries" / c["wards"]).to_crs(c["epsg"])
    g["geometry"] = g.geometry.map(_polygons)
    g = g[~g.geometry.is_empty & g.geometry.notna()]
    ward = g[c["ward_field"]].fillna("unnamed").astype(str).str.strip()
    # two different wards can share a name (Delhi) or have none (Kochi): number them
    dup = ward.duplicated(keep=False)
    g["ward"] = ward.where(~dup, ward + " #" + (ward.groupby(ward).cumcount() + 1).astype(str))
    return g[["ward", "geometry"]].reset_index(drop=True)


def load_boundary(name):
    """One (multi)polygon in the city's UTM zone, slivers between wards closed."""
    c = city(name)
    if c["boundary"]:
        g = gpd.read_file(DATA / "boundaries" / c["boundary"]).to_crs(c["epsg"])
        geom = unary_union(g.geometry.map(_polygons))
    else:
        geom = unary_union(load_wards(name).geometry).buffer(25).buffer(-25)
    return _polygons(geom)
