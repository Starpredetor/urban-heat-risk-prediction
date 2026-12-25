"""Cut Natural Earth 1:10m layers to South Asia. Usage: prepare_coast.py LAND COASTLINE"""
import sys

import geopandas as gpd
from shapely.geometry import box

from urban_heat.config import DATA

out = DATA / "coast"
area = box(64, 3, 98, 35)
for src, name in zip(sys.argv[1:3], ["land", "coastline"]):
    g = gpd.read_file(src)[["geometry"]].clip(area)
    g.to_file(out / f"ne_10m_{name}_india.geojson", driver="GeoJSON")
    print(name, len(g))
