"""Phase 1 check figure (PNG) and interactive satellite map (HTML)."""
import sys
from pathlib import Path

import folium
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.boundaries import load_boundary
from src.config import DATA, ROOT, city, city_names

SEA, LAND, IN = "#9ecae1", "#eeeeea", "#e6a15c"


def png(out):
    fig, axes = plt.subplots(2, 4, figsize=(16, 9.5), layout="constrained")
    for ax, n in zip(axes.flat, city_names()):
        g = gpd.read_file(DATA / "grids" / f"{n}.gpkg")
        colour = [IN if i else (LAND if l else SEA) for i, l in zip(g.inside_city, g.land_interim)]
        g.plot(ax=ax, color=colour, edgecolor="white", linewidth=0.15)
        gpd.GeoSeries([load_boundary(n)]).boundary.plot(ax=ax, color="black", linewidth=0.9)
        k = g[g.inside_city & ~g.open_sea & (g.row % 6 == 0) & (g.col % 6 == 0)]
        if g.d_sea_km.min() < 100:
            ax.quiver(k.x, k.y, k.nx, k.ny, color="#08306b", scale=16, width=0.005, headwidth=5, zorder=5)
        x0, y0, _, _ = g.total_bounds
        ax.plot([x0 + 2000, x0 + 12000], [y0 + 2000] * 2, color="black", lw=3)
        ax.text(x0 + 7000, y0 + 2800, "10 km", ha="center", fontsize=9)
        ax.set_title(f"{city(n)['name']}: {int(g.inside_city.sum())} city cells", fontsize=12)
        ax.set_axis_off()
    fig.legend(handles=[Patch(color=IN, label="Inside city (at least half the cell)"),
                        Patch(color=LAND, label="Land in 10 km buffer"),
                        Patch(color=SEA, label="Sea, creeks and backwaters (interim coastline)")],
               loc="outside lower center", ncol=3, frameon=False, fontsize=11)
    fig.suptitle("1 km grids; arrows point to the nearest open sea", fontsize=14)
    fig.savefig(out, dpi=110, bbox_inches="tight", pad_inches=0.2)


def html(out):
    m = folium.Map(location=[20.5, 79], zoom_start=5, tiles=None)
    folium.TileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                     attr="Esri World Imagery", name="Satellite").add_to(m)
    for n in city_names():
        c = city(n)
        g = gpd.read_file(DATA / "grids" / f"{n}.gpkg")
        g = g[g.inside_city][["cell_id", "ward", "geometry"]].to_crs(4326)
        g["ward"] = g["ward"].fillna("-")
        g["geometry"] = g.geometry.set_precision(1e-5)
        fg = folium.FeatureGroup(name=c["name"])
        folium.GeoJson(g.to_json(), style_function=lambda _: {"color": "#ffb000", "weight": 0.6, "fillOpacity": 0.08},
                       tooltip=folium.GeoJsonTooltip(["cell_id", "ward"])).add_to(fg)
        b = gpd.GeoSeries([load_boundary(n).simplify(30)], crs=c["epsg"]).to_crs(4326)
        folium.GeoJson(b.to_json(), style_function=lambda _: {"color": "#ffffff", "weight": 2, "fill": False}).add_to(fg)
        p = b.iloc[0].centroid
        folium.Marker([p.y, p.x], tooltip=c["name"]).add_to(fg)
        fg.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    m.save(out)


if __name__ == "__main__":
    (ROOT / "figures").mkdir(exist_ok=True)
    png(ROOT / "figures" / "phase1_grids.png")
    html(ROOT / "figures" / "phase1_map.html")
