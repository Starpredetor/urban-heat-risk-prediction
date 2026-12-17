"""Phase 1: build grids, masks and blocks. Usage: python scripts/run_phase1.py [--only hyderabad]

--only rebuilds the named cities and merges them into specs.json and summary.csv, leaving the other
cities (and their final Kaggle land masks) untouched."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.coast import add_coast
from src.config import DATA, city, city_names
from src.grid import build_blocks, build_grid, mark_shared, to_raster


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", help="cities to (re)build; default all, including test-only")
    names = ap.parse_args().only or city_names(include_test=True)
    for d in ["grids", "masks", "blocks", "wards"]:
        (DATA / d).mkdir(parents=True, exist_ok=True)
    specs, cells, weights = {}, {}, {}
    for n in names:
        specs[n], cells[n], weights[n] = build_grid(n)
        cells[n] = add_coast(cells[n], n)
    mark_shared(cells)

    rows = []
    for n in names:
        c, s = cells[n], specs[n]
        c["land_interim"] = c["sea_frac"] < 0.5
        c.to_file(DATA / "grids" / f"{n}.gpkg", driver="GPKG")
        build_blocks(c).to_file(DATA / "blocks" / f"{n}.gpkg", driver="GPKG")
        weights[n].to_csv(DATA / "wards" / f"{n}_weights.csv", index=False)
        bands = ["land_interim", "inside_city", "shared", "city_frac", "d_sea_km", "nx", "ny", "d_tidal_km"]
        with rasterio.open(DATA / "masks" / f"{n}.tif", "w", driver="GTiff", width=s.width,
                           height=s.height, count=len(bands), dtype="float32",
                           crs=f"EPSG:{s.epsg}", transform=s.transform, compress="deflate") as f:
            for i, b in enumerate(bands, 1):
                f.write(to_raster(c, s, b), i)
                f.set_band_description(i, b)
        ins = c[c["inside_city"]]
        rows.append({"city": n, "class": city(n)["coast_class"], "grid": f"{s.height}x{s.width}",
                     "cells": len(c), "inside": len(ins), "land": int(c["land_interim"].sum()),
                     "city_km2": round(c["city_frac"].sum(), 1), "wards": weights[n]["ward"].nunique(),
                     "wards_without_own_cell": weights[n]["ward"].nunique() - ins["ward"].nunique(),
                     "shared_inside": int(ins["shared"].sum()), "shared": int(c["shared"].sum()),
                     "d_tidal_median": round(ins["d_tidal_km"].median(), 1),
                     "d_sea_min": round(ins["d_sea_km"].min(), 1),
                     "d_sea_median": round(ins["d_sea_km"].median(), 1),
                     "d_sea_max": round(ins["d_sea_km"].max(), 1),
                     "decay20_median": round(float(np.exp(-ins["d_sea_km"] / 20).median()), 4),
                     "decay40_median": round(float(np.exp(-ins["d_sea_km"] / 40).median()), 4)})
    sp, sm = DATA / "grids" / "specs.json", DATA / "grids" / "summary.csv"
    old_specs = json.loads(sp.read_text()) if sp.exists() else {}
    sp.write_text(json.dumps(old_specs | {n: s.to_dict() for n, s in specs.items()}, indent=1))
    t = pd.DataFrame(rows)
    if sm.exists():
        old = pd.read_csv(sm)
        t = pd.concat([old[~old.city.isin(names)], t], ignore_index=True)
    t.to_csv(DATA / "grids" / "summary.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
