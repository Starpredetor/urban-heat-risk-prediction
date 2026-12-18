"""Phases 3-6 (core): raw downloads -> training cubes. Usage:

    python scripts/run_phase3.py --cities mumbai navi_mumbai kochi chennai kolkata
    python scripts/run_phase3.py                      # every city with Aqua data downloaded

Reads data/raw/*/ (all download folders), writes data/cubes/<city>.npz and data/cubes/scalers.json.
Scalers are pooled over the cities built together, so build the final set of cities in one run.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import cube
from src.config import DATA, city_names
from src.grid import GridSpec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cities", nargs="+")
    ap.add_argument("--raw", default=str(DATA / "raw"))
    ap.add_argument("--out", default=str(DATA / "cubes"))
    ap.add_argument("--years", nargs=2, type=int, default=[2003, 2026])
    ap.add_argument("--no-weather", action="store_true", help="leave weather channels at zero for every city")
    a = ap.parse_args()
    raw_dirs = [p for p in Path(a.raw).iterdir() if p.is_dir()]
    have = lambda c: any((d / "lst" / "aqua_day" / c).exists() for d in raw_dirs)
    cities = a.cities or [c for c in city_names(include_test=True) if have(c)]
    specs = {k: GridSpec(**v) for k, v in json.loads((DATA / "grids" / "specs.json").read_text()).items()}
    out = Path(a.out)

    built, start = {}, time.time()
    for i, c in enumerate(cities, 1):
        t0 = time.time()
        print(f"[{i}/{len(cities)}] {c}: building", flush=True)
        cells = gpd.read_file(DATA / "grids" / f"{c}.gpkg")
        # a city's files may sit in different download folders: merge them through a temporary view
        merged = _merged_view(raw_dirs, c, out / "_tmp_links")
        built[c] = cube.build_city(merged, c, cells, specs[c], tuple(a.years), cube.city_code(c),
                                   weather=not a.no_weather, log=lambda m: print(m, flush=True))
        src = built[c]["meta"]["sources"]
        print(f"{c}: built in {time.time() - t0:.0f}s; sources {[k for k, v in src.items() if v]}; "
              f"missing {[k for k, v in src.items() if not v]}; phi {built[c]['meta']['phi']}", flush=True)
        per = (time.time() - start) / i
        print(f"[{i}/{len(cities)}] {100 * i / len(cities):.0f}% of cities built; about {per * (len(cities) - i) / 60:.0f} min left "
              f"(+ about 1 min to save)", flush=True)
    sc = cube.scalers(built)
    report = {}
    for c, cb in built.items():
        report[c] = cube.apply_and_save(cb, sc, out / f"{c}.npz")
        print(f"{c}: saved {out / (c + '.npz')} ({(out / (c + '.npz')).stat().st_size / 1e6:.0f} MB), "
              f"seen share of day-1 targets in training years {report[c]['seen_share_train']:.2f}", flush=True)
    (out / "scalers.json").write_text(json.dumps({"scalers": sc, "cities": report}, indent=1, default=str))


def _merged_view(raw_dirs, city, tmp):
    """Return a folder whose lst/, table/, static/ trees list every download folder's files for `city`."""
    import shutil
    view = tmp / city
    if view.exists():
        shutil.rmtree(view)
    for d in raw_dirs:
        for f in d.glob(f"*/*/{city}/*"):
            dst = view / f.relative_to(d)
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                try:
                    dst.hardlink_to(f)
                except OSError:
                    shutil.copy2(f, dst)
    return view


if __name__ == "__main__":
    main()
