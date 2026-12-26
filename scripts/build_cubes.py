"""Phases 3-6 (core): raw downloads -> training cubes. Usage:

    python scripts/build_cubes.py --cities mumbai navi_mumbai kochi chennai kolkata
    python scripts/build_cubes.py                      # every city with Aqua data downloaded

Reads data/raw/*/ (all download folders), writes data/cubes/<city>.npz and data/cubes/scalers.json.
Scalers are pooled over the cities built together, so build the final set of cities in one run. Cubes for a model that
is already trained must reuse its scalers: pass --scalers data/cubes/scalers.json and another --out.
--fold N builds the cubes of one rolling fold (see scripts/run_folds.py).
"""
import argparse
import os
import shutil
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import json
import time
from pathlib import Path

import geopandas as gpd

from urban_heat.config import DATA, city_names
from urban_heat.data import cube
from urban_heat.data.grid import load_specs


warnings.filterwarnings("ignore", category=RuntimeWarning)   # all-NaN pixels in early years are expected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cities", nargs="+")
    ap.add_argument("--raw", default=str(DATA / "raw"))
    ap.add_argument("--out", default=str(DATA / "cubes"))
    ap.add_argument("--years", nargs=2, type=int, default=[2003, 2026])
    ap.add_argument("--workers", type=int, help="parallel city builds (default: one per city)")
    ap.add_argument("--no-weather", action="store_true", help="leave weather channels at zero for every city")
    ap.add_argument("--scalers", help="scalers.json to reuse unchanged (default: fit on the cities built)")
    ap.add_argument("--fold", type=int, metavar="N", help="cubes for a rolling fold, in data/folds/<N>: normal season and scalers "
                    "from 2003-N, windows up to N+2")
    a = ap.parse_args()
    train_years = (2003, a.fold) if a.fold else cube.TRAIN
    if a.fold:
        a.out, a.years = str(DATA / "folds" / str(a.fold)), [2003, a.fold + 2]
    raw_dirs = [p for p in Path(a.raw).iterdir() if p.is_dir()]
    have = lambda c: any((d / "lst" / "aqua_day" / c).exists() for d in raw_dirs)
    cities = a.cities or [c for c in city_names(include_test=True) if have(c)]
    specs = load_specs()
    out = Path(a.out)

    workers = max(1, min(a.workers or len(cities), len(cities), os.cpu_count() or 1))
    print(f"building {len(cities)} cities with {workers} parallel processes", flush=True)
    built, start = {}, time.time()
    job = dict(raw_dirs=raw_dirs, out=out, years=tuple(a.years), weather=not a.no_weather, train_years=train_years)
    with ProcessPoolExecutor(workers) as pool:
        futs = {pool.submit(build_one, c, specs[c], **job): c for c in cities}
        for i, f in enumerate(as_completed(futs), 1):
            c = futs[f]; built[c] = f.result()
            src = built[c]["meta"]["sources"]
            print(f"[{i}/{len(cities)}] {100 * i / len(cities):.0f}% of cities built: {c} after {time.time() - start:.0f}s; "
                  f"missing {[k for k, v in src.items() if not v]}; phi {built[c]['meta']['phi']}", flush=True)
    shutil.rmtree(out / "_tmp_links", ignore_errors=True)     # links are only needed while the workers read them
    sc = json.loads(Path(a.scalers).read_text())["scalers"] if a.scalers else cube.scalers(built)
    print("saving all cities in parallel (about 1 min)", flush=True)
    with ThreadPoolExecutor(len(built)) as pool:
        report = dict(zip(built, pool.map(lambda c: cube.apply_and_save(built[c], sc, out / f"{c}.npz"), built)))
    for c in built:
        print(f"{c}: saved {out / (c + '.npz')} ({(out / (c + '.npz')).stat().st_size / 1e6:.0f} MB), "
              f"seen share of day-1 targets in training years {report[c]['seen_share_train']:.2f}", flush=True)
    print(f"done in {(time.time() - start) / 60:.1f} min", flush=True)
    (out / "scalers.json").write_text(json.dumps({"scalers": sc, "cities": report}, indent=1, default=str))


def build_one(c, spec, raw_dirs, out, years, weather, train_years):
    """One city in its own process. Log lines are prefixed with the city so parallel output stays readable."""
    t0 = time.time()
    print(f"{c}: building", flush=True)
    cells = gpd.read_file(DATA / "grids" / f"{c}.gpkg")
    merged = cube.merged_view(raw_dirs, c, out / "_tmp_links")   # a city's files may sit in several download folders
    b = cube.build_city(merged, c, cells, spec, years, cube.city_code(c), weather=weather, train_years=train_years,
                        log=lambda m: print(f"{m}  ({time.time() - t0:.0f}s)", flush=True))
    print(f"{c}: built in {time.time() - t0:.0f}s", flush=True)
    return b


if __name__ == "__main__":
    main()
