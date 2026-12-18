"""Phase 2: download everything. Runs in Kaggle notebooks 01-03 (CPU, Internet on) or locally.

    python scripts/run_phase2.py catalogue                      # check every ID, band and date; stop on mismatch
    python scripts/run_phase2.py cost --city mumbai --year 2019 # one city-year of core data, timed
    python scripts/run_phase2.py download --group lst --years 2003 2026 [--cities ...] [--datasets ...]
    python scripts/run_phase2.py align                          # every array matches its grid
    python scripts/run_phase2.py status --out data/raw          # progress of every download, any time
    python scripts/run_phase2.py landmask --cities hyderabad    # final JRC land mask for new cities

Earth Engine sign-in: EE_PROJECT and EE_KEY environment variables (Kaggle notebooks set them from Secrets).
Output goes to --out (default /kaggle/working/uhi-raw, else ./data/raw). Re-runs skip finished rows of log.csv.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import geopandas as gpd
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import download as dl
from src import ee_io
from src.config import DATA, city_names
from src.grid import GridSpec

GROUPS = ("lst", "weather", "surface", "static")


def load_env():
    """EE_PROJECT from the repo's .env when the shell has not set it. Only that line is read: a multi-line
    key in .env is not a valid single value (locally, saved `earthengine authenticate` credentials sign in)."""
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            name, sep, value = line.partition("=")
            if sep and name.strip() == "EE_PROJECT":
                os.environ.setdefault("EE_PROJECT", value.strip().strip('"'))


def specs():
    return {k: GridSpec(**v) for k, v in json.loads((DATA / "grids" / "specs.json").read_text()).items()}


def core(group=None):
    cat = dl.catalogue()
    groups = [group] if group else GROUPS
    return [k for g in groups for k, v in cat[g].items() if v["tier"] == "core"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["catalogue", "cost", "download", "align", "landmask", "status"])
    ap.add_argument("--out", default="/kaggle/working/uhi-raw" if Path("/kaggle").exists() else str(DATA / "raw"))
    ap.add_argument("--cities", nargs="+", default=None)
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--group", choices=GROUPS)
    ap.add_argument("--years", nargs=2, type=int, default=None)
    ap.add_argument("--city", default="mumbai")
    ap.add_argument("--year", type=int, default=2019)
    ap.add_argument("--parallel", type=int, default=None)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cat = dl.catalogue()
    par = a.parallel or cat["max_parallel"]

    if a.step == "status":                              # no Earth Engine needed
        t = dl.status(a.out)
        print(t.astype(object).where(t.notna(), "").to_string(index=False) if len(t) else f"no downloads under {a.out}")
        return
    load_env()
    if a.step != "align" and not os.environ.get("EE_PROJECT"):
        sys.exit("EE_PROJECT is not set: add EE_PROJECT=<your cloud project id> to .env or set it in the shell")
    if a.step != "align":
        print("Earth Engine works:", ee_io.init_ee(os.environ.get("EE_PROJECT"), os.environ.get("EE_KEY")))

    if a.step == "catalogue":
        t = dl.check_catalogue(cat)
        t.to_csv(out / "catalogue_check.csv", index=False)
        with pd.option_context("display.width", 250, "display.max_colwidth", 70):
            print(t.drop(columns=["id"]).to_string(index=False))
        bad = t[(t.tier == "core") & ~t.ok.astype(bool)]
        if len(bad):
            sys.exit(f"STOP: {len(bad)} core datasets do not match the plan: {list(bad.key)}. Send this table to Claude.")
        print("all core datasets match the plan")

    elif a.step == "cost":
        tasks = dl.make_tasks([a.city], a.datasets or core(a.group), [a.year], cat)
        t0 = time.time()
        log = dl.run(tasks, specs(), out / "cost_test", par)
        mins = (time.time() - t0) / 60
        done = log[log.status == "done"]
        n_cities = len(city_names(include_test=True))
        years = cat["years"][1] - cat["years"][0] + 1
        print(f"\n{a.city} {a.year}: {len(done)}/{len(log)} tasks ok in {mins:.1f} min wall time")
        print(f"rough full run: {mins * n_cities * years / 60:.0f} h wall time for {n_cities} cities x {years} years")
        print("Now open console.cloud.google.com > Earth Engine > Usage (or the EE Code Editor's Profiler) and note the\n"
              "EECU-hours this test used. Multiply by the same factor and compare with your monthly quota.")

    elif a.step == "download":
        cities = a.cities or city_names(include_test=True)
        datasets = a.datasets or core(a.group)
        y0, y1 = a.years or cat["years"]
        years = list(range(y0, y1 + 1))
        tasks = dl.make_tasks(cities, datasets, years, cat)
        log = dl.run(tasks, specs(), out, par)
        print(log.status.value_counts().to_string())
        if (log.status == "failed").any():
            print("Some rows failed: run the same cell again; finished rows are skipped. Errors are in log.csv.")

    elif a.step == "align":
        bad = dl.check_alignment(out, specs())
        print("alignment test:", "PASS" if bad.empty else f"FAIL\n{bad.to_string(index=False)}")
        sys.exit(1 if len(bad) else 0)

    elif a.step == "landmask":
        sp = specs()
        for n in a.cities or ["hyderabad"]:
            path = DATA / "grids" / f"{n}.gpkg"
            c = ee_io.refine_land(gpd.read_file(path), ee_io.jrc_water_fraction(sp[n]))
            c.to_file(path, driver="GPKG")
            s = pd.read_csv(DATA / "grids" / "summary.csv")
            s.loc[s.city == n, "land_final"] = int(c.land.sum())
            s.to_csv(DATA / "grids" / "summary.csv", index=False)
            print(f"{n}: land {int(c.land_interim.sum())} -> {int(c.land.sum())} cells; saved {path}")


if __name__ == "__main__":
    main()
