"""Write notebooks 01-03 (Phase 2 downloads). Usage: python scripts/make_phase2_notebooks.py

Kaggle keeps at most about 20 GB in /kaggle/working, so the data is split over private datasets:
  uhi-raw-check (01), uhi-raw-aqua / uhi-raw-terra / uhi-raw-viirs (02, one per satellite), uhi-raw-other (03).
"""
import json
from pathlib import Path

NB = Path(__file__).resolve().parents[1] / "notebooks"


def setup(name_expr):
    """name_expr: a Python expression for the dataset name, e.g. "'uhi-raw-other'" or "'uhi-raw-' + SENSOR"."""
    return f"""
import glob, os, shutil, sys
from pathlib import Path
hits = glob.glob('/kaggle/input/**/config/cities.yaml', recursive=True)
assert hits, 'Attach the urban-heat-india dataset: Add Input > Your Datasets'
REPO = Path('/kaggle/working/urban-heat-india')
shutil.copytree(Path(hits[0]).parents[1], REPO, dirs_exist_ok=True)
os.chdir(REPO); sys.path.insert(0, str(REPO))
!pip install -q earthengine-api geopandas rasterio pyyaml pyproj
from kaggle_secrets import UserSecretsClient
s = UserSecretsClient()
os.environ['EE_PROJECT'] = s.get_secret('EE_PROJECT'); os.environ['EE_KEY'] = s.get_secret('EE_KEY')
NAME = {name_expr}
OUT = '/kaggle/working/' + NAME
# Resume: copy what an earlier version of this dataset holds, so finished rows are skipped
prev = [Path(p).parent for p in glob.glob('/kaggle/input/' + NAME + '*/**/log.csv', recursive=True)]
if prev:
    shutil.copytree(prev[0], OUT, dirs_exist_ok=True); print('resuming from', prev[0])
"""


def head(title, out):
    return f"""# {title}

**Settings:** Accelerator **None** (CPU), Internet **On**. **Inputs:** `urban-heat-india`, plus your latest
`{out}` version if one exists. **Secrets:** `EE_PROJECT`, `EE_KEY` (attach both to this notebook).

Use **Save Version > Save & Run All**. When it ends, save `/kaggle/working/{out}` as a new version of the private
dataset **{out}**. If a run stops or rows fail, run it again with that newest version attached: finished rows are skipped."""


EYE = """
import numpy as np, matplotlib.pyplot as plt
from src.config import city_names
cities = city_names(include_test=True)
fig, axes = plt.subplots(2, len(cities), figsize=(2.6 * len(cities), 6))
for j, n in enumerate(cities):
    for i, (month, tag) in enumerate([('2019-04', 'clear'), ('2019-07', 'cloudy')]):
        a = np.load(f'{OUT}/lst/{SENSOR}_day/{n}/{month}.npz')
        share = np.isfinite(a['lst']).mean((1, 2))
        k = int(np.argmax(share)) if i == 0 else int(np.argmin(share))
        im = axes[i, j].imshow(a['lst'][k], cmap='inferno', vmin=20, vmax=50)
        axes[i, j].set_title(f"{n}\\n{tag} {a['dates'][k]} ({share[k]:.0%})", fontsize=8); axes[i, j].axis('off')
fig.colorbar(im, ax=axes, shrink=.6, label=f'{SENSOR} day LST (deg C)')
fig.savefig(f'{OUT}/eye_check.png', dpi=120); plt.show()
"""

BOOKS = {
    "01_catalogue_and_cost": [
        ("md", head("01: Phase 2 check: catalogue, cost, Hyderabad land mask", "uhi-raw-check")),
        ("py", setup("'uhi-raw-check'")),
        ("md", "## 1. Catalogue check\nPrints first date, last date, bands and scale of every ID. **Stops on any core mismatch:** send the table to Claude."),
        ("py", "!python -u scripts/run_phase2.py catalogue --out {OUT}"),
        ("md", "## 2. VIIRS scale check\nRaw `LST_1KM` should be Kelvin (about 280-340). If it is about 14,000-17,000 it is scaled; `src/download.py` handles both, this just confirms which."),
        ("py", """
import ee
from src import ee_io
ee_io.init_ee(os.environ['EE_PROJECT'], os.environ['EE_KEY'])
img = ee.ImageCollection('NASA/VIIRS/002/VNP21A1D').filterDate('2019-04-01', '2019-04-08').first()
pt = ee.Geometry.Point([72.88, 19.10]).buffer(20000)
print(img.select(['LST_1KM', 'QC', 'View_Time']).reduceRegion(ee.Reducer.percentile([5, 50, 95]), pt, 1000).getInfo())
"""),
        ("md", "## 3. Cost test: one year of Mumbai, all core data\nWrite down the wall time it prints, and the EECU-hours from the Cloud console (Earth Engine > Usage)."),
        ("py", "!python -u scripts/run_phase2.py cost --city mumbai --year 2019 --out {OUT}"),
        ("md", "## 4. Hyderabad final land mask (test-only city)"),
        ("py", "!python -u scripts/run_phase2.py landmask --cities hyderabad\nfor f in ('hyderabad.gpkg', 'summary.csv'):\n    shutil.copy(f'data/grids/{f}', OUT)"),
        ("md", "Send Claude: the catalogue table, the VIIRS numbers, the cost lines, and `hyderabad.gpkg` + `summary.csv` from the Output tab."),
    ],
    "02_download_lst": [
        ("md", head("02: Phase 2: daily land surface temperature, one satellite per run", "uhi-raw-<satellite>") +
         "\n\nRun this notebook **three times**, setting `SENSOR` to `aqua`, then `terra`, then `viirs`. Each run saves to its own "
         "dataset (`uhi-raw-aqua`, `uhi-raw-terra`, `uhi-raw-viirs`), because one Kaggle session keeps at most about 20 GB."),
        ("py", "SENSOR = 'aqua'   # 'aqua' (also downloads the official 8-day product), 'terra' or 'viirs'\nDATASETS = {'aqua': 'aqua aqua_8day', 'terra': 'terra', 'viirs': 'viirs_day viirs_night'}[SENSOR]"),
        ("py", setup("'uhi-raw-' + SENSOR")),
        ("py", "!python -u scripts/run_phase2.py download --datasets {DATASETS} --out {OUT}"),
        ("py", "!python -u scripts/run_phase2.py align --out {OUT}"),
        ("md", "## Check by eye: one clear and one cloudy day for every city"),
        ("py", EYE),
    ],
    "03_download_weather_surface": [
        ("md", head("03: Phase 2: weather, GFS forecasts, surface and slow layers", "uhi-raw-other")),
        ("py", setup("'uhi-raw-other'")),
        ("py", "!python -u scripts/run_phase2.py download --group static --out {OUT}"),
        ("py", "!python -u scripts/run_phase2.py download --group weather --out {OUT}"),
        ("py", "!python -u scripts/run_phase2.py download --group surface --out {OUT}"),
        ("py", "!python -u scripts/run_phase2.py align --out {OUT}"),
        ("py", """
import pandas as pd
log = pd.read_csv(f'{OUT}/log.csv')
log['dataset'] = log.key.str.split('|').str[1]
print(log.pivot_table(index='dataset', columns='status', values='key', aggfunc='count', fill_value=0))
print(log[log.status != 'done'][['key', 'error']].head(20).to_string(index=False))
"""),
    ],
}


def write(name, cells):
    nb = {"cells": [], "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                     "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    for i, (t, s) in enumerate(cells):
        c = {"cell_type": "markdown" if t == "md" else "code", "metadata": {}, "id": f"cell{i:02d}",
             "source": s.strip("\n").splitlines(True)}
        if t == "py":
            c.update(outputs=[], execution_count=None)
        nb["cells"].append(c)
    (NB / f"{name}.ipynb").write_text(json.dumps(nb, indent=1))
    print(name, len(cells), "cells")


if __name__ == "__main__":
    for k, v in BOOKS.items():
        write(k, v)
