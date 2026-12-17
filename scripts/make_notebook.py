"""Write notebooks/00_kaggle_setup_and_checks.ipynb from the cells below."""
import json
from pathlib import Path

C = []
md = lambda s: C.append(("markdown", s.strip("\n")))
py = lambda s: C.append(("code", s.strip("\n")))

md("""
# 00: Kaggle setup, Earth Engine check, Phase 1 finish

**Before you run:** in the right-hand panel set *Internet* to **On**. A GPU is not needed for this notebook, so leave the accelerator off and save your weekly GPU hours.

Add two secrets under *Add-ons > Secrets*:
- `EE_PROJECT`: your Google Cloud project ID
- `EE_KEY`: the whole contents of the service-account JSON key (optional; without it you sign in by browser, which does not work in *Save & Run All*)
""")
py("""
import glob, os, shutil, sys
from pathlib import Path
hits = glob.glob('/kaggle/input/**/config/cities.yaml', recursive=True)
assert hits, 'Attach the urban-heat-india dataset: Add Input > Your Datasets'
src = Path(hits[0]).parents[1]
REPO = Path('/kaggle/working/urban-heat-india')
shutil.copytree(src, REPO, dirs_exist_ok=True)
os.chdir(REPO); sys.path.insert(0, str(REPO))
print('repo ready at', REPO)
""")
py("""
!pip install -q earthengine-api geopandas rasterio pyyaml pyproj folium pytest
!python -m pytest -q
""")
md("## Sign in to Earth Engine")
py("""
from src import ee_io
project = key = None
try:
    from kaggle_secrets import UserSecretsClient
    s = UserSecretsClient()
    try: project = s.get_secret('EE_PROJECT')
    except Exception: print('secret EE_PROJECT not found')
    try: key = s.get_secret('EE_KEY')
    except Exception: print('secret EE_KEY not found, using browser sign-in')
except ImportError:
    pass
print('Earth Engine works:', ee_io.init_ee(project, key))
""")
py("""
import json, numpy as np, pandas as pd, geopandas as gpd, matplotlib.pyplot as plt, ee
from src.config import DATA, city, city_names
from src.grid import GridSpec
specs = {k: GridSpec(**v) for k, v in json.loads((DATA/'grids'/'specs.json').read_text()).items()}
cells = {n: gpd.read_file(DATA/'grids'/f'{n}.gpkg') for n in city_names()}
OUT = Path('/kaggle/working/phase1_out'); OUT.mkdir(exist_ok=True)
""")
md("## Check 1: one real MODIS composite on the Mumbai grid\nThe outline of the city should line up with the temperature pattern.")
py("""
img = ee.ImageCollection('MODIS/061/MYD11A2').filterDate('2023-04-01', '2023-04-30').first()
a = ee_io.read_image(ee_io.prep_modis(img, 'Day'), specs['mumbai'])
s = specs['mumbai']
fig, ax = plt.subplots(figsize=(5, 7))
im = ax.imshow(a['lst_day'], cmap='inferno', extent=[s.x0, s.x0+s.width*1000, s.y1-s.height*1000, s.y1])
from src.boundaries import load_boundary
gpd.GeoSeries([load_boundary('mumbai')]).boundary.plot(ax=ax, color='white', lw=1)
fig.colorbar(im, label='Aqua daytime LST (deg C)'); ax.set_axis_off(); plt.show()
print('valid share %.2f, range %.1f to %.1f deg C' % (np.isfinite(a['lst_day']).mean(), np.nanmin(a['lst_day']), np.nanmax(a['lst_day'])))
""")
md("## Finish Phase 1: land mask from JRC surface water")
py("""
rows = []
for n in city_names():
    wf = ee_io.jrc_water_fraction(specs[n])
    c = ee_io.refine_land(cells[n], wf)
    c.to_file(OUT/f'{n}.gpkg', driver='GPKG'); cells[n] = c
    rows.append({'city': n, 'land_interim': int(c.land_interim.sum()), 'land_final': int(c.land.sum()),
                 'changed': int((c.land != c.land_interim).sum()), 'city_cells_that_are_water': int((c.inside_city.astype(bool) & ~c.land).sum())})
print(pd.DataFrame(rows).to_string(index=False))
""")
md("## Check 2 (evidence for N1): how much of each city does Aqua actually see?")
py("""
vf = {}
for n in city_names():
    d = ee_io.valid_fraction(cells[n], 'MODIS/061/MYD11A2', 'Day', '2019-01-01', '2024-01-01')
    vf[n] = d.groupby(d.t.dt.month)['valid'].mean()
vf = pd.DataFrame(vf).T; vf.to_csv(OUT/'valid_fraction_by_month.csv')
fig, ax = plt.subplots(figsize=(9, 4))
im = ax.imshow(vf, vmin=0, vmax=1, cmap='viridis', aspect='auto')
ax.set_yticks(range(len(vf)), [city(n)['name'] for n in vf.index]); ax.set_xticks(range(12), list('JFMAMJJASOND'))
for i in range(len(vf)):
    for j in range(12):
        v = vf.iloc[i, j]; ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=8, color='black' if v > .6 else 'white')
fig.colorbar(im, label='Valid share of city cells'); fig.savefig(OUT/'valid_fraction.png', dpi=150, bbox_inches='tight'); plt.show()
""")
md("## Check 3 (design of N2): does the onshore wind reverse between day and night?\nIf it does, a daily or 8-day mean wind hides the sea breeze, and the feature must use wind at the satellite overpass hour.")
py("""
w = pd.DataFrame({n: ee_io.onshore_by_hour(cells[n], '2023-03-01', '2023-04-01') for n in ['mumbai', 'chennai', 'kolkata', 'pune', 'ahmedabad']})
w.to_csv(OUT/'onshore_by_hour.csv')
ax = w.rename(columns=lambda n: city(n)['name']).plot(figsize=(9, 4)); ax.axhline(0, color='black', lw=.8)
ax.set_xlabel('Local solar hour'); ax.set_ylabel('Onshore wind (m/s)'); ax.figure.savefig(OUT/'onshore_by_hour.png', dpi=150, bbox_inches='tight'); plt.show()
print(pd.DataFrame({'13h': w.loc[13], '01h': w.loc[1], 'daily mean': w.mean()}).round(2))
""")
md("## Save\nDownload `phase1_out.zip` from the *Output* tab and send it back in the chat, with any error text.")
py("""
shutil.make_archive('/kaggle/working/phase1_out', 'zip', OUT)
print(sorted(p.name for p in OUT.iterdir()))
""")

nb = {"cells": [{"cell_type": t, "metadata": {}, "source": s.splitlines(True),
                 **({"outputs": [], "execution_count": None} if t == "code" else {})} for t, s in C],
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"cell{i:02d}"
p = Path(__file__).resolve().parents[1] / "notebooks" / "00_kaggle_setup_and_checks.ipynb"
p.write_text(json.dumps(nb, indent=1))
print(p.name, len(C), "cells")
