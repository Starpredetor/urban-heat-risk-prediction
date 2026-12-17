Here is the full plan rebuilt so all **8 cities are included from day one**. Every phase runs over every city, and the code is written once as a loop over a city config.

# Multi-City Urban Heat Forecasting System for India: Complete Build Plan

**Title:** *Gap-Aware and Sea-Breeze-Informed Spatiotemporal Deep Learning for Probabilistic Urban Heat Forecasting Across Indian Cities*

**Duration:** 24 weeks · **Platform:** Google Colab, Google Earth Engine, GitHub, Streamlit

## The 8 cities

| City | Role | Type | Main monsoon cloud season | UTM EPSG |
|---|---|---|---|---|
| Greater Mumbai | Main case study | Coastal, organic | Jun–Sep (very heavy) | 32643 |
| Navi Mumbai | Main case study | Coastal, **planned** | Jun–Sep (very heavy) | 32643 |
| Kochi | Coastal comparison | Coastal, organic | Jun–Sep, plus Oct–Nov | 32643 |
| Chennai | Coastal, different monsoon | Coastal, organic | **Oct–Dec** (northeast monsoon) | 32644 |
| Kolkata | Coastal-deltaic | Near-coastal, organic | Jun–Sep | 32645 |
| Delhi | Inland control | Inland, semi-arid | Jul–Sep (light) | 32643 |
| Ahmedabad | Inland control | Inland, hot semi-arid | Jul–Sep (light) | 32643 |
| Pune | Inland, near Mumbai | Inland plateau | Jun–Sep (moderate) | 32643 |

This mix tests every novelty: different cloud seasons (N1), coastal vs inland (N2), planned vs organic and cross-climate transfer (N4).

## The 5 novelties

| Code | Novelty | One-line idea | Proven in |
|---|---|---|---|
| **N1** | Gap-aware forecasting | Learn from cloudy, incomplete data using mask channels and a quality-weighted masked loss instead of interpolating | Phase 9 |
| **N2** | Sea-breeze-informed attention | Coastal physics inputs + spatial attention; must help coastal cities, not inland ones, and align with onshore wind | Phase 10 |
| **N3** | Probabilistic hotspots | Run hotspot analysis on every ensemble member to get hotspot and transition probabilities | Phase 12 |
| **N4** | Cross-city, cross-climate transfer | Planned ↔ organic, coastal ↔ inland, leave-one-city-out, explained by domain shift | Phase 11 |
| **N5** | Joint day–night forecasting | Predict day and night together and compare their drivers | Phases 9, 13 |

Standard (not claimed as novel): Random Forest, LightGBM, SHAP, multi-horizon output, Landsat features.

## Repository structure (create in Week 1)
```
urban-heat-india/
├── config/cities.yaml          # one entry per city
├── src/                        # reusable code (fetch, preprocess, features, models, hotspots)
├── notebooks/                  # 00–16, one per phase
├── data/                       # small outputs only; big data lives in Drive
├── models/
├── app/                        # Streamlit dashboard
├── tests/                      # leakage and alignment tests
└── .github/workflows/
```

---

## Phase 0: Setup, literature and protocol (Weeks 1–2)

**Goal:** Working environment, confirmed novelty, fixed evaluation rules.

**What to do:**
1. **Accounts and tools:**
   - Google Cloud project → enable Earth Engine API → register for non-commercial Earth Engine use.
   - GitHub repo (structure above), Weights & Biases account, Drive folder `UrbanHeat/`.
   - In Colab: `pip install earthengine-api geemap xee xarray rioxarray zarr geopandas osmnx libpysal esda pymannkendall lightgbm shap captum`.
2. **Literature matrix** (spreadsheet): paper, cities, data, model, horizon, gap handling, uncertainty, transfer test, limitation. Target 50+ papers. Must include existing Mumbai/MMR heat studies, ConvLSTM LST forecasting, SA-ConvLSTM, LST gap filling, cross-city UHI transfer, emerging hotspot analysis.
3. **Novelty check:** for N1, N2, N3 find the 5 closest papers each, and write one sentence per paper on how yours differs. If one is already done, adjust its framing now.
4. **Research questions:**
   - RQ1 (N1): Does gap-aware training beat interpolate-then-train, and does the gain depend on each city's cloud season?
   - RQ2 (N2): Do coastal inputs and attention improve coastal cities but not inland ones, and does attention follow onshore wind?
   - RQ3 (N3): Are ensemble hotspot probabilities well calibrated?
   - RQ4 (N4): How does skill change across planned/organic and coastal/inland transfer, and does domain shift explain it?
   - RQ5 (N5): Do day and night LST differ in predictability and drivers across cities?
5. **Protocol document:** splits, baselines, metrics, 5 seeds per experiment, significance test. Freeze it.

**Outputs:** environment, literature matrix, novelty-gap table, RQs, protocol.
**Done when:** supervisor approves RQs and protocol.

---

## Phase 1: Boundaries, grids and city config (Week 3)

**Goal:** Identical, comparable 1 km grids for all 8 cities. **(Foundation for N4)**

**What to do:**
1. **Boundaries** (municipal corporation limits):
   - Greater Mumbai: MCGM wards from DataMeet GitHub, or OSM.
   - All others: OSM via `osmnx.geocode_to_gdf()`, e.g. "Navi Mumbai Municipal Corporation", "Greater Chennai Corporation", "Kolkata Municipal Corporation", "Pune Municipal Corporation", "Ahmedabad Municipal Corporation", "Kochi Municipal Corporation", "National Capital Territory of Delhi".
   - Check every boundary on a map. If OSM returns the wrong level (district vs corporation), pick the right relation manually.
   - Also collect **ward boundaries** where available (for dashboard rankings).
2. **Clean:** `make_valid`, dissolve, reproject to each city's UTM EPSG.
3. **Extent:** boundary + 10 km buffer (gives non-urban reference areas for SUHI).
4. **Grid:** 1 km cells, origin snapped to whole kilometres. Columns: `cell_id`, `city`, `inside_city`, `ward`.
5. **Masks:** land (JRC water occurrence < 50%), inside-city.
6. **Spatial blocks:** 4×4 km for spatial cross-validation.
7. **City config:**
```yaml
# config/cities.yaml
mumbai:      {epsg: 32643, coastal: true,  planned: false, monsoon: [6,7,8,9],   climate: Am}
navi_mumbai: {epsg: 32643, coastal: true,  planned: true,  monsoon: [6,7,8,9],   climate: Am}
kochi:       {epsg: 32643, coastal: true,  planned: false, monsoon: [6,7,8,9,10], climate: Am}
chennai:     {epsg: 32644, coastal: true,  planned: false, monsoon: [10,11,12],  climate: As}
kolkata:     {epsg: 32645, coastal: true,  planned: false, monsoon: [6,7,8,9],   climate: Aw}
delhi:       {epsg: 32643, coastal: false, planned: false, monsoon: [7,8,9],     climate: BSh}
ahmedabad:   {epsg: 32643, coastal: false, planned: false, monsoon: [7,8,9],     climate: BSh}
pune:        {epsg: 32643, coastal: false, planned: false, monsoon: [6,7,8,9],   climate: Aw}
```
   Treat Kolkata as "near-coastal" in analysis (it is ~100 km from the open sea, with tidal river influence). It is a useful middle case for N2.
8. Write `src/grid.py` with `build_grid(city)` so every later step just loops: `for city in cities: ...`

**Outputs:** `grids/{city}.gpkg`, `masks/{city}.tif`, `blocks/{city}.gpkg`, `cities.yaml`.
**Done when:** all 8 grids overlay correctly on a Folium satellite basemap.

---

## Phase 2: Data acquisition for all cities (Weeks 4–6)

**Goal:** Every dataset for every city, aligned to that city's grid.

**Datasets:**

| Dataset | GEE ID | What to take | Period |
|---|---|---|---|
| MODIS Terra LST | `MODIS/061/MOD11A2` | LST_Day/Night_1km, QC_Day/Night, view times | 2003–latest |
| MODIS Aqua LST | `MODIS/061/MYD11A2` | same | 2003–latest |
| Landsat 8/9 L2 | `LANDSAT/LC08/C02/T1_L2`, `LANDSAT/LC09/C02/T1_L2` | SR_B3–B6, ST_B10, QA_PIXEL | 2013–latest |
| Dynamic World | `GOOGLE/DYNAMICWORLD/V1` | class probabilities | 2015–latest |
| ESA WorldCover | `ESA/WorldCover/v200` | Map | 2021 |
| ERA5-Land daily | `ECMWF/ERA5_LAND/DAILY_AGGR` | 2 m temp, dewpoint, 10 m u/v wind, precipitation, soil moisture | 2003–latest |
| SRTM | `USGS/SRTMGL1_003` | elevation | static |
| GHSL | built surface, built height | built fraction, height | epochal |
| JRC water | `JRC/GSW1_4/GlobalSurfaceWater` | occurrence | static |

**How to do it:**

1. **MODIS preparation:**
```python
def prep_modis(img, period='Day'):
    qc  = img.select(f'QC_{period}')
    mandatory = qc.bitwiseAnd(3)             # 0 good, 1 other quality
    err = qc.rightShift(6).bitwiseAnd(3)     # 0: <=1 K, 1: <=2 K
    keep = mandatory.lte(1).And(err.lte(1))
    p = period.lower()
    lst = img.select(f'LST_{period}_1km').multiply(0.02).subtract(273.15)
    return (lst.updateMask(keep).rename(f'lst_{p}')
            .addBands(err.updateMask(keep).rename(f'err_{p}'))
            .addBands(img.select(f'{period}_view_time').multiply(0.1).rename(f'vt_{p}'))
            .copyProperties(img, ['system:time_start']))
```

2. **Landsat preparation:**
```python
def prep_landsat(img):
    qa = img.select('QA_PIXEL')
    clear = (qa.bitwiseAnd(1<<1).eq(0).And(qa.bitwiseAnd(1<<3).eq(0))
             .And(qa.bitwiseAnd(1<<4).eq(0)))
    sr = (img.select(['SR_B3','SR_B4','SR_B5','SR_B6'])
             .multiply(0.0000275).add(-0.2).rename(['green','red','nir','swir1']))
    st = img.select('ST_B10').multiply(0.00341802).add(149.0).subtract(273.15)
    out = ee.Image.cat([sr.normalizedDifference(['nir','red']).rename('ndvi'),
                        sr.normalizedDifference(['swir1','nir']).rename('ndbi'),
                        sr.normalizedDifference(['green','nir']).rename('ndwi'),
                        st.rename('lst_ls')])
    return out.updateMask(clear).copyProperties(img, ['system:time_start'])
```
   Aggregate to 1 km with `reduceResolution(ee.Reducer.mean(), maxPixels=1500)` and also export the clear-pixel fraction.

3. **Pull data straight into xarray with `xee`.** For city-sized areas this is much faster than Drive exports:
```python
import xarray as xr, ee
ic = ee.ImageCollection('MODIS/061/MOD11A2').filterDate('2003-01-01', '2026-12-31') \
       .map(lambda i: prep_modis(i, 'Day'))
ds = xr.open_dataset(ic, engine='ee', crs=f"EPSG:{cfg['epsg']}", scale=1000,
                     geometry=city_extent_ee)
ds.to_zarr(f'/content/drive/MyDrive/UrbanHeat/raw/{city}/modis_terra_day.zarr')
```
   Use the same `crs`, `scale` and `geometry` for every dataset of a city so everything aligns. If xee times out, fall back to `ee.batch.Export.image.toDrive` one year per task.

4. **Loop over cities and datasets**, writing a status log (`city, dataset, years, status`). Run the loop overnight in Colab with Drive mounted; re-run only failed entries.

5. **Alignment test** (`tests/test_alignment.py`): for each city, every dataset must have identical shape and coordinates.

**Outputs:** raw Zarr stores per city per dataset.
**Done when:** alignment test passes for all 8 cities.

---

## Phase 3: Preprocessing and data cubes (Weeks 7–8)

**Goal:** One analysis-ready cube per city. **(N1 channels built here)**

**What to do (per city):**
1. Merge everything into one xarray `Dataset` on the 8-day MODIS timeline, dimensions `(time, y, x)`.
2. Keep **four LST channels** separate: Terra day, Terra night, Aqua day, Aqua night.
3. **N1 quality channels** for each LST channel:
   - `obs_mask` (1 = valid, 0 = missing)
   - `days_since_valid` (capped at 120)
   - `qc_weight` (1.0 for ≤1 K, 0.6 for ≤2 K, 0 if missing)
   - Missing LST stays NaN. **Never interpolate in the main cube.** Create a separate interpolated copy only for the N1 comparison (variant A in Phase 9).
4. **Landsat → 8-day timeline:** most recent valid value at or before each date, plus `ls_age_days`.
5. **Dynamic World:** annual median probabilities; years before 2015 use 2015 values with a flag.
6. **ERA5:** average over each 8-day window; derive relative humidity (Magnus formula) and wind speed.
7. **Climatology (training years only):** per pixel, fit a 3-harmonic curve of LST vs day-of-year. **Anomaly = LST − climatology.** All models predict anomalies.
8. **Normalisation:** pooled mean/std over all cities' training data; save `scalers.json`.
9. **Quality report** across cities:
   - Monthly valid-observation fraction per city on one chart. This is your N1 motivation figure: Mumbai and Kochi crash Jun–Sep, Chennai Oct–Dec, Delhi and Ahmedabad stay high.
   - View-time drift for Terra and Aqua.
   - Landsat clear-scene counts per city per year.

**Outputs:** `cubes/{city}.zarr`, `climatology/{city}.nc`, `scalers.json`, quality report.
**Done when:** the cross-city valid-fraction chart exists and training-period anomalies have near-zero mean.

---

## Phase 4: Feature engineering (Week 9)

**Goal:** Complete input stack, including the N2 physics features.

| Group | Features |
|---|---|
| LST | 4 anomaly channels |
| Quality (N1) | obs_mask, days_since_valid, qc_weight, view time |
| Spectral | NDVI, NDBI, NDWI, ls_age_days |
| Land cover | Dynamic World fractions |
| Urban form | built fraction, built height |
| Coastal physics (N2) | distance to sea, distance to creek/mangrove/river, onshore wind, sea_breeze |
| Weather (up to *t* only) | air temp, RH, wind speed, precipitation, soil moisture |
| Temporal | DOY sin/cos; lags and rolling stats (RF only) |
| Static | elevation |
| Neighbourhood (RF only) | 3×3 and 5×5 mean/max of anomaly, NDVI, NDBI, water |

**N2: onshore wind.** For each cell, find the nearest open-sea coastline point (from the JRC mask, keeping only sea connected to the ocean): distance `d_km` and unit vector `(nx, ny)` from land toward sea.
```python
onshore = -(u * nx + v * ny)              # >0 means sea-to-land wind
sea_breeze = onshore * np.exp(-d_km / 20)  # test decay lengths 10, 20, 40 km
```
For Delhi, Ahmedabad and Pune, `d_km` is hundreds of kilometres, so `sea_breeze` ≈ 0. That makes them the natural **control group**. For Kolkata, decay will be partial (middle case).

**Outputs:** feature stack added to each cube.
**Done when:** sea_breeze maps for Mumbai and Chennai look physically sensible on onshore-wind days, and are ~0 for inland cities.

---

## Phase 5: Historical UHI atlas (Weeks 9–10)

**Goal:** Descriptive science for all cities, plus the historical hotspot baseline needed for N3.

**What to do (per city, then compare):**
1. **Seasonal maps**, day and night: pre-monsoon, monsoon, post-monsoon, winter. Use each city's own monsoon months from the config (Chennai's differs).
2. **SUHI:** urban = built fraction > 50% inside city; reference = buffer cells with built < 10%, not water, elevation within ±50 m, similar distance to coast. SUHI = urban mean − reference mean, per composite, day and night.
3. **Trends:** Mann-Kendall + Sen's slope per pixel; compare Terra vs Aqua to flag drift artefacts.
4. **Drivers:** partial correlations of anomaly with NDVI, NDBI, built fraction, distance to coast, controlling for season.
5. **Historical hotspots:** Getis-Ord Gi* (`esda`, queen contiguity, 999 permutations, FDR correction), per season per year.
6. **Hotspot classes** over three epochs (2003–2010, 2011–2018, 2019–latest): persistent, emerging, declining, intermittent, never.
7. **Cross-city comparison figures:** SUHI day vs night by city, coastal vs inland, planned (Navi Mumbai) vs organic.

**Outputs:** historical atlas for 8 cities, comparison figures.
**Done when:** you can write the descriptive results section.

---

## Phase 6: Datasets and splits (Week 10)

**Goal:** Leak-free, balanced datasets across cities.

**What to do:**
1. **Temporal splits** (same for all cities):
   - MODIS-only: train 2003–2018, validate 2019–2021, test 2022–latest.
   - With Landsat: train 2013–2020, validate 2021–2022, test 2023–latest.
2. **Spatial hold-out:** 20% of blocks per city, 1-cell buffer.
3. **Targets:** anomalies at t+1, t+2, t+3 (8, 16, 24 days); day and night.
4. **RF table:** rows = (city, cell, date), Parquet.
5. **ConvLSTM samples:** sequence length T = 8, random 16×16 crops for training, full grids for inference. Keep samples whose target has ≥30% valid land pixels.
6. **City balancing:** Delhi's grid is much bigger than Kochi's. Use a sampler that draws **equal numbers of crops per city** per epoch, so large cities don't dominate.
7. **Leakage test:** assert no input timestamp is later than *t*.

**Outputs:** datasets and split indices for all cities.
**Done when:** leakage test passes.

---

## Phase 7: Baselines (Week 11)

**Goal:** The bar to beat, per city.

**Models:** persistence, climatology, damped persistence (α^h × last anomaly), Random Forest, LightGBM. RF ablation with vs without neighbourhood features.

**Metrics everywhere:** MAE, RMSE, R² per horizon × day/night × season × city; **skill score = 1 − RMSE_model / RMSE_climatology** (headline); error maps.

**Outputs:** baseline table for 8 cities.
**Done when:** you know the damped-persistence skill for every city.

---

## Phase 8: Model code (Week 12)

**Goal:** Write and test the model once, before running experiments.

```python
import torch, torch.nn as nn

class ConvLSTMCell(nn.Module):
    def __init__(self, cin, ch, k=3):
        super().__init__()
        self.ch = ch
        self.conv = nn.Conv2d(cin + ch, 4 * ch, k, padding=k // 2)
    def forward(self, x, h, c):
        i, f, o, g = torch.chunk(self.conv(torch.cat([x, h], 1)), 4, 1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        return torch.sigmoid(o) * torch.tanh(c), c

class SpatialAttention(nn.Module):              # used for N2
    def __init__(self, k=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, k, padding=k // 2)
    def forward(self, f):
        a = torch.cat([f.mean(1, keepdim=True), f.amax(1, keepdim=True)], 1)
        self.last_map = torch.sigmoid(self.conv(a))
        return f * self.last_map

class HeatNet(nn.Module):
    def __init__(self, cin, ch=32, n_out=6, use_att=False):
        super().__init__()
        self.c1, self.c2 = ConvLSTMCell(cin, ch), ConvLSTMCell(ch, ch)
        self.bn, self.drop = nn.BatchNorm2d(ch), nn.Dropout2d(0.3)
        self.att = SpatialAttention() if use_att else None
        self.head = nn.Conv2d(ch, n_out, 1)     # 3 horizons x (day, night) = N5
    def forward(self, x):                       # (B, T, C, H, W)
        B, T, _, H, W = x.shape
        h1 = c1 = h2 = c2 = x.new_zeros(B, self.c1.ch, H, W)
        for t in range(T):
            h1, c1 = self.c1(x[:, t], h1, c1)
            h2, c2 = self.c2(self.drop(self.bn(h1)), h2, c2)
        return self.head(self.att(h2) if self.att else h2)

def masked_huber(pred, target, valid, qc_w, delta=1.0):   # N1 loss
    w = valid * qc_w
    err = nn.functional.huber_loss(pred, torch.nan_to_num(target),
                                   reduction='none', delta=delta)
    return (err * w).sum() / w.sum().clamp(min=1.0)
```

**Training settings:** Adam lr 1e-3, weight decay 1e-4, batch 8, max 100 epochs, early stopping (patience 10) on validation skill, gradient clipping 1.0, 5 seeds, all logged to W&B.

**Sanity test:** overfit one small batch to near-zero loss, then train briefly on Mumbai to check the loss falls.

**Done when:** sanity tests pass.

---

## Phase 9: Gap-aware day–night forecasting (N1 + N5) (Weeks 13–14)

**Goal:** Prove N1, and run the N5 day–night analysis.

**Train on all 8 cities jointly** (balanced sampler), evaluate per city.

**N1 experiment:**

| Variant | Gap handling | Loss |
|---|---|---|
| A (prior-work style) | interpolated inputs and targets | plain MSE |
| B | zero-fill + obs_mask | masked |
| C (**proposed**) | B + days_since_valid | QC-weighted masked Huber |

**How to prove N1:**
1. Skill per city per season.
2. **Post-monsoon test:** the first 3 composites after each city's monsoon ends (from `cities.yaml`). This is where gap handling matters most.
3. **Cloud-regime plot:** x-axis = city's mean missing fraction, y-axis = skill gain of C over A. If the gain grows with cloudiness (Mumbai/Kochi large, Delhi small), that is strong evidence.
4. **Chennai check:** its gain should appear in Oct–Dec, not Jun–Sep. That shows the model responds to actual cloud, not calendar.

**N5 analysis:**
- Day vs night skill per city.
- Joint model vs separate day-only and night-only models.

**Outputs:** N1 tables and plots, day–night comparison.
**Done when:** RQ1 and the predictability half of RQ5 are answered.

---

## Phase 10: Sea-breeze-informed attention (N2) (Week 15)

**Goal:** Prove the coastal physics and attention contribution.

**Ablation** (all with N1 variant C, all cities, 5 seeds):

| Model | Coastal inputs | Attention |
|---|---|---|
| M0 | ✗ | ✗ |
| M1 | ✓ | ✗ |
| M2 | ✗ | ✓ |
| M3 (**proposed**) | ✓ | ✓ |

**How to prove N2:**
1. **Coastal vs inland contrast:** gain of M3 over M0 should be positive for Mumbai, Navi Mumbai, Kochi, Chennai; intermediate for Kolkata; near zero for Delhi, Ahmedabad, Pune. Grouped bar chart.
2. **Attention follows the wind:** for coastal cities, average attention maps separately for onshore and offshore wind composites. Quantify: correlation between attention and `exp(-d/20)` on onshore days vs offshore days. A higher correlation on onshore days supports N2.
3. **Sensitivity:** coastal decay length 10/20/40 km; kernel 3×3 vs 5×5.

**Outputs:** ablation table, coastal/inland chart, attention composites.
**Done when:** RQ2 is answered with numbers.

---

## Phase 11: Landsat fusion and cross-city transfer (N4) (Weeks 16–17)

**A. Landsat fusion (2013 onward, standard component):**

| Exp | Inputs |
|---|---|
| F1 | MODIS LST + quality + weather |
| F2 | + NDVI |
| F3 | + NDBI, NDWI |
| F4 | + land cover + urban form + coastal |

Plus matched clear-sky Landsat (~10:30) vs Terra day LST comparison by land-cover class, per city.

**B. Transfer experiments (N4):**

| # | Train | Test | Question |
|---|---|---|---|
| T1 | each city alone | same city, held-out blocks | in-domain reference |
| T2 | Greater Mumbai | Navi Mumbai | organic → planned |
| T3 | Navi Mumbai | Greater Mumbai | planned → organic |
| T4 | coastal cities | each inland city | coastal → inland |
| T5 | inland cities | each coastal city | inland → coastal |
| T6 | 7 cities | the 8th (repeat ×8) | leave-one-city-out |
| T7 | T2–T6 + fine-tune on 10% / 25% of target | target | data-efficient adaptation |

**Fine-tuning:** freeze ConvLSTM layers, train attention + head for a few epochs; then optionally unfreeze all with lr 1e-4.

**Explain transfer:** compute domain shift between each city pair (Wasserstein distance on built fraction, NDVI, distance to coast, climatology mean, cloud fraction). Plot transfer skill vs shift. A clear negative relationship is a strong finding.

**Outputs:** fusion table, 8×8 transfer heatmap, skill-vs-shift plot.
**Done when:** RQ4 is answered.

---

## Phase 12: Uncertainty and probabilistic hotspots (N3) (Week 18)

**Goal:** Hotspot probability maps for every city.

**What to do:**
1. **Ensemble:** 5 seeds of M3 × 10 MC-dropout passes = 50 members.
2. **Calibration:** 80% interval coverage, CRPS, reliability diagram per city. If intervals are too narrow, scale the spread using validation data.
3. **Hotspot probability per member:**
```python
import numpy as np
from esda.getisord import G_Local

def hotspot_probability(members, w, alpha=0.05):
    hot = []
    for y in members:                       # y: predicted LST for land cells
        g = G_Local(y, w, star=True, permutations=999)
        p = np.sort(g.p_sim); k = np.arange(1, len(p) + 1)
        ok = p <= alpha * k / len(p)        # Benjamini–Hochberg FDR
        thr = p[ok].max() if ok.any() else 0
        hot.append((g.Zs > 0) & (g.p_sim <= thr))
    return np.mean(hot, axis=0)
```
4. **Transition probabilities** using each cell's historical class (same season, last 5 years):
   - P(persistent) = historically hot × P(hot)
   - P(emerging) = historically not hot × P(hot)
   - P(declining) = historically hot × (1 − P(hot))
5. **Validate:** compute Gi* on the observed test-period maps; score probabilities with Brier score and reliability diagrams; compare with a deterministic single-model hotspot map.

**Outputs:** uncertainty, hotspot probability and transition maps for 8 cities; calibration results.
**Done when:** RQ3 is answered.

---

## Phase 13: Explainability (Week 19)

**What to do:**
1. **SHAP** on LightGBM: global, then per city, season, horizon, day vs night.
2. **Integrated Gradients** (Captum) on M3: channel importance per city.
3. **Occlusion** of spatial blocks.
4. **Comparisons to report:**
   - Day vs night drivers (N5).
   - Coastal vs inland drivers: sea-breeze channels should matter only in coastal cities (N2).
   - Planned vs organic: Navi Mumbai vs Greater Mumbai drivers (N4).
   - Horizon 1 vs 3: persistence should weaken, weather and land cover strengthen.
5. Aggregate to **wards** wherever ward boundaries exist.

**Outputs:** explanation figures and ward-level driver maps.
**Done when:** the driver half of RQ5 is answered.

---

## Phase 14: Final evaluation (Week 20)

**What to do:**
1. **Master table:** model × horizon × day/night × season × city, mean ± std over 5 seeds.
2. **Significance:** month-block bootstrap 95% CIs on RMSE differences (M3 vs best baseline); Diebold-Mariano test per city.
3. **N1 robustness:** hide 10/30/50% of inputs; plot skill degradation for variants A, B, C.
4. **Failure analysis:** extreme heat events, post-monsoon onset, worst cities.
5. **Optional:** 30 m downscaling for Mumbai only, validated against held-out Landsat scenes.

**Outputs:** final figures and tables.
**Done when:** every RQ has a quantitative answer with confidence intervals.

---

## Phase 15: Production pipeline (Week 21)

**Goal:** Automatic forecast updates for all 8 cities.

**What to do:**
1. Move notebook code into `src/` functions; everything takes `city` as an argument.
2. Export M3 ensemble as TorchScript; save scalers and climatologies.
3. `src/run_update.py`: for each city → fetch latest MODIS + ERA5 via `xee` → build inputs → run 50-member ensemble → forecasts, uncertainty, hotspot and transition probabilities → write COGs + ward stats (GeoParquet) to `data/live/{city}/`.
4. **GEE service account:** create in Google Cloud, register with Earth Engine, save the key as GitHub secret `GEE_KEY`.
5. **GitHub Actions**, every 8 days:
```yaml
name: update-forecasts
on:
  schedule: [{cron: "0 2 */8 * *"}]
  workflow_dispatch:
jobs:
  run:
    runs-on: ubuntu-latest
    timeout-minutes: 120
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: {python-version: "3.11"}
      - run: pip install -r requirements.txt
      - run: echo '${{ secrets.GEE_KEY }}' > key.json
      - run: python src/run_update.py --key key.json --cities all
      - run: |
          git config user.name bot
          git config user.email bot@users.noreply.github.com
          git add data/live && git commit -m "forecast update" || true
          git push
```
   If committing rasters to Git becomes heavy, push outputs to a Hugging Face dataset repo instead.

MODIS composites arrive a few days after each period, so forecasts are relative to the latest available composite. Show that date on the dashboard.

**Done when:** a manual workflow run updates all 8 cities.

---

## Phase 16: GIS dashboard (Weeks 22–23)

**Stack:** Streamlit + leafmap + Plotly, hosted on Streamlit Community Cloud or Hugging Face Spaces. The app only reads precomputed files.

**Pages:**
1. **India overview:** map with all 8 cities as markers coloured by current forecast heat-risk level; click to open a city.
2. **City overview:** latest observed LST, data and forecast dates, hottest wards, SUHI today vs historical average.
3. **Historical explorer:** year/season slider, day/night toggle, LST, SUHI, NDVI, built layers; click a cell for its time series.
4. **Forecast:** H1/H2/H3 maps, day/night toggle, forecast and uncertainty side by side.
5. **Heat risk (N3):** hotspot probability, transition probabilities, ward ranking table, downloads.
6. **Sea breeze (N2):** onshore wind and coastal influence layers, attention composites (onshore vs offshore), coastal vs inland chart.
7. **City comparison (N4):** SUHI and skill across cities, transfer heatmap, planned vs organic panel.
8. **Drivers (N5):** SHAP/IG charts, day vs night, city filter.
9. **Model performance (N1):** skill vs baselines, gap-aware comparison by season and city, calibration.
10. **About and limitations:** data sources, forecast meaning (8–24 days), 1 km resolution, LST ≠ air temperature, sensor caveats, citation.

**Tips:** `st.cache_data` on all reads; fixed colour scales across cities (e.g., 20–50 °C) so maps are comparable; download button on each map.

**Done when:** a non-expert can open the link on a phone and find heat risk for their city and ward.

---

## Phase 17: Paper and documentation (Week 24)

1. **Paper:** introduction (gap: cloudy, coastal, monsoon cities) → data and 8 cities → methods (N1–N3 in detail, N4–N5 as design) → results by RQ → discussion including negative results → limitations.
2. **Reproducibility:** pinned requirements, seeds, README with one command per figure, model card.
3. **Target journals:** *Urban Climate*, *Sustainable Cities and Society*, *IEEE JSTARS*, *Remote Sensing*, or *Remote Sensing of Environment* if results are strong.

---

## Timeline

| Weeks | Phase |
|---|---|
| 1–2 | 0. Setup, literature, novelty check, protocol |
| 3 | 1. Boundaries, grids, city config |
| 4–6 | 2. Data acquisition (all cities) |
| 7–8 | 3. Preprocessing and cubes (N1 channels) |
| 9 | 4. Features (N2 physics) |
| 9–10 | 5. Historical UHI atlas |
| 10 | 6. Datasets and splits |
| 11 | 7. Baselines |
| 12 | 8. Model code and sanity tests |
| 13–14 | 9. Gap-aware day–night model (**N1, N5**) |
| 15 | 10. Sea-breeze attention (**N2**) |
| 16–17 | 11. Fusion and transfer (**N4**) |
| 18 | 12. Probabilistic hotspots (**N3**) |
| 19 | 13. Explainability |
| 20 | 14. Final evaluation |
| 21 | 15. Production pipeline |
| 22–23 | 16. GIS dashboard |
| 24 | 17. Paper and documentation |

## Working rules for multiple cities
- **Write once, loop always:** every function takes `city`; never copy notebooks per city.
- **Test on Mumbai first within each phase,** then run the loop for all 8. This catches bugs cheaply without delaying the other cities.
- **Same rules for every city:** same splits, same metrics, same seeds.
- **Report per city and pooled,** never pooled only.

## Risks and fallbacks

| Risk | Fallback |
|---|---|
| A novelty is already published | Reframe in Phase 0; the others still carry the project |
| GEE/xee slow for big cities (Delhi) | Export one year per task to Drive |
| Too few valid samples in monsoon | T = 6, relax target validity to 20% |
| Overfitting | Hidden size 16, more dropout, more crops |
| Attention doesn't follow wind | Report as negative result; N2 becomes "coastal features help coastal cities only" |
| MODIS stops delivering | Use VIIRS LST for the live pipeline; keep MODIS for training |
| Running out of time | Drop 30 m downscaling, then drop Kolkata and Ahmedabad (6 cities still covers every novelty) |

## Deliverables checklist
- [ ] Literature matrix, novelty-gap table, protocol
- [ ] Grids, masks, cubes for 8 cities
- [ ] Historical UHI atlas with cross-city comparison
- [ ] Baselines for every city
- [ ] N1 gap-aware results with cloud-regime analysis
- [ ] N2 ablation, coastal vs inland contrast, attention–wind analysis
- [ ] N3 hotspot probability maps with calibration
- [ ] N4 8×8 transfer matrix and domain-shift analysis
- [ ] N5 day–night comparison
- [ ] Explainability results
- [ ] Automated update pipeline
- [ ] Live multi-city GIS dashboard
- [ ] Paper, repository, documentation

**Your first three tasks this week:**
1. Set up the Earth Engine project, GitHub repo and Colab environment.
2. Start the literature matrix and the N1–N3 novelty search.
3. Get all 8 city boundaries and check them on a map.

Bring me your results or errors at the end of each phase and we'll move to the next one together.