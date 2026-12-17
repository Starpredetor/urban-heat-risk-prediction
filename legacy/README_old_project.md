# Urban Heat Risk Prediction

A multi-source satellite and deep-learning pipeline for urban heat. It maps how land-surface temperature (LST) has changed across a city since 2001 and finds persistent hotspots. It relates heat to vegetation, built-up area, water and weather, and uses a **ConvLSTM** model to forecast near-term LST maps and future hot areas.

> Research project, Ramrao Adik Institute of Technology (D.Y. Patil University), Navi Mumbai.
> The full specification is in [`SRS_Urban_Heat_Risk_Mapping.md`](SRS_Urban_Heat_Risk_Mapping.md).

---

## Contents
- [Study areas](#study-areas)
- [Objectives](#objectives)
- [What is predicted (and what is not)](#what-is-predicted-and-what-is-not)
- [Data sources](#data-sources)
- [Pipeline: the twelve phases](#pipeline-the-twelve-phases)
- [Results so far](#results-so-far)
- [Repository layout](#repository-layout)
- [Setup](#setup)
- [Running the pipeline](#running-the-pipeline)
- [Testing](#testing)
- [Limitations](#limitations)
- [License](#license)

---

## Study areas
The pipeline is built around city boundary polygons and a shared 1 km grid. Nothing in the method is specific to one city. The current study covers two neighbouring but contrasting regions:

- **Mumbai**: the Greater Mumbai municipal region, a dense, long-established city.
- **Navi Mumbai**: a younger, planned city with more vegetation and open land.

Using two cities allows a comparison between them and a test of whether a model trained on one city transfers to the other (Phase 8).

Cities are listed in `src/urban_heat/config.py` (`CITIES`, projected CRS `EPSG:32643`, UTM 43N), and each city's boundary GeoJSON is built in Phase 1. Extending the study to another city also means updating the city IDs and labels that are currently fixed in `preprocessing.py` (`CITY_IDS`), `acquisition.py` (`BOTH_CITIES`), `experiments.py` (`TRAIN_SETS`) and `plotting.py` (`CITY_STYLE`). After that, re-run the pipeline from Phase 2.

## Objectives
1. **Historical urban heat analysis.** Temperature maps for each city, persistent hotspots, and change over the years.
2. **Environmental factor analysis.** How vegetation (NDVI), built-up area (NDBI), water (NDWI), land cover and weather relate to LST.
3. **Future heat prediction.** A ConvLSTM that learns spatiotemporal temperature patterns and predicts upcoming LST maps.
4. **Interactive dashboard.** Pick a city, browse historical heat maps, predicted maps and hotspots.

**Research contribution:** the combination of two-region prediction, multi-source data fusion (satellite LST, spectral indices, land cover, reanalysis weather), spatiotemporal deep learning, cross-city generalisation experiments, and future-hotspot identification. ConvLSTM by itself is not the novelty.

## What is predicted (and what is not)
**Target:** daytime MODIS MOD11A2 LST on a 1 km grid for the **next 1–3 eight-day composites (8, 16, 24 days ahead)**, given the preceding 12 composites.

- Satellite LST is surface temperature, **not** air temperature and not a person's heat exposure.
- Predictions are validated against later observed MODIS LST.
- This is a near-term forecast, not a long-range climate projection.

## Data sources
All free, all accessed through the Google Earth Engine Python API and stored locally.

| Dataset | Period | Resolution | Used for |
|---|---|---|---|
| NASA MODIS MOD11A2 v6.1 | 2001–2025 | 1 km, 8-day | Main LST time series (model target) |
| Landsat 8/9 Collection 2 Level-2 | 2013–2025 | 30 m grid (thermal 100 m native) | Detailed temperature maps; NDVI / NDBI / NDWI |
| ESA WorldCover | 2020, 2021 | 10 m | Land-cover classes (built-up, vegetation, water, other) |
| Copernicus ERA5-Land | 2001–2025 | ~9 km | Air temperature, dewpoint, skin temperature, wind |
| SRTM | static | 30 m | Elevation |

## Pipeline: the twelve phases
Every phase exists both as a notebook (for exploration and figures) and, where heavy, as a script that calls the same code in `src/urban_heat/`.

| # | Phase | Notebook / script | Main outputs | Status |
|---|---|---|---|---|
| 1 | **Study areas** — official boundaries, CRS check, geometry repair, shared 1 km grid | `01_study_area.ipynb` | `data/boundaries/*.geojson`, `data/grids.json` | Done |
| 2 | **Data acquisition** — parallel, resumable Earth Engine downloads + CSV catalogue | `02_data_acquisition.ipynb`, `scripts/download_data.py` | `data/raw/`, `data/catalog.csv` | Done |
| 3 | **Preprocessing** — MODIS QC masking, scale factors, °C conversion, clipping, reprojection to a common grid (GPU-accelerated Landsat masking) | `03_preprocessing.ipynb`, `scripts/preprocess_data.py` | `data/processed/` | Done |
| 4 | **Feature engineering** — NDVI/NDBI/NDWI, land-cover shares per 1 km cell, elevation, distance to water, ERA5 weather | `04_feature_engineering.ipynb`, `scripts/build_features.py` | `data/processed/features/` | Done |
| 5 | **Historical analysis** — March–May LST maps 2001–2025, Landsat detail maps, hotspot frequency, per-decade trend, LST vs NDVI/NDBI/land cover, city comparison | `05_historical_analysis.ipynb`, `scripts/historical_analysis.py` | `outputs/historical_maps/`, `outputs/charts/fig5_*` | Done |
| 6 | **Random Forest baseline** — XGBoost random-forest mode on GPU, time-split by whole years | `06_random_forest.ipynb`, `scripts/train_random_forest.py` | `outputs/evaluation/random_forest_report.md` | Done |
| 7 | **ConvLSTM** — sliding 12-step windows, 10 input channels, 3-step output, compared with RF and persistence | `07_sequence_preparation.ipynb`, `08_convlstm_training.ipynb`, `09_prediction_evaluation.ipynb`, `scripts/build_sequences.py`, `scripts/train_convlstm.py` | `outputs/evaluation/convlstm_report.md`, `outputs/predicted_maps/` | Done |
| 8 | **Two-city experiments** — per-city models, joint model, cross-city transfer (Mumbai→Navi Mumbai and reverse) | `10_city_comparison.ipynb`, `scripts/city_experiments.py` | `outputs/evaluation/city_experiments*` | Code ready, results pending |
| 9 | **Future prediction & hotspots** — 8/16/24-day maps, relative hotspot categories, ΔLST = LST_pred − LST_latest | — | — | Planned |
| 10 | **Streamlit dashboard** — Overview, Historical, Environmental, Prediction, City Comparison, Model Evaluation pages (loads precomputed outputs only) | `dashboard/app.py` | — | Planned |
| 11 | **Testing & validation** — leakage, alignment, transfer tests; ablation (LST only → +vegetation → +built-up +weather) | `tests/` | — | Partly (unit tests per phase) |
| 12 | **Documentation & IP** — methodology, formulas, configs, results | this README, SRS | — | Ongoing |

### Key methods
- **Indices:** NDVI = (NIR − Red)/(NIR + Red); NDBI = (SWIR1 − NIR)/(SWIR1 + NIR); NDWI = (Green − NIR)/(Green + NIR).
- **Landsat C2 scaling:** ST_C = DN × 0.00341802 + 149 − 273.15; SR = DN × 0.0000275 − 0.2, with official QA masks.
- **No leakage:** train/validation/test are split by whole years (train 2001–2019, validation 2020–2022, test 2023–2025 for ConvLSTM; RF uses 2014–2019 for training because it needs Landsat features). Neighbouring pixels of one composite never fall into different sets, and no window sees data later than its target.
- **ConvLSTM:** 2 layers (hidden 32, 32), kernel 3, PyTorch on CUDA. Input channels: `lst`, `lst_valid`, `share_vegetation`, `share_built_up`, `air_temp_2m_c`, `dewpoint_2m_c`, `skin_temp_c`, `wind_speed_10m_ms`, `season_sin`, `season_cos`. Cloudy pixels are masked out of the loss, not gap-filled.

## Results so far
Test years 2023–2025, identical samples for every model in a row group (from `outputs/evaluation/convlstm_vs_baselines.csv`):

| Horizon | Model | MAE (°C) | RMSE (°C) | R² |
|---|---|---|---|---|
| 8 days | **ConvLSTM** | 1.52 | 2.08 | 0.648 |
| 8 days | Random Forest | 1.46 | 1.96 | 0.688 |
| 8 days | Persistence | 1.62 | 2.37 | 0.546 |
| 16 days | **ConvLSTM** | 1.67 | 2.27 | 0.590 |
| 16 days | Persistence | 2.01 | 2.78 | 0.386 |
| 24 days | **ConvLSTM** | 1.79 | 2.39 | 0.554 |
| 24 days | Persistence | 2.31 | 3.13 | 0.236 |

Takeaways:
- At 8 days the Random Forest is slightly better than ConvLSTM — but it uses the *same-period* weather, which a true forecast would not have. The RF is a nowcasting baseline, so it is only scored at horizon 1.
- ConvLSTM beats persistence at every horizon, and the gap widens with lead time (RMSE −12 % at 8 days, −24 % at 24 days).
- Errors are largest in the monsoon (June–September, few clear-sky observations) and in 2025; the model runs about +0.7 °C warm on average.

Full breakdowns by city, year and season: [`convlstm_report.md`](outputs/evaluation/convlstm_report.md), [`random_forest_report.md`](outputs/evaluation/random_forest_report.md). Figures are in `outputs/charts/` (named `fig<phase>_<n>_*.png`).

## Repository layout
```
data/                     (git-ignored) boundaries, raw downloads, processed rasters, sequences
models/                   (git-ignored) random_forest/, convlstm/
notebooks/                01–10, one per pipeline step
outputs/
  charts/                 all figures
  evaluation/             metrics CSVs, reports, error-by-cell GeoTIFFs
  historical_maps/        MODIS/Landsat LST GeoTIFFs, hotspot frequency, trend, relative change
  predicted_maps/         example ConvLSTM forecast GeoTIFFs
scripts/                  command-line entry points for the heavy phases
src/urban_heat/           shared library
  config.py               paths, years, grid, Earth Engine project
  boundaries.py, grid.py  Phase 1
  acquisition.py          Phase 2
  modis_qc.py, preprocessing.py   Phase 3
  features.py             Phase 4
  analysis.py, plotting.py        Phase 5
  baseline.py             Phase 6
  sequences.py, convlstm.py       Phase 7
  experiments.py          Phase 8
  device.py, logs.py      GPU selection, logging
tests/                    test_phase1.py … test_phase8.py
SRS_Urban_Heat_Risk_Mapping.md    requirements specification
```

## Setup
Requirements: Windows, Python 3.12, an NVIDIA GPU (developed on an RTX 4060, 8 GB; CPU works but is slow), and a Google Earth Engine account for Phase 2.

With **uv** (uses `pyproject.toml` / `uv.lock`, pulls CUDA PyTorch automatically):
```bash
uv sync
```

Or with **pip**:
```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Earth Engine (only needed for downloading):
```bash
earthengine authenticate
# use your own Cloud project:
set EE_PROJECT=your-gcp-project-id      # PowerShell: $env:EE_PROJECT="your-gcp-project-id"
```

Set `URBAN_HEAT_DEVICE=cpu` to force CPU processing.

## Running the pipeline
Run the steps in order. Each script logs to `outputs/logs/` and skips finished files, so interrupted runs resume safely.

```bash
# Phase 1: run notebooks/01_study_area.ipynb (boundaries + grid)
python scripts/download_data.py             # Phase 2  (--datasets, --years, --workers available)
python scripts/preprocess_data.py           # Phase 3
python scripts/build_features.py            # Phase 4
python scripts/historical_analysis.py       # Phase 5  (figures: notebook 05)
python scripts/train_random_forest.py       # Phase 6
python scripts/build_sequences.py           # Phase 7, step 1
python scripts/train_convlstm.py            # Phase 7, steps 2–3
python scripts/city_experiments.py          # Phase 8
```

The notebooks run the same code and draw the figures saved in `outputs/charts/`.

## Testing
```bash
pytest
```
One test module per phase (`tests/test_phase1.py` … `test_phase8.py`) covering geometry, QC masking and scaling, grid alignment, feature formulas, time-split leakage, sequence windows and model shapes.

## Limitations
- MODIS LST is cloud-limited; monsoon months have few valid pixels and the highest errors.
- ERA5-Land (~9 km) is broad weather context, not neighbourhood-scale weather.
- Landsat thermal is 100 m native; the 30 m product is resampled, not true 30 m detail.
- Predicted hotspots are model outputs, not confirmed future events.

## License
GNU General Public License v3.0 — see [`LICENSE`](LICENSE).
