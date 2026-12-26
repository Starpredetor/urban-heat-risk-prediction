# Urban Heat India

Gap-aware, sea-breeze-informed, probabilistic forecasting of land surface temperature (LST) on a 1 km grid
for 8 Indian cities, 8/16/24 days ahead, day and night, turned into calibrated ward-level hotspot probabilities.
Private until IP is filed (see `docs/IPR.md`).

**Governing documents** (in priority order):
1. `docs/spec/Urban Heat India master implementation plan.docx` (17 Dec 2026): phases 0-17, exact recipes 1-5.
2. `docs/PROTOCOL.md` v2: splits, variants, metrics. Freeze after supervisor approval.
3. `docs/DECISIONS.md`: dated decisions that override earlier plans.
4. `docs/spec/SRS_v2_build_plan.md` (11 Dec): earlier build plan; where it differs, the docx wins.

    pip install -e ".[app,explain,maps,dev]"                    # GPU: install torch from pytorch.org first
    pytest -q -m "not slow"                                     # fast tests; plain `pytest -q` also trains tiny models
    ruff check .                                                # lint; both run on every push (.github/workflows/tests.yml)
    python scripts/build_grids.py                               # grids, masks, blocks, ward weights
    python scripts/run_train.py --config config/experiments/smoke.yaml --synthetic   # training speed test

## Status (25 Dec 2026)

| Phase | State |
|---|---|
| 0 Setup, protocol, IPR | Drafted. Supervisor approval and IPR meeting pending |
| 1 Boundaries and grids | **Done.** Final JRC land mask merged (17 Dec) |
| 2 Download | **Done** for Mumbai, Kochi, Kolkata (all sources); Aqua also for Navi Mumbai and Chennai |
| 3-4, 6 Cubes, features, splits | **Done** (`src/urban_heat/data/cube.py`, `scripts/build_cubes.py`; leakage tests in `tests/test_cube.py`) |
| 5 Historical atlas | **Code done** (`scripts/run_atlas.py`) |
| 7 Baselines | **Done** (`scripts/run_baselines.py`) |
| 8 Model and training | **Done**: `main3` (Mumbai, Kochi, Kolkata; M4, Track B), 3 seeds trained on the laptop |
| 9-10 Ablations (N1, N2) | Interim run done: D, E, M1-M5, 3 seeds (`scripts/run_ablation.py`, `docs/RESULTS.md`). Both mechanisms are still being developed. A-C need gap-filled cubes |
| 11 Fusion, transfer | Not run |
| 12 Hotspot probabilities (N3) | **Done**, with 2021 calibration (`scripts/run_hotspots.py`) |
| 13 Explanations | **Code done** (`scripts/run_explain.py`) |
| 14 Final test | **Done once**: HeatNet +0.046, LightGBM +0.051 (tied), damped persistence +0.028 (`runs/test_main3.json`) |
| 15 Live update | **Done**, local (`scripts/run_update.py`) |
| 16 Dashboard | **Done** (`streamlit run app/streamlit_app.py`) |
| 17 Report | Draft numbers in `docs/RESULTS.md` (`scripts/make_results.py`) |

See `docs/TRAINING.md` for how and where training runs.

## Layout (from the master plan)

| Path | Holds |
|---|---|
| `config/cities.yaml` | the 8 training cities and Hyderabad (role: test_only) |
| `config/datasets.yaml` | every Earth Engine dataset, its kind, dates and role (Phase 2) |
| `config/experiments/*.yaml` | `main3` (the reported 3-city study, also used for every ablation variant), `pilot` (short development run), `final` (all 8 cities), `smoke` (speed test) |
| `src/urban_heat/` | the installed package; everything below without a folder lives here |
| `channels.py`, `config.py` | the exact ordered model inputs (58 dynamic, 13 static, 8 forecast) and the six targets; cities, paths, experiment files |
| `data/download.py`, `data/ee_io.py` | grid-exact downloads with restart log and retries; Earth Engine reads, MODIS masking, JRC water |
| `data/grid.py`, `data/coast.py`, `data/boundaries.py` | 1 km grid (`grid_spec(city)` is the contract for every raster); distance and direction to the open sea; city and ward outlines |
| `data/cube.py` | raw downloads to training cubes (`data/cubes`) and live cubes (`data/cubes_live`) |
| `data/dataset.py` | loading cubes, the train/validation/test split, tracks and the shuffled-wind control |
| `models/heatnet.py`, `models/ensemble.py` | the network and every experiment variant; loading its trained seeds and predicting (the only place inputs are assembled) |
| `models/gbm.py` | persistence and LightGBM; trained once, saved in `runs/lightgbm_*`, retrained only if cubes, features or settings change |
| `losses.py`, `train.py` | losses and the resumable training loop |
| `evaluation/` | skill (`metrics.py`), block bootstrap (`bootstrap.py`), running drift correction (`drift.py`), Gi* hotspots and uncertainty (`hotspots.py`) |
| `scripts/run_folds.py` | compares models on four rolling folds (2018-2021), never the test years |
| `scripts/` | one command per step: `build_grids`, `download_data`, `build_cubes`, then `run_*` |
| `requirements-lock.txt` | exact versions behind the reported results |
| `app/streamlit_app.py` | the dashboard; reads `data/live` and `runs` only |
| `notebooks/` | one Kaggle notebook per step (00 setup, 01-03 downloads, 09 training; others to come) |
| `data/` | grids, masks, blocks, ward weights, boundaries (small, committed). Raw data and cubes live in private Kaggle datasets |
| `docs/` | NOVELTY, PROTOCOL, IPR, DECISIONS, TRAINING, `spec/` |

The earlier Mumbai/Navi Mumbai pipeline (`legacy/`) was removed on 25 Dec 2026; it is in Git at the tag `pre-cleanup`.

Grid columns: `cell_id`, `geo_id` (same ground cell = same ID across cities), `city_frac`, `inside_city`, `ward`, `block_id`, `shared`, `sea_frac`, `open_sea`, `d_sea_km`, `nx`, `ny`, `d_tidal_km`, `land_interim`. The Kaggle notebook adds `water_frac` and the final `land`.
