# Urban Heat India

Gap-aware, sea-breeze-informed, probabilistic forecasting of land surface temperature (LST) on a 1 km grid
for 8 Indian cities, 8/16/24 days ahead, day and night, turned into calibrated ward-level hotspot probabilities.
Private until IP is filed (see `docs/IPR.md`).

**Governing documents** (in priority order):
1. `docs/spec/Urban Heat India master implementation plan.docx` (17 Dec 2026): phases 0-17, exact recipes 1-5.
2. `docs/PROTOCOL.md` v2: splits, variants, metrics. Freeze after supervisor approval.
3. `docs/DECISIONS.md`: dated decisions that override earlier plans.
4. `docs/spec/SRS_v2_build_plan.md` (11 Dec): earlier build plan; where it differs, the docx wins.

    pip install -r requirements.txt
    pytest -q                                                   # 89 tests
    python scripts/run_phase1.py                                # grids, masks, blocks, ward weights
    python scripts/run_train.py --config config/experiments/smoke.yaml --synthetic   # training speed test

## Status (17 Dec 2026)

| Phase | State |
|---|---|
| 0 Setup, protocol, IPR | Drafted. Supervisor approval and IPR meeting pending |
| 1 Boundaries and grids | **Done.** Final JRC land mask merged (17 Dec) |
| 2 Download | **Code written** (`config/datasets.yaml`, `src/download.py`, `scripts/run_phase2.py`, notebooks 01-03). Waiting for your Kaggle runs. Hyderabad added as a test-only city |
| 3-7 Cubes, features, atlas, splits, baselines | Not started |
| 8 Model code | HeatNet (445,392 parameters), losses, training loop, `scripts/run_train.py`, experiment configs and Kaggle notebook 09 written and tested on made-up data. Real training needs Phase 6 cubes |
| 9-17 | Not started |

See `docs/TRAINING.md` for how and where training runs.

## Layout (from the master plan)

| Path | Holds |
|---|---|
| `config/cities.yaml` | the 8 training cities and Hyderabad (role: test_only) |
| `config/datasets.yaml` | every Earth Engine dataset, its kind, dates and role (Phase 2) |
| `src/download.py` | grid-exact downloads, restart log, retries (Phase 2) |
| `config/experiments/*.yaml` | `final` (M4, Track B), `ablation` (variants A-E, M1-M5), `smoke` (speed test) |
| `src/grid.py` | 1 km grid; `grid_spec(city)` is the contract for every raster |
| `src/coast.py` | distance and direction to the open sea |
| `src/ee_io.py` | Earth Engine reads, MODIS masking, JRC water |
| `src/channels.py` | the exact ordered list of model inputs (58 dynamic, 13 static, 8 forecast) |
| `src/models/heatnet.py` | the network and every experiment variant |
| `src/losses.py`, `src/train.py` | losses and the resumable training loop |
| `scripts/run_phaseN.py`, `scripts/run_train.py` | one command per step |
| `notebooks/` | one Kaggle notebook per step (00 setup, 01-03 downloads, 09 training; others to come) |
| `data/` | grids, masks, blocks, ward weights, boundaries (small, committed). Raw data and cubes live in private Kaggle datasets |
| `docs/` | NOVELTY, PROTOCOL, IPR, DECISIONS, TRAINING, `spec/` |
| `legacy/` | the earlier Mumbai/Navi Mumbai pipeline (`src/urban_heat`, ConvLSTM, Streamlit app). Reference only; not imported by the new code |

Planned, not yet present: `src/cube.py, features.py, atlas.py, splits.py, baselines.py, evaluate.py, hotspots.py, explain.py, live.py`, `app/`, `live/`, `.github/workflows/update.yml`.

Grid columns: `cell_id`, `geo_id` (same ground cell = same ID across cities), `city_frac`, `inside_city`, `ward`, `block_id`, `shared`, `sea_frac`, `open_sea`, `d_sea_km`, `nx`, `ny`, `d_tidal_km`, `land_interim`. The Kaggle notebook adds `water_frac` and the final `land`.
