# Project status and decisions (17 December 2026)

**Status:** Phase 0 drafted (novelty check, protocol, IPR plan). Phase 1 grids built and tested for all 8 cities; final JRC land mask pending a Kaggle run of `notebooks/00_kaggle_setup_and_checks.ipynb`. Next: Phase 2 data acquisition. The delivered `urban-heat-india` package is now the repository root (17 Dec 2026).

**Platform:** Kaggle (free GPU) instead of Colab. Repo uploaded as a private Kaggle Dataset. Earth Engine key in Kaggle Secrets `EE_PROJECT`, `EE_KEY`.

**Current plan:** the doc "Urban Heat India: master implementation plan" (https://claude.ai/artifact/8nGRkJWc77QbNgrS37j9Qo) replaces `projcontext` as the working plan.

## Decisions that override `projcontext`
1. Terra stopped on 1 Dec 2026: Aqua is the primary target, Terra is historical input, the live system uses VIIRS.
2. N1 sharpened to a **staleness-gated ConvLSTM** (memory relaxes to climatology by days since valid view and retrieval quality). Masked loss and mask channels alone are already published.
3. N2 sharpened to **upwind attention** (samples along the upwind path to the open sea), with a shuffled-wind control.
4. N3 (per-member Gi* hotspot probability and transitions) is the strongest: no match found in a first search. N4 and N5 are evaluations, not claims.
5. Nearest competitor: Rani et al. 2026, Buildings 16(19) 3929 (Chennai, Hyderabad, Delhi; graph network, hotspots, leave-one-city-out). Full text still to be read.
6. Distance of city cells to open sea, median km: Kochi 5, Chennai 6, Mumbai 8, Navi Mumbai 20, Kolkata 79, Ahmedabad 87, Pune 100, Delhi 848. Only Delhi is a clean inland control; test N2 as a trend with distance.
7. Wind features use ERA5-Land hourly near overpass time, not daily means.
8. All 118 Navi Mumbai cells sit inside Mumbai's buffer: drop `shared` cells from training in transfer tests.
9. Seeds: 3 for ablations, 5 for final models. Test years opened once, in Phase 14.
11. Splits are now train 2003-2019, validate 2020-2021, test 2022-2026 (replaces PROTOCOL.md v1), because archived 16-day GFS forecasts start 9 July 2017 and must fall inside training. Not frozen until the supervisor approves.
12. Two tracks for every model and rival: A (past data only) and B (plus GFS forecast weather). Accuracy claims rest on rivals re-run on the same data, never on quoted errors.
13. Hyderabad is added as a test-only ninth city, to score on Chennai, Delhi and Hyderabad like Rani et al.
14. 8-day composites are built from daily LST. Dashboard is Streamlit, version 1 in Phase 7, live updates by GitHub Actions.
15. HeatNet, losses and training loop are written (`src/channels.py`, `src/models/heatnet.py`, `src/losses.py`, `src/train.py`) and pass tests on made-up data only; no real-data result exists yet. Exact settings are in the plan doc's "Exact recipe 1-5" sections and PROTOCOL.md v2.
16. Validation years have separate jobs: 2020 for stopping and choosing settings, 2021 for blending and calibration.
10. Keep repo, notebooks and dashboard private until IP is filed. Boundary data is CC BY-SA 2.5 India (DataMeet), kept separate from code.

## Log (date, decision, reason, who decided)
- 17 Dec 2026. The `urban-heat-india` package became the repository root; the earlier pipeline moved to `legacy/` with its git history. Reason: the master plan's repository layout is the single source of truth. Decided by: project owner; carried out by Claude.
- 17 Dec 2026. Governing documents ranked: master plan docx > PROTOCOL.md v2 > this log > SRS v2 (11 Dec). Copies in `docs/spec/`.
- 17 Dec 2026. Added `scripts/run_train.py` and `config/experiments/{final,ablation,smoke}.yaml` (plan: "run_train.py and the config files come with the Phase 8 package") and Kaggle notebook 09. Splits in `run_train.split_times` are provisional until Phase 6 `splits.py`; they already keep the 11-step gap. Variants A-C refuse to run until Phase 6 builds causally filled cubes.
- 17 Dec 2026. Smoke test on the local RTX 4060 laptop GPU: 445,392 parameters (matches recipe 2), about 67 s per 50-step epoch with full-grid validation, synthetic data. T4 timing still to be recorded in Phase 8.
- 17 Dec 2026. Kaggle T4 smoke test (synthetic): about 14 s per 50-step epoch incl. validation, so about 1 min per real 200-step epoch and up to about 1.5 h per 80-epoch run. Two seeds per session gives roughly 40-50 full runs per 30 GPU-hour week. The local RTX 4060 is about 5x slower; use it for debugging, Kaggle for real runs.
- 17 Dec 2026. Phase 1 closed: final JRC land mask from Kaggle merged into data/grids/*.gpkg (columns land, water_frac; land_final in summary.csv). Mumbai map checked by eye: outline, coast and cool green areas line up. Cells changed vs interim: Mumbai 203, Kochi 152, Navi Mumbai 126, Chennai 81, Kolkata 48, Pune 10, Delhi 0, Ahmedabad 0. Checks 2 (valid share by month) and 3 (onshore wind by hour) outputs were not in phase1_out.zip.
- 18 Dec 2026. Phase 2 code written: `config/datasets.yaml` (catalogue with kinds and expected dates), `src/download.py` (recipe 1 cleaning, 8-day window stacks, box tables, GFS days 1-8 and 9-16 from the 00 UTC run, restart log, doubling retries, halving on timeouts), `scripts/run_phase2.py`, notebooks 01-03. Raw data is split over private datasets uhi-raw-check, uhi-raw-aqua, uhi-raw-terra, uhi-raw-viirs, uhi-raw-other because a Kaggle session keeps about 20 GB. Quality and view time stored as float16.
- 18 Dec 2026. Hyderabad added (role: test_only) from DataMeet GHMC boundaries (OSM, ODbL): 51x62 grid, 608 city cells, 145 wards, 272 km from open sea. `city_names()` excludes it, so training keeps 8 city codes; it uses the unseen-city code. Its final land mask comes from notebook 01.
- 18 Dec 2026. Catalogue check passed for all 25 datasets (run locally, about 1 min after limiting date search to windows around the expected start and end; EE stores no date range for MODIS collections). Confirmed: Aqua to 15 Dec 2026, Terra ended 1 Dec 2026, VIIRS VNP21 to 2 Nov 2026, GFS0P25 from 1 Apr 2015. DEM switched to COPERNICUS/DEM/GLO30_2024_1 (GLO30 is deprecated).
- 18 Dec 2026. Notebook 01 on Kaggle: VIIRS LST_1KM is Kelvin (Mumbai April p5-p95 306-320 K). Cost test: Mumbai 2019, 171 of 173 tasks in 3.2 min, so about 12 h wall time for 9 cities x 24 years. Hyderabad final land mask 3162 -> 3141 cells.
- 18 Dec 2026. Fixed fine-layer reads: Dynamic World and Landsat failed ("object too large", "too many input pixels"). Layers of 10-30 m are now sampled at 100 m in the city UTM zone, then averaged to 1 km (100 samples per cell). Population: EE serves stored images at 1 km from their mean pyramid, so a sum request returned the mean; now mean x 100 pixels per cell. Check: GHS_POP 2020 inside Greater Mumbai = 13.95 M (census 2011: 12.4 M). Water fraction (Phase 1 land mask) is a mean and was already right.
- 18 Dec 2026. Reduced study to fit the time available: cities Mumbai, Kochi, Kolkata (distance to open sea 8, 5, 79 km). Only the proposed model M4 (N1 gate + N2 upwind attention) is trained; the N1 (A-E) and N2 (M0-M5) ablations are skipped. Consequence: research questions 1 and 2 (does each mechanism add skill) cannot be answered; results compare M4 with the baselines only. Configs: pilot.yaml (laptop), main3.yaml (full schedule).
- 18 Dec 2026. Cubes now use every downloaded source: Terra and VIIRS LST, ERA5 cloud and boundary-layer height, land-sea difference (ERA5-Land t2m minus OISST), MODIS NDVI, Landsat NDBI/NDWI with landsat_age, albedo, AOD (all carried forward from past windows only), and GFS (Track B: newest 00 UTC run issued on or before the forecast date; horizons 1-2 only, since GFS stops at 16 days). Bug fixed: ERA5-Land weather and wind were all zero in earlier cubes (pandas index re-alignment); the 3-city pilot of 18 Dec ran without weather, so its numbers stand as an LST-only result.
- Open: GFS precipitation is a mean of the stored field, to be checked against its accumulation definition before Phase 4.
