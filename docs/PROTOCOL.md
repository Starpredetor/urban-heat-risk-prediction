# Evaluation protocol, draft v2

Freeze after your supervisor approves it. Later changes go in the log at the bottom, with a reason.

## Research questions
1. **N1:** Does the staleness-gated model beat interpolate-then-train, and does the gain grow with a city's cloudiness?
2. **N2:** Does upwind attention help coastal cities, and does the gain fall with distance to the open sea?
3. **N3:** Are the hotspot probabilities calibrated, and better than a single deterministic map?
4. **N4:** How does skill change across city pairs, and does domain shift explain it?
5. **N5:** How do day and night differ in predictability and drivers?

## Changes from the original plan

| # | Problem found | Change |
|---|---|---|
| 1 | Terra stopped collecting data on 1 December 2026 | Aqua is the primary target. Terra stays as a historical input. The live system moves to VIIRS (NOAA-20/21), bridged on the overlap years; confirm in Phase 2 which VIIRS LST products Earth Engine hosts |
| 2 | Terra and Aqua overpass times have drifted since 2020 and 2021, so the 2022+ test period is seen at a different time of day | Always input view time; report skill by view-time bin; repeat the main test on VIIRS |
| 3 | Pune (100 km) and Ahmedabad (87 km) are not "hundreds of km" from the sea, and Kolkata (79 km) is about as far | Delhi (848 km) is the only clean inland control. The other three are "transitional". Test N2 as a **trend against distance**, not two groups |
| 4 | The sea breeze reverses at night, so a daily-mean wind hides it | Use ERA5-Land **hourly** wind at the hours before each overpass |
| 5 | All 118 Navi Mumbai city cells lie inside Greater Mumbai's 10 km buffer | For T2, T3 and T6, drop every `shared` cell from training. Blocks have one ID in both grids, so a block is held out in both |
| 6 | Nearest coastline can be Thane Creek or the Kochi backwaters | `d_sea_km`, `nx`, `ny` use open sea only; `d_tidal_km` is a separate feature |
| 7 | Filling pre-2015 land cover with 2015 values, and using a full-year median, both use the future | Use the previous year's median; before that, GHSL epochs at or before the date |
| 8 | Variant A used interpolation that looks ahead, and changed both input and loss | Causal filling only (last value carried forward), and five variants that change one thing at a time |
| 9 | 174 wards across the 8 cities are too small to be any 1 km cell's main ward | Ward figures use area weights (`data/wards/`); flag small wards on the dashboard |

Distances are medians over city cells from the interim 1:10m coastline.

## Data splits
- Train 2003-2019, validate 2020 (stopping, choosing settings) and 2021 (blending, calibration), test 2022 to the last composite. One split for every experiment; Landsat channels are masked before 2013.
- Archived 16-day GFS forecasts start 9 July 2017, so real forecasts fall inside training.
- Two tracks for every model and rival: A (past data only) and B (plus GFS forecast weather).
- Hyderabad is a ninth, test-only city.
- Leave one composite window between splits as long as input plus horizon (8 + 3 steps).
- Spatial hold-out: 20% of 4 km blocks per city, with a one-cell buffer.
- Climatology, scaling and interval calibration use training or validation years only.
- Every input must have been available on the forecast date, not merely dated before it.

## N1 variants

| Variant | Input gaps | Loss | Isolates |
|---|---|---|---|
| A | causal fill | plain Huber, filled targets | prior practice |
| B | causal fill | masked Huber | effect of the loss |
| C | zero + mask | masked Huber | effect of not filling |
| D | C + staleness and quality channels | quality-weighted | effect of the channels |
| E (proposed) | D + staleness gate | quality-weighted | the new mechanism |

## N2 variants (all on top of E)
M0 none; M1 coastal inputs; M2 generic spatial attention; M3 upwind attention; M4 coastal inputs + upwind attention (proposed); M5 is M4 with the **wind direction shuffled in time**. If M5 equals M4, the model is not using the wind.

## Metrics
- Headline: skill = 1 - RMSE_model / RMSE_climatology. Also MAE, RMSE and skill against damped persistence.
- Per city, season, horizon and day/night. Never pooled only.
- N3: Brier score and skill, reliability diagram, CRPS, 80% interval coverage.
- Scores use observed pixels only, so results describe **clear-sky** LST. Say so in the paper.

## Statistics and compute
- Baselines: persistence, climatology, damped persistence, Random Forest, LightGBM.
- 3 seeds for ablations, 5 for final models (fits a free weekly GPU quota better than 5 everywhere).
- 95% intervals by block bootstrap over months; Diebold-Mariano per city; Holm correction across the 8 cities.
- Test years are opened once, in Phase 14. Phases 9 to 11 compare models on validation years.

## Change log
- v3, 26 December 2026 (draft, needs supervisor approval): models are compared on four rolling folds scoring 2018-2021 instead of 2020 or 2021 alone; test years unchanged. A running drift correction is applied to every model and baseline alike.
- v1, 17 December 2026: first draft.
- v2, 17 December 2026: new split dates, two tracks, Hyderabad added, validation years given separate jobs.
