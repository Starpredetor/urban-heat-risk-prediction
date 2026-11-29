# Phase 6: Random Forest baseline - evaluation report

Generated 2026-11-24 by `scripts/train_random_forest.py` (SRS FR-6.1 to FR-6.3).

## Set-up
- **Target:** observed MODIS MOD11A2 daytime LST (C) of a 1 km city cell in one 8-day composite. Cloudy cells are not targets; nothing is gap-filled.
- **Inputs (16):** `ndvi`, `ndbi`, `ndwi`, `share_built_up`, `share_vegetation`, `share_water`, `share_other`, `air_temp_2m_c`, `dewpoint_2m_c`, `skin_temp_c`, `wind_speed_10m_ms`, `lst_prev_1`, `lst_prev_2`, `lst_prev_3`, `lst_last_valid`, `composites_since_last_valid`.
  - NDVI/NDBI/NDWI: Landsat March-May features (1 km) of the latest selected Landsat year at or before the composite's year.
  - Land-cover proportions: WorldCover 2021 shares per 1 km cell.
  - Weather: ERA5-Land averaged over the same 8-day period (about 9 km, broad context only).
  - Previous temperature: the cell's LST in each of the 3 preceding composites (empty when cloudy), and its latest valid LST within the preceding 12 composites with its age. Only earlier composites are used.
- **Split by time (FR-6.3):** whole years, so all pixels of one composite are in the same set.

| set | years | samples |
|---|---|---|
| train | 2014-2019 | 117438 |
| validation | 2020-2022 | 56773 |
| test | 2023-2025 | 55674 |

- **Model:** Random Forest regression in XGBoost's random-forest mode on the CUDA GPU: 200 independent trees averaged (one round, learning rate 1), 0.632 of the samples per tree, at least 5 samples per leaf, random_state=42. Hyper-parameters chosen by validation RMSE: max_depth=18, colsample_bynode=0.33 (share of inputs tried at each split); the final model was refitted on train + validation and scored once on the test years.

## Test result (2023-2025)
**MAE 1.47 C, RMSE 1.96 C, R2 0.695** over 55674 cell-composites.

MAE = (1/n) sum |y - y_hat|; RMSE = sqrt((1/n) sum (y - y_hat)^2); R2 = 1 - SS_res/SS_tot; mean error = mean(y_hat - y) (positive = model too warm).

### By city
|  | samples | MAE (C) | RMSE (C) | R2 | mean error (C) |
|---|---|---|---|---|---|
| Mumbai | 45957 | 1.461 | 1.935 | 0.693 | 0.702 |
| Navi Mumbai | 9717 | 1.49 | 2.092 | 0.696 | 0.941 |

### By year
|  | samples | MAE (C) | RMSE (C) | R2 | mean error (C) |
|---|---|---|---|---|---|
| 2023 | 19716 | 1.524 | 2.091 | 0.637 | 0.41 |
| 2024 | 18376 | 1.382 | 1.799 | 0.708 | 0.76 |
| 2025 | 17582 | 1.49 | 1.98 | 0.686 | 1.103 |

### By season
|  | samples | MAE (C) | RMSE (C) | R2 | mean error (C) |
|---|---|---|---|---|---|
| March-May | 17004 | 1.382 | 1.908 | 0.478 | 0.377 |
| June-September | 8315 | 2.222 | 2.98 | 0.267 | 1.117 |
| October-February | 30355 | 1.306 | 1.612 | 0.643 | 0.847 |

### Fit on the training years (train + validation, in-sample)
|  | samples | MAE (C) | RMSE (C) | R2 | mean error (C) |
|---|---|---|---|---|---|
| both cities | 174211 | 0.618 | 0.924 | 0.938 | 0.002 |

## Validation search (trained 2014-2019, scored 2020-2022)
| max_depth | colsample_bynode | MAE (C) | RMSE (C) | R2 | fit (s) |
|---|---|---|---|---|---|
| 10 | 0.33 | 1.427 | 2.014 | 0.707 | 63.9 |
| 10 | 0.66 | 1.431 | 2.023 | 0.705 | 61.7 |
| 10 | 1.0 | 1.459 | 2.063 | 0.693 | 8.8 |
| 14 | 0.33 | 1.395 | 1.985 | 0.716 | 405.0 |
| 14 | 0.66 | 1.412 | 2.009 | 0.709 | 371.0 |
| 14 | 1.0 | 1.458 | 2.086 | 0.686 | 45.7 |
| 18 | 0.33 | 1.39 | 1.983 | 0.716 | 1022.4 |
| 18 | 0.66 | 1.41 | 2.01 | 0.709 | 978.1 |
| 18 | 1.0 | 1.461 | 2.09 | 0.685 | 125.1 |

## Feature importance (permutation on the test years)
Rise in test RMSE when one input is shuffled; larger = the model relies on it more.

| input | RMSE increase (C) | std (C) | share of split gain |
|---|---|---|---|
| lst_prev_1 | 0.474 | 0.004 | 0.272 |
| skin_temp_c | 0.37 | 0.004 | 0.087 |
| lst_last_valid | 0.263 | 0.002 | 0.221 |
| dewpoint_2m_c | 0.211 | 0.003 | 0.036 |
| air_temp_2m_c | 0.132 | 0.003 | 0.045 |
| lst_prev_2 | 0.117 | 0.002 | 0.076 |
| wind_speed_10m_ms | 0.109 | 0.001 | 0.042 |
| lst_prev_3 | 0.055 | 0.001 | 0.038 |
| share_built_up | 0.053 | 0.001 | 0.019 |
| composites_since_last_valid | 0.013 | 0.0 | 0.116 |
| share_vegetation | 0.006 | 0.0 | 0.01 |
| share_water | 0.005 | 0.0 | 0.006 |
| ndwi | 0.003 | 0.0 | 0.007 |
| share_other | 0.002 | 0.0 | 0.007 |
| ndvi | 0.001 | 0.0 | 0.008 |
| ndbi | -0.0 | 0.0 | 0.01 |

## Notes
- **MODIS Terra orbit drift (SRS section 6):** the test years 2023-2025 fall in the period when Terra passed over earlier (10:19 in 2023 to 9:40 in 2025 against about 10:40 before 2022), so observed LST there is biased low by the satellite. The per-year rows above show its effect on this baseline; how to handle it is a Phase 7 decision.
- LST is satellite land-surface (skin) temperature, not air temperature or personal heat exposure.
- Files: model `models/random_forest/random_forest.ubj` (XGBoost format, + `model_config.json`); tables `outputs/evaluation/rf_*.csv`; per-cell test error `outputs/evaluation/rf_test_error_by_cell.tif`.
