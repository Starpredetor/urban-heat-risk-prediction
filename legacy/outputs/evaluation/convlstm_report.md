# Phase 7: ConvLSTM - evaluation report

Generated 2026-11-28 by `scripts/evaluate_convlstm.py` (SRS FR-7.1 to FR-7.7).

## Set-up
- Inputs: the previous 12 MODIS 8-day composites of the whole 1 km grid; channels `lst`, `lst_valid`, `share_vegetation`, `share_built_up`, `air_temp_2m_c`, `dewpoint_2m_c`, `skin_temp_c`, `wind_speed_10m_ms`, `season_sin`, `season_cos`.
- Outputs: LST of the next 3 composites (8, 16, 24 days).
- Windows per split: {'train': 853, 'validation': 134, 'test': 134} (train/validation/test years {'train': [2001, 2019], 'validation': [2020, 2022], 'test': [2023, 2025]}).
- Model: ConvLSTM, hidden [32, 32], kernel 3; 34 epochs, best validation RMSE 2.072 C.

## Comparison with the baselines (FR-7.7)
Same samples for every model in a row group. Random Forest only at horizon 1 (it estimates a composite from the preceding ones plus same-period weather).

| horizon | model | samples | MAE (C) | RMSE (C) | R2 | mean error (C) |
|---|---|---|---|---|---|---|
| 1 | ConvLSTM | 54554 | 1.52 | 2.084 | 0.648 | 0.698 |
| 1 | persistence | 54554 | 1.624 | 2.368 | 0.546 | 0.012 |
| 1 | Random Forest | 54554 | 1.46 | 1.961 | 0.688 | 0.725 |
| 2 | ConvLSTM | 54497 | 1.675 | 2.272 | 0.59 | 0.651 |
| 2 | persistence | 54497 | 2.012 | 2.781 | 0.386 | -0.078 |
| 3 | ConvLSTM | 54295 | 1.788 | 2.389 | 0.554 | 0.837 |
| 3 | persistence | 54295 | 2.314 | 3.126 | 0.236 | -0.18 |

## Horizon 1 (8 days)
|  | samples | MAE (C) | RMSE (C) | R2 | mean error (C) |
|---|---|---|---|---|---|
| both cities | 54791 | 1.523 | 2.088 | 0.647 | 0.704 |
| Mumbai | 45228 | 1.534 | 2.082 | 0.636 | 0.713 |
| Navi Mumbai | 9563 | 1.469 | 2.114 | 0.682 | 0.658 |

By year:
|  | samples | MAE (C) | RMSE (C) | R2 | mean error (C) |
|---|---|---|---|---|---|
| 2023 | 19716 | 1.389 | 2.007 | 0.665 | 0.301 |
| 2024 | 18376 | 1.4 | 1.824 | 0.7 | 0.49 |
| 2025 | 16699 | 1.815 | 2.425 | 0.514 | 1.414 |

By season:
|  | samples | MAE (C) | RMSE (C) | R2 | mean error (C) |
|---|---|---|---|---|---|
| March-May | 17004 | 1.326 | 1.858 | 0.505 | 0.651 |
| June-September | 8315 | 2.422 | 3.223 | 0.142 | 1.198 |
| October-February | 29472 | 1.382 | 1.784 | 0.539 | 0.595 |

## Horizon 2 (16 days)
|  | samples | MAE (C) | RMSE (C) | R2 | mean error (C) |
|---|---|---|---|---|---|
| both cities | 54780 | 1.681 | 2.28 | 0.588 | 0.661 |
| Mumbai | 45217 | 1.699 | 2.283 | 0.571 | 0.682 |
| Navi Mumbai | 9563 | 1.596 | 2.262 | 0.644 | 0.563 |

By year:
|  | samples | MAE (C) | RMSE (C) | R2 | mean error (C) |
|---|---|---|---|---|---|
| 2023 | 19169 | 1.515 | 2.127 | 0.626 | 0.163 |
| 2024 | 18376 | 1.467 | 1.916 | 0.669 | 0.4 |
| 2025 | 17235 | 2.093 | 2.752 | 0.388 | 1.494 |

By season:
|  | samples | MAE (C) | RMSE (C) | R2 | mean error (C) |
|---|---|---|---|---|---|
| March-May | 17004 | 1.356 | 1.926 | 0.468 | 0.495 |
| June-September | 8315 | 2.625 | 3.468 | 0.007 | 1.204 |
| October-February | 29461 | 1.602 | 2.031 | 0.428 | 0.604 |

## Horizon 3 (24 days)
|  | samples | MAE (C) | RMSE (C) | R2 | mean error (C) |
|---|---|---|---|---|---|
| both cities | 54579 | 1.793 | 2.394 | 0.551 | 0.847 |
| Mumbai | 45059 | 1.808 | 2.395 | 0.534 | 0.859 |
| Navi Mumbai | 9520 | 1.719 | 2.39 | 0.607 | 0.79 |

By year:
|  | samples | MAE (C) | RMSE (C) | R2 | mean error (C) |
|---|---|---|---|---|---|
| 2023 | 18621 | 1.614 | 2.215 | 0.593 | 0.29 |
| 2024 | 18376 | 1.48 | 1.947 | 0.659 | 0.57 |
| 2025 | 17582 | 2.309 | 2.939 | 0.309 | 1.725 |

By season:
|  | samples | MAE (C) | RMSE (C) | R2 | mean error (C) |
|---|---|---|---|---|---|
| March-May | 17004 | 1.462 | 2.053 | 0.396 | 0.706 |
| June-September | 8315 | 2.607 | 3.416 | 0.036 | 1.18 |
| October-February | 29260 | 1.754 | 2.22 | 0.335 | 0.833 |

## Notes
- **MODIS Terra orbit drift (SRS section 6, A15):** the test years 2023-2025 are in the drift period, so the observed LST is biased low by the satellite. The model is trained on observed LST unchanged; the per-year mean error above shows the effect, and persistence is affected in the same way.
- Error maps: `outputs/evaluation/convlstm_test_error_by_cell_h<1-3>.tif`. Example predicted maps: `outputs/predicted_maps/convlstm_test_example_20251211.tif` (model output, not a confirmed observation).
- LST is satellite land-surface (skin) temperature, not air temperature or personal heat exposure.
