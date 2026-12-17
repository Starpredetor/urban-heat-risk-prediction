# Phase 8: Two-city research experiments

Generated 2026-12-07 by `scripts/city_experiments.py` (SRS FR-8.1 to FR-8.4).

Three ConvLSTMs with the Phase 7 set-up, trained on Mumbai only, Navi Mumbai only, or both cities (the other city invisible: inputs 0 and no loss there), each scored on each city's test windows 2023-2025. A = same city, B = one model for both cities, C = trained on the other city. Persistence on the same samples is the reference. Results are reported as found, positive or negative (FR-8.4).

## Tested on Mumbai, 8 days ahead
| experiment | trained on | model | samples | MAE (C) | RMSE (C) | R2 | mean error (C) |
|---|---|---|---|---|---|---|---|
| A | Mumbai | ConvLSTM | 45051 | 1.49 | 2.056 | 0.645 | 0.636 |
| B | both cities | ConvLSTM | 45051 | 1.595 | 2.132 | 0.618 | 0.875 |
| C | Navi Mumbai | ConvLSTM | 45051 | 1.89 | 2.451 | 0.495 | 1.27 |
| reference | - | persistence | 45051 | 1.617 | 2.337 | 0.541 | 0.013 |

## Tested on Mumbai, 16 days ahead
| experiment | trained on | model | samples | MAE (C) | RMSE (C) | R2 | mean error (C) |
|---|---|---|---|---|---|---|---|
| A | Mumbai | ConvLSTM | 45007 | 1.649 | 2.239 | 0.587 | 0.565 |
| B | both cities | ConvLSTM | 45007 | 1.697 | 2.282 | 0.571 | 0.77 |
| C | Navi Mumbai | ConvLSTM | 45007 | 1.975 | 2.555 | 0.463 | 1.195 |
| reference | - | persistence | 45007 | 2.006 | 2.755 | 0.375 | -0.067 |

## Tested on Mumbai, 24 days ahead
| experiment | trained on | model | samples | MAE (C) | RMSE (C) | R2 | mean error (C) |
|---|---|---|---|---|---|---|---|
| A | Mumbai | ConvLSTM | 44864 | 1.729 | 2.331 | 0.56 | 0.568 |
| B | both cities | ConvLSTM | 44864 | 1.745 | 2.328 | 0.561 | 0.682 |
| C | Navi Mumbai | ConvLSTM | 44864 | 2.045 | 2.632 | 0.439 | 1.208 |
| reference | - | persistence | 44864 | 2.307 | 3.088 | 0.227 | -0.169 |

## Tested on Navi Mumbai, 8 days ahead
| experiment | trained on | model | samples | MAE (C) | RMSE (C) | R2 | mean error (C) |
|---|---|---|---|---|---|---|---|
| A | Navi Mumbai | ConvLSTM | 9503 | 1.619 | 2.3 | 0.623 | 1.023 |
| B | both cities | ConvLSTM | 9503 | 1.532 | 2.181 | 0.661 | 0.64 |
| C | Mumbai | ConvLSTM | 9503 | 1.487 | 2.136 | 0.675 | 0.258 |
| reference | - | persistence | 9503 | 1.657 | 2.506 | 0.553 | 0.005 |

## Tested on Navi Mumbai, 16 days ahead
| experiment | trained on | model | samples | MAE (C) | RMSE (C) | R2 | mean error (C) |
|---|---|---|---|---|---|---|---|
| A | Navi Mumbai | ConvLSTM | 9490 | 1.691 | 2.405 | 0.597 | 0.919 |
| B | both cities | ConvLSTM | 9490 | 1.666 | 2.356 | 0.613 | 0.613 |
| C | Mumbai | ConvLSTM | 9490 | 1.66 | 2.323 | 0.624 | 0.172 |
| reference | - | persistence | 9490 | 2.038 | 2.901 | 0.414 | -0.128 |

## Tested on Navi Mumbai, 24 days ahead
| experiment | trained on | model | samples | MAE (C) | RMSE (C) | R2 | mean error (C) |
|---|---|---|---|---|---|---|---|
| A | Navi Mumbai | ConvLSTM | 9431 | 1.736 | 2.481 | 0.579 | 0.986 |
| B | both cities | ConvLSTM | 9431 | 1.751 | 2.424 | 0.598 | 0.56 |
| C | Mumbai | ConvLSTM | 9431 | 1.738 | 2.406 | 0.604 | 0.239 |
| reference | - | persistence | 9431 | 2.35 | 3.3 | 0.255 | -0.234 |

## Transfer gap (RMSE minus the same-city model; positive = worse)
| tested on | horizon | same city (C) | other city (C) | gap C (C) | both cities (C) | gap B (C) |
|---|---|---|---|---|---|---|
| Mumbai | 1 | 2.056 | 2.451 | 0.396 | 2.132 | 0.077 |
| Mumbai | 2 | 2.239 | 2.555 | 0.316 | 2.282 | 0.043 |
| Mumbai | 3 | 2.331 | 2.632 | 0.301 | 2.328 | -0.003 |
| Navi Mumbai | 1 | 2.3 | 2.136 | -0.164 | 2.181 | -0.119 |
| Navi Mumbai | 2 | 2.405 | 2.323 | -0.081 | 2.356 | -0.048 |
| Navi Mumbai | 3 | 2.481 | 2.406 | -0.075 | 2.424 | -0.057 |

## Notes
- Navi Mumbai has far fewer cells than Mumbai (about 100 against 470 km2), so its models learn from less data and its scores are less certain.
- The test years fall in the MODIS Terra drift period (SRS section 6); it affects every model and persistence alike, so it does not favour one experiment.
- LST is satellite land-surface temperature, not air temperature or personal heat exposure.
