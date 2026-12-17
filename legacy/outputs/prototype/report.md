# Prototype results (New SRS, small scale)

Seed 0, device cuda, 2.5 min. Windows {'train': 591, 'validation': 111, 'test': 141}. Data: Terra day LST 2001-2025 already on disk, Mumbai + Navi Mumbai. Targets are LST anomalies from a 3-harmonic climatology fitted on 2003-2018 (anomaly SD 1.83 C). Splits: train 2003-18, validation 2019-21, test 2022-25.

## Skill vs climatology (test, all seasons)
Skill = 1 - RMSE / RMSE(climatology). Higher is better; 0 = no better than climatology.

| city | horizon_days | A_gap_filled | C_gap_aware(M0) | M3_gap_aware+coastal+attention | damped_persistence | persistence |
|---|---|---|---|---|---|---|
| mumbai | 8 | 0.116 | 0.124 | 0.093 | 0.075 | 0.121 |
| mumbai | 16 | 0.081 | 0.089 | 0.096 | 0.026 | 0.064 |
| mumbai | 24 | 0.073 | 0.038 | 0.081 | 0.034 | 0.015 |
| navi_mumbai | 8 | 0.127 | 0.154 | 0.116 | 0.091 | 0.246 |
| navi_mumbai | 16 | 0.096 | 0.117 | 0.121 | 0.032 | 0.182 |
| navi_mumbai | 24 | 0.089 | 0.053 | 0.096 | 0.041 | 0.143 |

## N1: gap-aware (C) vs gap-fill-then-train (A), 8 days ahead, by season

| city | group | A_gap_filled | C_gap_aware(M0) | gain_C_over_A |
|---|---|---|---|---|
| mumbai | all | 0.116 | 0.124 | 0.008 |
| mumbai | monsoon | 0.052 | 0.019 | -0.033 |
| mumbai | post_monsoon | 0.158 | 0.173 | 0.015 |
| mumbai | post_monsoon_first3 | 0.044 | -0.009 | -0.053 |
| mumbai | pre_monsoon | 0.088 | 0.13 | 0.042 |
| mumbai | winter | 0.188 | 0.187 | -0.0 |
| navi_mumbai | all | 0.127 | 0.154 | 0.027 |
| navi_mumbai | monsoon | 0.071 | 0.046 | -0.025 |
| navi_mumbai | post_monsoon | 0.164 | 0.205 | 0.041 |
| navi_mumbai | post_monsoon_first3 | 0.063 | 0.057 | -0.005 |
| navi_mumbai | pre_monsoon | 0.106 | 0.169 | 0.063 |
| navi_mumbai | winter | 0.174 | 0.191 | 0.017 |

## N2: does attention follow the sea breeze?
Correlation of the mean attention map with exp(-d/20 km): onshore days r = -0.032 (n=70), offshore days r = -0.011 (n=71). A higher onshore value supports N2.

## Figures
![fig_n1_gain_by_season](fig_n1_gain_by_season.png)
![fig_n2_attention_vs_wind](fig_n2_attention_vs_wind.png)
![fig_n3_hotspot_probability](fig_n3_hotspot_probability.png)
![fig_skill_by_model](fig_skill_by_model.png)
![fig_valid_fraction_by_month](fig_valid_fraction_by_month.png)

## Limits of this prototype
- 1 seed, 2 cities, day LST only (Terra). No night/Aqua (N5), no inland control city (N2 contrast), no 8-city transfer (N4).
- ERA5 wind is a city mean, so onshore wind varies in time but not across the grid.
- Hotspot probability uses 199 permutations and one model's MC-dropout members.