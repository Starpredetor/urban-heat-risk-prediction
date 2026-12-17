# Novelty check and sharpened claims (Phase 0)

First pass, 17 December 2026. It rests on a focused web search, not a full review: complete the 50-paper matrix before you submit a paper or file anything. "Not found" means not found in this search.

## Closest work

| Work | What it already does | What it leaves open |
|---|---|---|
| [Rani 2026](https://doi.org/10.3390/buildings16193929) (not read in full) | Graph network + LSTM for LST in Chennai, Hyderabad and Delhi, 8-day steps, 2018-2023; hotspot assessment, SHAP, leave-one-city-out | Its abstract mentions no gap handling, coastal physics or hotspot probabilities. **Get the full text: this is your nearest competitor** |
| [Ling 2026](https://doi.org/10.48550/arXiv.2608.23857) (preprint) | UHI benchmark in about 20 cities, directed cross-climate transfer, cloud pixels kept missing | No Indian monsoon focus, no sea-breeze mechanism, no formal domain-shift measure, no uncertainty |
| [Guerrero 2026](https://doi.org/10.48550/arXiv.2608.07640) (preprint) | Monthly Landsat LST forecasting, 124 US cities | Interpolates gaps of up to two months and drops tiles with longer ones; no persistence or climatology baseline; no unseen-city test |
| [Kurchaba 2026](https://doi.org/10.48550/arXiv.2605.13566) (preprint, not read in full) | ConvLSTM nowcasting of urban LST in Europe, 15-75 minutes ahead | Different horizon and climate |
| [Robin 2022](https://doi.org/10.48550/arXiv.2210.13648) (preprint) | ConvLSTM with a **masked loss** for NDVI over Africa | Inputs are still interpolated; no mask or staleness input |
| [Che 2018](https://doi.org/10.1038/s41598-018-24271-9) (not read in full) | GRU-D: masks and time since last observation, with learned decay, for clinical time series | Not spatial, no retrieval quality, no satellite use |
| [Chen 2025](https://doi.org/10.1016/j.scs.2024.106017) (not read in full) | Separates the sea breeze from background wind and relates it to MODIS LST in Shanghai | Analysis only, no LST forecasting |
| [Maddu 2021](https://doi.org/10.2166/wcc.2021.460) (not read in full) | LSTM-BiLSTM surface temperature prediction for Indian coastal cities including Chennai and Kochi | City time series, not maps |

## Verdict on the five novelties

| | As written in the plan | Verdict | Sharpened claim |
|---|---|---|---|
| N1 | Mask channels + masked loss | **Weak.** Both parts exist separately | **Staleness-gated ConvLSTM**: memory relaxes toward climatology at a learned rate set per pixel by days since a valid view and by retrieval quality |
| N2 | Coastal inputs + generic spatial attention | **Medium.** The attention never sees the wind | **Upwind attention**: attention samples the latent field along the upwind path toward the open sea |
| N3 | Gi* on every ensemble member, with transitions | **Strongest.** No match found | Keep, with spatially coherent members and calibration against observed Gi* maps |
| N4 | Cross-city transfer | **Not novel alone** | Use as an evaluation, with a formal domain-shift measure across planned/organic and monsoon regimes |
| N5 | Joint day and night | **Weak alone** | Supporting analysis |

The main claim is the **combination**: N1 feeds N2, which feeds N3, in one system that turns cloud-broken satellite data into calibrated ward-level hotspot probabilities.

## The two new mechanisms

**N1, staleness gate.** Inputs at pixel *p*, step *t*: staleness `s` (days since valid / 120), quality `q` (1.0, 0.6 or 0), validity `m`.

    g_t = exp(-softplus(W_g) * [s, 1 - q, 1 - m])       values in (0, 1], exactly 1 when fresh
    c'_{t-1} = g_t . c_{t-1}      h'_{t-1} = g_t . h_{t-1}

followed by the normal ConvLSTM update. Targets are anomalies, so a memory of zero *is* climatology. After a long cloudy spell the model therefore falls back to climatology instead of trusting old heat. `W_g` is a small convolution with positive weights and no bias, so trust can only fall with staleness, and a pixel's trust depends on its neighbours too.

**N2, upwind attention.** For wind unit vector `w` and steps `k = 0..K` of length 2 km:

    z_k(p) = bilinear sample of H at p - 2k.w
    a_k(p) = softmax_k( query(H(p)) . key(z_k) / sqrt(d) - fetch_k / L )
    out(p) = H(p) + onshore_gate(p) . sum_k a_k(p) value(z_k)

`L` is a learned decay length. `onshore_gate` is a sigmoid of onshore wind and distance to the sea, so the block switches itself off inland. The weights `a_k` directly show how far upwind the model looks, which is a stronger test than correlating a generic attention map with distance.

These are designs. Whether they improve skill is what Phases 9 and 10 test; a negative result must be reported.
