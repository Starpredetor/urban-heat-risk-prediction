# Urban Heat Risk Prediction: Project Status Handout

*For undergraduate students · Status as of 16 December 2026*
*Ramrao Adik Institute of Technology (D.Y. Patil University), Navi Mumbai*

---

## 1. The project in one paragraph

Cities get hotter than the countryside around them. Concrete and asphalt soak up sunlight, there are fewer trees, and buildings trap heat. This is called the **Urban Heat Island (UHI)** effect. Our project uses **free satellite images from 2001 to 2025** to answer three questions:

1. **Where** in a city is it hottest, and has that changed over 25 years?
2. **Why** are those places hot? (Too little greenery? Too many buildings? Far from water?)
3. **What next?** Can a computer model predict the city's heat map **8, 16 and 24 days ahead**?

We started with **Mumbai** and **Navi Mumbai**. We are now expanding to **8 Indian cities**.

---

## 2. Key ideas you need first

| Term | Plain meaning |
|---|---|
| **LST (Land Surface Temperature)** | How hot the *ground surface* is (roof, road, field), as seen by a satellite. It is **not** the air temperature a weather app shows, and not how hot a person feels. |
| **MODIS** | A NASA satellite sensor. It gives one temperature value for every 1 km × 1 km square, every 8 days, since 2001. This is our main data. |
| **Landsat** | Another satellite with much sharper images (30–100 m), but fewer of them. We use it for detailed maps and vegetation/building indices. |
| **NDVI / NDBI / NDWI** | Simple formulas on satellite colours that score how green (vegetation), built-up (buildings) and wet (water) each place is. |
| **ERA5** | A weather dataset: air temperature, humidity, wind. Coarse (~9 km squares). |
| **Grid cell** | We cut each city into 1 km × 1 km squares. Every number in the project belongs to one square at one time. |
| **Hotspot** | A square that is unusually hot compared with the rest of the city. |
| **Cloud gap** | Satellites can't see through clouds. In the monsoon, most squares have **no temperature reading** for weeks. This is the project's biggest practical problem. |

---

## 3. How the system works (the pipeline)

Think of it as an assembly line. Each step feeds the next.

```
 Draw city borders  →  Download satellite data  →  Clean it  →  Compute features
 + 1 km grid           (Google Earth Engine)       (remove        (greenery, buildings,
                                                    clouds, °C)     water, weather)
        ↓
 Study the past (maps, trends, hotspots)  →  Train models  →  Test them on 2023–2025
        ↓
 Forecast maps  →  Dashboard (website)
```

**Golden rule: no cheating ("no leakage").** Models are trained on older years (2001–2019), tuned on 2020–2022 and tested only on **2023–2025**, which they never saw during training. A model must never peek at the future.

---

## 4. Phase 1 (original two-city project): DONE

| Step | What it does | Status |
|---|---|---|
| 1. Study area | City borders + shared 1 km grid | ✅ Done |
| 2. Data download | MODIS, Landsat, land cover, weather, elevation, 2001–2025 | ✅ Done |
| 3. Cleaning | Remove cloudy pixels, convert to °C, align all data to one grid | ✅ Done |
| 4. Features | Greenery, buildings, water, elevation, distance to water, weather | ✅ Done |
| 5. Historical analysis | 25 years of summer heat maps, hotspots, warming trend | ✅ Done |
| 6. Random Forest model | A classic machine-learning baseline | ✅ Done |
| 7. ConvLSTM model | Our deep-learning forecaster | ✅ Done |
| 8. Two-city experiments | Does a Mumbai model work on Navi Mumbai, and vice versa? | ✅ Done |

About 60 figures are in `outputs/charts/`, and the full reports are in `outputs/evaluation/`.

### The models, simply explained

- **Persistence ("lazy guess"):** *"the next map will look like the last one."* Every real model has to beat this.
- **Random Forest:** hundreds of decision trees vote. It uses greenery, buildings, weather and recent temperatures.
- **ConvLSTM:** a neural network that looks at the last **12 maps** (about 3 months) as a "video". The **Conv** part sees space (neighbouring squares affect each other). The **LSTM** part has memory, so it sees time (trends). It outputs the next 3 maps. Cloudy squares are simply ignored when the model learns. We don't make up values for them.

### Results (test years 2023–2025)

Error is in °C. **MAE** is the average miss, so lower is better.

| Forecast lead | ConvLSTM | Random Forest | Persistence |
|---|---|---|---|
| 8 days | 1.52 °C | **1.46 °C** | 1.62 °C |
| 16 days | **1.67 °C** | – | 2.01 °C |
| 24 days | **1.79 °C** | – | 2.31 °C |

**What this means:**
- The ConvLSTM **beats the lazy guess at every lead time**, and the further ahead we look, the bigger its advantage.
- The Random Forest is slightly better at 8 days. But it was given the weather of the *same* period, which a real forecast would not know. So it is a fair reference, not a true competitor.
- The model is **worst in the monsoon** (June–September, ~2.4 °C error) because clouds hide most of the ground.
- It runs about **0.7 °C too warm** on average, and 2025 was the hardest year to predict.

**Cross-city test:** a model trained only on Mumbai predicted Navi Mumbai *as well as or better than* a model trained on Navi Mumbai itself (Navi Mumbai has much less data). The reverse transfer (Navi Mumbai → Mumbai) was clearly worse. **Lesson: more training data helps more than "same city".**

---

## 5. Phase 2 (new, bigger project): IN PROGRESS

A new plan (`New SRS.md`) widens the project to **8 cities** and adds **5 research ideas ("novelties")** that could make it publishable.

**The 8 cities:** Mumbai, Navi Mumbai, Kochi, Chennai, Kolkata (coastal), plus Delhi, Ahmedabad, Pune (inland). The mix gives us coastal vs inland, planned vs unplanned, and different monsoon seasons. The city list is already set up in `config/cities.yaml`.

### The 5 novelties, in plain words

| Code | Idea | Everyday analogy |
|---|---|---|
| **N1 Gap-aware** | Teach the model to work *with* missing (cloudy) data instead of filling the holes with guesses first. | Learning from a book with torn pages, instead of making up the missing text. |
| **N2 Sea breeze** | Give coastal cities "sea-breeze" inputs (distance to sea × onshore wind) and an *attention* layer that can focus on the coast. | The sea cools the shore. Does the model notice this? |
| **N3 Probabilistic hotspots** | Run the model many times with small random changes, then report "**70 % chance this area is a hotspot**" instead of a plain yes/no. | A weather app saying "70 % chance of rain". |
| **N4 Cross-city transfer** | Train on some cities, test on others (coastal ↔ inland, planned ↔ unplanned) and explain the failures. | Does a driver who learned in Mumbai drive well in Delhi? |
| **N5 Day + night** | Predict day and night temperatures together. | Cities often stay hot at night. That is a big health risk. |

### What is already built for Phase 2

| Piece | Status |
|---|---|
| Code for all 5 novelties (`gapaware.py`, `coastal.py`, `heatnet.py`, `uncertainty.py`, `research.py`, `explain.py`, …) | ✅ Written, with tests |
| **Small prototype** on Mumbai + Navi Mumbai (`outputs/prototype/report.md`) | ✅ Run (1 seed, ~6 min on a laptop GPU) |
| Automatic update pipeline + scheduled GitHub workflow (`.github/workflows/update-forecasts.yml`) | ✅ Built |
| **Streamlit dashboard** with 10 pages (`app/streamlit_app.py`) | ✅ Built, showing the 2 prototype cities |
| Data download for the other 6 cities | ⏳ Not done yet |
| Night-time temperature (Aqua satellite) for N5 | ⏳ Not done yet |
| Full experiments (5 random seeds, significance tests) | ⏳ Not done yet |
| Research paper | ⏳ Not started |

### What the prototype found (early and honest)

The scores here are **skill**, meaning how much better than the "normal for this time of year" (climatology) guess. 0 means no better, higher is better.

- **N1 (gap-aware):** helps a little overall, and clearly in the dry pre-monsoon season (+0.04 to +0.06). It **does not help during the monsoon itself**. Promising, but not proven.
- **N2 (sea breeze):** the extra coastal inputs helped at the 16- and 24-day leads, but the attention map did **not** line up with the sea breeze (correlation ≈ 0). This is not supported yet. It needs an inland city for comparison and finer wind data.
- **N3 (hotspot probability):** works and produces probability maps.
- **Surprise:** for Navi Mumbai, the simple "lazy guess" still scored very well. The models have room to improve.

These are early results from **one run on two cities**. Science means reporting results honestly, including the negative ones. The full 8-city runs will settle these questions.

---

## 6. Known limitations

- **Clouds:** monsoon months have very few readings and the biggest errors.
- **Surface ≠ air:** LST is the temperature of the ground, not the air people breathe.
- **Coarse weather:** ERA5 squares are ~9 km, so they can't capture neighbourhood weather.
- **Short-range only:** we forecast weeks ahead, not climate decades ahead.
- **Predicted hotspots are model outputs**, not guaranteed future events.

---

## 7. What's next (roadmap)

1. Download and clean data for the remaining **6 cities**, including night-time LST.
2. Run the full N1, N2, N4 and N5 experiments with **5 seeds each** and statistical tests.
3. Check whether hotspot probabilities are **calibrated** (does "70 %" really happen 70 % of the time?).
4. Explainability: which factors (greenery, buildings, sea breeze) drive heat in each city.
5. Extend the dashboard to all 8 cities and write the paper.

---

## 8. Want to try it?

```powershell
uv sync                                   # install everything
uv run pytest                             # run the tests
uv run python scripts/prototype.py        # rerun the small prototype (~10-20 min, GPU)
uv run streamlit run app/streamlit_app.py # open the dashboard in your browser
```

Downloading new data needs a (free) Google Earth Engine account. See `README.md`.

**Tools used:** Python, PyTorch (deep learning), XGBoost (Random Forest), Google Earth Engine (satellite data), GeoPandas/Rasterio (maps), Streamlit (dashboard).
