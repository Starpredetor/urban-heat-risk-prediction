# Legacy pipeline (before 17 Dec 2026)

The first version of the project: MODIS 8-day LST for Mumbai and Navi Mumbai, Random Forest and ConvLSTM,
and a first Streamlit app. It was superseded by the master implementation plan (`docs/spec/`).

Kept for reference and for its results (`outputs/`). Nothing in the new `src/` imports it.
`data/` and `models/` here are on disk only (git-ignored). The old `.github/workflows/update-forecasts.yml`
was moved here so it no longer runs; Phase 15 will add a new `update.yml`.
Useful pieces to port when their phase comes: `src/urban_heat/explain.py` (Phase 13), `app/` (Phase 7/16),
`src/urban_heat/significance.py` (Phase 14).
