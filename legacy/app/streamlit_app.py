"""Multi-city heat dashboard (New SRS, Phase 16). Reads only precomputed files in data/live/.

    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from urban_heat import cities  # noqa: E402

LIVE = ROOT / "data" / "live"
EVAL = ROOT / "outputs" / "evaluation"
PROTO = ROOT / "outputs" / "prototype"
CHARTS = ROOT / "outputs" / "charts"
VMIN, VMAX = -5, 5      # fixed anomaly colour scale across cities

PAGES = ["India overview", "City overview", "Historical explorer", "Forecast", "Heat risk (N3)",
         "Sea breeze (N2)", "City comparison (N4)", "Drivers (N5)", "Model performance (N1)",
         "About and limitations"]


@st.cache_data
def meta(city: str) -> dict | None:
    p = LIVE / city / "meta.json"
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_data
def layer(city: str, name: str):
    p = LIVE / city / f"{name}.npy"
    return np.load(p) if p.exists() else None


def figure(path: Path, caption: str = ""):
    if path.exists():
        st.image(str(path), caption=caption or None, use_container_width=True)
    else:
        no_data(path.stem)


def no_data(what: str):
    st.info(f"{what} is not available yet. It appears once the pipeline has produced it.")


st.set_page_config(page_title="Urban heat forecasts - India", layout="wide")
page = st.sidebar.radio("Page", PAGES)
cfg = cities.load()
city = st.sidebar.selectbox("City", list(cfg), format_func=lambda k: cfg[k].name)

if page == "India overview":
    rows = [{"city": c.name, "lat": c.lat, "lon": c.lon, "group": c.group,
             "risk": (meta(k) or {}).get("risk", "no forecast")} for k, c in cfg.items()]
    fig = px.scatter_map(rows, lat="lat", lon="lon", color="risk", hover_name="city", zoom=3.8, center={"lat": 22.0, "lon": 79.0},
                            map_style="carto-positron", height=600)
    st.plotly_chart(fig, use_container_width=True)
elif page in ("City overview", "Forecast", "Heat risk (N3)"):
    m = meta(city)
    if not m:
        no_data("A live forecast for this city")
    else:
        st.metric("Latest MODIS composite", m["latest_composite"])
        st.metric("Mean H1 day anomaly (C)", f"{m['mean_anomaly_h1_day']:.2f}", help=m["risk"])
        name = {"Forecast": "forecast_mean", "Heat risk (N3)": "hotspot_probability_h1_day"}.get(page, "forecast_mean")
        a = layer(city, name)
        if a is not None:
            img = a[0] if a.ndim == 3 else a
            rng = (0, 1) if "probability" in name else (VMIN, VMAX)
            st.plotly_chart(px.imshow(img, color_continuous_scale="RdYlBu_r", zmin=rng[0], zmax=rng[1]),
                            use_container_width=True)
            st.download_button("Download layer (.npy)", (LIVE / city / f"{name}.npy").read_bytes(), f"{city}_{name}.npy")
        if page == "Heat risk (N3)":
            figure(PROTO / "fig_n3_hotspot_probability.png")
        if m.get("forecast_dates"):
            st.caption("Forecast for composites starting " + ", ".join(m["forecast_dates"]))
        if page == "Heat risk (N3)" and m.get("wards"):
            st.dataframe(sorted(({"ward": w, **v} for w, v in m["wards"].items()), key=lambda r: -r["p_hot"]))
elif page == "Model performance (N1)":
    import pandas as pd
    f = PROTO / "metrics.csv"
    if f.exists():
        df = pd.read_csv(f)
        st.subheader("Skill vs climatology on the 2022-2025 test period")
        st.caption("Skill = 1 - RMSE/RMSE(climatology); 0 means no better than the seasonal average.")
        st.dataframe(df[df.group == "all"].pivot_table(index=["city", "horizon_days"], columns="model",
                                                        values="skill").round(3))
        figure(PROTO / "fig_skill_by_model.png")
        st.subheader("N1: gap-aware training vs interpolation")
        figure(PROTO / "fig_valid_fraction_by_month.png", "Why it matters: monsoon clouds remove most observations")
        figure(PROTO / "fig_n1_gain_by_season.png")
    else:
        no_data("Prototype metrics (run scripts/prototype.py)")
elif page == "Sea breeze (N2)":
    figure(PROTO / "fig_n2_attention_vs_wind.png",
           "Attention of the M3 model on onshore vs offshore wind composites, against exp(-distance/20 km)")
    s_ = PROTO / "summary.json"
    if s_.exists():
        st.json(json.loads(s_.read_text())["attention_wind"])
elif page == "City comparison (N4)":
    figure(CHARTS / "fig10_2_transfer_gap.png", "Mumbai <-> Navi Mumbai transfer (organic vs planned)")
    figure(CHARTS / "fig10_1a_experiments_mumbai.png")
    figure(CHARTS / "fig10_1b_experiments_navi_mumbai.png")
elif page == "Historical explorer":
    figure(CHARTS / "fig5_1_modis_mam_mean_2001_2025.png")
    figure(CHARTS / "fig5_6_lst_trend.png")
    figure(CHARTS / "fig5_5_hotspot_frequency.png")
elif page == "Drivers (N5)":
    st.caption("Night LST (N5) needs the Aqua/night download; drivers shown are from the daytime Random Forest.")
    figure(CHARTS / "fig6_4_feature_importance.png")
    figure(CHARTS / "fig5_8_lst_vs_builtup.png")
elif page == "About and limitations":
    st.markdown("""
**Data:** MODIS Terra/Aqua LST (8-day, 1 km), Landsat 8/9, Dynamic World, ERA5-Land, SRTM, GHSL, JRC water.
**Forecasts:** LST anomalies 8, 16 and 24 days after the latest available composite, day and night.
**Caveats:** 1 km resolution; land surface temperature is not air temperature; clouds leave gaps,
especially in the monsoon; sensor overpass drift. Forecasts are relative to the latest composite.
""")
else:
    no_data(page)
