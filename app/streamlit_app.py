"""Phase 16: Urban Heat India dashboard. Reads only precomputed files (data/live, runs/*), never runs a model.

    streamlit run app/streamlit_app.py
"""
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parents[1]
LIVE, RUNS = ROOT / "data" / "live", ROOT / "runs"
TARGETS = [f"{p}_{d}d" for p in ("day", "night") for d in (8, 16, 24)]
LST_RANGE = (20, 50)                                       # fixed colour scale for raw deg C maps
# Hot and cold are judged against each city's own 2003-2019 LST (percentile 0-100), not a national deg C scale:
# 38 deg C is hot for Mumbai but ordinary for Jaipur.
LEVELS = [(10, "cold"), (25, "cool"), (75, "normal"), (90, "warm"), (101, "hot")]


def level(p):
    return "-" if not np.isfinite(p) else next(name for top, name in LEVELS if p < top)
st.set_page_config(page_title="Urban Heat India", layout="wide")


@st.cache_data
def cities_cfg():
    return yaml.safe_load((ROOT / "config" / "cities.yaml").read_text())["cities"]


@st.cache_data
def live(city):
    d = LIVE / city
    if not (d / "forecast.npz").exists():
        return None
    z = np.load(d / "forecast.npz")
    return {k: z[k] for k in z.files}, json.loads((d / "meta.json").read_text()), pd.read_csv(d / "wards.csv", dtype={"ward": str})


@st.cache_data
def centre(city):
    c = gpd.read_file(ROOT / "data" / "grids" / f"{city}.gpkg")
    c = c[c["inside_city"].astype(bool)]
    return float(c["lat"].mean()), float(c["lon"].mean())


@st.cache_data
def csv(path):
    p = RUNS / path
    return pd.read_csv(p) if p.exists() else None


@st.cache_data
def atlas(city):
    p = RUNS / "atlas" / f"{city}_atlas.npz"
    return dict(np.load(p)) if p.exists() else None


def grid_map(a, title, scale="inferno", rng=None, unit=""):
    fig = px.imshow(a, color_continuous_scale=scale, zmin=rng[0] if rng else None, zmax=rng[1] if rng else None,
                    labels={"color": unit}, title=title)
    fig.update_xaxes(visible=False); fig.update_yaxes(visible=False)
    fig.update_layout(margin=dict(l=0, r=0, t=40, b=0), height=430)
    return fig


cities = [c for c in cities_cfg() if (LIVE / c).exists()] or ["mumbai", "kochi", "kolkata"]
names = {k: v["name"] for k, v in cities_cfg().items()}
page = st.sidebar.radio("Page", ["India overview", "Forecast", "Heat risk (hotspots)", "Historical atlas",
                                 "Sea breeze", "Drivers", "Model performance", "About and limitations"])
st.sidebar.caption("1 km grid · forecasts 8, 16 and 24 days ahead · land surface temperature (LST), not air temperature")

if page == "India overview":
    st.title("Urban Heat India: surface heat forecasts")
    rows = []
    for c in cities:
        L = live(c)
        if L is None:
            continue
        arr, meta, wards = L
        lat, lon = centre(c)
        pct = float(np.nanmean(arr["heat_pct"][0])) if "heat_pct" in arr else np.nan
        rows.append({"city": names[c], "key": c, "lat": lat, "lon": lon, "forecast made from": meta["forecast_date"],
                     "heat vs city normal (percentile, day, 8 days)": pct, "level": level(pct),
                     "mean hotspot probability (day, 8 days)": float(np.nanmean(arr["hot_prob"][0])),
                     "forecast mean LST day, 8 days (deg C)": float(np.nanmean(arr["lst_mean"][0])),
                     "hottest ward": wards["ward"].iloc[0] if len(wards) else "-"})
    if not rows:
        st.warning("No live forecasts yet. Run: python -u scripts/run_update.py --config config/experiments/main3.yaml")
    else:
        df = pd.DataFrame(rows)
        rel = df["heat vs city normal (percentile, day, 8 days)"].notna().all()
        fig = px.scatter_map(df, lat="lat", lon="lon", size=[18] * len(df),
                                color="heat vs city normal (percentile, day, 8 days)" if rel else "forecast mean LST day, 8 days (deg C)",
                                hover_name="city", hover_data={"hottest ward": True, "level": True, "lat": False, "lon": False},
                                color_continuous_scale="RdBu_r" if rel else "inferno", range_color=(0, 100) if rel else LST_RANGE,
                                zoom=3.6, height=520,
                                center={"lat": 21, "lon": 79})
        fig.update_layout(map_style="open-street-map", margin=dict(l=0, r=0, t=0, b=0))
        st.plotly_chart(fig, width="stretch")
        st.dataframe(df.drop(columns=["key", "lat", "lon"]).round(2), hide_index=True, width="stretch")
        st.caption("Colour is relative to each city's own climate: 90+ means hotter than 90% of that city's 2003-2019 "
                   "observations, 10 or less means colder than 90% of them.")

elif page in ("Forecast", "Heat risk (hotspots)"):
    c = st.sidebar.selectbox("City", cities, format_func=lambda k: names[k])
    L = live(c)
    if L is None:
        st.warning("No live forecast for this city yet: run scripts/run_update.py"); st.stop()
    arr, meta, wards = L
    per = st.sidebar.radio("Time of day", ["day", "night"], horizontal=True)
    h = st.sidebar.radio("Days ahead", [8, 16, 24], horizontal=True)
    k = TARGETS.index(f"{per}_{h}d"); tgt = meta["targets"][k]
    st.title(f"{names[c]}: {'forecast' if page == 'Forecast' else 'heat risk'}")
    st.caption(f"Data up to {meta['forecast_date']} · forecast window {tgt['window_start']} to {tgt['window_end']} · "
               f"{meta['members']} ensemble members · made {meta['made_at']}")
    if page == "Forecast":
        a, b, c3 = st.columns(3)
        a.plotly_chart(grid_map(arr[f"obs_{per}"], f"latest observed LST, {per}", rng=LST_RANGE, unit="deg C"), width="stretch")
        b.plotly_chart(grid_map(arr["lst_mean"][k], f"forecast LST, {h} days ahead", rng=LST_RANGE, unit="deg C"), width="stretch")
        c3.plotly_chart(grid_map(arr["lst_sd"][k], f"uncertainty ({meta.get('uncertainty', 'ensemble spread')})", scale="Blues", unit="deg C"), width="stretch")
        if "heat_pct" in arr:
            th = meta.get("city_lst_deg_c", {}).get(per, {})
            st.plotly_chart(grid_map(arr["heat_pct"][k], f"heat vs {names[c]}'s own normal (percentile), {h} days ahead",
                                     scale="RdBu_r", rng=(0, 100), unit="percentile"), width="stretch")
            if th:
                st.caption(f"For {names[c]} ({per}): cold below {th['p10']} deg C (P10), typical {th['p50']} deg C, "
                           f"hot above {th['p90']} deg C (P90), from 2003-2019 observations.")
        st.info("Forecasts are 8-day mean land surface temperature at the satellite overpass (about 13:30 by day, "
                "01:30 at night). Typical skill over the normal season is modest; see Model performance.")
    else:
        a, b = st.columns([3, 2])
        a.plotly_chart(grid_map(arr["hot_prob"][k], f"probability of being a hotspot, {h} days ahead", scale="Reds", rng=(0, 1),
                                unit="probability"), width="stretch")
        cols = ["ward", f"hot_{per}_{h}d", f"lst_{per}_{h}d"] + [f"pct_{per}_{h}d"] * (f"pct_{per}_{h}d" in wards) + ["cells"]
        w = wards[cols].sort_values(cols[1], ascending=False).rename(columns={cols[1]: "hotspot probability", cols[2]: "forecast LST (deg C)",
                                                                            f"pct_{per}_{h}d": "vs city normal (pct)"})
        if "vs city normal (pct)" in w:
            w.insert(4, "level", w["vs city normal (pct)"].map(level))
        b.subheader("Ward ranking"); b.dataframe(w.round(2), hide_index=True, height=380, width="stretch")
        b.download_button("Download ward table (CSV)", w.to_csv(index=False), f"{c}_wards_{per}_{h}d.csv")
        A = atlas(c)
        if A is not None and f"hotspot_class_{per}" in A:
            k2 = A[f"hotspot_class_{per}"].astype(float); k2[k2 < 0] = np.nan
            st.plotly_chart(grid_map(k2, "historical hotspot class 2003-2021 (0 never, 1 intermittent, 2 emerging, 3 declining, 4 persistent)",
                                     scale="YlOrRd", rng=(0, 4)), width="stretch")
        if not meta.get("calibrated"):
            st.warning("Probabilities are not calibrated yet (run scripts/run_hotspots.py once).")

elif page == "Historical atlas":
    allc = [c for c in cities_cfg() if (RUNS / "atlas" / f"{c}_atlas.npz").exists()]
    if not allc:
        st.warning("Run scripts/run_atlas.py first"); st.stop()
    c = st.sidebar.selectbox("City", allc, format_func=lambda k: names[k])
    per = st.sidebar.radio("Time of day", ["day", "night"], horizontal=True)
    A = atlas(c); st.title(f"{names[c]}: historical atlas (Aqua, 2003-2020)")
    s = st.select_slider("Season", ["hot", "monsoon", "post_monsoon", "winter"])
    a, b = st.columns(2)
    a.plotly_chart(grid_map(A[f"lst_{per}_{s}"], f"mean LST, {s.replace('_', '-')}", rng=LST_RANGE, unit="deg C"), width="stretch")
    tr = np.where(A[f"trend_sig_{per}"], A[f"trend_{per}"], np.nan)
    b.plotly_chart(grid_map(tr, "trend 2003-2020 (deg C per decade, significant cells only)", scale="RdBu_r", rng=(-1, 1)), width="stretch")
    su = csv("atlas/suhi.csv")
    if su is not None:
        st.subheader("Surface urban heat island (urban minus rural reference)")
        st.plotly_chart(px.bar(su[su.season != "all"], x="season", y="suhi_c", color="period", barmode="group", facet_col="city",
                               labels={"suhi_c": "SUHI (deg C)"}, height=350), width="stretch")

elif page == "Sea breeze":
    st.title("Sea breeze (N2)")
    wh = csv("atlas/wind_hours.csv")
    if wh is not None:
        st.plotly_chart(px.line(wh[wh.solar_hour >= 0].sort_values("solar_hour"), x="solar_hour", y="onshore_ms", color="city",
                                labels={"solar_hour": "local solar hour", "onshore_ms": "onshore wind (m/s, + from the sea)"},
                                title="Average onshore wind through the day (ERA5-Land, 2003-2021)"), width="stretch")
    imp = csv("explain/heatnet_importance.csv")
    if imp is not None:
        g = imp[imp.group == "sea breeze and coast (N2)"].groupby(["city", "period"]).skill_drop.mean().reset_index()
        st.plotly_chart(px.bar(g, x="city", y="skill_drop", color="period", barmode="group",
                               title="Skill lost when sea-breeze and coastal inputs are shuffled (HeatNet, 2021)"), width="stretch")

elif page == "Drivers":
    st.title("What drives the forecasts")
    for f, val, t in (("explain/heatnet_importance.csv", "skill_drop", "HeatNet: skill lost when each input group is shuffled (2021)"),
                      ("explain/shap_groups.csv", "mean_abs_shap_c", "LightGBM: mean |SHAP| per input group (deg C, 2021)")):
        d = csv(f)
        if d is None:
            st.warning("Run scripts/run_explain.py first"); continue
        per = st.radio("Time of day", ["day", "night"], horizontal=True, key=f)
        g = d[d.period == per].groupby(["group", "city"])[val].mean().reset_index()
        st.plotly_chart(px.bar(g, y="group", x=val, color="city", barmode="group", orientation="h", title=t, height=450), width="stretch")

elif page == "Model performance":
    st.title("Model performance (test period 2022-2026, scored once)")
    p = RUNS / "test_main3.json"
    if p.exists():
        r = json.loads(p.read_text())
        df = pd.DataFrame([{"model": k, "skill": v["value"], "lo": v["ci95"][0], "hi": v["ci95"][1]} for k, v in r["skill"].items()])
        fig = go.Figure(go.Bar(x=df.model, y=df.skill, error_y=dict(type="data", array=df.hi - df.skill, arrayminus=df.skill - df.lo)))
        fig.update_layout(title="Skill over climatology (1 - RMSE/RMSE of the normal season), 95% interval", height=400)
        st.plotly_chart(fig, width="stretch")
        st.dataframe(csv("test_main3.csv"), hide_index=True, width="stretch")
    hm = csv("hotspots_main3/metrics.csv")
    if hm is not None:
        st.subheader("Hotspot probabilities (Brier score, lower is better)"); st.dataframe(hm.round(4), hide_index=True, width="stretch")
    rel = csv("hotspots_main3/reliability.csv")
    if rel is not None:
        fig = px.line(rel, x="forecast", y="observed", color="kind" if "kind" in rel else None, markers=True, title="Reliability of hotspot probabilities")
        fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color="grey"))
        st.plotly_chart(fig, width="stretch")

else:
    st.title("About and limitations")
    st.markdown("""
**What this shows.** Forecasts of 8-day mean **land surface temperature** (LST) on a 1 km grid, 8, 16 and 24 days ahead,
by day (about 13:30) and night (about 01:30), from MODIS Aqua. LST is the temperature of the ground and roofs, **not air temperature**.

**Model.** HeatNet: a ConvLSTM with a gate that discounts stale or cloudy satellite data (N1) and attention that looks upwind
for sea-breeze effects (N2). Trained on 2003-2019, stopped on 2020, calibrated on 2021, tested once on 2022-2026.
Hotspots: Getis-Ord Gi* on each ensemble member; probability = share of members that mark the cell (calibrated on 2021).

**Limitations.** Skill over the normal season is modest (about +0.05 on 2022-2026) and statistically tied with a LightGBM model.
Clouds hide much of the monsoon, so forecasts then rely on weather inputs. 1 km cells average over many buildings.
Satellite orbits drift slowly; Terra and Aqua trends were compared to check this.

**Data.** MODIS (NASA LP DAAC), VIIRS, ERA5 and ERA5-Land (Copernicus), GFS (NOAA), OISST, GHSL (EC JRC), Dynamic World,
Copernicus DEM, ward boundaries from DataMeet/OSM (ODbL). See NOTICE.md.
""")
