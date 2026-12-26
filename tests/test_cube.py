"""Phase 3-6 cube building on made-up daily data with known answers, including leakage checks."""
import json

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest

from urban_heat.data import cube
from urban_heat.channels import DYNAMIC
from urban_heat.config import DATA
from urban_heat.data.grid import GridSpec

D = np.datetime64


def test_composite_staleness_and_clear_count():
    starts = cube.windows((2019, 2019))[:3]                      # 1, 9, 17 Jan
    dates = np.arange(D("2019-01-01"), D("2019-01-25"))
    L = np.full((len(dates), 1, 2), np.nan, "float32"); Q = np.ones_like(L); V = np.full_like(L, 13.5)
    L[2, 0, 0] = 30.0                                            # seen only on 3 Jan
    c = cube.composite((dates, L, Q, V), starts, (1, 2))
    assert c["lst"][0, 0, 0] == 30 and np.isnan(c["lst"][1, 0, 0])
    assert c["nclear"][0, 0, 0] == pytest.approx(1 / 8) and c["nclear"][1, 0, 0] == 0
    assert c["stale"][0, 0, 0] == pytest.approx(6 / 120)      # 3 Jan -> window end 9 Jan
    assert c["stale"][1, 0, 0] == pytest.approx(14 / 120)     # keeps growing without a clear day
    assert c["stale"][0, 0, 1] == 1.0                            # never seen


def test_climatology_recovers_the_season_despite_outliers():
    starts = cube.windows((2003, 2010)); doy = np.array([(s - s.astype("datetime64[Y]")).astype(int) + 4 for s in starts])
    true = 30 + 5 * np.cos(2 * np.pi * doy / 365.25) - 2 * np.sin(4 * np.pi * doy / 365.25)
    lst = np.repeat(true[:, None, None], 2, 2).astype("float32"); lst[::7, 0, 0] += 15    # outliers
    lst[:, 0, 1][np.arange(len(starts)) % 10 != 0] = np.nan                             # too few clear values
    beta, n = cube.fit_climatology(lst, doy, np.ones(len(starts), bool))
    fit = cube.season(beta, doy)
    assert np.abs(fit[:, 0, 0] - true).max() < 0.3              # Huber ignores the outliers
    assert n[0, 1] < cube.MIN_CLEAR and np.allclose(beta[0, 1], beta[0, 0])   # class-mean fallback


def test_damped_persistence():
    a = np.array([[[2.0]], [[np.nan]], [[np.nan]]], "float32")
    last, steps = cube.last_seen_anomaly(a)
    assert steps[:, 0, 0].tolist() == [0, 1, 2] and (last == 2).all()
    assert cube.damped(last, steps, 0.5, 1)[2, 0, 0] == pytest.approx(2 * 0.5 ** 3)


@pytest.fixture(scope="module")
def kochi():
    sp = GridSpec(**json.loads((DATA / "grids" / "specs.json").read_text())["kochi"])
    return sp, gpd.read_file(DATA / "grids" / "kochi.gpkg")


def fake_raw(tmp, sp, years, bump_after=None):
    r = np.random.default_rng(0)
    for period in ("day", "night"):
        for y in range(years[0], years[1] + 1):
            for m in range(1, 13):
                d = np.arange(D(f"{y}-{m:02d}-01"), D(f"{y}-{m % 12 + 1:02d}-01" if m < 12 else f"{y + 1}-01-01"))
                doy = (d - d.astype("datetime64[Y]")).astype(int)
                L = (32 + 4 * np.sin(2 * np.pi * doy / 365.25))[:, None, None] + r.normal(0, 1, (len(d), sp.height, sp.width))
                L[r.random(L.shape) < 0.5] = np.nan
                if bump_after is not None:
                    L[d >= bump_after] += 50                       # a huge change in the future
                f = tmp / "lst" / f"aqua_{period}" / "kochi" / f"{y}-{m:02d}.npz"
                f.parent.mkdir(parents=True, exist_ok=True)
                np.savez(f, dates=d, lst=L.astype("float32"), q=np.ones_like(L, "float16"), vt=np.full_like(L, 13.5, "float16"))


def test_targets_shift_and_no_leakage(tmp_path, kochi):
    sp, cells = kochi
    years = (2018, 2020)
    fake_raw(tmp_path / "a", sp, years)
    fake_raw(tmp_path / "b", sp, years, bump_after=D("2020-06-01"))
    A = cube.build_city(tmp_path / "a", "kochi", cells, sp, years, 3)
    B = cube.build_city(tmp_path / "b", "kochi", cells, sp, years, 3)
    t = int(np.flatnonzero(A["dates"] < D("2020-06-01"))[-1])   # last window before the change
    # targets are the next windows' anomalies
    assert np.allclose(A["y"][t - 5, 0], np.nan_to_num(A["dyn"]["anom_aqua_day"][t - 4] * cube.ANOM_SCALE), atol=1e-4)
    # leakage: a change after the forecast date must not move any input at or before it
    # (climatology uses training years only, 2003-2019, so 2020 data cannot reach it)
    for n in DYNAMIC:
        assert np.array_equal(A["dyn"][n][:t - 2], B["dyn"][n][:t - 2]), n
    assert np.array_equal(A["damped"][:t - 2], B["damped"][:t - 2])
    assert A["w"][:, 0][~(A["static"][-1] > 0.5)[None].repeat(len(A["dates"]), 0)].max() == 0   # sea never weighted


def test_era5_land_windows_keep_values(tmp_path):
    """Regression: the hourly table once re-aligned to a time index and came out all NaN."""
    starts = cube.windows((2019, 2019))[:2]
    t = pd.date_range("2019-01-01", periods=16 * 24, freq="h")
    d = pd.DataFrame({"t": t.strftime("%Y-%m-%dT%H:%M"), "temperature_2m": 300.0, "dewpoint_temperature_2m": 295.0,
                      "u_component_of_wind_10m": 3.0, "v_component_of_wind_10m": -1.0,
                      "total_precipitation_hourly": 0.001, "volumetric_soil_water_layer_1": 0.3,
                      "surface_solar_radiation_downwards_hourly": 3600.0 * 200})
    f = tmp_path / "table" / "era5_land" / "x" / "2019-01.csv.gz"; f.parent.mkdir(parents=True)
    d.to_csv(f, index=False)
    w = cube.era5_windows(tmp_path, "x", starts, 73.0)
    assert w["t2m"].round(2).tolist() == [26.85, 26.85] and w["u_day"].tolist() == [3.0, 3.0]
    assert w["solar"].round(1).tolist() == [200.0, 200.0] and w["rain_log1p"].round(3).iloc[0] == round(np.log1p(24 * 1.0), 3)


def test_gfs_uses_only_runs_issued_by_the_forecast_date(tmp_path):
    starts = cube.windows((2019, 2019))[:3]
    runs = pd.date_range("2019-01-01", "2019-01-24", freq="D")
    cols = {f"{v}_{s}": 1.0 for v in cube.GFS_COLS.values() for s in ("d1_8", "d9_16")}
    d = pd.DataFrame([{"run": r.strftime("%Y-%m-%dT00:00"), "n_d1_8": 144, "n_d9_16": 28, **cols} for r in runs])
    d["temperature_2m_above_ground_d1_8"] = np.arange(len(runs), dtype=float)      # value = day of the run
    f = tmp_path / "table" / "gfs" / "x" / "2019-01.csv.gz"; f.parent.mkdir(parents=True)
    d.to_csv(f, index=False)
    F, ok = cube.gfs_future(tmp_path, "x", starts, (1.0, 0.0))
    from urban_heat.channels import FUTURE
    i = FUTURE.index("f_t2m")
    assert ok and F[0, 0, i] == 7 and F[1, 0, i] == 15                 # runs of 8 and 16 Jan: last day of windows 0, 1
    assert (F[:, 2, FUTURE.index("f_available")] == 0).all()           # no GFS beyond 16 days
