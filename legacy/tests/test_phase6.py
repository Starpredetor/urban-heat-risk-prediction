"""Phase 6 baseline functions on hand-made inputs (SRS FR-6.1 to FR-6.3)."""

from datetime import date

import numpy as np
import pytest

from urban_heat import baseline as bl


def test_metrics_formulas():
    y, yhat = np.array([30.0, 32.0, 34.0]), np.array([31.0, 31.0, 37.0])
    m = bl.metrics(y, yhat)
    assert m["mae_c"] == pytest.approx((1 + 1 + 3) / 3)
    assert m["rmse_c"] == pytest.approx(np.sqrt((1 + 1 + 9) / 3))
    assert m["r2"] == pytest.approx(1 - 11 / 8)                 # SS_tot = 4 + 0 + 4
    assert m["mean_error_c"] == pytest.approx(1.0)
    assert bl.metrics(y, y)["r2"] == 1.0


def test_split_is_by_whole_years_and_disjoint():
    assert [bl.split_of(y) for y in (2013, 2014, 2019, 2020, 2022, 2023, 2025, 2026)] == \
        [None, "train", "train", "validation", "validation", "test", "test", None]
    years = [set(range(a, b + 1)) for a, b in bl.SPLITS.values()]
    assert not (years[0] & years[1] or years[0] & years[2] or years[1] & years[2])
    assert max(years[0]) < min(years[1]) and max(years[1]) < min(years[2])     # chronological


def test_index_year_never_uses_a_later_landsat_year():
    ly = (2014, 2017, 2020, 2023, 2025)
    assert bl.index_year(2013, ly) is None
    assert [bl.index_year(y, ly) for y in (2014, 2016, 2017, 2022, 2024, 2025)] == [2014, 2014, 2017, 2020, 2023, 2025]


def test_lag_features_use_only_earlier_composites():
    nan = np.nan
    stack = np.array([[[20.0]], [[nan]], [[22.0]], [[nan]], [[nan]], [[99.0]]])
    lags = bl.lag_features(stack, 5, n_lags=3, lookback=12)
    assert np.isnan(lags["lst_prev_1"][0, 0]) and np.isnan(lags["lst_prev_2"][0, 0])
    assert lags["lst_prev_3"][0, 0] == 22.0
    assert lags["lst_last_valid"][0, 0] == 22.0 and lags["composites_since_last_valid"][0, 0] == 3
    assert 99.0 not in [float(a[0, 0]) for a in lags.values()]            # the target itself never leaks in
    short = bl.lag_features(stack, 5, n_lags=3, lookback=2)                 # nothing valid in the last 2
    assert np.isnan(short["lst_last_valid"][0, 0]) and np.isnan(short["composites_since_last_valid"][0, 0])
    first = bl.lag_features(stack, 0)
    assert all(np.isnan(a[0, 0]) for a in first.values())


def _toy_inputs():
    ids = np.array([[1, 2, 0]])
    dates = [date(2019, 12, 19), date(2019, 12, 27), date(2020, 1, 1), date(2023, 1, 1)]
    stack = np.array([[[30.0, 31.0, 40.0]], [[32.0, np.nan, 40.0]], [[33.0, 34.0, 40.0]], [[np.nan, 35.0, 40.0]]])
    static = {k: np.full((1, 3), 0.25, np.float32) for k in bl.SHARES}
    landsat = {y: {k: np.full((1, 3), y / 10000, np.float32) for k in bl.INDICES} for y in (2014, 2017, 2020, 2023, 2025)}
    era5 = {d: {k: np.full((1, 3), 25.0, np.float32) for k in bl.WEATHER} for d in dates}
    return stack, dates, ids, static, landsat, era5


def test_build_table_rows_targets_and_splits():
    stack, dates, ids, static, landsat, era5 = _toy_inputs()
    df = bl.build_table(stack, dates, ids, static, landsat, era5)
    # outside-city cell (id 0) and cloudy targets are excluded
    assert (df.city_id > 0).all() and df.lst_c.notna().all()
    assert len(df) == 2 + 1 + 2 + 1
    assert set(df.columns) >= set(bl.FEATURES) | {bl.TARGET, "split", "date"}
    assert df[df.date == "2020-01-01"].split.unique().tolist() == ["validation"]
    assert df[df.date == "2023-01-01"].split.unique().tolist() == ["test"]
    # every pixel of one composite is in one set (FR-6.3)
    assert (df.groupby("date").split.nunique() == 1).all()
    # indices come from the latest selected Landsat year at or before the composite year
    assert df[df.year == 2019].ndvi.unique().tolist() == pytest.approx([0.2017])
    assert df[df.year == 2023].ndvi.unique().tolist() == pytest.approx([0.2023])
    # the previous observation is from the preceding composite only
    row = df[(df.date == "2020-01-01") & (df.city_id == 2)].iloc[0]
    assert np.isnan(row.lst_prev_1) and row.lst_prev_2 == 31.0 and row.lst_last_valid == 31.0


def test_error_maps_per_cell():
    import pandas as pd
    test = pd.DataFrame({"row": [0, 0, 1], "col": [0, 0, 1], bl.TARGET: [30.0, 32.0, 28.0]})
    m = bl.error_maps(test, np.array([31.0, 31.0, 30.0]), (2, 2))
    assert m["mae_c"][0, 0] == pytest.approx(1.0) and m["mean_error_c"][0, 0] == pytest.approx(0.0)
    assert m["mean_error_c"][1, 1] == pytest.approx(2.0) and m["test_samples"][0, 0] == 2
    assert np.isnan(m["mae_c"][0, 1])


def test_random_forest_learns_a_simple_relation():
    rng = np.random.default_rng(0)
    X = rng.random((400, len(bl.FEATURES)))
    y = 30 + 5 * X[:, 0]
    model = bl.make_model(max_depth=8, colsample_bynode=1.0, n_trees=30, device="cpu").fit(X[:300], y[:300])
    assert bl.metrics(y[300:], model.predict(X[300:]))["r2"] > 0.9


def test_random_forest_mode_is_one_round_of_averaged_trees():
    p = bl.make_model(device="cpu").get_params()
    assert p["n_estimators"] == 1 and p["num_parallel_tree"] == bl.N_TREES and p["learning_rate"] == 1.0
    assert p["subsample"] < 1.0                                   # each tree sees a different sample


def test_random_forest_trains_on_cuda():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    rng = np.random.default_rng(1)
    X = rng.random((2000, len(bl.FEATURES)))
    y = 30 + 5 * X[:, 0]
    model = bl.make_model(max_depth=8, n_trees=20, device="cuda").fit(X, y)
    assert model.get_params()["device"] == "cuda"
    cpu = bl.make_model(max_depth=8, n_trees=20, device="cpu").fit(X, y)
    # row sampling uses a different random stream per device, so compare accuracy, not identical trees
    gpu_m, cpu_m = bl.metrics(y, model.predict(X)), bl.metrics(y, cpu.predict(X))
    assert gpu_m["r2"] > 0.95 and cpu_m["r2"] > 0.95
    assert abs(gpu_m["rmse_c"] - cpu_m["rmse_c"]) < 0.1
