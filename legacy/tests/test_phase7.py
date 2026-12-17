"""Phase 7 sequences and ConvLSTM pieces on hand-made inputs (SRS FR-7.1 to FR-7.7). No training."""

from datetime import date, timedelta

import numpy as np
import pytest

from urban_heat import convlstm as cl, sequences as sq

torch = pytest.importorskip("torch")


def _dates(start_year, n):
    d0 = date(start_year, 1, 1)
    return [d0 + timedelta(days=8 * i) for i in range(n)]


def test_split_years_are_chronological_and_disjoint():
    spans = list(sq.SPLITS.values())
    assert spans == sorted(spans)
    assert all(a[1] < b[0] for a, b in zip(spans, spans[1:]))


def test_training_stats_use_only_training_years():
    dates = [date(2019, 6, 1), date(2020, 6, 1)]
    lst = np.array([[[10.0, 20.0]], [[1000.0, 1000.0]]])          # validation-year values must not leak in
    weather = {"w": np.array([[[1.0, np.nan]], [[50.0, 50.0]]])}
    s = sq.training_stats(lst, weather, dates)
    assert s["lst"] == {"mean": 15.0, "std": 5.0}
    assert s["w"]["mean"] == 1.0


def test_assemble_channels_and_missing_values():
    dates = [date(2010, 1, 1), date(2010, 7, 4)]
    lst = np.array([[[30.0, np.nan]], [[34.0, 32.0]]], np.float32)
    weather = {k: np.full(lst.shape, 25.0, np.float32) for k in sq.WEATHER}
    weather[sq.WEATHER[0]][1, 0, 1] = np.nan
    static = {"share_vegetation": np.array([[0.2, np.nan]]), "share_built_up": np.array([[0.7, 0.1]])}
    stats = {"lst": {"mean": 30.0, "std": 2.0}, **{k: {"mean": 25.0, "std": 1.0} for k in sq.WEATHER}}
    x = sq.assemble(lst, weather, static, dates, stats)
    c = {name: j for j, name in enumerate(sq.CHANNELS)}
    assert x.shape == (2, len(sq.CHANNELS), 1, 2) and np.isfinite(x).all()
    assert x[1, c["lst"], 0, 0] == pytest.approx(2.0) and x[0, c["lst"], 0, 1] == 0.0
    assert x[:, c["lst_valid"]].tolist() == [[[1, 0]], [[1, 1]]]
    assert x[1, c["share_built_up"], 0, 0] == pytest.approx(0.7) and x[0, c["share_vegetation"], 0, 1] == 0.0
    assert x[0, c["season_sin"], 0, 0] == pytest.approx(0.0) and x[0, c["season_cos"], 0, 0] == pytest.approx(1.0)


def test_windows_never_cross_into_a_later_split_and_skip_empty_targets():
    dates = _dates(2019, 60)                       # spans 2019-2020
    has = np.ones(len(dates), bool)
    has[20:23] = False                             # three cloudy composites in a row
    tr, va = sq.windows(dates, has, "train"), sq.windows(dates, has, "validation")
    for t in tr:
        assert all(dates[t + h].year <= 2019 for h in range(sq.HORIZONS))
        assert t >= sq.N_IN
    assert 20 not in tr and 19 in tr               # window 20..22 has no valid target; 19..21 has one
    assert all(dates[t].year == 2020 for t in va)  # validation inputs may start in 2019, targets may not
    assert set(tr).isdisjoint(va)


def test_batch_inputs_end_before_targets():
    T = 20
    x = torch.arange(T, dtype=torch.float32).view(T, 1, 1, 1)
    y = torch.arange(T, dtype=torch.float32).view(T, 1, 1) + 100
    m = torch.ones(T, 1, 1, dtype=torch.bool)
    inp, yb, _ = cl.batch_of(x, y, m, torch.tensor([12, 15]), n_in=12, horizons=3)
    assert inp.shape == (2, 12, 1, 1, 1) and yb.shape == (2, 3, 1, 1)
    assert inp[0, :, 0, 0, 0].tolist() == list(range(0, 12))        # composites 0..11 for target 12
    assert yb[1, :, 0, 0].tolist() == [115, 116, 117]


def test_masked_mse_ignores_cells_without_target():
    pred = torch.tensor([1.0, 2.0, 100.0])
    target = torch.tensor([0.0, 0.0, 0.0])
    assert float(cl.masked_mse(pred, target, torch.tensor([True, True, False]))) == pytest.approx(2.5)
    assert float(cl.masked_mse(pred, target, torch.zeros(3, dtype=torch.bool))) == 0.0


def test_model_maps_a_sequence_to_one_map_per_horizon():
    model = cl.build_model(in_channels=len(sq.CHANNELS), hidden=(4, 4), horizons=3)
    out = model(torch.zeros(2, sq.N_IN, len(sq.CHANNELS), 47, 34))
    assert out.shape == (2, 3, 47, 34)


def test_persistence_is_latest_valid_input_observation():
    lst = np.array([[[20.0, np.nan]], [[21.0, np.nan]], [[np.nan, np.nan]], [[99.0, 99.0]]])
    p = cl.persistence(lst, 3, n_in=3)
    assert p[0, 0] == 21.0 and np.isnan(p[0, 1])


def test_compare_baselines_uses_shared_samples():
    import pandas as pd
    table = pd.DataFrame({"date": ["2023-01-01"] * 3 + ["2023-01-09"], "horizon": [1, 1, 1, 2],
                          "row": [0, 0, 1, 0], "col": [0, 1, 0, 0], "lst_c": [30.0, 31.0, 32.0, 33.0],
                          "convlstm_c": [30.0, 31.0, 34.0, 33.0], "persistence_c": [29.0, np.nan, 32.0, 31.0]})
    rf = pd.DataFrame({"date": ["2023-01-01"], "row": [0], "col": [0], "predicted_c": [31.0]})
    rows = {(r["horizon"], r["model"]): r for r in cl.compare_baselines(table, rf)}
    assert rows[(1, "Random Forest")]["n"] == 1 and rows[(1, "ConvLSTM")]["n"] == 1   # cell (0,1) lacks persistence
    assert rows[(1, "Random Forest")]["mae_c"] == 1.0 and rows[(1, "persistence")]["mae_c"] == 1.0
    assert (2, "Random Forest") not in rows and rows[(2, "persistence")]["mae_c"] == 2.0
