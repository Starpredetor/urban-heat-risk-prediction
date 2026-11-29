"""Phase 8 two-city experiment logic on hand-made inputs (SRS FR-8.1 to FR-8.4). No training."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from urban_heat import experiments as ex, sequences as sq


def _data():
    dates = [date(2019, 1, 1) + timedelta(days=8 * i) for i in range(60)]
    ids = np.array([[1, 1, 2, 0]])
    lst = np.full((len(dates), 1, 4), 30.0, np.float32)
    lst[:, 0, 2] = np.nan                       # Navi Mumbai cloudy ...
    lst[50, 0, 2] = 31.0                        # ... except once, in 2020
    x = np.ones((len(dates), len(sq.CHANNELS), 1, 4), np.float32)
    tv = np.isfinite(lst) & (ids > 0)[None]
    return {"x": x, "lst": lst, "ids": ids, "dates": dates, "target_valid": tv,
            "windows": {s: sq.windows(dates, tv.any(axis=(1, 2)), s) for s in sq.SPLITS}}


def test_restrict_hides_the_other_city_completely():
    data = _data()
    m = ex.restrict(data, ("mumbai",))
    assert (m["x"][:, :, 0, :2] == 1).all() and (m["x"][:, :, 0, 2:] == 0).all()    # Navi + outside zeroed
    assert not m["target_valid"][:, 0, 2].any() and m["target_valid"][:, 0, :2].all()
    assert (data["x"] == 1).all()                                                      # original untouched
    n = ex.restrict(data, ("navi_mumbai",))
    # windows follow the restricted targets: Navi has one valid composite (index 50, a 2020 date)
    assert len(n["windows"]["train"]) == 0 and set(n["windows"]["validation"]) == {48, 49, 50}
    both = ex.restrict(data, ("mumbai", "navi_mumbai"))
    assert (both["x"][:, :, 0, :3] == 1).all() and (both["x"][:, :, 0, 3] == 0).all()


def test_experiment_labels():
    assert ex.experiment_of("mumbai", "mumbai") == "A" and ex.experiment_of("navi_mumbai", "navi_mumbai") == "A"
    assert ex.experiment_of("both", "mumbai") == "B"
    assert ex.experiment_of("mumbai", "navi_mumbai") == "C" and ex.experiment_of("navi_mumbai", "mumbai") == "C"


def test_score_compares_with_persistence_on_the_same_samples():
    table = pd.DataFrame({"horizon": [1, 1, 1], "lst_c": [30.0, 32.0, 34.0], "convlstm_c": [31.0, 32.0, 99.0],
                          "persistence_c": [29.0, 30.0, np.nan]})
    rows = ex.score(table, "mumbai", "navi_mumbai")
    assert [r["model"] for r in rows] == ["ConvLSTM", "persistence"]
    assert all(r["experiment"] == "C" and r["n"] == 2 for r in rows)        # the cell without persistence is dropped
    assert rows[0]["mae_c"] == pytest.approx(0.5) and rows[1]["mae_c"] == pytest.approx(1.5)


def test_transfer_gaps():
    def r(tr, te, rmse):
        return {"model": "ConvLSTM", "trained_on": tr, "tested_on": te, "horizon": 1, "rmse_c": rmse}
    rows = [r("mumbai", "mumbai", 1.5), r("navi_mumbai", "mumbai", 2.0), r("both", "mumbai", 1.4),
            r("navi_mumbai", "navi_mumbai", 1.8), r("mumbai", "navi_mumbai", 1.9), r("both", "navi_mumbai", 1.7),
            {"model": "persistence", "trained_on": "mumbai", "tested_on": "mumbai", "horizon": 1, "rmse_c": 9.0}]
    g = {x["tested_on"]: x for x in ex.transfer_gaps(rows)}
    assert g["mumbai"]["gap_other_city_c"] == pytest.approx(0.5) and g["mumbai"]["gap_both_cities_c"] == pytest.approx(-0.1)
    assert g["navi_mumbai"]["gap_other_city_c"] == pytest.approx(0.1)


def test_write_report_covers_every_experiment(tmp_path, monkeypatch):
    monkeypatch.setattr(ex, "REPORT", tmp_path / "report.md")
    rows = []
    for tr in ex.TRAIN_SETS:
        for te in ("mumbai", "navi_mumbai"):
            table = pd.DataFrame({"horizon": [1, 2, 3] * 2, "lst_c": [30.0, 31.0, 32.0, 33.0, 34.0, 35.0],
                                  "convlstm_c": [30.5] * 6, "persistence_c": [31.0] * 6})
            rows += ex.score(table, tr, te)
    before = [dict(r) for r in rows]
    text = ex.write_report(rows).read_text(encoding="utf-8")
    assert rows == before                                                   # caller's rows not modified
    for city in ("Mumbai", "Navi Mumbai"):
        for days in (8, 16, 24):
            assert f"## Tested on {city}, {days} days ahead" in text
    assert "| A |" in text and "| B |" in text and "| C |" in text and "| reference |" in text
    assert "Transfer gap" in text
