"""Phase 2 logic that needs no Earth Engine account: windows, tasks, restart log, retries, alignment."""
import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

from urban_heat.data import download as dl
from urban_heat.config import DATA, city_names
from urban_heat.data.grid import GridSpec


def test_windows_match_the_official_8_day_product():
    w = dl.windows(2019)
    assert len(w) == 46 and w[0][0] == dt.date(2019, 1, 1)
    assert all((b - a).days == 8 for a, b in w[:-1])
    assert w[-1][1] == dt.date(2020, 1, 1) and (w[-1][1] - w[-1][0]).days == 5
    assert (dl.windows(2020)[-1][1] - dl.windows(2020)[-1][0]).days == 6        # leap year


def test_every_core_entry_has_a_known_kind():
    for k, e in dl.entries().items():
        assert e["kind"] in {"lst_daily", "stack", "static", "box_hourly", "gfs"}, k
        assert e["tier"] in {"core", "extra"}, k


def test_tasks_respect_dataset_dates_and_periods():
    t = dl.make_tasks(["mumbai"], ["terra", "viirs_day", "era5_land", "landsat9", "ghsl_pop", "dynamic_world"], [2012, 2026])
    by = pd.DataFrame([vars(x) | {"key": x.key} for x in t])
    terra = by[by.dataset == "terra"]
    assert set(terra.period) == {"Day", "Night"} and terra.end.max() <= dt.date(2027, 1, 1)
    assert not ((terra.start > dt.date(2026, 12, 1))).any()                     # Terra ended 1 Dec 2026
    assert set(by[by.dataset == "viirs_day"].period) == {"Day"}
    assert by[by.dataset == "landsat9"].label.tolist() == ["2026"]              # Landsat 9 starts late 2021
    assert len(by[by.dataset == "ghsl_pop"]) == 10
    assert by[by.dataset == "dynamic_world"].label.tolist() == ["2025"]         # previous year only, from 2015
    assert by.key.is_unique


def test_stack_bands_orders_days():
    a = {f"{i}_{d}_{b}": np.full((2, 3), i, "float32") for i, d in enumerate(["20190103", "20190101"]) for b in ("lst", "q", "vt")}
    dates, out = dl.stack_bands(a)
    assert list(dates.astype(str)) == ["2019-01-01", "2019-01-03"]
    assert out["lst"].shape == (2, 2, 3) and out["lst"][0, 0, 0] == 1


def test_retry_doubles_then_splits():
    calls, waits = [], []

    def busy():
        calls.append(1)
        if len(calls) < 3:
            raise RuntimeError("Too many concurrent aggregations")
        return "ok"
    assert dl.retry(busy, sleep=waits.append) == "ok" and waits == [2.0, 4.0]
    with pytest.raises(dl.SplitRequest):
        dl.retry(lambda: (_ for _ in ()).throw(RuntimeError("Computation timed out.")), sleep=waits.append)


def test_run_skips_finished_rows_and_retries_failed(tmp_path, monkeypatch):
    tasks = dl.make_tasks(["kochi"], ["era5_land"], [2019])[:3]
    seen, state = [], {"first_run": True}

    def fake(task, spec, entry, out):
        seen.append(task.key)
        if task.label == "2019-02" and state["first_run"]:
            raise RuntimeError("boom")
        return dl._save_csv(task.path(out), pd.DataFrame({"t": [1]})), 1, 0.0
    monkeypatch.setattr(dl, "run_task", fake)
    specs = {"kochi": None}
    log = dl.run(tasks, specs, tmp_path, 2, log=lambda *_: None)
    assert (log.status == "failed").sum() == 1
    seen.clear(); state["first_run"] = False
    log = dl.run(tasks, specs, tmp_path, 2, log=lambda *_: None)
    assert seen == [tasks[1].key] and (log.status == "done").all()


def test_alignment_check(tmp_path):
    sp = {k: GridSpec(**v) for k, v in json.loads((DATA / "grids" / "specs.json").read_text()).items()}
    s = sp["kochi"]
    good = tmp_path / "lst" / "aqua_day" / "kochi"; good.mkdir(parents=True)
    np.savez(good / "2019-01.npz", lst=np.zeros((3, s.height, s.width)))
    assert dl.check_alignment(tmp_path, sp).empty
    np.savez(good / "2019-02.npz", lst=np.zeros((3, s.height + 1, s.width)))
    assert len(dl.check_alignment(tmp_path, sp)) == 1


def test_hyderabad_is_test_only():
    assert "hyderabad" not in city_names() and len(city_names()) == 8
    assert city_names(include_test=True)[-1] == "hyderabad"


def test_period_fetched_before_it_ended_is_refetched(tmp_path):
    import datetime as dt
    from urban_heat.data.download import RunLog, Task
    t = Task("kochi", "era5_land", "box_hourly", "", dt.date(2026, 12, 1), dt.date(2027, 1, 1), "2026-12")
    t.path(tmp_path).parent.mkdir(parents=True); t.path(tmp_path).write_text("x")
    rl = RunLog(tmp_path)
    rl.rows[t.key] = {"status": "done", "time": "2026-12-18T10:00:00"}
    assert not rl.done(t, tmp_path)                       # December was still running when fetched
    rl.rows[t.key] = {"status": "done", "time": "2027-01-03T10:00:00"}
    assert rl.done(t, tmp_path)
