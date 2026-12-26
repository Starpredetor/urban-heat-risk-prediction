"""Regression tests for the bugs fixed in Phase 1 of docs/CLEANUP_PLAN.md."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
from urban_heat.data import cube  # noqa: E402
from urban_heat.channels import DYNAMIC, STATIC  # noqa: E402
from urban_heat.config import DATA  # noqa: E402
from urban_heat.data.grid import GridSpec  # noqa: E402

D = np.datetime64


# ---------- target dates ----------

def test_target_window_follows_the_official_windows_across_new_year():
    assert cube.target_window(D("2026-12-19"), 1) == (D("2026-12-27"), D("2026-12-31"))   # last window is short
    assert cube.target_window(D("2026-12-19"), 2) == (D("2027-01-01"), D("2027-01-08"))
    assert cube.target_window(D("2026-12-19"), 3) == (D("2027-01-09"), D("2027-01-16"))
    assert cube.target_window(D("2026-06-02"), 1) == (D("2026-06-10"), D("2026-06-17"))


# ---------- the live update must not touch the training cubes or refit the scalers ----------

def test_live_update_builds_apart_from_training_with_frozen_scalers(tmp_path, monkeypatch):
    import run_update as ru
    assert ru.TRAIN_CUBES.resolve() == (DATA / "cubes").resolve()
    (tmp_path / "scalers.json").write_text("{}")                # the real one is not in Git
    monkeypatch.setattr(ru, "TRAIN_CUBES", tmp_path)
    seen = []

    def fake_sh(cmd):
        seen.append(cmd)
        raise SystemExit("stop after the cube step")
    monkeypatch.setattr(ru, "sh", fake_sh)
    monkeypatch.setattr(sys, "argv", ["run_update.py", "--config", str(ROOT / "config/experiments/main3.yaml"),
                                      "--cities", "mumbai", "--skip-download"])
    with pytest.raises(SystemExit):
        ru.main()
    cmd = seen[0]; arg = lambda k: Path(cmd[cmd.index(k) + 1]).resolve()
    assert arg("--out") not in ((DATA / "cubes").resolve(), tmp_path.resolve())
    assert arg("--scalers") == (tmp_path / "scalers.json").resolve()


def test_cubes_built_with_given_scalers_use_them_unchanged(tmp_path):
    from test_cube import fake_raw
    sp = GridSpec(**json.loads((DATA / "grids" / "specs.json").read_text())["kochi"])
    fake_raw(tmp_path / "raw" / "a", sp, (2018, 2019))
    names = cube.STANDARDISE + ["static_" + n for n in cube.STANDARDISE_STATIC]
    frozen = {n: [1.0, 2.0] for n in names}; frozen["season_day"] = [10.0, 20.0]
    f = tmp_path / "scalers.json"; f.write_text(json.dumps({"scalers": frozen}))
    subprocess.run([sys.executable, str(ROOT / "scripts/build_cubes.py"), "--cities", "kochi", "--raw", str(tmp_path / "raw"),
                    "--out", str(tmp_path / "out"), "--years", "2018", "2019", "--scalers", str(f)], check=True, capture_output=True)
    assert json.loads((tmp_path / "out" / "scalers.json").read_text())["scalers"] == frozen
    assert not (tmp_path / "out" / "_tmp_links").exists()       # temporary links are cleaned up
    z = np.load(tmp_path / "out" / "kochi.npz")
    land = z["static"][STATIC.index("land")] > 0.5
    season = z["dyn"][:, DYNAMIC.index("season_day")].astype("float32")[:, land] * 20 + 10
    assert abs(season.mean() - 32) < 1                            # made-up season: 32 deg C on average


# ---------- gap filling uses training years only ----------

def test_gap_fill_mean_ignores_later_years():
    v = np.array([np.nan, 1.0, 3.0, 100.0], "float32"); train = np.array([True, True, True, False])
    assert cube.fill_with_train_mean(v, train).tolist() == [2.0, 1.0, 3.0, 100.0]
    assert cube.fill_with_train_mean(np.full(4, np.nan), train).tolist() == [0.0] * 4


# ---------- persistence, uncertainty, bootstrap ----------

def test_persistence_is_the_last_seen_anomaly():
    from urban_heat.models import gbm
    dyn = np.zeros((4, len(DYNAMIC), 1, 1), "float32")
    dyn[1, DYNAMIC.index("anom_aqua_day")] = 2 / cube.ANOM_SCALE; dyn[1, DYNAMIC.index("mask_aqua_day")] = 1
    p = gbm.persistence({"dyn": dyn})                              # seen in window 1 only, then cloudy
    assert p.shape == (4, 6, 1, 1)
    assert np.allclose(p[:, 0, 0, 0], [0, 2, 2, 2], atol=1e-5) and not p[:, 3:].any()


def test_total_uncertainty_adds_ensemble_spread_and_model_sigma():
    from urban_heat.evaluation.hotspots import total_sd
    mean = np.array([[0.0], [2.0]]); sigma = np.array([[2.0], [2.0]])        # spread 1, sigma 2
    assert total_sd(mean, sigma)[0] == pytest.approx(5 ** 0.5)


def test_block_bootstrap_can_draw_every_date():
    from urban_heat.evaluation.bootstrap import block_draw
    rng = np.random.default_rng(0)
    draws = [block_draw(rng, 20, 6) for _ in range(500)]
    assert all(len(d) == 20 for d in draws)
    assert set(np.concatenate(draws)) == set(range(20))
    assert block_draw(rng, 4, 6).max() < 4                        # fewer dates than one block
    count = np.bincount(np.concatenate([block_draw(rng, 20, 6) for _ in range(20000)]), minlength=20)
    assert count.min() > 0.95 * count.mean()                      # first and last dates as often as the others


def test_cities_share_the_drawn_dates():
    from urban_heat.evaluation.bootstrap import shared_draw
    d = shared_draw(np.random.default_rng(0), {"a": 20, "b": 20}, 6)
    assert np.array_equal(d["a"], d["b"])
    with pytest.raises(ValueError):
        shared_draw(np.random.default_rng(0), {"a": 20, "b": 19}, 6)


# ---------- the report says what the numbers say ----------

@pytest.mark.parametrize("ci, word", [([0.01, 0.03], "better"), ([-0.03, -0.01], "worse"), ([-0.01, 0.02], "tied")])
def test_report_wording_follows_the_interval(ci, word):
    from make_results import verdict
    assert word in verdict({"value": sum(ci) / 2, "ci95": ci})


def test_report_includes_the_ablation(tmp_path):
    from make_results import ablation_section
    pair = {"question": "N1: staleness gate", "compare": "E - D", "difference": -0.0042, "ci95": [-0.006, 0.0052], "beyond_chance": False}
    var = {"variant": "D", "description": "no gate", "seeds": 3, "skill_seed_mean": 0.0419, "ci95": [0.026, 0.0604],
           "single_seed_mean": 0.0328, "single_seed_sd": 0.0067}
    for years, name in (([2021, 2021], "compare_main3.json"), ([2022, 2026], "compare_main3_test.json")):
        (tmp_path / name).write_text(json.dumps({"years": years, "variants": [var], "pairs": [pair]}))
    text = ablation_section(tmp_path, [2022, 2026])
    assert "2022-2026" in text and "staleness gate" in text and "-0.004" in text
    assert ablation_section(tmp_path / "none", [2022, 2026]) == ""


# ---------- saved LightGBM models ----------

def _tiny(tmp_path):
    from urban_heat.channels import FUTURE
    r = np.random.default_rng(0); T, H, W = 60, 12, 12
    c = dict(dyn=r.normal(size=(T, len(DYNAMIC), H, W)).astype("float32"), static=np.ones((len(STATIC), H, W), "float32"),
             future=np.zeros((T, 3, len(FUTURE), H, W), "float32"), damped=np.zeros((T, 6, H, W), "float32"),
             y=r.normal(size=(T, 6, H, W)).astype("float32"), w=np.ones((T, 6, H, W), "float32"))
    (tmp_path / "kochi.npz").write_bytes(b"x")
    return {"name": "t", "track": "B", "data": {"cubes": str(tmp_path)}}, {"kochi": c}, {"kochi": np.arange(7, 50)}


def test_feature_names_match_the_feature_table(tmp_path):
    from urban_heat.models import gbm
    cfg, cubes, _ = _tiny(tmp_path)
    for track in "AB":
        assert gbm.features(cubes["kochi"], 10, track).shape[1] == len(gbm.feature_names(track))


@pytest.mark.slow
def test_lightgbm_models_are_reused_until_the_cubes_change(tmp_path, monkeypatch):
    from urban_heat.models import gbm
    cfg, cubes, times = _tiny(tmp_path); X = gbm.features(cubes["kochi"], 10, "B")
    first = gbm.predict(gbm.load_or_fit(cfg, tmp_path, cubes, times), X)

    def no_training(*a):
        raise RuntimeError("trained again")
    monkeypatch.setattr(gbm, "fit", no_training)
    assert np.allclose(gbm.predict(gbm.load_or_fit(cfg, tmp_path, cubes, times), X), first, atol=1e-6)
    (tmp_path / "kochi.npz").write_bytes(b"new cube")
    with pytest.raises(RuntimeError, match="trained again"):
        gbm.load_or_fit(cfg, tmp_path, cubes, times)


# ---------- rolling folds and drift correction ----------

def test_drift_offsets_use_only_errors_known_on_the_forecast_date():
    from urban_heat.evaluation import drift
    r = np.random.default_rng(0); y = r.normal(1.0, 1.0, (60, 6, 5, 5)); w = (r.random(y.shape) > 0.4).astype(float); p = np.zeros_like(y)
    a = drift.offsets(p, y, w)
    for k in range(6):
        h, t = k % 3 + 1, 40
        y2 = y.copy(); y2[t - h + 1:, k] += 100                    # targets that are observed after date t
        b = drift.offsets(p, y2, w)
        assert np.array_equal(a[:t + 1, k], b[:t + 1, k]) and b[t + 1, k] > a[t + 1, k] + 0.5


def test_drift_offsets_remove_half_of_a_lasting_bias_after_a_full_window():
    from urban_heat.evaluation import drift
    y = np.full((60, 6, 4, 4), 2.0); w = np.ones_like(y)
    assert np.allclose(drift.offsets(np.zeros_like(y), y, w)[-1], 2.0 * drift.WINDOW / (drift.WINDOW + drift.SHRINK))
    assert np.allclose(drift.offsets(np.zeros_like(y), y, np.zeros_like(y)), 0)              # nothing seen: no shift


def test_fold_never_reaches_the_scored_year():
    from urban_heat.config import experiment
    d = experiment(ROOT / "config/experiments/main3.yaml", fold=2016)["data"]
    assert (d["train_years"], d["val_years"], d["cubes"]) == ([2003, 2016], [2017, 2017], "data/folds/2016")


def test_short_gfs_runs_do_not_count_as_eight_day_forecasts(tmp_path):
    import pandas as pd
    from urban_heat.channels import FUTURE
    runs = pd.date_range("2016-07-01", "2016-08-31"); full = runs >= "2016-07-24"
    d = pd.DataFrame({"run": runs, "n_d1_8": np.where(full, 144, 12), "n_d9_16": np.where(full, 28, 0)})
    for band in cube.GFS_COLS.values():
        d[f"{band}_d1_8"] = d[f"{band}_d9_16"] = 1.0
    out = tmp_path / "table/gfs/kochi"; out.mkdir(parents=True); d.to_csv(out / "2016.csv.gz", index=False)
    starts = cube.windows((2016, 2016)); F, found = cube.gfs_future(tmp_path, "kochi", starts, (1.0, 0.0))
    on = F[:, 0, FUTURE.index("f_available")] > 0
    assert found and starts[on][0] >= D("2016-07-19") and cube.window_end(starts)[on][0] > D("2016-07-24")


def test_stopped_lightgbm_forecasts_damped_persistence_plus_its_correction(tmp_path):
    from urban_heat.models import gbm
    cfg, cubes, times = _tiny(tmp_path); c = cubes["kochi"]; c["damped"] += np.arange(6)[None, :, None, None]
    X = gbm.features(c, 10, "B")
    assert gbm.feature_names("B")[gbm.DAMPED:gbm.DAMPED + 6] == [f"damped_{t}" for t in gbm.TARGETS]

    class Half:
        def predict(self, X): return np.full(len(X), 0.5)
    assert np.allclose(gbm.predict([Half()] * 6, X, stopped=True), np.arange(6) + 0.5)
    fixed, stopped = (gbm._saved(cfg, tmp_path, cubes, times, 10, s) for s in (None, {"kochi": np.arange(50, 55)}))
    assert fixed[0] != stopped[0] and "stop" not in fixed[1]       # models saved before this version stay valid


@pytest.mark.slow
def test_stopped_lightgbm_trains_and_stops(tmp_path):
    from urban_heat.models import gbm
    cfg, cubes, times = _tiny(tmp_path); stop = {"kochi": np.arange(50, 56)}; X = gbm.features(cubes["kochi"], 52, "B"); said = []
    first = gbm.predict(gbm.load_or_fit(cfg, tmp_path, cubes, times, said.append, stop_times=stop), X, stopped=True)
    assert max(int(m.split()[1]) for m in said if "kept" in m) < 500                         # targets are noise: stops early
    again = gbm.load(cfg, tmp_path, cubes, times, stop_times=stop)
    assert np.allclose(gbm.predict(again, X, stopped=True), first, atol=1e-6)
