"""Regression tests for the bugs fixed in Phase 1 of docs/CLEANUP_PLAN.md."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "tests"))
from src import cube  # noqa: E402
from src.channels import DYNAMIC, STATIC  # noqa: E402
from src.config import DATA  # noqa: E402
from src.grid import GridSpec  # noqa: E402

D = np.datetime64


# ---------- target dates ----------

def test_target_window_follows_the_official_windows_across_new_year():
    assert cube.target_window(D("2026-12-19"), 1) == (D("2026-12-27"), D("2026-12-31"))   # last window is short
    assert cube.target_window(D("2026-12-19"), 2) == (D("2027-01-01"), D("2027-01-08"))
    assert cube.target_window(D("2026-12-19"), 3) == (D("2027-01-09"), D("2027-01-16"))
    assert cube.target_window(D("2026-06-02"), 1) == (D("2026-06-10"), D("2026-06-17"))


# ---------- the live update must not touch the training cubes or refit the scalers ----------

def test_live_update_builds_apart_from_training_with_frozen_scalers(monkeypatch):
    import run_update as ru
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
    assert arg("--out") != (DATA / "cubes").resolve()
    assert arg("--scalers") == (DATA / "cubes" / "scalers.json").resolve()


def test_cubes_built_with_given_scalers_use_them_unchanged(tmp_path):
    from test_cube import fake_raw
    sp = GridSpec(**json.loads((DATA / "grids" / "specs.json").read_text())["kochi"])
    fake_raw(tmp_path / "raw" / "a", sp, (2018, 2019))
    names = cube.STANDARDISE + ["static_" + n for n in cube.STANDARDISE_STATIC]
    frozen = {n: [1.0, 2.0] for n in names}; frozen["season_day"] = [10.0, 20.0]
    f = tmp_path / "scalers.json"; f.write_text(json.dumps({"scalers": frozen}))
    subprocess.run([sys.executable, str(ROOT / "scripts/run_phase3.py"), "--cities", "kochi", "--raw", str(tmp_path / "raw"),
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
    import run_baselines as rb
    dyn = np.zeros((4, len(DYNAMIC), 1, 1), "float32")
    dyn[1, DYNAMIC.index("anom_aqua_day")] = 2 / cube.ANOM_SCALE; dyn[1, DYNAMIC.index("mask_aqua_day")] = 1
    p = rb.persistence({"dyn": dyn})                              # seen in window 1 only, then cloudy
    assert p.shape == (4, 6, 1, 1)
    assert np.allclose(p[:, 0, 0, 0], [0, 2, 2, 2], atol=1e-5) and not p[:, 3:].any()


def test_total_uncertainty_adds_ensemble_spread_and_model_sigma():
    from src.hotspots import total_sd
    mean = np.array([[0.0], [2.0]]); sigma = np.array([[2.0], [2.0]])        # spread 1, sigma 2
    assert total_sd(mean, sigma)[0] == pytest.approx(5 ** 0.5)


def test_block_bootstrap_can_draw_every_date():
    from src.bootstrap import block_draw
    rng = np.random.default_rng(0)
    draws = [block_draw(rng, 20, 6) for _ in range(500)]
    assert all(len(d) == 20 for d in draws)
    assert set(np.concatenate(draws)) == set(range(20))
    assert block_draw(rng, 4, 6).max() < 4                        # fewer dates than one block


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
