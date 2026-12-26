"""run_train.py end to end on tiny made-up cubes: splits, tracks, M5 shuffle and resume."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

pytest.importorskip("torch")
from urban_heat.data import dataset  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_split_leaves_gap_between_sets():
    dates = np.datetime64("2003-01-01") + 8 * np.arange(1100)
    tr, va = dataset.split_times(dates, [2003, 2019]), dataset.split_times(dates, [2020, 2020])
    assert dates[tr].max() + np.timedelta64(24, "D") < np.datetime64("2020-01-01")
    assert dates[va - 7].min() >= np.datetime64("2020-01-01")
    assert va.min() - tr.max() >= 11


def test_track_a_and_shuffled_wind():
    cubes, dates = dataset.synthetic_cubes(["kochi"], T=120)
    wind = cubes["kochi"]["wind"].copy()
    cfg = {"track": "A", "model": {"variant": "M5"}}
    c = dataset.prepare(cubes, dates, cfg, 0)["kochi"]
    assert not c["future"].any()
    assert not np.array_equal(c["wind"], wind)
    assert np.allclose(np.sort(c["wind"].ravel()), np.sort(wind.ravel()))   # same values, new dates


def test_weather_departures_remove_the_season_and_use_training_years_only():
    from urban_heat.channels import DYNAMIC, FUTURE
    T = 46 * 8; r = np.random.default_rng(0); dates = np.datetime64("2010-01-01") + 8 * np.arange(T)
    doy = lambda d: (d - d.astype("datetime64[Y]")).astype(int) + 1
    wave = lambda d: 2 * np.cos(2 * np.pi * doy(d) / 365.25); noise = r.normal(size=T) * 0.5
    k, f, on = DYNAMIC.index("t2m"), FUTURE.index("f_t2m"), FUTURE.index("f_available")

    def cube(late=0.0):
        dyn, fut = np.zeros((T, len(DYNAMIC), 3, 3), "float32"), np.zeros((T, 3, len(FUTURE), 3, 3), "float32")
        dyn[:, k] = (wave(dates) + noise + late * (dates >= np.datetime64("2016-01-01")))[:, None, None]
        dyn[:, DYNAMIC.index("onshore_day")] = 0.7
        fut[200:, 0, on] = 1; fut[200:, 0, f] = (1 + 0.5 * wave(dates + 8) + noise)[200:, None, None]
        return {"a": dict(dyn=dyn, future=fut)}
    c, later = cube(), cube(late=1.0); tr = dates < np.datetime64("2016-01-01")
    for x in (c, later): dataset.weather_departures(x, {"a": dates}, [2010, 2015])
    d, g = c["a"]["dyn"][:, k, 1, 1], c["a"]["future"][:, 0, f, 1, 1]
    assert np.corrcoef(d, noise)[0, 1] > 0.97 and abs(d[tr].std() - 1) < 0.01             # only the departure is left
    assert np.corrcoef(g[200:], noise[200:])[0, 1] > 0.97 and not g[:200].any()          # GFS too; unavailable stays 0
    assert np.allclose(later["a"]["dyn"][tr, k], c["a"]["dyn"][tr, k])                   # later years do not change the fit
    assert np.allclose(c["a"]["dyn"][:, DYNAMIC.index("onshore_day")], 0.7)


def test_seed_fixes_the_starting_weights():
    from urban_heat.models.ensemble import build_model
    cfg = {"track": "B", "model": {"variant": "M4", "channels": 16}}
    flat = lambda seed: np.concatenate([p.detach().numpy().ravel() for p in build_model(cfg, seed).parameters()])
    assert np.array_equal(flat(0), flat(0)) and not np.array_equal(flat(0), flat(1))


@pytest.mark.slow
def test_cli_trains_and_resumes(tmp_path):
    cfg = yaml.safe_load((ROOT / "config/experiments/smoke.yaml").read_text())
    cfg["data"]["cities"] = ["kochi"]
    cfg["train"] = {"steps_per_epoch": 2, "max_epochs": 1, "warmup_steps": 1, "batch": 2}
    p = tmp_path / "c.yaml"; p.write_text(yaml.safe_dump(cfg))
    cmd = [sys.executable, str(ROOT / "scripts/run_train.py"), "--config", str(p), "--synthetic", "--out", str(tmp_path)]
    subprocess.run(cmd, check=True, capture_output=True)
    cfg["train"]["max_epochs"] = 2; p.write_text(yaml.safe_dump(cfg))
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    assert "resumed at epoch 1" in out
    assert (tmp_path / "smoke_M4_trackB" / "seed0" / "best.pt").exists()
