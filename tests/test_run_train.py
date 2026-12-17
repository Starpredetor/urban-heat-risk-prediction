"""run_train.py end to end on tiny made-up cubes: splits, tracks, M5 shuffle and resume."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_train as rt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_split_leaves_gap_between_sets():
    dates = np.datetime64("2003-01-01") + 8 * np.arange(1100)
    tr, va = rt.split_times(dates, [2003, 2019]), rt.split_times(dates, [2020, 2020])
    assert dates[tr].max() + np.timedelta64(24, "D") < np.datetime64("2020-01-01")
    assert dates[va - 7].min() >= np.datetime64("2020-01-01")
    assert va.min() - tr.max() >= 11


def test_track_a_and_shuffled_wind():
    cubes, dates = rt.synthetic_cubes(["kochi"], T=120)
    wind = cubes["kochi"]["wind"].copy()
    cfg = {"track": "A", "model": {"variant": "M5"}}
    c = rt.prepare(cubes, dates, cfg, 0)["kochi"]
    assert not c["future"].any()
    assert not np.array_equal(c["wind"], wind)
    assert np.allclose(np.sort(c["wind"].ravel()), np.sort(wind.ravel()))   # same values, new dates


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
