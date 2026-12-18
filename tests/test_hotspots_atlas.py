"""Phase 5 and 12 statistics on made-up data with known answers."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from src.hotspots import gi_star, reliability


def test_gi_star_finds_a_planted_hot_block_and_nothing_in_noise():
    r = np.random.default_rng(0)
    x = r.normal(0, 1, (2, 30, 30)); x[0, 10:15, 10:15] += 4
    hot, z = gi_star(x, np.ones((30, 30), bool))
    assert hot[0, 10:15, 10:15].mean() > 0.8 and hot[0].sum() < 40
    assert hot[1].sum() <= 2                                  # FDR keeps pure noise almost free of hotspots
    hot_m, _ = gi_star(x[:1], np.zeros((30, 30), bool))
    assert not hot_m.any()                                    # cells not in use are never hot


def test_reliability_bins():
    rel = reliability(np.array([0.05, 0.05, 0.95, 0.95]), np.array([0, 0, 1, 0]))
    assert [round(r[2], 2) for r in rel] == [0.0, 0.5]


def test_mann_kendall_and_sen_slope():
    from run_atlas import mann_kendall
    t = np.arange(18, dtype=float)
    x = np.stack([0.05 * t, np.zeros_like(t), np.r_[0.05 * t[:-1], np.nan]], 1)
    slope, z, p = mann_kendall(x)
    assert abs(slope[0] - 0.05) < 1e-9 and p[0] < 0.001
    assert slope[1] == 0 and p[1] == 1.0
    assert abs(slope[2] - 0.05) < 1e-9                       # a missing year is skipped, not filled


def test_seasons_follow_each_city_monsoon():
    from run_atlas import season_of
    assert list(season_of(range(1, 13), [6, 7, 8, 9])) == (["winter"] * 2 + ["hot"] * 3 + ["monsoon"] * 4
                                                          + ["post_monsoon"] * 2 + ["winter"])
    ch = season_of(range(1, 13), [10, 11, 12])                # Chennai: north-east monsoon
    assert ch[9] == "monsoon" and ch[0] == "post_monsoon" and ch[3] == "hot" and ch[6] == "winter"
