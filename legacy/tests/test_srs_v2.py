"""New SRS (multi-city) building blocks on small synthetic inputs. No downloads, no real training."""

from datetime import date, timedelta

import numpy as np
import pytest
import shapely

from urban_heat import (atlas, cities, city_grid, climatology as cl, coastal, datasets as ds,
                        forecast_baselines as fb, gapaware as ga, research, significance, sources,
                        uncertainty as un)

RNG = np.random.default_rng(0)


# Phase 1 ------------------------------------------------------------------------------------
def test_cities_config():
    c = cities.load()
    assert len(c) == 8 and c["chennai"].epsg == 32644 and c["kolkata"].epsg == 32645
    assert c["navi_mumbai"].planned and not c["delhi"].coastal and c["kolkata"].group == "near_coastal"
    assert c["chennai"].season(11) == "monsoon" and c["mumbai"].season(11) == "post_monsoon"
    assert cities.names("mumbai,pune") == ["mumbai", "pune"]
    with pytest.raises(KeyError):
        cities.names("atlantis")


def test_city_grid_buffer_and_blocks():
    city = cities.get("mumbai")
    box = shapely.box(300_500, 2_100_200, 305_700, 2_108_900)
    g = city_grid.build_grid(city, box)
    assert g.crs == "EPSG:32643" and g.res == 1000
    assert g.xmin % 1000 == 0 and g.xmin <= 300_500 - 10_000
    b = city_grid.block_ids((8, 8))
    assert len(np.unique(b)) == 4 and (b[:4, :4] == b[0, 0]).all()
    assert city_grid.land_mask(np.array([0, 49, 50, np.nan])).tolist() == [True, True, False, True]


# Phase 2 ------------------------------------------------------------------------------------
def test_modis_qc_numpy_and_plan():
    keep, err, w = sources.modis_qc_numpy(np.array([0, 1 | (1 << 6), 2, 0 | (2 << 6)]))
    assert keep.tolist() == [True, True, False, False] and w.tolist() == [1.0, 0.6, 0.0, 0.0]
    plan = sources.download_plan(["mumbai", "pune"], 2025)
    assert len(plan) == 2 * len(sources.DATASETS)
    assert next(t for t in plan if t.dataset == "landsat").years == (2013, 2025)


# Phase 3 ------------------------------------------------------------------------------------
def test_quality_channels():
    lst = np.array([1, np.nan, np.nan, 2, np.nan], float)[:, None, None]
    err = np.array([0, 0, 0, 1, 0])[:, None, None]
    q = ga.quality_channels(lst, err)
    assert q["obs_mask"].ravel().tolist() == [1, 0, 0, 1, 0]
    assert q["days_since_valid"].ravel().tolist() == [0, 8, 16, 0, 8]
    assert q["qc_weight"].ravel().tolist() == pytest.approx([1, 0, 0, 0.6, 0])
    first = ga.days_since_valid(np.full((2, 1, 1), np.nan))
    assert first.ravel().tolist() == [120, 120]
    assert ga.interpolate_time(lst).ravel().tolist() == pytest.approx([1, 1 + 1 / 3, 1 + 2 / 3, 2, 2])


def test_carry_forward_age():
    vals = np.array([[[1.0]], [[np.nan]], [[3.0]]])
    out, age = ga.carry_forward(vals, np.array([0, 10, 20]), np.array([-1, 5, 15, 25]))
    assert np.isnan(out[0, 0, 0]) and out[1:, 0, 0].tolist() == [1, 1, 3]
    assert age[1:, 0, 0].tolist() == [5, 15, 5]


def test_climatology_recovers_harmonic_and_uses_train_only():
    doy = np.tile(np.arange(1, 366, 8), 6)
    truth = 30 + 4 * np.cos(2 * np.pi * doy / 365.25)
    lst = np.repeat(truth[:, None, None], 2, 1).repeat(2, 2) + RNG.normal(0, 0.1, (len(doy), 2, 2))
    train = np.arange(len(doy)) < len(doy) // 2
    lst[~train] += 100                               # test-period shift must not affect the fit
    coef = cl.fit(lst, doy, train)
    an = cl.anomaly(lst, coef, doy)
    assert abs(np.nanmean(an[train])) < 0.05
    assert cl.relative_humidity(20.0, 20.0) == pytest.approx(100)
    s = cl.pooled_scalers({"a": {"x": np.array([0.0, 2.0])}, "b": {"x": np.array([4.0, np.nan])}})
    assert s["x"]["mean"] == pytest.approx(2.0)


# Phase 4 ------------------------------------------------------------------------------------
def test_sea_breeze_geometry():
    water = np.zeros((10, 10), bool)
    water[:, :3] = True                              # sea to the west
    water[5, 7] = True                               # inland pond, not connected
    sea = coastal.open_sea(water, "W")
    assert sea[:, :3].all() and not sea[5, 7]
    d, nx, ny = coastal.coast_geometry(sea)
    assert d[5, 6] == pytest.approx(4) and nx[5, 6] == pytest.approx(-1) and ny[5, 6] == pytest.approx(0)
    # westerly wind (u>0) blows from the sea onto land -> onshore > 0
    assert coastal.onshore(np.float32(5), 0, nx[5, 6], ny[5, 6]) == pytest.approx(5)
    assert coastal.sea_breeze(5, 0, d, nx, ny)[5, 9] < coastal.sea_breeze(5, 0, d, nx, ny)[5, 3]
    d2, nx2, _ = coastal.coast_geometry(np.zeros((4, 4), bool))
    assert np.isinf(d2).all() and (coastal.sea_breeze(5, 0, d2, nx2, nx2) == 0).all()
    m = coastal.neighbourhood(np.array([[1, np.nan], [3, 5]], float), 3)
    assert m[0, 0] == pytest.approx(3)


# Phase 5 ------------------------------------------------------------------------------------
def test_mann_kendall_and_gi_star():
    r = atlas.mann_kendall(np.arange(20) * 0.5 + RNG.normal(0, 0.01, 20))
    assert r["p"] < 0.001 and r["slope"] == pytest.approx(0.5, abs=0.01)
    vals = RNG.normal(0, 1, (12, 12))
    vals[2:5, 2:5] += 6
    valid = np.ones_like(vals, bool)
    hc = atlas.hot_cold(vals, valid, permutations=999)
    assert (hc[2:5, 2:5] == 1).sum() >= 5 and (hc[8:, 8:] == 1).sum() == 0
    assert atlas.fdr_threshold(np.array([0.001, 0.2, 0.9])) == pytest.approx(0.001)


def test_hotspot_classes_and_suhi():
    h = np.array([[1, 1, 1], [0, 0, 1], [1, 0, 0], [1, 0, 1], [0, 0, 0]], bool).T[:, :, None]
    assert atlas.hotspot_classes(h).ravel().tolist() == [1, 2, 3, 4, 0]
    built = np.array([[0.8, 0.9], [0.05, 0.0]]); inside = np.array([[1, 1], [0, 0]], bool)
    urban, ref = atlas.suhi_masks(built, inside, np.ones((2, 2), bool), np.zeros((2, 2)),
                                  np.zeros((2, 2)))
    assert atlas.suhi(np.array([[35, 37], [30, 32]], float), urban, ref) == pytest.approx(5)
    x = RNG.normal(size=200); c = RNG.normal(size=200)
    assert atlas.partial_correlation(2 * x + 5 * c, x, [c]) > 0.95


# Phase 6 ------------------------------------------------------------------------------------
def test_splits_windows_leakage_and_sampler():
    years = np.repeat(np.arange(2015, 2025), 46)
    w = ds.windows("mumbai", years, np.ones(len(years)))
    assert {x.split for x in w} == {"train", "validation", "test"}
    for x in w:
        tgt = years[x.t + 1: x.t + 4]
        assert len({ds.split_of(int(y)) for y in tgt}) == 1
        ds.assert_no_leakage(np.arange(x.t - 7, x.t + 1), np.arange(x.t + 1, x.t + 4))
    with pytest.raises(AssertionError):
        ds.assert_no_leakage([1, 2, 5], [5, 6])
    blocks = city_grid.block_ids((20, 20))
    test, buf, train = ds.holdout_blocks(blocks, np.ones((20, 20), bool))
    assert not (test & train).any() and not (buf & train).any() and test.sum() == 16 * 5
    s = ds.BalancedCitySampler({"a": [1, 2], "b": list(range(100))}, {"a": (40, 40), "b": (90, 90)}, per_city=7)
    ep = s.epoch()
    assert sum(1 for c, *_ in ep if c == "a") == sum(1 for c, *_ in ep if c == "b") == 7
    assert all(sl[0].stop - sl[0].start == 16 for _, _, sl in ep)


# Phase 7 ------------------------------------------------------------------------------------
def test_baselines_and_skill():
    a = np.zeros((50, 3, 3))
    a[0] = 1.0
    for t in range(1, 50):
        a[t] = 0.8 * a[t - 1] + RNG.normal(0, 0.01, (3, 3))
    alpha = fb.fit_damping(a, range(0, 40), 1)
    assert alpha == pytest.approx(0.8, abs=0.05)
    assert fb.skill(1.0, 2.0) == 0.5
    lv = fb.last_valid(np.array([[[1.0]], [[np.nan]]]), 1)
    assert lv[0, 0] == 1.0


# Phases 9-11 -----------------------------------------------------------------------------
def test_research_definitions():
    cfg = cities.load()
    ch = cfg["chennai"]
    dates = [date(2020, 1, 1) + timedelta(days=8 * i) for i in range(92)]
    pm = research.post_monsoon_steps(dates, ch)
    assert len(pm) == 3 and all(dates[i].month == 1 for i in pm)
    exps = research.transfer_experiments(cfg)
    codes = [e.code for e in exps]
    assert codes.count("T6") == 8 and codes.count("T4") == 3 and codes.count("T5") == 5
    assert all(e.test[0] not in e.train for e in exps if e.code == "T6")
    assert research.ablation_config("M3") == {"model": "M3", "coastal_inputs": True, "use_att": True, "variant": "C"}
    a = {"built": RNG.normal(0, 1, 500)}; b = {"built": RNG.normal(2, 1, 500)}
    assert research.domain_shift(a, b) > research.domain_shift(a, {"built": RNG.normal(0, 1, 500)})
    gain = research.group_gain({("M0", "mumbai"): 0.1, ("M3", "mumbai"): 0.3,
                                ("M0", "delhi"): 0.2, ("M3", "delhi"): 0.2}, cfg)
    assert gain["per_group"]["coastal"] == pytest.approx(0.2) and gain["per_group"]["inland"] == 0
    cr = research.cloud_regime({"a": 0.1, "b": 0.5, "c": 0.8}, {"a": 0.0, "b": 0.05, "c": 0.1})
    assert cr["slope"] > 0 and cr["spearman"] == pytest.approx(1)


# Phase 12 ---------------------------------------------------------------------------------
def test_uncertainty_and_hotspot_probability():
    truth = RNG.normal(0, 1, 2000)
    obs = truth + RNG.normal(0, 1, 2000)
    members = truth + RNG.normal(0, 1, (200, 2000))       # calibrated: same spread as the error
    assert 0.75 < un.interval_coverage(members, obs) < 0.85
    perfect = np.repeat(obs[None], 5, 0)
    assert un.crps_ensemble(perfect, obs) == pytest.approx(0, abs=1e-9)
    assert un.crps_ensemble(members, obs) > 0
    narrow = obs + 0.2 * RNG.normal(0, 1, (50, 2000)) + RNG.normal(0, 1, 2000)
    assert un.spread_scale(narrow, obs) > 2
    land = np.ones((10, 10), bool)
    base = np.zeros((10, 10)); base[1:4, 1:4] = 8
    ens = np.stack([base + RNG.normal(0, 1, (10, 10)) for _ in range(4)])
    p = un.hotspot_probability(ens, land, permutations=999)
    assert p[2, 2] > 0.5 and p[8, 8] < 0.5
    t = un.transition_probabilities(np.array([0.9, 0.9]), np.array([1, 0]))
    assert t["persistent"].tolist() == [0.9, 0] and t["emerging"].tolist() == [0, 0.9]
    assert un.brier(np.array([1.0, 0.0]), np.array([1, 0])) == 0


# Phase 14 ---------------------------------------------------------------------------------
def test_significance():
    ea = RNG.normal(0, 2, 600); eb = RNG.normal(0, 1, 600)
    r = significance.block_bootstrap_rmse_diff(ea, eb, np.repeat(np.arange(30), 20), n_boot=300)
    assert r["lo"] > 0
    dm = significance.diebold_mariano(ea, eb)
    assert dm["dm"] > 0 and dm["p"] < 0.01
