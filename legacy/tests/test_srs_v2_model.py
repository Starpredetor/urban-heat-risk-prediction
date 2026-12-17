"""HeatNet sanity tests (New SRS, Phase 8): shapes, losses, overfit one tiny batch, explainers."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from urban_heat import explain, heatnet as hn, live  # noqa: E402


def test_shapes_attention_and_losses():
    m = hn.HeatNet(cin=5, ch=8, use_att=True)
    y = m(torch.randn(2, 8, 5, 16, 16))
    assert y.shape == (2, 6, 16, 16) and m.att.last_map.shape == (2, 1, 16, 16)
    pred = torch.zeros(1, 1, 2, 2)
    tgt = torch.tensor([[[[1.0, float("nan")], [1.0, 1.0]]]])
    valid = torch.isfinite(tgt).float()
    assert hn.masked_mse(pred, tgt, valid).item() == pytest.approx(1.0)
    w = torch.tensor([[[[1.0, 1.0], [0.0, 0.0]]]])
    assert hn.masked_huber(pred, tgt, valid, w).item() == pytest.approx(0.5)
    for v in "ABC":
        assert torch.isfinite(hn.loss_for(v)(pred, tgt, valid, w))


def test_overfit_one_batch():
    hn.set_seed(0)
    m = hn.HeatNet(cin=3, ch=8, dropout=0.0)
    x = torch.randn(2, 4, 3, 8, 8)
    y = torch.randn(2, 6, 8, 8) * 0.5
    v, w = torch.ones_like(y), torch.ones_like(y)
    loss = hn.loss_for("C")
    first = loss(m(x), y, v, w).item()
    m, hist = hn.train(m, lambda: [(x, y, v, w)], lambda mod: -loss(mod(x), y, v, w).item(), loss,
                       epochs=300, lr=1e-2, patience=300)
    assert hist[-1]["train_loss"] < 0.1 * first


def test_mc_dropout_finetune_and_explain():
    m = hn.HeatNet(cin=3, ch=4, use_att=True)
    x = torch.randn(1, 3, 3, 8, 8)
    ens = hn.mc_dropout_predict(m, x, passes=4)
    assert ens.shape == (4, 1, 6, 8, 8) and ens.std(0).sum() > 0
    params = hn.freeze_for_finetune(m)
    assert all(not p.requires_grad for p in m.c1.parameters()) and len(params) > 0
    attr = explain.integrated_gradients(m, x, 0, steps=4)
    imp = explain.channel_importance(attr, ["a", "b", "c"])
    assert sum(imp.values()) == pytest.approx(1)
    assert explain.occlusion(m, x, block=4).shape == (2, 2)


def test_live_update_offline(tmp_path):
    land = np.ones((6, 6), bool)
    out = live.update_city("mumbai", fetch=lambda c: (None, "2026-12-01"),
                           predict=lambda _: np.random.default_rng(0).normal(0, 1, (5, 6, 6, 6)),
                           land=land, hist_hot=np.zeros((6, 6)), wards=np.arange(36).reshape(6, 6) % 3,
                           out_root=tmp_path, permutations=19)
    assert (out / "meta.json").exists() and (out / "hotspot_probability_h1_day.npy").exists()
