"""Model and training checks on made-up data. They test the code, not forecast accuracy."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from urban_heat.channels import DYNAMIC, FUTURE, SENSORS, STATIC
from urban_heat.losses import gaussian_crps, masked_huber
from urban_heat.models.heatnet import VARIANTS, HeatNet, StalenessGate, UpwindAttention
from urban_heat.train import CropSampler, TrainConfig, evaluate, fit


def inputs(B=2, H=24, W=24):
    return (torch.randn(B, 8, len(DYNAMIC), H, W), torch.rand(B, len(STATIC), H, W),
            torch.randn(B, 3, len(FUTURE), H, W), torch.randn(B, 2, 2, H, W),
            torch.randint(0, 9, (B,)), torch.randn(B, 6, H, W))


def test_channel_counts():
    assert (len(DYNAMIC), len(STATIC), len(FUTURE)) == (58, 13, 8)
    assert len(set(DYNAMIC)) == 58


@pytest.mark.parametrize("name", VARIANTS)
def test_every_variant_runs(name):
    m, s = HeatNet(**VARIANTS[name])(*inputs())
    assert m.shape == s.shape == (2, 6, 24, 24) and torch.isfinite(m).all() and (s > 0).all()


def test_starts_as_damped_persistence():
    x = inputs()
    m, _ = HeatNet().eval()(*x)
    assert torch.allclose(m, x[-1])


def test_biggest_grid_and_all_missing():
    x = list(inputs(1, 74, 71))
    i = [DYNAMIC.index(f"{p}_{s}") for p in ("anom", "mask", "qual") for s in SENSORS]
    x[0][:, :, i] = 0
    x[0][:, :, [DYNAMIC.index(f"stale_{s}") for s in SENSORS]] = 1
    m, s = HeatNet().eval()(*x)
    assert m.shape[-2:] == (74, 71) and torch.isfinite(m).all()


def test_gate_is_one_when_fresh_and_falls_with_staleness():
    g = StalenessGate(4)
    out = [g(torch.full((1, 3, 9, 9), v)) for v in (0.0, 0.3, 0.6, 1.0)]
    assert torch.equal(out[0], torch.ones_like(out[0]))
    assert all((b < a).all() for a, b in zip(out, out[1:]))


@pytest.mark.parametrize("u,v,src", [(5, 0, (12, 4)), (-5, 0, (12, 20)), (0, 5, (20, 12)), (0, -5, (4, 12))])
def test_attention_looks_upwind(u, v, src):
    """A signal 8 cells upwind must reach the centre; row 0 is north."""
    a = UpwindAttention(1, use_gate=False)
    with torch.no_grad():
        for c in (a.q, a.k):
            c.weight.zero_(); c.bias.zero_()
        a.v.weight.fill_(1); a.v.bias.zero_()
    x = torch.zeros(1, 1, 25, 25); x[0, 0, src[0], src[1]] = 1
    wind = torch.tensor([u, v], dtype=torch.float32).view(1, 2, 1, 1).expand(1, 2, 25, 25)
    y = a(x, wind, None, None)
    assert y[0, 0, 12, 12] > 0.01
    assert a(x, -wind, None, None)[0, 0, 12, 12].abs() < 1e-6


def test_crps_matches_simulation():
    torch.manual_seed(0)
    m, s, y = torch.tensor(0.4), torch.tensor(1.3), torch.tensor(-0.5)
    e = m + s * torch.randn(2, 400000)
    mc = (e[0] - y).abs().mean() - 0.5 * (e[0] - e[1]).abs().mean()
    f = gaussian_crps(*(t.view(1, 1, 1, 1).expand(1, 6, 1, 1) for t in (m, s, y)), torch.ones(1, 6, 1, 1))
    assert abs(f - mc) < 0.01


def test_unseen_targets_do_not_matter():
    m, s, y = torch.randn(1, 6, 8, 8), torch.ones(1, 6, 8, 8), torch.randn(1, 6, 8, 8)
    w = (torch.rand(1, 6, 8, 8) > 0.5).float()
    y2 = torch.where(w > 0, y, torch.full_like(y, 99.0))
    for f in (masked_huber, gaussian_crps):
        assert torch.allclose(f(m, s, y, w), f(m, s, y2, w))


def fake_cube(city, T=90, H=30, W=28, seed=0):
    """Next week's heat = 0.5 x last + 0.8 x forecast air temperature + noise."""
    r = np.random.default_rng(seed)
    f = r.normal(size=(T + 4, 1, 1)).astype("float32") * np.ones((1, H, W), "float32")
    a = np.zeros((T + 4, H, W), "float32")
    for t in range(1, T + 4):
        a[t] = 0.5 * a[t - 1] + 0.8 * f[t] + 0.1 * r.normal(size=(H, W))
    seen = (r.random((T + 4, H, W)) > 0.3).astype("float32")
    dyn = np.zeros((T, len(DYNAMIC), H, W), "float32")
    for s in SENSORS:
        dyn[:, DYNAMIC.index(f"anom_{s}")] = a[:T] * seen[:T]
        dyn[:, DYNAMIC.index(f"mask_{s}")] = dyn[:, DYNAMIC.index(f"qual_{s}")] = seen[:T]
        dyn[:, DYNAMIC.index(f"stale_{s}")] = (1 - seen[:T]) * 0.1
    fut = np.zeros((T, 3, len(FUTURE), H, W), "float32")
    y, w, dp = (np.zeros((T, 6, H, W), "float32") for _ in range(3))
    for h in range(3):
        fut[:, h, 0], fut[:, h, -1] = f[h + 1:T + h + 1], 1
        for p in (0, 3):
            y[:, p + h] = a[h + 1:T + h + 1] * seen[h + 1:T + h + 1]; w[:, p + h] = seen[h + 1:T + h + 1]
            dp[:, p + h] = 0.5 ** (h + 1) * a[:T] * seen[:T]
    return dict(dyn=dyn, static=np.ones((len(STATIC), H, W), "float32"), future=fut,
                wind=r.normal(size=(T, 2, 2, H, W)).astype("float32"), damped=dp, y=y, w=w, city=city)


def test_flip_flips_the_wind():
    c = fake_cube(1); c["wind"][:] = 0; c["wind"][:, :, 0] = 3.0
    s = CropSampler({"a": c}, {"a": [20]}, TrainConfig(crop=16), np.random.default_rng(0))
    assert set(s.batch()[0][3][:, 0, 0, 0, 0].tolist()) == {3.0, -3.0}


def test_crops_equal_plain_slicing():
    """The batched cut must give exactly what slicing, flipping and turning the wind one crop at a time gives."""
    cubes = {"a": fake_cube(1), "b": fake_cube(2, H=26, W=31, seed=1)}; times = {k: np.arange(7, 80) for k in cubes}
    cfg = TrainConfig(crop=16, batch=33)
    x, city = CropSampler(cubes, times, cfg, np.random.default_rng(5)).batch()
    again = CropSampler(cubes, times, cfg, np.random.default_rng(5))
    for n in range(cfg.batch):
        name = "ab"[n % 2]; c = cubes[name]; t, i, j, flip_x, flip_y, hide, code = again.draw(name)
        want = [c["dyn"][t - 7:t + 1], c["static"], c["future"][t], c["wind"][t], c["damped"][t], c["y"][t], c["w"][t]]
        want = [a[..., i:i + 16, j:j + 16].copy() for a in want]
        if flip_x: want = [a[..., ::-1].copy() for a in want]; want[3][:, 0] *= -1
        if flip_y: want = [a[..., ::-1, :].copy() for a in want]; want[3][:, 1] *= -1
        if hide: want[2][:] = 0
        assert city[n] == code and all(np.array_equal(g[n].numpy(), a) for g, a in zip(x, want)), n


@pytest.mark.slow
def test_training_learns(tmp_path):
    cubes = {"a": fake_cube(1), "b": fake_cube(2, seed=1)}
    tr, va = {k: np.arange(7, 60) for k in cubes}, {k: np.arange(71, 86) for k in cubes}
    torch.manual_seed(0); net = HeatNet(ch=16, drop=0.0)
    base = np.nanmean([r["skill"] for r in evaluate(net, cubes, va, "cpu").values()])
    cfg = TrainConfig(batch=8, crop=16, steps_per_epoch=25, warmup_steps=20, huber_epochs=2, ema=0.95, lr=3e-3, max_epochs=4)
    best = fit(net, cubes, tr, va, cfg, tmp_path)
    assert best > base + 0.15, (base, best)


@pytest.mark.slow
def test_interrupted_training_ends_exactly_like_an_uninterrupted_run(tmp_path):
    cubes = {"a": fake_cube(1)}; tr, va = {"a": np.arange(7, 60)}, {"a": np.arange(71, 74)}
    cfg = TrainConfig(batch=2, crop=16, steps_per_epoch=3, warmup_steps=2, huber_epochs=1, max_epochs=3)

    def run(out, log=print):
        torch.manual_seed(0)
        return fit(HeatNet(ch=16, drop=0.15), cubes, tr, va, cfg, out, log=log)

    def stop(msg):
        if msg.startswith("epoch   1"):
            raise KeyboardInterrupt
    whole = run(tmp_path / "whole"); said = []
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path / "cut", stop)
    assert run(tmp_path / "cut", said.append) == whole and said[0] == "resumed at epoch 1"
    a, b = (torch.load(tmp_path / d / "last.pt", weights_only=False) for d in ("whole", "cut"))
    assert all(torch.equal(a[part][k], b[part][k]) for part in ("model", "ema") for k in a[part])
