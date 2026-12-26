"""Build HeatNet from an experiment config, load its trained seeds and run them. The only place that knows how a
cube becomes model input, so a change to the model's inputs or mechanisms is made once."""
from pathlib import Path

import numpy as np
import torch

from ..channels import T_IN
from ..config import run_name
from .heatnet import VARIANTS, HeatNet

CHUNK = 16                                                     # full-grid dates run at once


def build_model(cfg, seed=None):
    """HeatNet for this experiment; `seed` fixes its random starting weights."""
    if seed is not None:
        torch.manual_seed(seed)
    m = cfg["model"]
    return HeatNet(ch=m.get("channels", 48), drop=m.get("dropout", 0.15), future=cfg["track"] == "B", **VARIANTS[m["variant"]])


def checkpoints(cfg, runs):
    return sorted((Path(runs) / run_name(cfg)).glob("seed*/best.pt"))


def load_ensemble(cfg, runs, device):
    """Every trained seed of this experiment, in eval mode."""
    files = checkpoints(cfg, runs)
    if not files:
        raise SystemExit(f"no trained seeds in {Path(runs) / run_name(cfg)}")
    nets = []
    for f in files:
        net = build_model(cfg)
        net.load_state_dict(torch.load(f, map_location=device, weights_only=False)["model"])     # own checkpoints (hold numpy scores)
        nets.append(net.to(device).eval())
    return nets


def set_dropout(nets, on):
    """MC dropout: only the dropout layers switch, the rest stays in eval mode."""
    for net in nets:
        for mod in net.modules():
            if isinstance(mod, torch.nn.modules.dropout._DropoutNd):
                mod.train(on)


def window(c, times):
    """Model inputs of cube c, one row per forecast date: dyn (T_IN windows up to it), static, future, wind, damped."""
    times = np.asarray(times)
    return [c["dyn"][times[:, None] + np.arange(1 - T_IN, 1)], np.repeat(c["static"][None], len(times), 0),
            c["future"][times], c["wind"][times], c["damped"][times]]


@torch.no_grad()
def forward(nets, arrays, city, device, passes=1):
    """Mean and sigma of every member (deg C of anomaly), each (nets x passes, dates, 6, H, W)."""
    parts = []
    for i in range(0, len(arrays[0]), CHUNK):
        x = [torch.from_numpy(np.ascontiguousarray(a[i:i + CHUNK])).to(device).float() for a in arrays]
        code = torch.full((len(x[0]),), city, device=device)
        out = [net(*x[:4], code, x[4]) for net in nets for _ in range(passes)]
        parts.append([torch.stack([o[k] for o in out]).float().cpu().numpy() for k in (0, 1)])
    return tuple(np.concatenate(p, 1) for p in zip(*parts))


def predict(nets, c, times, device, passes=1):
    """forward() for one forecast date, or for an array of dates (then with a dates axis after the members)."""
    if np.ndim(times):
        return forward(nets, window(c, times), c["city"], device, passes)
    return tuple(a[:, 0] for a in predict(nets, c, [times], device, passes))
