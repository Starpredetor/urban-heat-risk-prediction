"""Build HeatNet from an experiment config, load its trained seeds and run them. The only place that knows how a
cube becomes model input, so a change to the model's inputs or mechanisms is made once."""
from pathlib import Path

import numpy as np
import torch

from ..channels import T_IN
from ..config import run_name
from .heatnet import VARIANTS, HeatNet


def build_model(cfg):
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


def window(c, t):
    """Model inputs of cube c for forecast date t: dyn (T_IN windows up to t), static, future, wind, damped."""
    return [c["dyn"][t - T_IN + 1:t + 1], c["static"], c["future"][t], c["wind"][t], c["damped"][t]]


@torch.no_grad()
def forward(nets, arrays, city, device, passes=1):
    """Mean and sigma of every member (deg C of anomaly), each (nets x passes, 6, H, W)."""
    x = [torch.from_numpy(np.ascontiguousarray(a, dtype="float32"))[None].to(device) for a in arrays]
    code = torch.tensor([city], device=device)
    out = [net(*x[:4], code, x[4]) for net in nets for _ in range(passes)]
    return tuple(np.stack([o[i][0].float().cpu().numpy() for o in out]) for i in (0, 1))


def predict(nets, c, t, device, passes=1):
    return forward(nets, window(c, t), c["city"], device, passes)
