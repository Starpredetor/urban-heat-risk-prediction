"""Training loop: balanced crops, mixed precision, EMA, resumable checkpoints.

A cube is a dict of float32 arrays for one city:
  dyn T,58,H,W | static 13,H,W | future T,3,8,H,W | wind T,2,2,H,W
  damped T,6,H,W | y T,6,H,W (anomaly, 0 if unseen) | w T,6,H,W (weight, 0 if unseen) | city int 1..8
Index t is the forecast date: inputs use t-7..t, targets are already shifted to t+1..t+3.
"""
import copy
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from .channels import T_IN
from .losses import gaussian_crps, masked_huber


@dataclass
class TrainConfig:
    seed: int = 0
    crop: int = 24
    batch: int = 32
    steps_per_epoch: int = 200
    max_epochs: int = 80
    huber_epochs: int = 10
    lr: float = 1e-3
    min_lr: float = 1e-5
    warmup_steps: int = 500
    weight_decay: float = 1e-4
    clip: float = 1.0
    ema: float = 0.999
    patience: int = 10
    min_valid: float = 0.30
    city_drop: float = 0.10       # show the 'unseen city' code this often
    future_drop: float = 0.15     # hide forecast weather this often


class CropSampler:
    """Equal crops per city; keeps crops whose targets are at least min_valid seen."""
    def __init__(self, cubes, times, cfg, rng):
        self.cubes, self.times, self.cfg, self.rng = cubes, times, cfg, rng
        self.names = list(cubes)

    def one(self, name):
        c, k, r = self.cubes[name], self.cfg.crop, self.rng
        H, W = c["static"].shape[1:]
        for _ in range(20):
            t = int(r.choice(self.times[name]))
            i, j = int(r.integers(0, H - k + 1)), int(r.integers(0, W - k + 1))
            s = (..., slice(i, i + k), slice(j, j + k))
            land = c["static"][-1][s] > 0.5
            if land.any() and (c["w"][t][s][:, land] > 0).mean() >= self.cfg.min_valid:
                break
        out = [c["dyn"][t - T_IN + 1:t + 1][s], c["static"][s], c["future"][t][s], c["wind"][t][s],
               c["damped"][t][s], c["y"][t][s], c["w"][t][s]]
        out = [np.array(a, dtype="float32") for a in out]          # cubes may store float16
        for axis, comp in ((-1, 0), (-2, 1)):                   # mirror E-W flips u, N-S flips v
            if r.random() < 0.5:
                out = [np.flip(a, axis).copy() for a in out]
                out[3][:, comp] *= -1
        if r.random() < self.cfg.future_drop:
            out[2][:] = 0
        return out, (0 if r.random() < self.cfg.city_drop else c["city"])

    def batch(self, device):
        rows = [self.one(self.names[n % len(self.names)]) for n in range(self.cfg.batch)]
        x = [torch.from_numpy(np.stack(a)).to(device, non_blocking=True) for a in zip(*[r[0] for r in rows])]
        return x, torch.tensor([r[1] for r in rows], device=device)


@torch.no_grad()
def evaluate(model, cubes, times, device):
    """Skill over climatology per city: 1 - RMSE / RMSE(anomaly = 0). Full grids, no crops."""
    model.eval()
    out = {}
    for n, c in cubes.items():
        se = np.zeros(6); s0 = np.zeros(6); cnt = np.zeros(6)
        for t in times[n]:
            a = [torch.from_numpy(np.ascontiguousarray(v, dtype="float32"))[None].to(device) for v in
                 (c["dyn"][t - T_IN + 1:t + 1], c["static"], c["future"][t], c["wind"][t], c["damped"][t])]
            m, _ = model(*a[:4], torch.tensor([c["city"]], device=device), a[4])
            m, seen = m[0].float().cpu().numpy(), c["w"][t] > 0
            se += (((m - c["y"][t]) ** 2) * seen).sum((1, 2)); s0 += ((c["y"][t] ** 2) * seen).sum((1, 2))
            cnt += seen.sum((1, 2))
        ok = cnt > 0
        out[n] = {"rmse": np.sqrt(se / np.maximum(cnt, 1)), "skill": np.where(ok, 1 - np.sqrt(se / np.maximum(s0, 1e-9)), np.nan)}
    return out


def lr_at(step, cfg):
    total = cfg.steps_per_epoch * cfg.max_epochs
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    p = (step - cfg.warmup_steps) / max(total - cfg.warmup_steps, 1)
    return cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1 + math.cos(math.pi * min(p, 1)))


def fit(model, cubes, train_times, val_times, cfg, out_dir, device="cpu", log=print):
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    model = model.to(device); ema = copy.deepcopy(model).eval()
    decay = [p for p in model.parameters() if p.ndim > 1]
    other = [p for p in model.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay},
                             {"params": other, "weight_decay": 0.0}], lr=cfg.lr)
    amp = str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    sampler = CropSampler(cubes, train_times, cfg, rng)
    state = {"epoch": 0, "step": 0, "best": -1e9, "bad": 0}
    last = out_dir / "last.pt"
    if last.exists():
        k = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(k["model"]); ema.load_state_dict(k["ema"]); opt.load_state_dict(k["opt"])
        scaler.load_state_dict(k["scaler"]); state = k["state"]; rng.bit_generator.state = k["rng"]
        log(f"resumed at epoch {state['epoch']}")
    while state["epoch"] < cfg.max_epochs and state["bad"] < cfg.patience:
        model.train(); t0 = time.time(); tot = 0.0
        loss_fn = masked_huber if state["epoch"] < cfg.huber_epochs else gaussian_crps
        for _ in range(cfg.steps_per_epoch):
            for g in opt.param_groups:
                g["lr"] = lr_at(state["step"], cfg)
            (dyn, sta, fut, wind, damped, y, w), city = sampler.batch(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                m, s = model(dyn, sta, fut, wind, city, damped)
            loss = loss_fn(m.float(), s.float(), y, w)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
            scaler.step(opt); scaler.update()
            d = min(cfg.ema, (1 + state["step"]) / (10 + state["step"]))
            with torch.no_grad():
                for a, b in zip(ema.parameters(), model.parameters()):
                    a.lerp_(b, 1 - d)
            state["step"] += 1; tot += loss.item()
        res = evaluate(ema, cubes, val_times, device)
        score = float(np.nanmean([r["skill"] for r in res.values()]))   # every city counts equally
        state["epoch"] += 1
        better = score > state["best"] + 1e-4
        state["bad"] = 0 if better else state["bad"] + 1
        if better:
            state["best"] = score
            torch.save({"model": ema.state_dict(), "cfg": asdict(cfg), "val": res}, out_dir / "best.pt")
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                    "scaler": scaler.state_dict(), "state": state, "rng": rng.bit_generator.state}, last)
        sec = time.time() - t0
        left = min(cfg.max_epochs - state["epoch"], cfg.patience - state["bad"]) * sec / 60
        log(f"epoch {state['epoch']:3d} loss {tot / cfg.steps_per_epoch:.4f} val skill {score:+.4f} "
            f"best {state['best']:+.4f} {sec:.0f}s | {100 * state['epoch'] / cfg.max_epochs:.0f}% of max epochs, "
            f"at most {left:.0f} min left")
    return state["best"]
