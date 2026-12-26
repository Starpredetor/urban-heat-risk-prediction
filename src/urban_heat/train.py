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
from .evaluation.metrics import skill, squared_errors
from .losses import gaussian_crps, masked_huber
from .models.ensemble import predict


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
    """Equal crops per city; keeps crops whose targets are at least min_valid seen. Places and flips are drawn on the
    CPU; the crops are cut in one step per city on `device`, where the cubes stay if they fit in its memory."""
    KEYS = ("dyn", "static", "future", "wind", "damped", "y", "w")

    def __init__(self, cubes, times, cfg, rng, device="cpu"):
        self.cubes, self.times, self.cfg, self.rng, self.device = cubes, times, cfg, rng, device
        self.names = list(cubes)
        size = sum(c[k].nbytes for c in cubes.values() for k in self.KEYS)
        fits = str(device).startswith("cuda") and size < 0.6 * torch.cuda.mem_get_info(device)[0]
        self.home = device if fits else "cpu"
        self.data = {n: {k: torch.as_tensor(c[k]).to(self.home) for k in self.KEYS} for n, c in cubes.items()}

    def draw(self, name):
        """One crop: date, top row, left column, mirror E-W, mirror N-S, hide the forecast weather, city code."""
        c, k, r = self.cubes[name], self.cfg.crop, self.rng
        H, W = c["static"].shape[1:]
        for _ in range(20):
            t = int(r.choice(self.times[name]))
            i, j = int(r.integers(0, H - k + 1)), int(r.integers(0, W - k + 1))
            s = (..., slice(i, i + k), slice(j, j + k))
            land = c["static"][-1][s] > 0.5
            if land.any() and (c["w"][t][s][:, land] > 0).mean() >= self.cfg.min_valid:
                break
        flip_x, flip_y = r.random() < 0.5, r.random() < 0.5
        hide = r.random() < self.cfg.future_drop
        return t, i, j, flip_x, flip_y, hide, 0 if r.random() < self.cfg.city_drop else c["city"]

    def cut(self, name, rows):
        """The seven arrays of these crops of one city, float32."""
        k, a = self.cfg.crop, self.data[name]
        t, i, j, flip_x, flip_y, hide, _ = torch.tensor(rows, device=self.home).T
        n, step = len(rows), torch.arange(k, device=self.home)
        ii = (i[:, None] + torch.where(flip_y[:, None] > 0, k - 1 - step, step)).view(n, k, 1)
        jj = (j[:, None] + torch.where(flip_x[:, None] > 0, k - 1 - step, step)).view(n, 1, k)
        past = (t[:, None] + torch.arange(1 - T_IN, 1, device=self.home)).view(n, T_IN, 1, 1)
        at = lambda v: v[t.view(n, 1, 1), ..., ii, jj].movedim((1, 2), (-2, -1)).float()
        out = [a["dyn"][past, :, ii[:, None], jj[:, None]].movedim(-1, 2).float(), a["static"][:, ii, jj].movedim(0, 1).float(),
               at(a["future"]), at(a["wind"]), at(a["damped"]), at(a["y"]), at(a["w"])]
        out[2] *= (1 - hide).view(n, 1, 1, 1, 1)
        for comp, flip in ((0, flip_x), (1, flip_y)):              # a mirror E-W turns u around, N-S turns v around
            out[3][:, :, comp] *= (1 - 2 * flip).view(n, 1, 1, 1)
        return out

    def batch(self):
        rows = [self.draw(self.names[n % len(self.names)]) for n in range(self.cfg.batch)]
        C = min(len(self.names), len(rows))
        parts = zip(*[self.cut(self.names[m], rows[m::C]) for m in range(C)])
        order = torch.tensor(np.argsort(np.concatenate([np.arange(m, len(rows), C) for m in range(C)])), device=self.home)
        x = [torch.cat(p)[order].to(self.device) for p in parts]
        return x, torch.tensor([r[-1] for r in rows], device=self.device)


def evaluate(model, cubes, times, device):
    """Skill over climatology per city: 1 - RMSE / RMSE(anomaly = 0). Full grids, no crops."""
    model.eval()
    out = {}
    for n, c in cubes.items():
        se = np.zeros(6); s0 = np.zeros(6); cnt = np.zeros(6)
        for t, p in zip(times[n], predict([model], c, times[n], device)[0][0]):
            a, b = squared_errors(p, c["y"][t], c["w"][t])
            se += a; s0 += b; cnt += (c["w"][t] > 0).sum((1, 2))
        out[n] = {"rmse": np.sqrt(se / np.maximum(cnt, 1)), "skill": np.where(cnt > 0, skill(se, s0), np.nan)}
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
    sampler = CropSampler(cubes, train_times, cfg, rng, device)
    state = {"epoch": 0, "step": 0, "best": -1e9, "bad": 0}
    last = out_dir / "last.pt"
    if last.exists():
        k = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(k["model"]); ema.load_state_dict(k["ema"]); opt.load_state_dict(k["opt"])
        scaler.load_state_dict(k["scaler"]); state = k["state"]; rng.bit_generator.state = k["rng"]
        if "torch_rng" in k:                                       # dropout goes on where it stopped
            torch.set_rng_state(k["torch_rng"].cpu())
            if amp: torch.cuda.set_rng_state(k["cuda_rng"].cpu(), device)
        log(f"resumed at epoch {state['epoch']}")
    while state["epoch"] < cfg.max_epochs and state["bad"] < cfg.patience:
        model.train(); t0 = time.time(); tot = 0.0
        loss_fn = masked_huber if state["epoch"] < cfg.huber_epochs else gaussian_crps
        for _ in range(cfg.steps_per_epoch):
            for g in opt.param_groups:
                g["lr"] = lr_at(state["step"], cfg)
            (dyn, sta, fut, wind, damped, y, w), city = sampler.batch()
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                m, s = model(dyn, sta, fut, wind, city, damped)
            loss = loss_fn(m.float(), s.float(), y, w)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
            scaler.step(opt); scaler.update()
            d = min(cfg.ema, (1 + state["step"]) / (10 + state["step"]))
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1 - d)
            state["step"] += 1; tot = tot + loss.detach()       # read once per epoch: reading waits for the GPU
        tot = float(tot)
        res = evaluate(ema, cubes, val_times, device)
        score = float(np.nanmean([r["skill"] for r in res.values()]))   # every city counts equally
        state["epoch"] += 1
        better = score > state["best"] + 1e-4
        state["bad"] = 0 if better else state["bad"] + 1
        if better:
            state["best"] = score
            torch.save({"model": ema.state_dict(), "cfg": asdict(cfg), "val": res}, out_dir / "best.pt")
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                    "scaler": scaler.state_dict(), "state": state, "rng": rng.bit_generator.state,
                    "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(device) if amp else None}, last)
        sec = time.time() - t0
        left = min(cfg.max_epochs - state["epoch"], cfg.patience - state["bad"]) * sec / 60
        log(f"epoch {state['epoch']:3d} loss {tot / cfg.steps_per_epoch:.4f} val skill {score:+.4f} "
            f"best {state['best']:+.4f} {sec:.0f}s | {100 * state['epoch'] / cfg.max_epochs:.0f}% of max epochs, "
            f"at most {left:.0f} min left")
    return state["best"]
