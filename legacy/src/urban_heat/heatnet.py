"""HeatNet: ConvLSTM with optional spatial attention and joint day-night multi-horizon output,
plus the N1 masked losses and a seeded training loop (New SRS, Phase 8)."""

from __future__ import annotations

import copy
import random

import numpy as np
import torch
import torch.nn as nn

N_OUT = 6                    # 3 horizons x (day, night)  -> N5


class ConvLSTMCell(nn.Module):
    def __init__(self, cin, ch, k=3):
        super().__init__()
        self.ch = ch
        self.conv = nn.Conv2d(cin + ch, 4 * ch, k, padding=k // 2)

    def forward(self, x, h, c):
        i, f, o, g = torch.chunk(self.conv(torch.cat([x, h], 1)), 4, 1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        return torch.sigmoid(o) * torch.tanh(c), c


class SpatialAttention(nn.Module):              # N2
    def __init__(self, k=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, k, padding=k // 2)
        self.last_map = None

    def forward(self, f):
        a = torch.cat([f.mean(1, keepdim=True), f.amax(1, keepdim=True)], 1)
        self.last_map = torch.sigmoid(self.conv(a))
        return f * self.last_map


class HeatNet(nn.Module):
    def __init__(self, cin, ch=32, n_out=N_OUT, use_att=False, att_kernel=7, dropout=0.3):
        super().__init__()
        self.c1, self.c2 = ConvLSTMCell(cin, ch), ConvLSTMCell(ch, ch)
        self.bn, self.drop = nn.BatchNorm2d(ch), nn.Dropout2d(dropout)
        self.att = SpatialAttention(att_kernel) if use_att else None
        self.head = nn.Conv2d(ch, n_out, 1)

    def forward(self, x):                       # (B, T, C, H, W) -> (B, n_out, H, W)
        B, T, _, H, W = x.shape
        h1 = c1 = h2 = c2 = x.new_zeros(B, self.c1.ch, H, W)
        for t in range(T):
            h1, c1 = self.c1(x[:, t], h1, c1)
            h2, c2 = self.c2(self.drop(self.bn(h1)), h2, c2)
        return self.head(self.att(h2) if self.att else h2)


# --- losses (N1 variants) --------------------------------------------------------------
def masked_huber(pred, target, valid, qc_w, delta=1.0):          # variant C
    w = valid * qc_w
    err = nn.functional.huber_loss(pred, torch.nan_to_num(target), reduction="none", delta=delta)
    return (err * w).sum() / w.sum().clamp(min=1.0)


def masked_mse(pred, target, valid):                              # variant B
    err = (pred - torch.nan_to_num(target)) ** 2
    return (err * valid).sum() / valid.sum().clamp(min=1.0)


def plain_mse(pred, target, valid=None):                          # variant A (interpolated targets)
    return ((pred - torch.nan_to_num(target)) ** 2).mean()


VARIANTS = {
    "A": {"inputs": "interpolated", "extra_channels": (), "loss": "mse"},
    "B": {"inputs": "zero_fill", "extra_channels": ("obs_mask",), "loss": "masked_mse"},
    "C": {"inputs": "zero_fill", "extra_channels": ("obs_mask", "days_since_valid"), "loss": "masked_huber"},
}


def loss_for(variant: str):
    name = VARIANTS[variant]["loss"]
    if name == "mse":
        return lambda p, y, v, w: plain_mse(p, y)
    if name == "masked_mse":
        return lambda p, y, v, w: masked_mse(p, y, v)
    return lambda p, y, v, w: masked_huber(p, y, v, w)


# --- training ---------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train(model, train_batches, val_fn, loss_fn, *, epochs=100, lr=1e-3, weight_decay=1e-4,
          patience=10, clip=1.0, device="cpu", log=None):
    """train_batches(): iterable of (x, y, valid, qc_w) tensors for one epoch.
    val_fn(model) -> validation skill (higher is better); early stopping on it.
    log: optional callable(dict) e.g. wandb.log."""
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best, best_state, bad, history = -np.inf, None, 0, []
    for ep in range(epochs):
        model.train()
        losses = []
        for x, y, v, w in train_batches():
            x, y, v, w = (a.to(device) for a in (x, y, v, w))
            opt.zero_grad()
            loss = loss_fn(model(x), y, v, w)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            score = float(val_fn(model))
        rec = {"epoch": ep, "train_loss": float(np.mean(losses)) if losses else np.nan, "val_skill": score}
        history.append(rec)
        if log:
            log(rec)
        if score > best:
            best, best_state, bad = score, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def mc_dropout_predict(model, x, passes: int = 10):
    """Stack of `passes` stochastic forward passes with dropout on and BatchNorm in eval mode."""
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout2d):
            m.train()
    with torch.no_grad():
        out = torch.stack([model(x) for _ in range(passes)])
    model.eval()
    return out


def freeze_for_finetune(model) -> list:
    """Phase 11 T7: freeze ConvLSTM layers; train attention + head. Returns trainable params."""
    for p in list(model.c1.parameters()) + list(model.c2.parameters()) + list(model.bn.parameters()):
        p.requires_grad = False
    return [p for p in model.parameters() if p.requires_grad]
