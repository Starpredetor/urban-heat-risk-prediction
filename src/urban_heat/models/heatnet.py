"""HeatNet: ConvLSTM with a staleness gate (N1) and upwind attention (N2).

Shapes: B batch, T=8 past steps, H x W cells of 1 km. Row 0 is north.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..channels import (COASTAL_DYNAMIC, COASTAL_STATIC, DYNAMIC, FUTURE, HORIZONS, SENSORS,
                        STATIC, index)


def conv(cin, cout, k=3):
    return nn.Conv2d(cin, cout, k, padding=k // 2)


class ConvLSTMCell(nn.Module):
    def __init__(self, cin, ch, k=3):
        super().__init__()
        self.gates = conv(cin + ch, 4 * ch, k)
        with torch.no_grad():                       # start by remembering
            self.gates.bias[ch:2 * ch].fill_(1.0)

    def forward(self, x, h, c):
        i, f, o, g = self.gates(torch.cat([x, h], 1)).chunk(4, 1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        return torch.sigmoid(o) * torch.tanh(c), c


class StalenessGate(nn.Module):
    """g = exp(-softplus(W) * s), s = [staleness, 1 - quality, 1 - seen], all >= 0.

    Weights are kept positive and there is no bias, so g is exactly 1 where a pixel and its
    neighbours are fresh, and can only fall as they get staler.
    """
    def __init__(self, ch, k=3):
        super().__init__()
        self.weight = nn.Parameter(torch.full((ch, 3, k, k), -4.0) + 0.1 * torch.randn(ch, 3, k, k))
        self.pad = k // 2

    def forward(self, s):
        return torch.exp(-F.conv2d(s, F.softplus(self.weight), padding=self.pad))


class UpwindAttention(nn.Module):
    """Each cell looks at itself and k steps back along the wind, and learns how far matters."""
    def __init__(self, ch, steps=8, step_cells=2.0, d=16, use_gate=True):
        super().__init__()
        self.steps, self.step = steps, step_cells
        self.q, self.k, self.v = nn.Conv2d(ch, d, 1), nn.Conv2d(ch, d, 1), nn.Conv2d(ch, ch, 1)
        self.log_reach = nn.Parameter(torch.tensor(2.0))          # reach L = exp(2) = 7.4 km at start
        self.gate = nn.Conv2d(2, 1, 1) if use_gate else None
        if use_gate:
            nn.init.zeros_(self.gate.weight)
            nn.init.constant_(self.gate.bias, -1.0)

    def forward(self, x, wind, onshore, near_sea):
        B, C, H, W = x.shape
        speed = wind.norm(dim=1, keepdim=True)
        unit = wind / speed.clamp(min=1e-3)
        col = torch.arange(W, device=x.device, dtype=x.dtype).view(1, 1, W)
        row = torch.arange(H, device=x.device, dtype=x.dtype).view(1, H, 1)
        key, val, q = self.k(x), self.v(x), self.q(x)
        K = self.steps + 1
        back = self.step * torch.arange(K, device=x.device, dtype=x.dtype).view(1, K, 1, 1)
        c = col - back * unit[:, :1]                               # wind to the east: look west
        r = row + back * unit[:, 1:]                               # wind to the north: look south
        grid = torch.stack([2 * c / max(W - 1, 1) - 1, 2 * r / max(H - 1, 1) - 1], -1)      # B, K+1, H, W, 2
        inside = (grid.abs() <= 1 + 1e-4).all(-1)
        inside[:, 0] = True                                        # the cell itself always counts
        seen = F.grid_sample(torch.cat([key, val], 1), grid.flatten(1, 2), align_corners=True, padding_mode="border")
        key, val = seen.view(B, -1, K, H, W).split([q.shape[1], C], 1)
        score = (q[:, :, None] * key).sum(1) / q.shape[1] ** 0.5 - back / self.log_reach.exp()
        a = score.masked_fill(~inside, -1e4).softmax(1)[:, :, None]                         # B, K+1, 1, H, W
        self.last_attention = a.detach()
        out = (a.transpose(1, 2) * val).sum(2)
        if self.gate is not None:
            out = out * torch.sigmoid(self.gate(torch.cat([onshore, near_sea], 1)))
        return x + out

    def mean_reach_km(self):
        k = torch.arange(self.steps + 1, device=self.last_attention.device).view(1, -1, 1, 1, 1)
        return (self.last_attention * k).sum(1) * self.step


class SpatialAttention(nn.Module):
    """Ordinary attention, for ablation M2."""
    def __init__(self, k=7):
        super().__init__()
        self.c = conv(2, 1, k)

    def forward(self, x, *_):
        return x * torch.sigmoid(self.c(torch.cat([x.mean(1, True), x.amax(1, True)], 1)))


class HeatNet(nn.Module):
    """gate: N1 on/off. attention: 'none' | 'spatial' | 'upwind'. coastal: use sea inputs.
    quality_inputs: use staleness, quality and clear-count channels. future: Track B."""
    def __init__(self, ch=48, gate=True, attention="upwind", coastal=True, quality_inputs=True,
                 future=True, n_cities=8, drop=0.15):
        super().__init__()
        self.use_future = future
        drop_dyn = [] if coastal else list(COASTAL_DYNAMIC)
        if not quality_inputs:
            drop_dyn += [f"{p}_{s}" for p in ("stale", "qual", "nclear") for s in SENSORS]
        self.register_buffer("dyn_on", torch.tensor([n not in drop_dyn for n in DYNAMIC]).float().view(1, 1, -1, 1, 1))
        self.register_buffer("sta_on", torch.tensor([coastal or n not in COASTAL_STATIC for n in STATIC]).float().view(1, -1, 1, 1))
        self.i_mask, self.i_stale, self.i_qual = (index([f"{p}_{s}" for s in SENSORS], DYNAMIC) for p in ("mask", "stale", "qual"))
        self.i_on = index(["onshore_day", "onshore_night"], DYNAMIC)
        self.i_sea = STATIC.index("near_sea")

        self.enc_static = nn.Sequential(conv(len(STATIC), 16), nn.GELU(), conv(16, 16), nn.GELU())
        self.enc_dyn = nn.Sequential(conv(len(DYNAMIC) + 16, 64), nn.GroupNorm(8, 64), nn.GELU(),
                                     conv(64, ch), nn.GroupNorm(8, ch), nn.GELU())
        self.l1, self.l2 = ConvLSTMCell(ch, ch), ConvLSTMCell(ch, ch)
        self.g1 = StalenessGate(ch) if gate else None
        self.g2 = StalenessGate(ch) if gate else None
        self.norm, self.drop = nn.GroupNorm(8, ch), nn.Dropout2d(drop)
        self.att = {"none": None, "spatial": SpatialAttention(),
                    "upwind": UpwindAttention(ch, use_gate=coastal)}[attention]
        self.city = nn.Embedding(n_cities + 1, 8, padding_idx=0)   # 0 = unseen city
        self.city_to = nn.Linear(8, ch, bias=False)
        self.film = nn.Sequential(nn.Conv2d(len(FUTURE), 32, 1), nn.GELU(), nn.Conv2d(32, 2 * ch, 1))
        nn.init.zeros_(self.film[-1].weight); nn.init.zeros_(self.film[-1].bias)
        self.head = nn.Sequential(conv(ch + 16, ch), nn.GELU(), nn.Dropout2d(drop), nn.Conv2d(ch, 2 * 2 * 1, 1))
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)

    def forward(self, dyn, static, future, wind, city, damped):
        """dyn B,T,58,H,W; static B,13,H,W; future B,3,8,H,W; wind B,2,2,H,W (day/night, u/v);
        city B; damped B,6,H,W. Returns mean and sigma, each B,6,H,W, in deg C of anomaly."""
        B, T, _, H, W = dyn.shape
        mask, stale, qual = (dyn[:, :, i] for i in (self.i_mask, self.i_stale, self.i_qual))
        s_all = torch.stack([stale.amin(2), 1 - qual.amax(2), 1 - mask.amax(2)], 2)   # freshest sensor
        onshore, near_sea = dyn[:, -1][:, self.i_on], static[:, self.i_sea:self.i_sea + 1]
        x = dyn * self.dyn_on
        st = self.enc_static(static * self.sta_on)
        # steps, periods and horizons that do not depend on each other go through as one batch: far fewer GPU calls
        e = self.enc_dyn(torch.cat([x, st[:, None].expand(-1, T, -1, -1, -1)], 2).flatten(0, 1)).view(B, T, -1, H, W)
        if self.g1 is not None:
            a, b = (g(s_all.flatten(0, 1)).view(B, T, -1, H, W) for g in (self.g1, self.g2))
        h1 = c1 = h2 = c2 = x.new_zeros(B, self.norm.num_channels, H, W)
        for t in range(T):
            if self.g1 is not None:
                h1, c1, h2, c2 = a[:, t] * h1, a[:, t] * c1, b[:, t] * h2, b[:, t] * c2
            h1, c1 = self.l1(e[:, t], h1, c1)
            h2, c2 = self.l2(self.drop(self.norm(h1)), h2, c2)
        z = (h2 + self.city_to(self.city(city)).view(B, -1, 1, 1)).repeat(2, 1, 1, 1)       # day rows, then night rows
        if self.att is not None:
            z = self.att(z, wind.transpose(0, 1).flatten(0, 1), onshore.transpose(0, 1).reshape(2 * B, 1, H, W), near_sea.repeat(2, 1, 1, 1))
        z = z.view(2, 1, B, -1, H, W).expand(-1, HORIZONS, -1, -1, -1, -1)
        if self.use_future:
            ga, be = self.film(future.transpose(0, 1).flatten(0, 1)).view(1, HORIZONS, B, -1, H, W).chunk(2, 3)
            z = z * (1 + ga) + be
        out = self.head(torch.cat([z.flatten(0, 2), st.repeat(2 * HORIZONS, 1, 1, 1)], 1)).view(2, HORIZONS, B, 4, H, W)
        pick = lambda k: torch.cat([out[0, :, :, k], out[1, :, :, k + 1]]).transpose(0, 1)  # 4 = day mu, night mu, day s, night s
        return damped + pick(0), F.softplus(pick(2) + 1.0) + 0.1


VARIANTS = {   # phases 9 and 10; A, B and C also differ in data filling and loss, see train.py
    "A": dict(gate=False, attention="none", coastal=False, quality_inputs=False),
    "B": dict(gate=False, attention="none", coastal=False, quality_inputs=False),
    "C": dict(gate=False, attention="none", coastal=False, quality_inputs=False),
    "D": dict(gate=False, attention="none", coastal=False),
    "E": dict(gate=True, attention="none", coastal=False),      # = M0
    "M1": dict(gate=True, attention="none", coastal=True),
    "M2": dict(gate=True, attention="spatial", coastal=False),
    "M3": dict(gate=True, attention="upwind", coastal=False),
    "M4": dict(gate=True, attention="upwind", coastal=True),    # proposed
    "M5": dict(gate=True, attention="upwind", coastal=True),    # wind shuffled in time
}
