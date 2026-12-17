"""Losses. weight = land x seen target x quality; horizons are weighted 1.0, 0.8, 0.6."""
import math

import torch
import torch.nn.functional as F

H_W = torch.tensor([1.0, 0.8, 0.6, 1.0, 0.8, 0.6]).view(1, 6, 1, 1)


def _wmean(err, w):
    w = w * H_W.to(err)
    return (err * w).sum() / w.sum().clamp(min=1.0)


def masked_huber(mean, sigma, y, w, delta=1.0):
    # sigma is tied to the detached error so it is sensible when CRPS takes over
    err = F.huber_loss(mean, y, reduction="none", delta=delta)
    return _wmean(err, w) + 0.1 * _wmean((sigma - 1.25 * (mean - y).abs().detach()).abs(), w)


def gaussian_crps(mean, sigma, y, w):
    z = (y - mean) / sigma
    pdf = torch.exp(-0.5 * z ** 2) / math.sqrt(2 * math.pi)
    cdf = 0.5 * (1 + torch.erf(z / math.sqrt(2)))
    return _wmean(sigma * (z * (2 * cdf - 1) + 2 * pdf - 1 / math.sqrt(math.pi)), w)
