"""Explainability for HeatNet without extra dependencies (New SRS, Phase 13).

Integrated Gradients per input channel (Captum-equivalent with a zero baseline) and block occlusion.
SHAP on LightGBM uses the `shap` package when installed (see shap_values).
"""

from __future__ import annotations

import numpy as np
import torch


def integrated_gradients(model, x, output_index: int, steps: int = 32, baseline=None) -> torch.Tensor:
    """IG attributions with the same shape as x (B, T, C, H, W) for the spatial mean of one output."""
    model.eval()
    base = torch.zeros_like(x) if baseline is None else baseline
    total = torch.zeros_like(x)
    for a in torch.linspace(1.0 / steps, 1.0, steps):
        xi = (base + a * (x - base)).requires_grad_(True)
        out = model(xi)[:, output_index].mean()
        grad, = torch.autograd.grad(out, xi)
        total += grad
    return (x - base) * total / steps


def channel_importance(attr: torch.Tensor, channels) -> dict[str, float]:
    """Mean |attribution| per channel, normalised to sum 1."""
    v = attr.abs().mean(dim=(0, 1, 3, 4)).detach().cpu().numpy()
    v = v / max(v.sum(), 1e-12)
    return dict(zip(channels, v.tolist()))


def occlusion(model, x, block: int = 4, output_index: int = 0) -> np.ndarray:
    """Change in the spatial-mean prediction when each block x block patch of all inputs is zeroed."""
    model.eval()
    with torch.no_grad():
        ref = model(x)[:, output_index].mean().item()
        H, W = x.shape[-2:]
        out = np.zeros((-(-H // block), -(-W // block)))
        for i in range(out.shape[0]):
            for j in range(out.shape[1]):
                xo = x.clone()
                xo[..., i * block:(i + 1) * block, j * block:(j + 1) * block] = 0
                out[i, j] = ref - model(xo)[:, output_index].mean().item()
    return out


def shap_values(model, X):  # pragma: no cover - optional dependency
    import shap
    return shap.TreeExplainer(model).shap_values(X)


def aggregate_to_wards(values: np.ndarray, wards: np.ndarray) -> dict[int, float]:
    ok = np.isfinite(values) & (wards >= 0)
    return {int(w): float(values[ok & (wards == w)].mean()) for w in np.unique(wards[ok])}
