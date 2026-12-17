"""Production update for all cities (New SRS, Phase 15). Writes data/live/{city}/...

The heavy pieces (Earth Engine fetch, TorchScript ensemble) are injected so the orchestration is
testable offline: `update_city(city, fetch=..., predict=...)`.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from urban_heat import config, uncertainty

LIVE = config.DATA / "live"
MODEL_DIR = config.MODELS / "heatnet"


def risk_level(mean_anomaly: float) -> str:
    return "extreme" if mean_anomaly >= 3 else "high" if mean_anomaly >= 1.5 else \
        "moderate" if mean_anomaly >= 0.5 else "low"


def update_city(city: str, fetch, predict, land: np.ndarray, hist_hot: np.ndarray,
                wards: np.ndarray | None = None, out_root: Path = LIVE, permutations: int = 199) -> Path:
    """fetch(city) -> (inputs, latest_composite_date); predict(inputs) -> members (m, 6, H, W) anomalies."""
    inputs, latest = fetch(city)
    members = np.asarray(predict(inputs))
    out = Path(out_root) / city
    out.mkdir(parents=True, exist_ok=True)
    mean, std = members.mean(0), members.std(0)
    np.save(out / "forecast_mean.npy", mean.astype(np.float32))
    np.save(out / "forecast_std.npy", std.astype(np.float32))
    p_hot = uncertainty.hotspot_probability(members[:, 0], land, permutations=permutations)
    np.save(out / "hotspot_probability_h1_day.npy", p_hot.astype(np.float32))
    for k, v in uncertainty.transition_probabilities(np.nan_to_num(p_hot), hist_hot).items():
        np.save(out / f"p_{k}_h1_day.npy", v.astype(np.float32))
    city_mean = float(np.nanmean(mean[0][land]))
    meta = {"city": city, "latest_composite": str(latest), "run_utc": datetime.now(timezone.utc).isoformat(),
            "members": int(members.shape[0]), "mean_anomaly_h1_day": city_mean, "risk": risk_level(city_mean)}
    if wards is not None:
        ok = land & (wards >= 0)
        meta["wards"] = {int(w): {"anomaly": float(np.nanmean(mean[0][ok & (wards == w)])),
                                  "p_hot": float(np.nanmean(p_hot[ok & (wards == w)]))}
                         for w in np.unique(wards[ok])}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return out
