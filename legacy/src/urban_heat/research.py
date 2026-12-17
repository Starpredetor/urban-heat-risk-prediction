"""Experiment definitions for the novelty phases (New SRS, Phases 9-11).

N1: gap-handling variants A/B/C, post-monsoon windows, cloud-regime gain.
N2: ablation M0-M3, coastal vs inland contrast, attention-wind correlation.
N4: transfer experiments T1-T7 and Wasserstein domain shift.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import wasserstein_distance

from urban_heat.cities import City

SEEDS = (0, 1, 2, 3, 4)

# --- N1 -----------------------------------------------------------------------------------
def post_monsoon_steps(dates, city: City, n: int = 3) -> list[int]:
    """Indices of the first n composites after each monsoon season ends (per year)."""
    out, after, count = [], False, 0
    for i, d in enumerate(dates):
        inside = d.month in city.monsoon
        if inside:
            after, count = True, 0
        elif after and count < n:
            out.append(i); count += 1
            if count == n:
                after = False
    return out


def cloud_regime(missing_frac: dict[str, float], gain: dict[str, float]) -> dict:
    """Relation between each city's mean missing fraction and the skill gain of C over A."""
    keys = sorted(set(missing_frac) & set(gain))
    x = np.array([missing_frac[k] for k in keys]); y = np.array([gain[k] for k in keys])
    slope, intercept = np.polyfit(x, y, 1) if len(keys) >= 2 else (np.nan, np.nan)
    from scipy.stats import spearmanr
    rho = spearmanr(x, y).statistic if len(keys) >= 3 else np.nan
    return {"cities": keys, "missing": x.tolist(), "gain": y.tolist(), "slope": float(slope),
            "intercept": float(intercept), "spearman": float(rho)}


# --- N2 -----------------------------------------------------------------------------------
ABLATION = {"M0": (False, False), "M1": (True, False), "M2": (False, True), "M3": (True, True)}
COASTAL_CHANNELS = ("dist_sea_km", "dist_creek_km", "onshore", "sea_breeze")


def ablation_config(model: str) -> dict:
    coastal, att = ABLATION[model]
    return {"model": model, "coastal_inputs": coastal, "use_att": att, "variant": "C"}


def group_gain(skill_by_model_city: dict[tuple[str, str], float], cities: dict[str, City],
               base="M0", proposed="M3") -> dict[str, dict]:
    """Gain of M3 over M0 per city and averaged per coastal / near_coastal / inland group."""
    per_city = {c: skill_by_model_city[(proposed, c)] - skill_by_model_city[(base, c)]
                for c in cities if (proposed, c) in skill_by_model_city and (base, c) in skill_by_model_city}
    groups: dict[str, list] = {}
    for c, g in per_city.items():
        groups.setdefault(cities[c].group, []).append(g)
    return {"per_city": per_city, "per_group": {k: float(np.mean(v)) for k, v in groups.items()}}


def attention_wind_correlation(att_maps, onshore_mean, coastal_weight, land) -> dict:
    """Correlate composite attention maps with exp(-d/L) on onshore vs offshore days.

    att_maps: (n, y, x); onshore_mean: (n,) city-mean onshore wind per sample."""
    att_maps = np.asarray(att_maps); on = np.asarray(onshore_mean) > 0
    def corr(sel):
        if not sel.any():
            return np.nan
        a = att_maps[sel].mean(0)[land]
        return float(np.corrcoef(a, coastal_weight[land])[0, 1])
    r_on, r_off = corr(on), corr(~on)
    return {"onshore": r_on, "offshore": r_off, "difference": r_on - r_off,
            "n_onshore": int(on.sum()), "n_offshore": int((~on).sum())}


# --- N4 -----------------------------------------------------------------------------------
@dataclass(frozen=True)
class Transfer:
    code: str
    train: tuple[str, ...]
    test: tuple[str, ...]
    question: str
    finetune_frac: tuple[float, ...] = field(default=())


def transfer_experiments(cities: dict[str, City]) -> list[Transfer]:
    keys = list(cities)
    coastal = tuple(k for k in keys if cities[k].coastal)
    inland = tuple(k for k in keys if not cities[k].coastal)
    exps = [Transfer("T1", (k,), (k,), "in-domain (held-out blocks)") for k in keys]
    if {"mumbai", "navi_mumbai"} <= set(keys):
        exps += [Transfer("T2", ("mumbai",), ("navi_mumbai",), "organic -> planned"),
                 Transfer("T3", ("navi_mumbai",), ("mumbai",), "planned -> organic")]
    exps += [Transfer("T4", coastal, (k,), "coastal -> inland") for k in inland]
    exps += [Transfer("T5", inland, (k,), "inland -> coastal") for k in coastal]
    exps += [Transfer("T6", tuple(o for o in keys if o != k), (k,), "leave-one-city-out") for k in keys]
    exps += [Transfer("T7", e.train, e.test, e.question + " + fine-tune", (0.10, 0.25))
             for e in exps if e.code in ("T2", "T3", "T4", "T5", "T6")]
    return exps


SHIFT_VARS = ("built", "ndvi", "dist_sea_km", "clim_mean", "cloud_frac")


def domain_shift(a: dict[str, np.ndarray], b: dict[str, np.ndarray], scales: dict[str, float] | None = None,
                 variables=SHIFT_VARS) -> float:
    """Mean Wasserstein distance over variables, each divided by a scale (pooled std) to be unitless."""
    ds = []
    for v in variables:
        if v not in a or v not in b:
            continue
        x, y = np.ravel(a[v]), np.ravel(b[v])
        x, y = x[np.isfinite(x)], y[np.isfinite(y)]
        if len(x) and len(y):
            s = (scales or {}).get(v) or np.std(np.concatenate([x, y])) or 1.0
            ds.append(wasserstein_distance(x, y) / s)
    return float(np.mean(ds)) if ds else np.nan


def shift_matrix(features: dict[str, dict[str, np.ndarray]]) -> tuple[list[str], np.ndarray]:
    keys = list(features)
    m = np.zeros((len(keys), len(keys)))
    for i, a in enumerate(keys):
        for j, b in enumerate(keys):
            if i != j:
                m[i, j] = domain_shift(features[a], features[b])
    return keys, m


FUSION = {"F1": ("modis_lst", "quality", "weather"),
          "F2": ("modis_lst", "quality", "weather", "ndvi"),
          "F3": ("modis_lst", "quality", "weather", "ndvi", "ndbi", "ndwi"),
          "F4": ("modis_lst", "quality", "weather", "ndvi", "ndbi", "ndwi", "landcover", "urban_form", "coastal")}
