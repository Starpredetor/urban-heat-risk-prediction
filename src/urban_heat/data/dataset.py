"""Cubes in memory: loading, made-up cubes for tests, the train/validation/test split, tracks and the wind control."""
import json
from pathlib import Path

import numpy as np

from ..channels import DYNAMIC, FUTURE, STATIC, T_IN
from ..config import DATA, city_names

KEYS = ("dyn", "static", "future", "wind", "damped", "y", "w")


def load_cubes(cubes_dir, cities, float32=False):
    """city -> arrays, city -> dates. float32: unpack the float16 arrays (faster to use, twice the memory)."""
    cubes, dates = {}, {}
    for i, n in enumerate(city_names(), start=1):
        if n not in cities:
            continue
        z = np.load(Path(cubes_dir) / f"{n}.npz")
        cubes[n] = {k: z[k].astype("float32") if float32 else z[k] for k in KEYS} | {"city": i}
        dates[n] = z["dates"].astype("datetime64[D]")
    return cubes, dates


def synthetic_cubes(cities, T=1100, seed=0):
    """Made-up cubes with real grid sizes, for timing and pipeline checks. Not for results."""
    sizes = json.loads((DATA / "grids" / "specs.json").read_text())
    r = np.random.default_rng(seed)
    cubes, dates = {}, {}
    for i, n in enumerate(city_names(), start=1):
        if n not in cities:
            continue
        H, W = sizes[n]["height"], sizes[n]["width"]
        a = r.normal(size=(T + 3, H, W)).astype("float16").cumsum(0).astype("float32") * 0.1
        seen = (r.random((T + 3, H, W)) > 0.4).astype("float32")
        dyn = r.normal(size=(T, len(DYNAMIC), H, W)).astype("float32")
        dyn[:, 0] = a[:T] * seen[:T]
        y = np.stack([a[1 + h:T + 1 + h] * seen[1 + h:T + 1 + h] for h in (0, 1, 2)] * 2, 1)
        w = np.stack([seen[1 + h:T + 1 + h] for h in (0, 1, 2)] * 2, 1)
        cubes[n] = dict(dyn=dyn, static=np.ones((len(STATIC), H, W), "float32"),
                        future=r.normal(size=(T, 3, len(FUTURE), H, W)).astype("float32"),
                        wind=r.normal(size=(T, 2, 2, H, W)).astype("float32"),
                        damped=0.5 * np.repeat(dyn[:, :1], 6, 1), y=y, w=w, city=i)
        dates[n] = np.datetime64("2003-01-01") + 8 * np.arange(T)
    return cubes, dates


def split_times(dates, years):
    """Indices t whose 8 inputs and 3 targets (8-day steps) all fall inside `years`.
    That leaves the 11-step gap between sets that PROTOCOL.md asks for."""
    first, last = (np.datetime64(f"{years[0]}-01-01"), np.datetime64(f"{years[1] + 1}-01-01"))
    t = np.arange(T_IN - 1, len(dates) - 3)
    start, end = dates[t - T_IN + 1], dates[t] + np.timedelta64(24, "D")
    return t[(start >= first) & (end < last)]


def prepare(cubes, dates, cfg, seed):
    track, variant = cfg["track"], cfg["model"]["variant"]
    rng = np.random.default_rng(1000 + seed)
    for n, c in cubes.items():
        if track == "A":                                   # past data only
            c["future"] = np.zeros_like(c["future"])
        if variant == "M5":                                # control: wind swapped between dates of the same month
            month = dates[n].astype("datetime64[M]").astype(int) % 12
            perm = np.arange(len(month))
            for m in range(12):
                idx = np.flatnonzero(month == m)
                perm[idx] = rng.permutation(idx)
            c["wind"] = c["wind"][perm]
    return cubes
