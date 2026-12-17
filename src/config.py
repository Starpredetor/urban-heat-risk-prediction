"""Project paths and city configuration."""
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


@lru_cache(maxsize=1)
def _raw():
    return yaml.safe_load((ROOT / "config" / "cities.yaml").read_text())


def grid_params():
    return _raw()["grid"]


def city_names(include_test=False):
    """Training cities in config order (their city codes are 1..8). include_test adds test-only cities."""
    return [k for k, v in _raw()["cities"].items() if include_test or v.get("role") != "test_only"]


def city(name):
    cfg = _raw()["cities"]
    if name not in cfg:
        raise KeyError(f"unknown city {name!r}; choose from {list(cfg)}")
    return {"key": name, **cfg[name]}
