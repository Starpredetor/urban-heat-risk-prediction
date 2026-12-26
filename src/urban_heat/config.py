"""Project paths and city configuration."""
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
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


def experiment(path, cubes=None, variant=None, track=None, fold=None):
    """An experiment file from config/experiments, with command-line overrides applied.
    fold N: train to year N, stop on N+1, score N+2, with cubes whose normal season and scalers end in N too."""
    cfg = yaml.safe_load(Path(path).read_text())
    if fold:
        cfg["data"] |= {"cubes": f"data/folds/{fold}", "train_years": [2003, fold], "val_years": [fold + 1, fold + 1]}
        cfg["out"] = f"runs/folds/{fold}"
    if cubes: cfg["data"]["cubes"] = cubes
    if variant: cfg["model"]["variant"] = variant
    if track: cfg["track"] = track
    return cfg


def run_name(cfg):
    """Folder of an experiment's trained seeds under runs/."""
    return f"{cfg['name']}_{cfg['model']['variant']}_track{cfg['track']}"
