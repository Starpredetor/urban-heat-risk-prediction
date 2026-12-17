"""Multi-city configuration (New SRS, Phase 1). Every later step loops `for city in names(): ...`."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

from urban_heat import config

CITIES_FILE = config.ROOT / "config" / "cities.yaml"


@dataclass(frozen=True)
class City:
    key: str
    name: str
    epsg: int
    coastal: bool
    near_coastal: bool
    planned: bool
    monsoon: tuple[int, ...]
    climate: str
    lat: float
    lon: float
    osm_query: str

    @property
    def crs(self) -> str:
        return f"EPSG:{self.epsg}"

    @property
    def group(self) -> str:
        """'coastal', 'near_coastal' or 'inland' (the N2 contrast groups)."""
        if self.near_coastal:
            return "near_coastal"
        return "coastal" if self.coastal else "inland"

    def season(self, month: int) -> str:
        """City-specific season: monsoon from the config, otherwise pre-monsoon / post-monsoon / winter."""
        if month in self.monsoon:
            return "monsoon"
        if month in (12, 1, 2):
            return "winter"
        return "pre_monsoon" if month < self.monsoon[0] else "post_monsoon"

    def post_monsoon_months(self, n: int = 2) -> tuple[int, ...]:
        """The months right after the monsoon ends (window for the N1 post-monsoon test)."""
        last = self.monsoon[-1]
        return tuple((last + i - 1) % 12 + 1 for i in range(1, n + 1))


@lru_cache(maxsize=4)
def load(path: Path = CITIES_FILE) -> dict[str, City]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return {k: City(key=k, name=v["name"], epsg=int(v["epsg"]), coastal=bool(v["coastal"]),
                    near_coastal=bool(v.get("near_coastal", False)), planned=bool(v["planned"]),
                    monsoon=tuple(int(m) for m in v["monsoon"]), climate=v["climate"],
                    lat=float(v["lat"]), lon=float(v["lon"]), osm_query=v["osm_query"])
            for k, v in raw.items()}


def names(selection: str | list[str] | None = "all") -> list[str]:
    """City keys for a CLI-style selection: 'all', a comma list, or a list."""
    allc = list(load())
    if selection in (None, "all"):
        return allc
    sel = selection.split(",") if isinstance(selection, str) else list(selection)
    unknown = set(sel) - set(allc)
    if unknown:
        raise KeyError(f"unknown cities: {sorted(unknown)}")
    return sel


def get(key: str) -> City:
    return load()[key]


def city_dir(base: Path, key: str) -> Path:
    """Per-city folder under a data root, created on demand."""
    d = Path(base) / key
    d.mkdir(parents=True, exist_ok=True)
    return d
