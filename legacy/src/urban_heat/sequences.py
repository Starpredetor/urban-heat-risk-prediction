"""Phase 7 data: sequences for the ConvLSTM (SRS FR-7.1, FR-7.3 to FR-7.5, assumption A15).

One sample is the whole 1 km study grid (both cities): a 64 x 64 km patch is larger than
the grid itself (SRS section 6), and a fully convolutional model works on any size.

Channels per 8-day composite (FR-7.1, FR-7.3):
    lst                MODIS daytime LST, standardised with training-year statistics; 0 where missing
    lst_valid          1 where that LST was observed, 0 where cloudy / outside the cities
    share_vegetation   vegetation proxy: WorldCover vegetation share (same for every year,
                       because Landsat NDVI exists only for the selected years from 2014)
    share_built_up     built-up proportion (WorldCover)
    air_temp_2m_c, dewpoint_2m_c, skin_temp_c, wind_speed_10m_ms
                       ERA5-Land averaged over the same 8-day period (A10); each 1 km cell
                       carries its ERA5 cell's value (A6), so coarse weather stays coarse
    season_sin, season_cos
                       day of year of the composite start on a circle (month/season encoding)
Missing values are 0 after standardisation; `lst_valid` tells the model which LST is real.

Windows (FR-7.4): inputs = composites t-12 .. t-1, targets = composites t .. t+2. The calendar
is the full MODIS composite calendar (a composite with no file is all-missing), so 12 steps
always mean 12 consecutive 8-day periods. A window belongs to the split containing all of its
target years (FR-7.5: train 2001-2019, validation 2020-2022, test 2023-2025); inputs may come
from earlier years, never from later ones. Windows whose targets have no valid city cell are dropped.
"""

from __future__ import annotations

import json
import logging
import math
from datetime import date
from pathlib import Path

import numpy as np

from urban_heat import acquisition as acq, baseline as bl, config, preprocessing as pp
from urban_heat.logs import progress

log = logging.getLogger("phase7")
SEQ = config.SEQUENCES
SEQ_FILE, STATS_FILE = SEQ / "sequences.npz", SEQ / "stats.json"

N_IN, HORIZONS = 12, 3
SPLITS = {"train": (2001, 2019), "validation": (2020, 2022), "test": (2023, 2025)}
STATIC = ("share_vegetation", "share_built_up")
WEATHER = bl.WEATHER
CHANNELS = ("lst", "lst_valid", *STATIC, *WEATHER, "season_sin", "season_cos")


# --- assembling the channel stack ---------------------------------------------------------------

def season_encoding(d: date) -> tuple[float, float]:
    angle = 2 * math.pi * (d.timetuple().tm_yday - 1) / 365.25
    return math.sin(angle), math.cos(angle)


def training_stats(lst: np.ndarray, weather: dict[str, np.ndarray], dates: list[date]) -> dict:
    """Mean and standard deviation of LST and each weather variable over the training years only."""
    a, b = SPLITS["train"]
    sel = np.array([a <= d.year <= b for d in dates])
    out = {}
    for name, arr in {"lst": lst, **weather}.items():
        v = arr[sel]
        v = v[np.isfinite(v)]
        out[name] = {"mean": float(v.mean()), "std": float(v.std())}
    return out


def assemble(lst, weather: dict, static: dict, dates: list[date], stats: dict) -> np.ndarray:
    """(T, C, H, W) float32 input stack in CHANNELS order."""
    T, H, W = lst.shape
    x = np.zeros((T, len(CHANNELS), H, W), np.float32)
    x[:, 0] = (lst - stats["lst"]["mean"]) / stats["lst"]["std"]
    x[:, 1] = np.isfinite(lst)
    for j, k in enumerate(STATIC, start=2):
        x[:, j] = static[k][None]
    for j, k in enumerate(WEATHER, start=2 + len(STATIC)):
        x[:, j] = (weather[k] - stats[k]["mean"]) / stats[k]["std"]
    enc = np.array([season_encoding(d) for d in dates], np.float32)
    x[:, -2] = enc[:, 0, None, None]
    x[:, -1] = enc[:, 1, None, None]
    return np.nan_to_num(x, nan=0.0)


# --- windows --------------------------------------------------------------------------------------

def windows(dates: list[date], has_target: np.ndarray, split: str,
            n_in: int = N_IN, horizons: int = HORIZONS) -> np.ndarray:
    """Indices t of the first target composite for every window of `split`."""
    a, b = SPLITS[split]
    ts = [t for t in range(n_in, len(dates) - horizons + 1)
          if all(a <= dates[t + h].year <= b for h in range(horizons)) and has_target[t:t + horizons].any()]
    return np.array(ts, dtype=np.int64)


# --- build / load -----------------------------------------------------------------------------------

def load_calendar_inputs():
    """LST on the full composite calendar plus weather and static layers from Phases 3-4."""
    dates = acq.modis_dates(config.START_YEAR, config.END_YEAR)
    ids = pp.read(pp.P_MASKS / "city_id_1km.tif")["city_id"]
    lst = np.full((len(dates), *ids.shape), np.nan, np.float32)
    for t, d in enumerate(progress(dates, desc="Load MODIS LST (full calendar)", unit="composite")):
        if pp.modis_out(d).exists():
            lst[t] = pp.read(pp.modis_out(d))["lst_celsius"]
    weather = {k: np.full(lst.shape, np.nan, np.float32) for k in WEATHER}
    t = 0
    for y in progress(list(range(config.START_YEAR, config.END_YEAR + 1)), desc="Load ERA5-Land 8-day", unit="year"):
        bands = pp.read(config.FEATURES / f"era5_8day_{y}_1km.tif")
        for d in acq.modis_dates(y, y):
            for k in WEATHER:
                weather[k][t] = bands[f"{k}_{d:%Y%m%d}"]
            t += 1
    static_all = pp.read(config.FEATURES / "static_1km.tif")
    static = {k: static_all[k] for k in STATIC}
    return dates, ids, lst, weather, static


def build() -> Path:
    """Write data/sequences/sequences.npz and stats.json."""
    SEQ.mkdir(parents=True, exist_ok=True)
    dates, ids, lst, weather, static = load_calendar_inputs()
    missing = sum(not pp.modis_out(d).exists() for d in dates)
    log.info("calendar %s to %s: %d composites (%d without a file, treated as all-missing)",
             dates[0], dates[-1], len(dates), missing)
    stats = training_stats(lst, weather, dates)
    x = assemble(lst, weather, static, dates, stats)
    np.savez_compressed(SEQ_FILE, x=x, lst=lst, city_id=ids, dates=np.array([d.isoformat() for d in dates]))
    has_target = np.isfinite(np.where(ids > 0, lst, np.nan)).any(axis=(1, 2))
    counts = {s: int(windows(dates, has_target, s).size) for s in SPLITS}
    STATS_FILE.write_text(json.dumps({"channels": list(CHANNELS), "n_in": N_IN, "horizons": HORIZONS,
                                      "splits": {k: list(v) for k, v in SPLITS.items()}, "stats": stats,
                                      "windows": counts, "grid_shape": list(ids.shape)}, indent=2), encoding="utf-8")
    log.info("sequences: x %s (%s), windows per split %s -> %s", x.shape, ", ".join(CHANNELS), counts,
             SEQ_FILE.relative_to(config.ROOT))
    return SEQ_FILE


def load() -> dict:
    """Everything the training and evaluation steps need, as NumPy arrays."""
    z = np.load(SEQ_FILE)
    meta = json.loads(STATS_FILE.read_text(encoding="utf-8"))
    dates = [date.fromisoformat(s) for s in z["dates"]]
    ids, lst = z["city_id"], z["lst"]
    target_valid = np.isfinite(lst) & (ids > 0)[None]
    has_target = target_valid.any(axis=(1, 2))
    return {"x": z["x"], "lst": lst, "ids": ids, "dates": dates, "meta": meta,
            "target_valid": target_valid, "windows": {s: windows(dates, has_target, s) for s in SPLITS}}
