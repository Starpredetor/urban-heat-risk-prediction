"""The exact, ordered list of model inputs. Everything that builds or reads a cube imports this."""
SENSORS = ["aqua_day", "aqua_night", "terra_day", "terra_night", "viirs_day", "viirs_night"]
DYNAMIC = (
    [f"anom_{s}" for s in SENSORS]          # LST minus the normal season, 0 where missing
    + [f"mask_{s}" for s in SENSORS]        # 1 seen, 0 not
    + [f"stale_{s}" for s in SENSORS]       # days since last seen, capped at 120, / 120
    + [f"qual_{s}" for s in SENSORS]        # 1.0, 0.6 or 0
    + [f"nclear_{s}" for s in SENSORS]      # clear days in the composite / 8
    + [f"dview_{s}" for s in SENSORS]       # view time minus the sensor's training mean, hours
    + ["ndvi", "ndbi", "ndwi", "albedo", "aod", "landsat_age"]
    + ["t2m", "rh", "wind_speed", "rain_log1p", "soil_moisture", "solar", "cloud", "blh"]
    + ["onshore_day", "onshore_night", "sea_breeze", "land_sea_dt"]
    + ["doy_sin", "doy_cos", "season_day", "season_night"])
# built_frac is the built-up fraction (0-1) of each 1 km cell, from GHSL
STATIC = ["elevation", "slope", "built_frac", "built_height", "log_population",
          "lc_water", "lc_trees", "lc_crops", "lc_grass", "lc_bare",
          "near_sea", "near_tidal", "land"]          # near_sea = exp(-d_sea/20), near_tidal = exp(-d_tidal/5)
FUTURE = ["f_t2m", "f_rh", "f_wind", "f_rain_log1p", "f_cloud", "f_solar", "f_onshore", "f_available"]
COASTAL_DYNAMIC = ["onshore_day", "onshore_night", "sea_breeze", "land_sea_dt"]
COASTAL_STATIC = ["near_sea", "near_tidal"]
TARGETS = [f"{p}_{d}d" for p in ("day", "night") for d in (8, 16, 24)]          # the six forecasts, in cube order
T_IN, HORIZONS = 8, 3


def index(names, group):
    return [group.index(n) for n in names]
