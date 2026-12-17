"""Earth Engine dataset definitions for the multi-city build (New SRS, Phase 2).

Only image-preparation recipes and a download plan live here; nothing is fetched on import.
`prep_modis` / `prep_landsat` take the `ee` module explicitly so tests can run without Earth Engine.
"""

from __future__ import annotations

from dataclasses import dataclass

MODIS = {"terra": "MODIS/061/MOD11A2", "aqua": "MODIS/061/MYD11A2"}
LANDSAT = ("LANDSAT/LC08/C02/T1_L2", "LANDSAT/LC09/C02/T1_L2")
DYNAMIC_WORLD = "GOOGLE/DYNAMICWORLD/V1"
DW_CLASSES = ("water", "trees", "grass", "flooded_vegetation", "crops", "shrub_and_scrub",
              "built", "bare", "snow_and_ice")
WORLDCOVER = "ESA/WorldCover/v200"
ERA5 = "ECMWF/ERA5_LAND/DAILY_AGGR"
ERA5_BANDS = ("temperature_2m", "dewpoint_temperature_2m", "u_component_of_wind_10m",
              "v_component_of_wind_10m", "total_precipitation_sum", "volumetric_soil_water_layer_1")
SRTM = "USGS/SRTMGL1_003"
GHSL_BUILT_S = "JRC/GHSL/P2023A/GHS_BUILT_S"
GHSL_BUILT_H = "JRC/GHSL/P2023A/GHS_BUILT_H"
JRC_WATER = "JRC/GSW1_4/GlobalSurfaceWater"

START_YEAR = 2003           # Aqua starts mid-2002; both sensors from 2003
LANDSAT_START, DW_START = 2013, 2015

# MODIS QC: bits 0-1 mandatory QA (0 good, 1 other quality), bits 6-7 LST error (0 <=1 K, 1 <=2 K, ...)
QC_WEIGHT = {0: 1.0, 1: 0.6}


def prep_modis(ee, img, period: str = "Day"):
    """Scaled LST (C), error class and view time, masked to QA <= 1 and error <= 2 K."""
    qc = img.select(f"QC_{period}")
    mandatory = qc.bitwiseAnd(3)
    err = qc.rightShift(6).bitwiseAnd(3)
    keep = mandatory.lte(1).And(err.lte(1))
    p = period.lower()
    lst = img.select(f"LST_{period}_1km").multiply(0.02).subtract(273.15)
    return (lst.updateMask(keep).rename(f"lst_{p}")
            .addBands(err.updateMask(keep).rename(f"err_{p}"))
            .addBands(img.select(f"{period}_view_time").multiply(0.1).rename(f"vt_{p}"))
            .copyProperties(img, ["system:time_start"]))


def prep_landsat(ee, img):
    """NDVI, NDBI, NDWI and surface temperature (C) on clear pixels (no dilated cloud, cloud, shadow)."""
    qa = img.select("QA_PIXEL")
    clear = (qa.bitwiseAnd(1 << 1).eq(0).And(qa.bitwiseAnd(1 << 3).eq(0))
             .And(qa.bitwiseAnd(1 << 4).eq(0)))
    sr = (img.select(["SR_B3", "SR_B4", "SR_B5", "SR_B6"])
          .multiply(0.0000275).add(-0.2).rename(["green", "red", "nir", "swir1"]))
    st = img.select("ST_B10").multiply(0.00341802).add(149.0).subtract(273.15)
    out = ee.Image.cat([sr.normalizedDifference(["nir", "red"]).rename("ndvi"),
                        sr.normalizedDifference(["swir1", "nir"]).rename("ndbi"),
                        sr.normalizedDifference(["green", "nir"]).rename("ndwi"),
                        st.rename("lst_ls"),
                        clear.rename("clear")])
    return out.updateMask(clear).copyProperties(img, ["system:time_start"])


# Pure-numpy twins of the QC rules, for local rasters and tests.
def modis_qc_numpy(qc):
    import numpy as np

    qc = np.asarray(qc).astype(np.int64)
    mandatory = qc & 3
    err = (qc >> 6) & 3
    keep = (mandatory <= 1) & (err <= 1)
    weight = np.where(keep, np.where(err == 0, QC_WEIGHT[0], QC_WEIGHT[1]), 0.0)
    return keep, err, weight


@dataclass(frozen=True)
class Task:
    city: str
    dataset: str
    years: tuple[int, int]


DATASETS = ("modis_terra_day", "modis_terra_night", "modis_aqua_day", "modis_aqua_night",
            "landsat", "dynamic_world", "worldcover", "era5", "srtm", "ghsl", "jrc_water")
STATIC = {"worldcover", "srtm", "ghsl", "jrc_water"}


def download_plan(city_keys, end_year: int) -> list[Task]:
    """Every (city, dataset) item the Phase 2 loop must fetch; static layers have one item."""
    plan = []
    for c in city_keys:
        for d in DATASETS:
            start = LANDSAT_START if d == "landsat" else DW_START if d == "dynamic_world" else START_YEAR
            plan.append(Task(c, d, (start, start) if d in STATIC else (start, end_year)))
    return plan
