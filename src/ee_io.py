"""Earth Engine access. Every read lands exactly on the city's GridSpec."""
import json
import math

import numpy as np
import pandas as pd

import ee

FILL = -9999.0


def init_ee(project=None, key_json=None):
    """Service-account key if given (needed for Kaggle 'Save & Run All'), else browser sign-in."""
    if key_json:
        info = json.loads(key_json)
        cred = ee.ServiceAccountCredentials(info["client_email"], key_data=key_json)
        ee.Initialize(cred, project=project or info["project_id"])
    else:
        try:                                    # saved credentials (earthengine authenticate) first
            ee.Initialize(project=project)
        except Exception:
            ee.Authenticate(auth_mode="notebook")
            ee.Initialize(project=project)
    return ee.Number(1).add(1).getInfo() == 2


def read_image(img, spec):
    """Read an ee.Image onto the grid. Returns {band: float32 array}, missing = NaN."""
    arr = ee.data.computePixels({"expression": img.toFloat().unmask(FILL, False),
                                 "fileFormat": "NUMPY_NDARRAY", "grid": spec.ee_grid()})
    out = {}
    for b in arr.dtype.names:
        a = np.asarray(arr[b], "float32")
        if a.shape != (spec.height, spec.width):
            raise ValueError(f"{b}: got {a.shape}, expected {(spec.height, spec.width)}")
        out[b] = np.where(a <= FILL + 1, np.nan, a)
    return out


def region(spec):
    s = spec
    return ee.Geometry.Rectangle([s.x0, s.y1 - s.height * s.cell, s.x0 + s.width * s.cell, s.y1],
                                 f"EPSG:{s.epsg}", False)


def city_geometry(cells):
    """The inside-city cells as one EE geometry (simplified to keep the request small)."""
    g = cells[cells["inside_city"]].to_crs(4326).geometry.union_all()
    return ee.Geometry(json.loads(json.dumps(g.__geo_interface__)))


def prep_modis(img, period="Day"):
    """LST in deg C, masked to error <= 2 K; works for MOD11A2 and MYD11A2 v061."""
    qc = img.select(f"QC_{period}")
    err = qc.rightShift(6).bitwiseAnd(3)
    keep = qc.bitwiseAnd(3).lte(1).And(err.lte(1))
    p = period.lower()
    lst = img.select(f"LST_{period}_1km").multiply(0.02).subtract(273.15)
    return ee.Image(lst.updateMask(keep).rename(f"lst_{p}")
                    .addBands(err.updateMask(keep).rename(f"err_{p}"))
                    .addBands(img.select(f"{period}_view_time").multiply(0.1)
                              .updateMask(keep).rename(f"vt_{p}"))
                    .copyProperties(img, ["system:time_start"]))


def jrc_water_fraction(spec):
    """Share of each 1 km cell that is water in at least half of Landsat looks (NaN = no JRC data)."""
    occ = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence")
    water = occ.unmask(0).gte(50).setDefaultProjection(occ.projection())
    frac = water.reduceResolution(ee.Reducer.mean(), maxPixels=4096).rename("water_frac")
    return read_image(frac, spec)["water_frac"]


def refine_land(cells, water_frac):
    """Final land mask: JRC water fraction, plus open sea that JRC does not map."""
    c = cells.copy()
    c["water_frac"] = np.nan_to_num(water_frac[c["row"], c["col"]], nan=0.0)
    far_sea = (c["sea_frac"] >= 0.999) & c["open_sea"].astype(bool)
    c["land"] = (c["water_frac"] < 0.5) & ~far_sea
    return c


def valid_fraction(cells, product, period="Day", start="2022-01-01", end="2025-01-01"):
    """Share of city cells with valid LST, per 8-day composite."""
    geom = city_geometry(cells)

    def one(img):
        ok = prep_modis(ee.Image(img), period).select(0).mask().unmask(0).rename("ok")
        v = ok.reduceRegion(ee.Reducer.mean(), geom, 1000).get("ok")
        return ee.Feature(None, {"t": img.date().format("YYYY-MM-dd"), "valid": v})

    fc = ee.ImageCollection(product).filterDate(start, end).map(one)
    df = pd.DataFrame([f["properties"] for f in fc.getInfo()["features"]])
    df["t"] = pd.to_datetime(df["t"])
    return df


def onshore_by_hour(cells, start, end):
    """Mean onshore wind (m/s, > 0 = sea to land) by local solar hour, from ERA5-Land hourly."""
    ins = cells[cells["inside_city"]]
    nx, ny = float(ins["nx"].mean()), float(ins["ny"].mean())
    r = math.hypot(nx, ny)
    nx, ny = nx / r, ny / r
    pt = ee.Geometry.Point([float(ins["lon"].mean()), float(ins["lat"].mean())])
    bands = ["u_component_of_wind_10m", "v_component_of_wind_10m"]

    def one(img):
        v = img.select(bands).reduceRegion(ee.Reducer.mean(), pt.buffer(12000), 5000)
        return ee.Feature(None, {"t": img.date().format("YYYY-MM-dd'T'HH:mm"),
                                 "u": v.get(bands[0]), "v": v.get(bands[1])})

    fc = ee.ImageCollection("ECMWF/ERA5_LAND/HOURLY").filterDate(start, end).map(one)
    df = pd.DataFrame([f["properties"] for f in fc.getInfo()["features"]])
    df["onshore"] = -(df["u"].astype(float) * nx + df["v"].astype(float) * ny)
    solar = pd.to_datetime(df["t"]) + pd.to_timedelta(float(ins["lon"].mean()) / 15, unit="h")
    df["hour"] = solar.dt.hour
    return df.groupby("hour")["onshore"].mean()
