"""Phase 2: download everything onto each city's 1 km grid.

Master plan, Phase 2 and "Exact recipe 1". Output layout under OUT (the Kaggle dataset uhi-raw):
  lst/<dataset>/<city>/<YYYY-MM>.npz     lst, q, vt  (D, H, W) float32, NaN = missing; dates (D,)
  stack/<dataset>/<city>/<YYYY>.npz      one band per 8-day window (46, H, W); start (46,)
  static/<dataset>/<city>/<epoch>.npz    bands (H, W)
  table/<dataset>/<city>/<YYYY-MM>.csv.gz  box means: hourly (ERA5), daily (OISST) or per forecast date (GFS)
  log.csv                                one row per task: status, checksum, seconds. Re-runs skip done rows.
Nothing is filled here; Phase 3 builds composites and anomalies.
"""
import calendar
import datetime as dt
import hashlib
import io
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ..config import ROOT

try:                                   # tests run without Earth Engine
    import ee
    from . import ee_io
except ImportError:                    # pragma: no cover
    ee = ee_io = None

LST_MIN, LST_MAX = -10.0, 75.0         # recipe 1: reject as impossible


def catalogue():
    return yaml.safe_load((ROOT / "config" / "datasets.yaml").read_text())


def entries(cat=None):
    """Flat {key: entry} over all groups."""
    cat = cat or catalogue()
    return {k: v for g in ("lst", "weather", "surface", "static") for k, v in cat[g].items()}


# ---------- time windows ----------

def windows(year):
    """The official 8-day windows: start 1 Jan, 46 a year, the last one shorter."""
    start = [dt.date(year, 1, 1) + dt.timedelta(days=8 * i) for i in range(46)]
    end = start[1:] + [dt.date(year + 1, 1, 1)]
    return list(zip(start, end))


def month_range(year, month):
    return dt.date(year, month, 1), dt.date(year, month, calendar.monthrange(year, month)[1]) + dt.timedelta(days=1)


def halves(start, end):
    mid = start + (end - start) // 2
    return [(start, mid), (mid, end)]


# ---------- Earth Engine images (recipe 1) ----------

def clean_lst(img, sensor, period):
    """One daily image -> bands lst (deg C), q (1.0 / 0.6), vt (hours). Masked where rejected."""
    if sensor == "modis":
        qc = img.select(f"QC_{period}")
        raw, vt = img.select(f"LST_{period}_1km"), img.select(f"{period}_view_time").multiply(0.1)
        lst = raw.multiply(0.02).subtract(273.15)
        acc = qc.rightShift(6).bitwiseAnd(3)                       # bits 6-7: error <= 1 K (0), <= 2 K (1)
        keep = qc.bitwiseAnd(3).lte(1).And(acc.lte(1))
    else:                                                          # VNP21 / MYD21: LST_1KM, QC, View_Time
        qc, raw, vt = img.select("QC"), img.select("LST_1KM"), img.select("View_Time")
        # LST_1KM is Kelvin in EE's VNP21; if a version stores scaled integers (> 1000) apply 0.02.
        # Notebook 01 prints raw values so this is confirmed, as the plan asks.
        lst = raw.multiply(raw.gt(1000).multiply(0.02 - 1).add(1)).subtract(273.15)
        acc = qc.bitwiseAnd(3)                                     # provisional: mandatory QA as the 2 levels
        keep = qc.bitwiseAnd(3).lte(1)
    keep = keep.And(lst.gte(LST_MIN)).And(lst.lte(LST_MAX))
    q = acc.eq(0).multiply(1.0).add(acc.eq(1).multiply(0.6))
    ymd = img.date().format("YYYYMMdd")
    out = lst.addBands(q).addBands(vt).toFloat().updateMask(keep)
    return out.rename([ymd.cat("_lst"), ymd.cat("_q"), ymd.cat("_vt")])


def lst_image(entry, period, start, end):
    col = ee.ImageCollection(entry["id"]).filterDate(str(start), str(end))
    sensor = entry["sensor"]
    return col, col.map(lambda i: clean_lst(ee.Image(i), sensor, period)).toBands()


_BAND = re.compile(r"(\d{8})_(lst|q|vt)$")


def stack_bands(arrays):
    """{'<idx>_20190101_lst': a, ...} -> dates (D,), {'lst','q','vt': (D, H, W)} sorted by date."""
    by = {}
    for name, a in arrays.items():
        m = _BAND.search(name)
        if m:
            by.setdefault(m.group(1), {})[m.group(2)] = a
    dates = sorted(by)
    out = {k: np.stack([by[d][k] for d in dates]) for k in ("lst", "q", "vt")} if dates else {}
    return np.array([np.datetime64(f"{d[:4]}-{d[4:6]}-{d[6:]}") for d in dates], "datetime64[D]"), out


def landsat_indices(img):
    qa = img.select("QA_PIXEL")
    clear = qa.bitwiseAnd(0b11111).eq(0)                           # fill, dilated, cirrus, cloud, shadow
    sr = img.select(["SR_B3", "SR_B4", "SR_B5", "SR_B6"]).multiply(0.0000275).add(-0.2)
    g, r, n, s = (sr.select(b) for b in ("SR_B3", "SR_B4", "SR_B5", "SR_B6"))
    idx = ee.Image.cat([n.subtract(r).divide(n.add(r)), s.subtract(n).divide(s.add(n)),
                        g.subtract(n).divide(g.add(n))]).rename(["ndvi", "ndbi", "ndwi"])
    return idx.updateMask(clear).addBands(clear.rename("clear")).copyProperties(img, ["system:time_start"])


def _to_km(img, native, spec, reducer=None, fine=False):
    """Bring native pixels to the 1 km cells by aggregation, not by sampling one pixel.

    fine (10-30 m): sampled on a 100 m grid in the city's UTM zone first, so each 1 km cell averages
    100 samples. Aggregating 1,000-10,000 native pixels per cell directly is refused by Earth Engine
    ("object too large"). Coarser layers aggregate in one step."""
    img = img.reproject(crs=f"EPSG:{spec.epsg}", scale=100) if fine else img.setDefaultProjection(native)
    return img.reduceResolution(reducer or ee.Reducer.mean(), maxPixels=4096)


def stack_image(entry, year, spec):
    """46 window means as one multi-band image, bands '<w>_<band>'. Empty windows stay masked."""
    col = ee.ImageCollection(entry["id"]).filterBounds(ee_io.region(spec))
    if entry.get("landsat"):
        native = col.first().select("SR_B4").projection()
        col, bands = col.map(landsat_indices), ["ndvi", "ndbi", "ndwi", "clear"]
    else:
        bands = entry["bands"]
        native = col.first().select(bands[0]).projection()
        col = col.select(bands).map(lambda i: i.multiply(entry.get("scale", 1)).copyProperties(i, ["system:time_start"]))
    empty = ee.Image.constant([0] * len(bands)).rename(bands).toFloat().updateMask(0)
    imgs = []
    for w, (a, b) in enumerate(windows(year)):
        sub = col.filterDate(str(a), str(b))
        m = ee.Image(ee.Algorithms.If(sub.size().gt(0), sub.mean().toFloat(), empty))
        m = _to_km(m, native, spec, fine=bool(entry.get("fine"))) if entry.get("fine") or entry.get("reduce") else m
        imgs.append(m.rename([f"{w:02d}_{x}" for x in bands]))
    return ee.Image.cat(imgs), bands


def static_image(entry, spec, when=None):
    """One grid layer averaged (or summed, or modal) from its native pixels into 1 km cells."""
    eid, bands = entry["id"], entry.get("bands")
    if entry.get("epochs"):
        img = ee.Image(f"{eid}/{when}")
        native = img.select(0).projection()
    elif ee.data.getAsset(eid)["type"] == "IMAGE":
        img = ee.Image(eid); native = img.select(0).projection()
    else:
        col = ee.ImageCollection(eid).filterBounds(ee_io.region(spec))
        if entry.get("yearly"):
            col = col.filterDate(f"{when}-01-01", f"{when + 1}-01-01")
        native = col.first().select(bands[0] if bands else 0).projection()
        col = col.select(bands) if bands else col
        img = col.mean() if entry.get("yearly") else col.mosaic()
    img = img.select(bands) if bands else img
    if entry.get("reducer") == "sum":
        # Earth Engine serves stored images at 1 km from their mean pyramid, so a sum request returns the
        # mean (checked: Mumbai GHS_POP gave 1/100 of the 6.34 M true total). Sum = mean x pixels per cell.
        per_cell = (spec.cell / entry["native_m"]) ** 2
        return _to_km(img.toFloat(), native, spec, fine=bool(entry.get("fine"))).multiply(per_cell)
    red = ee.Reducer.mode() if entry.get("reducer") == "mode" else ee.Reducer.mean()
    return _to_km(img.toFloat(), native, spec, red, fine=bool(entry.get("fine")))


# ---------- box means (tables) ----------

def box(spec, km=None):
    g = ee_io.region(spec)
    return g.buffer(km * 1000).bounds() if km else g


def box_table(spec, entry, start, end):
    geom, bands = box(spec, entry.get("box_km")), entry["bands"]

    def one(img):
        v = img.select(bands).reduceRegion(ee.Reducer.mean(), geom, 5000, bestEffort=True)
        return ee.Feature(None, v).set("t", img.date().format("YYYY-MM-dd'T'HH:mm"))

    fc = ee.ImageCollection(entry["id"]).filterDate(str(start), str(end)).map(one)
    df = pd.DataFrame([f["properties"] for f in fc.getInfo()["features"]])
    return df.reindex(columns=["t"] + bands)


def gfs_table(spec, entry, start, end):
    """Per forecast date: the 00 UTC run, mean over lead days 1-8 and 9-16, box mean. Run time kept."""
    geom, bands = box(spec, 50), entry["bands"]
    col = ee.ImageCollection(entry["id"]).select(bands)
    n = (end - start).days

    def one(d):
        run = ee.Date(str(start)).advance(d, "day")
        r = col.filter(ee.Filter.eq("creation_time", run.millis()))
        props = {"run": run.format("YYYY-MM-dd'T'HH:mm")}
        f = ee.Feature(None, props)
        for tag, lo, hi in (("d1_8", 1, 192), ("d9_16", 193, 384)):
            sub = r.filter(ee.Filter.rangeContains("forecast_hours", lo, hi))
            v = ee.Dictionary(ee.Algorithms.If(
                sub.size().gt(0),
                ee.Dictionary(sub.mean().reduceRegion(ee.Reducer.mean(), geom, 25000, bestEffort=True))
                .rename(bands, [f"{b}_{tag}" for b in bands], True),
                ee.Dictionary({})))
            f = f.set(v).set(f"n_{tag}", sub.size())
        return f

    fc = ee.FeatureCollection(ee.List.sequence(0, n - 1).map(one))
    return pd.DataFrame([f["properties"] for f in fc.getInfo()["features"]])


# ---------- tasks, restart log, retries ----------

@dataclass(frozen=True)
class Task:
    city: str
    dataset: str
    kind: str
    period: str        # 'Day' / 'Night' for LST, '' otherwise
    start: dt.date
    end: dt.date
    label: str         # YYYY-MM, YYYY or epoch

    @property
    def key(self):
        return f"{self.city}|{self.dataset}|{self.period}|{self.label}"

    def path(self, out):
        sub = {"lst_daily": "lst", "stack": "stack", "static": "static"}.get(self.kind, "table")
        name = self.dataset + (f"_{self.period.lower()}" if self.period else "")
        ext = "csv.gz" if sub == "table" else "npz"
        return Path(out) / sub / name / self.city / f"{self.label}.{ext}"


def make_tasks(cities, datasets, years, cat=None):
    e, out = entries(cat), []
    for key in datasets:
        d = e[key]
        first = dt.date.fromisoformat(d.get("first", "1900-01-01"))
        last = dt.date.fromisoformat(d["last"]) if d.get("last") else dt.date.today()
        for c in cities:
            if d["kind"] == "static":
                whens = d.get("epochs") or ([y - 1 for y in years if y - 1 >= first.year] if d.get("yearly") else [0])
                out += [Task(c, key, "static", "", first, first, str(w)) for w in sorted(set(whens))]
                continue
            for y in years:
                if d["kind"] == "stack":
                    if dt.date(y, 12, 31) >= first and dt.date(y, 1, 1) <= last:
                        out.append(Task(c, key, "stack", "", dt.date(y, 1, 1), dt.date(y + 1, 1, 1), str(y)))
                    continue
                for m in range(1, 13):
                    a, b = month_range(y, m)
                    if b <= first or a > last:
                        continue
                    periods = [d["period"]] if d.get("period") else (["Day", "Night"] if d["kind"] == "lst_daily" else [""])
                    out += [Task(c, key, d["kind"], p, a, b, f"{y}-{m:02d}") for p in periods]
    return out


class RunLog:
    COLS = ["key", "status", "checksum", "seconds", "n", "error", "time"]

    def __init__(self, out):
        self.path = Path(out) / "log.csv"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.rows = pd.read_csv(self.path).set_index("key").to_dict("index") if self.path.exists() else {}

    def done(self, task, out):
        r = self.rows.get(task.key)
        if not r:
            return False
        fetched = str(r.get("time") or "")[:10]
        if fetched and task.kind != "static" and fetched < task.end.isoformat():
            return False                     # fetched before its period ended: refetch to pick up the newer days
        return r["status"] == "empty" or r["status"] == "done" and task.path(out).exists()

    def write(self, task, **kw):
        with self.lock:
            self.rows[task.key] = {"time": dt.datetime.now().isoformat(timespec="seconds"), **kw}
            pd.DataFrame([{"key": k, **v} for k, v in self.rows.items()]).reindex(columns=self.COLS).to_csv(self.path, index=False)


class SplitRequest(Exception):
    """Earth Engine timed out or the request was too big: retry in two halves."""


def retry(fn, tries=6, wait=2.0, sleep=time.sleep):
    """Doubling delays for 'too many requests'; SplitRequest for timeouts or size limits."""
    for k in range(tries):
        try:
            return fn()
        except Exception as e:
            msg = str(e).lower()
            if "timed out" in msg or "too large" in msg or "limit" in msg and "user memory" in msg:
                raise SplitRequest(msg) from e
            if k == tries - 1 or not ("too many" in msg or "429" in msg or "quota" in msg or "503" in msg):
                raise
            sleep(wait * 2 ** k)


def _save_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO(); np.savez_compressed(buf, **arrays)
    data = buf.getvalue(); tmp = path.with_suffix(".tmp"); tmp.write_bytes(data); tmp.replace(path)
    return hashlib.sha1(data).hexdigest()[:12]


def _save_csv(path, df):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / (path.name + ".tmp"); df.to_csv(tmp, index=False, compression="gzip"); tmp.replace(path)
    return hashlib.sha1(path.read_bytes()).hexdigest()[:12]


def fetch(task, spec, entry, start=None, end=None):
    """Run one task (or a half of it after a timeout). Returns arrays or a DataFrame."""
    start, end = start or task.start, end or task.end
    try:
        if task.kind == "lst_daily":
            col, img = lst_image(entry, task.period, start, end)
            if col.size().getInfo() == 0:
                return np.array([], "datetime64[D]"), {}
            return stack_bands(retry(lambda: ee_io.read_image(img, spec)))
        if task.kind == "stack":
            img, bands = stack_image(entry, int(task.label), spec)
            arr = retry(lambda: ee_io.read_image(img, spec))
            return {b: np.stack([arr[f"{w:02d}_{b}"] for w in range(46)]) for b in bands}
        if task.kind == "static":
            when = int(task.label) if task.label != "0" else None
            return retry(lambda: ee_io.read_image(static_image(entry, spec, when), spec))
        f = gfs_table if task.kind == "gfs" else box_table
        return retry(lambda: f(spec, entry, start, end))
    except SplitRequest:
        if task.kind in ("stack", "static") or (end - start).days <= 1:
            raise
        parts = [fetch(task, spec, entry, a, b) for a, b in halves(start, end)]
        if isinstance(parts[0], pd.DataFrame):
            return pd.concat(parts, ignore_index=True)
        dates = np.concatenate([p[0] for p in parts])
        keys = next((p[1].keys() for p in parts if p[1]), [])
        return dates, {k: np.concatenate([p[1][k] for p in parts if p[1]]) for k in keys}


def run_task(task, spec, entry, out):
    t0 = time.time()
    res = fetch(task, spec, entry)
    p = task.path(out)
    if isinstance(res, pd.DataFrame):
        return _save_csv(p, res), len(res), time.time() - t0
    if task.kind == "lst_daily":
        dates, arrs = res                       # q (1.0 / 0.6) and vt (hours) lose nothing in float16
        arrs = {k: v.astype("float16" if k in ("q", "vt") else "float32") for k, v in arrs.items()}
        return _save_npz(p, dates=dates.astype("datetime64[D]"), **arrs), len(dates), time.time() - t0
    if task.kind == "stack":
        return _save_npz(p, start=np.array([a for a, _ in windows(int(task.label))], "datetime64[D]"), **res), 46, time.time() - t0
    return _save_npz(p, **res), 1, time.time() - t0


def _hm(minutes):
    return f"{int(minutes // 60)}h{int(minutes % 60):02d}m" if minutes == minutes and minutes < 1e6 else "?"


def run(tasks, specs, out, max_parallel=4, log=print):
    """Run tasks with at most max_parallel reads; finished rows are skipped. Returns the log table.

    Prints one progress line every 25 tasks (and on every failure): percent of the whole plan done,
    ok/failed counts, speed and time left. plan.csv records every task, so `status` knows the totals."""
    rl, e = RunLog(out), entries()
    plan = Path(out) / "plan.csv"
    old = set(pd.read_csv(plan).key) if plan.exists() else set()
    pd.DataFrame({"key": sorted(old | {t.key for t in tasks})}).to_csv(plan, index=False)
    todo = [t for t in tasks if not rl.done(t, out)]
    total, before = len(tasks), len(tasks) - len(todo)
    log(f"{before} of {total} tasks already done; {len(todo)} to run with {max_parallel} parallel reads")

    def go(t):
        try:
            ck, n, s = run_task(t, specs[t.city], e[t.dataset], out)
            rl.write(t, status="done", checksum=ck, seconds=round(s, 1), n=n, error="")
            return t, None
        except Exception as ex:      # keep going; the row stays 'failed' and is retried next run
            if "applied to an Image with no bands" in str(ex):     # no images exist (e.g. Dynamic World 2015)
                rl.write(t, status="empty", checksum="", seconds=0, n=0, error="no images in this period")
                return t, None
            rl.write(t, status="failed", checksum="", seconds=0, n=0, error=str(ex)[:300])
            return t, ex

    t0, ok, bad = time.time(), 0, 0
    with ThreadPoolExecutor(max_parallel) as pool:
        for i, f in enumerate(as_completed([pool.submit(go, t) for t in todo]), 1):
            t, ex = f.result()
            ok, bad = ok + (ex is None), bad + (ex is not None)
            if ex or i % 25 == 0 or i == len(todo):
                rate = i / max((time.time() - t0) / 60, 1e-9)
                left = (len(todo) - i) / rate if rate else float("nan")
                msg = f"FAILED {str(ex)[:120]}" if ex else "ok"
                log(f"[{100 * (before + i) / total:5.1f}%] {before + i}/{total} | ok {ok} failed {bad} | "
                    f"{rate:.0f}/min | left {_hm(left)} | {t.key}: {msg}")
    return pd.read_csv(rl.path) if rl.path.exists() else pd.DataFrame(columns=RunLog.COLS)


def status(root):
    """Progress of every download under root (each folder with a plan.csv): per dataset and overall."""
    rows = []
    for plan in sorted(Path(root).rglob("plan.csv")):
        keys = pd.read_csv(plan).key
        lg = plan.parent / "log.csv"
        l = pd.read_csv(lg) if lg.exists() else pd.DataFrame(columns=RunLog.COLS)
        st = dict(zip(l.key, l.status))
        for ds, g in pd.DataFrame({"key": keys, "ds": keys.str.split("|").str[1]}).groupby("ds"):
            s = g.key.map(st)
            rows.append({"folder": plan.parent.name, "dataset": ds, "total": len(g),
                         "done": int(s.isin(["done", "empty"]).sum()), "failed": int((s == "failed").sum())})
        if len(l):
            tt = pd.to_datetime(l.time); recent = tt[tt > tt.max() - pd.Timedelta(minutes=10)]
            mins = max((recent.max() - recent.min()).total_seconds() / 60, 1e-9)
            rate = len(recent) / mins if len(recent) > 1 else float("nan")
            left = int((~keys.map(st).isin(["done", "empty"])).sum())
            rows.append({"folder": plan.parent.name, "dataset": f"(last write {tt.max():%H:%M}, {rate:.0f}/min, left {_hm(left / rate if rate == rate and rate else float('nan'))})",
                         "total": None, "done": None, "failed": None})
    t = pd.DataFrame(rows, columns=["folder", "dataset", "total", "done", "failed"])
    m = t.total.notna()
    t.loc[m, "pct"] = (100 * t.loc[m, "done"] / t.loc[m, "total"]).round(1)
    return t.astype({"total": "Int64", "done": "Int64", "failed": "Int64"})


# ---------- checks ----------

def _date_span(col, d, pad=120):
    """First and last image date, searched in windows of +-pad days: around the expected first date,
    around the expected last date (or the last pad days if the dataset is still running)."""
    today = dt.date.today()
    f0 = dt.date.fromisoformat(d.get("first", "2000-01-01"))
    l0 = dt.date.fromisoformat(d["last"]) if d.get("last") else today

    def span(a, b):
        return col.filterDate(str(a), str(b)).reduceColumns(ee.Reducer.minMax(), ["system:time_start"])

    lo, hi = span(f0 - dt.timedelta(pad), f0 + dt.timedelta(pad)), span(l0 - dt.timedelta(pad), min(l0 + dt.timedelta(pad), today + dt.timedelta(1)))
    fmt = lambda v: ee.Algorithms.If(v, ee.Date(v).format("YYYY-MM-dd"), None)
    out = ee.Dictionary({"first": fmt(lo.get("min")), "last": fmt(hi.get("max")),
                         "before_first": col.filterDate("1900-01-01", str(f0 - dt.timedelta(pad))).limit(1).size()}).getInfo()
    if out.pop("before_first"):
        out["first"] = f"before {f0 - dt.timedelta(pad)}"
    return out


def check_catalogue(cat=None):
    """First/last date, bands and nominal scale of every ID, compared with what the plan expects."""
    rows = []
    for key, d in entries(cat).items():
        r = {"key": key, "id": d["id"], "tier": d["tier"]}
        try:
            info = ee.data.getAsset(d["id"])
            r["type"] = info["type"]
            if info["type"] == "IMAGE_COLLECTION":
                col = ee.ImageCollection(d["id"])
                one = ee.Image(col.first())
                got = ee.Dictionary({"bands": one.bandNames(), "scale": one.select(0).projection().nominalScale()}).getInfo()
                if info.get("startTime") and info.get("endTime"):          # catalogue metadata: fast
                    got["first"], got["last"] = info["startTime"][:10], info["endTime"][:10]
                else:   # no metadata: look only near the expected start and in the last months (a full scan takes hours)
                    got.update(_date_span(col, d))
            else:
                img = ee.Image(d["id"])
                got = ee.Dictionary({"bands": img.bandNames(), "scale": img.select(0).projection().nominalScale()}).getInfo()
            r.update(first=got.get("first"), last=got.get("last"), scale_m=round(got["scale"]), n_bands=len(got["bands"]))
            need = set(d.get("bands") or []) | ({"QC", "LST_1KM", "View_Time"} if d.get("sensor") == "viirs" else set())
            if d.get("sensor") == "modis":
                need |= {"LST_Day_1km", "QC_Day", "Day_view_time", "LST_Night_1km", "QC_Night", "Night_view_time"}
            if d.get("landsat"):
                need |= {"SR_B3", "SR_B4", "SR_B5", "SR_B6", "QA_PIXEL"}
            missing = sorted(need - set(got["bands"]))
            problems = [f"missing bands {missing}"] if missing else []
            if got.get("first") and got["first"][0].isdigit() and d.get("first") and got["first"] > d["first"]:
                problems.append(f"starts {got['first']}, plan expects {d['first']}")
            if got.get("last") and d.get("last") and got["last"] < d["last"]:
                problems.append(f"ends {got['last']}, plan expects {d['last']}")
            r["problems"] = "; ".join(problems)
            r["ok"] = not problems
        except Exception as e:
            r.update(ok=False, problems=f"not readable: {str(e)[:200]}")
        print(f"checked {key:14s} {'ok' if r.get('ok') else 'PROBLEM: ' + r.get('problems', '')}", flush=True)
        rows.append(r)
    return pd.DataFrame(rows)


def check_alignment(out, specs):
    """Every saved grid array must have its city's (H, W). Returns a table of failures (empty = pass)."""
    bad = []
    for p in Path(out).glob("*/*/*/*.npz"):
        city = p.parent.name
        H, W = specs[city].height, specs[city].width
        with np.load(p) as z:
            for k in z.files:
                a = z[k]
                if a.ndim >= 2 and a.shape[-2:] != (H, W):
                    bad.append({"file": str(p), "array": k, "shape": a.shape, "expected": (H, W)})
    return pd.DataFrame(bad, columns=["file", "array", "shape", "expected"])
