"""Phase 15: refresh the live forecast for each city (run every 8 days, by hand or with Task Scheduler).

    python -u scripts/run_update.py --config config/experiments/main3.yaml

1. Download: fetches the current and previous year again where needed (pieces fetched before their period ended are
   refetched; finished ones are skipped).
2. Cubes: rebuilt in data/cubes_live/ with the scalers the model was trained with; data/cubes/ is never touched.
3. Forecast: the newest forecast date whose 8-day window is complete. Ensemble = every seed x 10 MC-dropout passes.
   Per target (day/night x 8/16/24 days): mean LST, standard deviation, hotspot probability (Gi* per member, calibrated on 2021),
   and heat_pct: forecast LST as a percentile of the city's own 2003-2019 LST (so hot/cold is judged per city).
4. Writes data/live/<city>/forecast.npz, wards.csv (ward ranking) and meta.json; the dashboard reads only these.
"""
import argparse
import datetime as dt
import json
import subprocess
import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from run_baselines import TARGETS
from run_train import load_cubes, prepare
from src import cube
from src.channels import DYNAMIC, T_IN
from src.hotspots import gi_star, total_sd
from src.models.heatnet import VARIANTS, HeatNet

TRAIN_CUBES, LIVE_CUBES = ROOT / "data" / "cubes", ROOT / "data" / "cubes_live"
LST_SETS = {"aqua": ["aqua", "terra", "viirs_day", "viirs_night"]}
OTHER_SETS = ["era5_land", "era5", "oisst", "gfs", "vegetation", "albedo", "aerosol", "landsat8", "landsat9"]


def sh(cmd):
    print("$ " + " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode:
        sys.exit(f"step failed: {' '.join(cmd)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--cities", nargs="+")
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--passes", type=int, default=10)
    ap.add_argument("--parallel", type=int, default=8)
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    cities = a.cities or cfg["data"]["cities"]
    t0 = time.time(); say = lambda m: print(f"[{time.time() - t0:5.0f}s] {m}", flush=True)
    py = sys.executable
    y = dt.date.today().year
    if not a.skip_download:
        say(f"step 1/4: download {y - 1}-{y} for {', '.join(cities)}")
        sh([py, "-u", "scripts/run_phase2.py", "download", "--cities", *cities, "--datasets", *LST_SETS["aqua"],
            "--years", str(y - 1), str(y), "--parallel", str(a.parallel), "--out", "data/raw/aqua"])
        sh([py, "-u", "scripts/run_phase2.py", "download", "--cities", *cities, "--datasets", *OTHER_SETS,
            "--years", str(y - 1), str(y), "--parallel", str(a.parallel), "--out", "data/raw/other"])
    scalers = TRAIN_CUBES / "scalers.json"
    if not scalers.exists():
        sys.exit(f"{scalers} is missing: the live cubes must use the scalers the model was trained with")
    say("step 2/4: rebuild live cubes")
    sh([py, "-u", "scripts/run_phase3.py", "--cities", *cities, "--years", "2003", str(y),
        "--out", str(LIVE_CUBES), "--scalers", str(scalers)])

    say("step 3/4: ensemble forecast")
    cubes, dates = load_cubes(LIVE_CUBES, cities)
    cubes = prepare(cubes, dates, cfg, 0)
    sc = json.loads(scalers.read_text())["scalers"]
    calib = ROOT / "runs" / f"hotspots_{cfg['name']}" / "calibration.json"
    cal = json.loads(calib.read_text()) if calib.exists() else None
    if cal is None:
        print("  no calibration.json yet (run run_hotspots.py first): hotspot probabilities are uncalibrated", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mc = cfg["model"]; name = f"{cfg['name']}_{mc['variant']}_track{cfg['track']}"; nets = []
    for f in sorted((ROOT / "runs" / name).glob("seed*/best.pt")):
        net = HeatNet(ch=mc.get("channels", 48), drop=mc.get("dropout", 0.15), future=cfg["track"] == "B", **VARIANTS[mc["variant"]])
        net.load_state_dict(torch.load(f, map_location=device, weights_only=False)["model"]); nets.append(net.to(device).eval())
    if not nets:
        sys.exit(f"no trained seeds in runs/{name}")
    for net in nets:
        for mod in net.modules():
            if isinstance(mod, torch.nn.modules.dropout._DropoutNd):
                mod.train()                                       # MC dropout
    for n, c in cubes.items():
        for k in ("dyn", "future", "static", "wind", "damped"):
            c[k] = c[k].astype("float32")
        mask = c["dyn"][:, DYNAMIC.index("mask_aqua_day")].reshape(len(dates[n]), -1).max(1)
        ends = cube.window_end(dates[n])
        latest_data = dates[n][np.flatnonzero(mask > 0)[-1]]       # newest window with any clear Aqua cell
        ok = np.flatnonzero((ends <= np.datetime64(dt.date.today())) & (dates[n] <= latest_data))
        t = int(ok[-1])
        land = c["static"][-1] > 0.5
        args = [torch.from_numpy(np.ascontiguousarray(v))[None].to(device) for v in
                (c["dyn"][t - T_IN + 1:t + 1], c["static"], c["future"][t], c["wind"][t], c["damped"][t])]
        city = torch.tensor([c["city"]], device=device)
        with torch.no_grad():
            runs = [net(*args[:4], city, args[4]) for net in nets for _ in range(a.passes)]
        mem, sig = (np.stack([r[i][0].float().cpu().numpy() for r in runs]) for i in (0, 1))   # mean and sigma, (M, 6, H, W)
        H, W = land.shape
        lst_mean = np.zeros((6, H, W), "float32"); lst_sd = np.zeros_like(lst_mean); prob = np.zeros_like(lst_mean)
        targets = []
        qs = {per: cube.city_lst_quantiles(c["dyn"], dates[n], land, sc, per) for per in ("day", "night")}
        pct = np.zeros_like(lst_mean)                             # forecast LST as a percentile of this city's own history
        for k in range(6):
            h = k % 3 + 1; per = "day" if k < 3 else "night"
            mu, sd = sc[f"season_{per}"]
            seas = c["dyn"][min(t + h, len(dates[n]) - 1), DYNAMIC.index(f"season_{per}")] * sd + mu
            if t + h >= len(dates[n]):                            # target window beyond the cube: season from a year earlier
                seas = c["dyn"][t + h - 46, DYNAMIC.index(f"season_{per}")] * sd + mu
            members = seas + mem[:, k]
            lst_mean[k], lst_sd[k] = members.mean(0), total_sd(members, sig[:, k])
            pct[k] = np.interp(lst_mean[k], qs[per], np.arange(101))
            hot, _ = gi_star(members, land[None])
            p = hot.mean(0)
            prob[k] = np.interp(p, cal["x"], cal["y"]) if cal else p
            start, end = cube.target_window(dates[n][t], h)
            targets.append({"target": TARGETS[k], "period": per, "window_start": str(start),
                            "window_end": str(end)})
        obs = {}
        for per in ("day", "night"):
            mu, sd = sc[f"season_{per}"]
            a_ = c["dyn"][t, DYNAMIC.index(f"anom_aqua_{per}")] * cube.ANOM_SCALE
            seen = c["dyn"][t, DYNAMIC.index(f"mask_aqua_{per}")] > 0
            obs[per] = np.where(seen, c["dyn"][t, DYNAMIC.index(f"season_{per}")] * sd + mu + a_, np.nan).astype("float32")
        out = ROOT / "data" / "live" / n; out.mkdir(parents=True, exist_ok=True)
        lm = np.where(land, 1, np.nan)
        np.savez_compressed(out / "forecast.npz", lst_mean=lst_mean * lm, lst_sd=lst_sd * lm, hot_prob=prob * lm,
                            heat_pct=pct * lm,
                            obs_day=obs["day"], obs_night=obs["night"], land=land)
        cells = gpd.read_file(ROOT / "data" / "grids" / f"{n}.gpkg")
        cells = cells[cells["inside_city"].astype(bool) & cells["land"].astype(bool) & cells["ward"].notna()]
        r, cc = cells["row"].values, cells["col"].values
        wd = pd.DataFrame({"ward": cells["ward"].values})
        for k in range(6):
            wd[f"lst_{TARGETS[k]}"] = lst_mean[k][r, cc]; wd[f"hot_{TARGETS[k]}"] = prob[k][r, cc]
            wd[f"pct_{TARGETS[k]}"] = pct[k][r, cc]
        wards = wd.groupby("ward").mean().round(3)
        wards["cells"] = wd.groupby("ward").size()
        wards = wards.sort_values("hot_day_8d", ascending=False); wards.to_csv(out / "wards.csv")
        meta = {"city": n, "made_at": dt.datetime.now().isoformat(timespec="minutes"), "forecast_date": str(ends[t] - np.timedelta64(1, "D")),
                "latest_window": str(dates[n][t]), "members": len(mem), "calibrated": cal is not None, "targets": targets,
                "uncertainty": "1 standard deviation, spread + model",
                "model": name,
                "city_lst_deg_c": {per: {"p10": round(float(q[10]), 1), "p50": round(float(q[50]), 1),
                                         "p90": round(float(q[90]), 1)} for per, q in qs.items()}}
        (out / "meta.json").write_text(json.dumps(meta, indent=1))
        top = wards.index[:3].tolist()
        say(f"  {n}: forecast from {meta['forecast_date']} | {len(mem)} members | hottest wards (day, 8 days): {top}")
    say("step 4/4: done; data/live/<city>/ updated (open the dashboard to view)")


if __name__ == "__main__":
    main()
