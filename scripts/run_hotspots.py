"""Phase 12 (N3): ensemble hotspot probabilities on the test period, scored against observed hotspots.

    python -u scripts/run_hotspots.py --config config/experiments/main3.yaml --cubes data/cubes

Members: every trained seed x --passes MC-dropout passes (3 x 10 = 30). Member LST map = normal season + forecast anomaly.
Observed: Gi* on observed LST (season + observed anomaly) at the target window, on cells seen there.
Dates with < 60% of land cells seen are skipped. Both maps use the same cells.
Scores (Brier, lower is better): ensemble probability; deterministic (Gi* of the 3-seed mean forecast);
climatology (each cell's observed hotspot frequency in the training years, same month, day/night).
Writes runs/hotspots_<name>/metrics.csv, reliability.csv, reliability.png and a map figure.
No model is changed: evaluation only.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from run_baselines import TARGETS
from run_train import load_cubes, prepare, split_times
from src.channels import DYNAMIC, T_IN
from src.hotspots import gi_star, reliability
from src.models.heatnet import VARIANTS, HeatNet

MIN_SEEN = 0.6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--cubes"); ap.add_argument("--runs", default="runs")
    ap.add_argument("--years", nargs=2, type=int, default=[2022, 2026])
    ap.add_argument("--calib-years", nargs=2, type=int, default=[2021, 2021], help="fit the calibration map here (never the test years)")
    ap.add_argument("--passes", type=int, default=10, help="MC-dropout passes per seed")
    ap.add_argument("--map-city", default="mumbai")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    if a.cubes: cfg["data"]["cubes"] = a.cubes
    name = f"{cfg['name']}_{cfg['model']['variant']}_track{cfg['track']}"
    runs = Path(a.runs); out = runs / f"hotspots_{cfg['name']}"; out.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); say = lambda m: print(f"[{time.time() - t0:5.0f}s] {m}", flush=True)
    sc = json.loads((Path(cfg["data"]["cubes"]) / "scalers.json").read_text())["scalers"]

    say("step 1/4: loading cubes and seeds")
    cubes, dates = load_cubes(cfg["data"]["cubes"], cfg["data"]["cities"])
    cubes = prepare(cubes, dates, cfg, 0)
    for c in cubes.values():
        for k in ("dyn", "future", "static", "wind", "damped", "y", "w"):
            c[k] = c[k].astype("float32")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m = cfg["model"]; nets = []
    for f in sorted((runs / name).glob("seed*/best.pt")):
        net = HeatNet(ch=m.get("channels", 48), drop=m.get("dropout", 0.15), future=cfg["track"] == "B", **VARIANTS[m["variant"]])
        net.load_state_dict(torch.load(f, map_location=device, weights_only=False)["model"]); nets.append(net.to(device).eval())
    def set_dropout(on):                              # MC dropout: only dropout layers switch, the rest stays in eval mode
        for net in nets:
            for mod in net.modules():
                if isinstance(mod, torch.nn.modules.dropout._DropoutNd):
                    mod.train(on)
    say(f"  {len(nets)} seeds x {a.passes} passes = {len(nets) * a.passes} members on {device}")

    def season(c, t):                                  # unscaled normal-season LST (deg C), day and night
        out = []
        for p in ("day", "night"):
            mu, sd = sc[f"season_{p}"]; out.append(c["dyn"][t, DYNAMIC.index(f"season_{p}")] * sd + mu)
        return out

    train = {n: split_times(dates[n], cfg["data"]["train_years"]) for n in cubes}
    periods = {"calibration": a.calib_years, "test": a.years}
    recs, maps = [], {}
    clims = {}
    for n, c in cubes.items():
        land = c["static"][-1] > 0.5
        month = dates[n].astype("datetime64[M]").astype(int) % 12
        say(f"step 2/4: {n}: observed hotspots in training years (climatology reference)")
        clim = np.zeros((12, 6, *land.shape)); cnt = np.zeros((12, 6, *land.shape))
        for t in train[n]:
            for k in range(6):
                h = k % 3 + 1; use = (c["w"][t, k] > 0) & land
                if use.sum() < MIN_SEEN * land.sum():
                    continue
                hot, _ = gi_star((season(c, t + h)[k // 3] + c["y"][t, k])[None], use[None])
                clim[month[t + h], k] += hot[0]; cnt[month[t + h], k] += use
        clims[n] = clim / np.maximum(cnt, 1)
    total = sum(len(split_times(dates[n], yrs)) for n in cubes for yrs in periods.values()); done = 0
    for period, yrs in periods.items():
        for n, c in cubes.items():
            land = c["static"][-1] > 0.5
            month = dates[n].astype("datetime64[M]").astype(int) % 12
            T = split_times(dates[n], yrs)
            say(f"step 3/4: {period} {yrs[0]}-{yrs[1]}: {n}: ensemble hotspot probability ({len(T)} dates)")
            for i, t in enumerate(T):
                args = [torch.from_numpy(np.ascontiguousarray(v))[None].to(device) for v in
                        (c["dyn"][t - T_IN + 1:t + 1], c["static"], c["future"][t], c["wind"][t], c["damped"][t])]
                city = torch.tensor([c["city"]], device=device)
                with torch.no_grad():
                    set_dropout(True)
                    mem = np.stack([net(*args[:4], city, args[4])[0][0].float().cpu().numpy()
                                    for net in nets for _ in range(a.passes)])                  # (M, 6, H, W)
                    set_dropout(False)
                    det = np.stack([net(*args[:4], city, args[4])[0][0].float().cpu().numpy() for net in nets]).mean(0)
                for k in range(6):
                    h = k % 3 + 1; use = (c["w"][t, k] > 0) & land
                    if use.sum() < MIN_SEEN * land.sum():
                        continue
                    s_ = season(c, t + h)[k // 3]
                    obs_hot, _ = gi_star((s_ + c["y"][t, k])[None], use[None])
                    mem_hot, _ = gi_star(s_ + mem[:, k], use[None])
                    det_hot, _ = gi_star((s_ + det[k])[None], use[None])
                    recs.append({"period": period, "city": n, "target": TARGETS[k], "date": str(dates[n][t]),
                                 "prob": mem_hot.mean(0)[use].astype("float32"), "obs": obs_hot[0][use].astype("float32"),
                                 "det": det_hot[0][use].astype("float32"), "clim": clims[n][month[t + h], k][use].astype("float32")})
                    if period == "test" and n == a.map_city and k == 0 and obs_hot[0][use].mean() > 0.05:
                        maps = {"date": str(dates[n][t + h]), "prob": np.where(use, mem_hot.mean(0), np.nan),
                                "obs": np.where(use, obs_hot[0], np.nan), "lst": np.where(use, s_ + c["y"][t, k], np.nan)}
                done += 1
                if (i + 1) % 20 == 0 or i + 1 == len(T):
                    el = time.time() - t0
                    say(f"  {period} {n} {i + 1}/{len(T)} | all {100 * done / total:.0f}% | about {el / done * (total - done) / 60:.0f} min left")

    # calibration: isotonic map fitted on the calibration year only, applied to the test period
    from sklearn.isotonic import IsotonicRegression
    cal = [r for r in recs if r["period"] == "calibration"]
    iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(
        np.concatenate([r["prob"] for r in cal]), np.concatenate([r["obs"] for r in cal]))
    (out / "calibration.json").write_text(json.dumps({"fitted_on": a.calib_years, "x": iso.X_thresholds_.tolist(),
                                                      "y": iso.y_thresholds_.tolist()}))     # used by run_update.py
    rows, rel_p, rel_c, rel_o = [], [], [], []
    for r in recs:
        if r["period"] != "test":
            continue
        pc = iso.predict(r["prob"]); o = r["obs"]
        rows.append({"city": r["city"], "target": r["target"], "date": r["date"],
                     "brier_prob": float(((r["prob"] - o) ** 2).mean()), "brier_cal": float(((pc - o) ** 2).mean()),
                     "brier_det": float(((r["det"] - o) ** 2).mean()), "brier_clim": float(((r["clim"] - o) ** 2).mean()),
                     "obs_hot_share": float(o.mean())})
        rel_p.append(r["prob"]); rel_c.append(pc); rel_o.append(o)
    say("step 4/4: scores and figures")
    df = pd.DataFrame(rows); df.to_csv(out / "dates.csv", index=False)
    g = df.groupby(["city", "target"])[["brier_prob", "brier_cal", "brier_det", "brier_clim", "obs_hot_share"]].mean()
    g["n_dates"] = df.groupby(["city", "target"]).size()
    g["bss_vs_clim"] = 1 - g.brier_prob / g.brier_clim; g["bss_vs_det"] = 1 - g.brier_prob / g.brier_det
    g["bss_cal_vs_clim"] = 1 - g.brier_cal / g.brier_clim
    g = g.round(4); g.to_csv(out / "metrics.csv")
    tot = df[["brier_prob", "brier_cal", "brier_det", "brier_clim"]].mean()
    O = np.concatenate(rel_o)
    rel = pd.DataFrame(reliability(np.concatenate(rel_p), O), columns=["bin", "forecast", "observed", "cells"])
    relc = pd.DataFrame(reliability(np.concatenate(rel_c), O), columns=["bin", "forecast", "observed", "cells"])
    rel.assign(kind="raw").pipe(lambda d: pd.concat([d, relc.assign(kind="calibrated")])).to_csv(out / "reliability.csv", index=False)

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], color="0.6", lw=1, ls="--", label="perfect")
    ax.plot(rel.forecast, rel.observed, marker="o", color="#c0392b", label="ensemble, raw")
    ax.plot(relc.forecast, relc.observed, marker="s", color="#2471a3", label="calibrated on 2021")
    ax.set_xlabel("forecast hotspot probability"); ax.set_ylabel("observed hotspot frequency")
    ax.set_title(f"Reliability, {a.years[0]}-{a.years[1]}, all cities and targets"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(out / "reliability.png", dpi=200); plt.close(fig)
    if maps:
        fig, axs = plt.subplots(1, 3, figsize=(12, 5))
        for axx, key, title, cmap in zip(axs, ("lst", "prob", "obs"), ("observed LST (deg C)", "forecast hotspot probability (8 days ahead)", "observed hotspots (Gi*, FDR 5%)"), ("inferno", "Reds", "Greys")):
            im = axx.imshow(maps[key], cmap=cmap, vmin=0 if key != "lst" else None, vmax=1 if key != "lst" else None)
            axx.set_title(title, fontsize=9); axx.axis("off"); fig.colorbar(im, ax=axx, shrink=0.7)
        fig.suptitle(f"{a.map_city.title()}, daytime, window starting {maps['date']}")
        fig.tight_layout(); fig.savefig(out / f"map_{a.map_city}.png", dpi=200); plt.close(fig)
    print("\nper city and target (Brier: lower is better; BSS > 0: ensemble probability beats the reference):")
    print(g.to_string())
    print(f"\noverall Brier: ensemble raw {tot.brier_prob:.4f} | calibrated {tot.brier_cal:.4f} | "
          f"single deterministic map {tot.brier_det:.4f} | climatology {tot.brier_clim:.4f}")
    print(f"raw skill vs climatology {1 - tot.brier_prob / tot.brier_clim:+.3f} | calibrated vs climatology "
          f"{1 - tot.brier_cal / tot.brier_clim:+.3f} | raw vs deterministic {1 - tot.brier_prob / tot.brier_det:+.3f}")
    print("\nreliability, raw:"); print(rel.round(3).to_string(index=False))
    print("\nreliability, calibrated on 2021:"); print(relc.round(3).to_string(index=False))
    say(f"saved {out}")


if __name__ == "__main__":
    main()
