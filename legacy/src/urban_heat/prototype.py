"""Smallest end-to-end prototype of the New SRS on the data already on disk (no downloads).

Cities: Greater Mumbai and Navi Mumbai (the shared 1 km grid from Phases 1-4).
Covers: N1 gap-aware (variants A vs C), N2 sea-breeze attention (M0 vs M3), N3 hotspot
probability from an MC-dropout ensemble, anomaly targets and skill vs climatology, plus
dashboard files in data/live/. Not covered (needs downloads): night LST / Aqua (N5), the
other 6 cities (full N4), Landsat fusion. One seed by default.

    uv run python scripts/prototype.py            # ~10-20 min on an RTX 4060
"""

from __future__ import annotations

import csv
import json
import logging
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from urban_heat import (atlas, cities, climatology as clim, coastal, config, datasets as ds,
                        forecast_baselines as fb, gapaware as ga, heatnet as hn, live, modis_qc,
                        preprocessing as pp, research, sequences as sq)

log = logging.getLogger("prototype")
OUT = config.OUTPUTS / "prototype"
MODEL_DIR = config.MODELS / "prototype"
CITY_IDS = {1: "mumbai", 2: "navi_mumbai"}
SEQ, H = 8, 3
SPLITS = {"train": (2003, 2018), "validation": (2019, 2021), "test": (2022, 2025)}
DECAY_KM = 20.0


# --- data ---------------------------------------------------------------------------------
def _modis(dates):
    """Terra day LST (C, QC rule of Phase 3) and LST error class for each date; NaN when missing."""
    shape = None
    lst, err = [], []
    for d in dates:
        p = config.RAW_MODIS / f"MOD11A2_{d:%Y%m%d}.tif"
        if not p.exists():
            lst.append(None); err.append(None); continue
        b = pp.read(p)
        dn, qc = b["LST_Day_1km"], b["QC_Day"]
        shape = dn.shape
        lst.append(modis_qc.lst_celsius(dn, qc))
        err.append(modis_qc.lst_error_class(qc))
    fill = lambda a, v: a if a is not None else np.full(shape, v, np.float32)
    return (np.stack([fill(a, np.nan) for a in lst]).astype(np.float32),
            np.stack([fill(a, 3) for a in err]))


def _wind(dates):
    """City-mean ERA5-Land 10 m u, v averaged over each 8-day composite."""
    frames = [pd.read_csv(p, parse_dates=["date"]) for p in sorted(config.RAW_ERA5.glob("era5_land_daily_*.csv"))]
    df = pd.concat(frames).groupby("date")[["u_component_of_wind_10m", "v_component_of_wind_10m"]].mean()
    u, v = np.full(len(dates), np.nan), np.full(len(dates), np.nan)
    for i, d in enumerate(dates):
        w = df.loc[pd.Timestamp(d): pd.Timestamp(d + timedelta(days=7))]
        if len(w):
            u[i], v[i] = w.iloc[:, 0].mean(), w.iloc[:, 1].mean()
    return np.nan_to_num(u), np.nan_to_num(v)


def water_share_1km(shape) -> np.ndarray:
    """Share of WorldCover 'permanent water' (80) per 1 km cell from the raw 10 m map, which, unlike
    the Phase 4 static layer, also covers the sea and the buffer outside the city boundaries."""
    import rasterio
    from urban_heat.grid import load_grids
    g = load_grids(config.DATA / "grids.json")["modis_1km"]
    with rasterio.open(config.RAW_WORLDCOVER / "worldcover_2021_10m.tif") as r:
        a, b = r.read(1), r.bounds
    f = int(g.res // 10)
    pad = np.zeros((shape[0] * f, shape[1] * f), a.dtype)
    r0, c0 = int(round((g.ymax - b.top) / 10)), int(round((b.left - g.xmin) / 10))
    pad[r0:r0 + a.shape[0], c0:c0 + a.shape[1]] = a
    blocks = pad.reshape(shape[0], f, shape[1], f)
    covered = (blocks > 0).sum((1, 3))
    return np.where(covered > 0, (blocks == 80).sum((1, 3)) / np.maximum(covered, 1), 0.0)


def load() -> dict:
    s = sq.load()
    dates = list(s["dates"])
    ids = s["ids"]
    water = water_share_1km(ids.shape) > 0.5
    land = ~water
    lst, err = _modis(dates)
    years = np.array([d.year for d in dates])
    doy = np.array([d.timetuple().tm_yday for d in dates])
    train = (years >= SPLITS["train"][0]) & (years <= SPLITS["train"][1])
    lst = np.where(land[None], lst, np.nan)
    coef = clim.fit(lst, doy, train)
    anom = clim.anomaly(lst, coef, doy)
    sd = float(np.nanstd(anom[train]))
    q = ga.quality_channels(anom, err)
    interp = ga.interpolate_time(np.where(land[None], anom, np.nan))   # variant A training targets only
    ffill = ga.forward_fill(np.where(land[None], anom, np.nan))         # causal: safe as an input
    sea = coastal.open_sea(water, "WS")
    d_km, nx, ny = coastal.coast_geometry(sea)
    u, v = _wind(dates)
    onshore = np.stack([coastal.onshore(u[t], v[t], nx, ny) for t in range(len(dates))]).astype(np.float32)
    ch = sq.CHANNELS
    other = s["x"][:, [ch.index(k) for k in (*sq.STATIC, *sq.WEATHER, "season_sin", "season_cos")]]
    return dict(dates=dates, years=years, doy=doy, ids=ids, land=land, water=water, lst=lst, err=err,
                anom=anom, sd=sd, coef=coef, q=q, interp=interp, ffill=ffill, d_km=d_km, nx=nx, ny=ny, u=u, v=v,
                onshore=onshore, other=np.nan_to_num(other).astype(np.float32))


def channels(D: dict, variant: str, coastal_inputs: bool) -> tuple[np.ndarray, list[str]]:
    """(time, C, H, W) inputs for a gap-handling variant.

    A: gaps filled causally (last valid value), no quality information; trained on interpolated targets.
    C: raw anomaly (0 where missing) + last valid value + obs_mask + days_since_valid; QC-weighted
       masked loss on real observations only. Inputs never use values after the forecast time."""
    sd = D["sd"]
    names, parts = [], []
    if variant == "A":
        parts.append(np.nan_to_num(D["ffill"] / sd)[:, None]); names.append("anom_filled")
    else:
        parts += [np.nan_to_num(D["anom"] / sd)[:, None], np.nan_to_num(D["ffill"] / sd)[:, None],
                  D["q"]["obs_mask"][:, None],
                  (D["q"]["days_since_valid"] / ga.DAYS_CAP)[:, None]]
        names += ["anom", "anom_last_valid", "obs_mask", "days_since_valid"]
    parts.append(D["other"]); names += [*sq.STATIC, *sq.WEATHER, "season_sin", "season_cos"]
    if coastal_inputs:
        T = len(D["dates"])
        w = np.exp(-D["d_km"] / DECAY_KM).astype(np.float32)
        on = D["onshore"] / max(np.abs(D["onshore"]).max(), 1e-6)
        parts += [np.broadcast_to(w, (T, *w.shape))[:, None], on[:, None], (on * w)[:, None]]
        names += ["coastal_weight", "onshore", "sea_breeze"]
    return np.concatenate(parts, 1).astype(np.float32), names


def targets(D: dict, variant: str):
    """Standardised anomaly targets, validity and QC weight per time step."""
    sd = D["sd"]
    if variant == "A":
        y = D["interp"] / sd
        valid = np.isfinite(y) & D["land"][None]
        w = valid.astype(np.float32)
    else:
        y = D["anom"] / sd
        valid = np.isfinite(y) & D["land"][None]
        w = D["q"]["qc_weight"]
    return np.nan_to_num(y).astype(np.float32), valid.astype(np.float32), w.astype(np.float32)


def make_windows(D: dict) -> dict[str, list[int]]:
    city = D["ids"] > 0
    frac = np.array([np.isfinite(a[city]).mean() for a in D["anom"]])
    ws = ds.windows("proto", D["years"], frac, splits=SPLITS, seq_len=SEQ, horizons=H, min_valid=0.3)
    out = {"train": [], "validation": [], "test": []}
    for w in ws:
        out[w.split].append(w.t)
    return out


# --- training ---------------------------------------------------------------------------
def _batch(X, Y, V, W, ts, device):
    idx = torch.as_tensor(ts, device=device)
    x = torch.stack([X[t - SEQ + 1: t + 1] for t in ts])
    y = torch.stack([Y[t + 1: t + 1 + H] for t in ts])
    v = torch.stack([V[t + 1: t + 1 + H] for t in ts])
    w = torch.stack([W[t + 1: t + 1 + H] for t in ts])
    return x, y, v, w


def predict(model, X, ts, device, batch=16):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(ts), batch):
            x = torch.stack([X[t - SEQ + 1: t + 1] for t in ts[i:i + batch]])
            out.append(model(x).cpu().numpy())
    return np.concatenate(out)


def fit(D, wins, variant, coastal_inputs, use_att, *, seed=0, epochs=40, batch=8, device=None, log_fn=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    hn.set_seed(seed)
    Xn, names = channels(D, variant, coastal_inputs)
    Yn, Vn, Wn = targets(D, variant)
    X, Y, V, W = (torch.as_tensor(a, device=device) for a in (Xn, Yn, Vn, Wn))
    # validation always scored on REAL observed anomalies, whatever the variant
    Yo, Vo, _ = targets(D, "C")
    city = torch.as_tensor(D["ids"] > 0, device=device)
    Yo, Vo = torch.as_tensor(Yo, device=device), torch.as_tensor(Vo, device=device) * city
    model = hn.HeatNet(len(names), ch=32, n_out=H, use_att=use_att)
    loss = hn.loss_for(variant)
    rng = np.random.default_rng(seed)
    tr, va = np.array(wins["train"]), wins["validation"]

    def batches():
        order = rng.permutation(tr)
        for i in range(0, len(order), batch):
            yield _batch(X, Y, V, W, order[i:i + batch], device)

    def val_skill(m):
        p = torch.as_tensor(predict(m, X, va, device), device=device)
        y = torch.stack([Yo[t + 1: t + 1 + H] for t in va]); v = torch.stack([Vo[t + 1: t + 1 + H] for t in va])
        mse = ((p - y) ** 2 * v).sum() / v.sum(); mse_c = (y ** 2 * v).sum() / v.sum()
        return 1 - torch.sqrt(mse / mse_c).item()

    model, hist = hn.train(model, batches, val_skill, loss, epochs=epochs, patience=8, device=device, log=log_fn)
    return model, names, hist, X


# --- evaluation ---------------------------------------------------------------------------
def evaluate(D, model_preds: dict[str, np.ndarray], test_ts) -> pd.DataFrame:
    """Per city x horizon x season: RMSE (C) and skill vs climatology for models and baselines."""
    sd, anom, ids = D["sd"], D["anom"], D["ids"]
    train_ts = [t for t in range(SEQ, len(D["dates"]) - H) if SPLITS["train"][0] <= D["years"][t + 1] <= SPLITS["train"][1]]
    alphas = {h: fb.fit_damping(anom, train_ts, h) for h in range(1, H + 1)}
    rows = []
    for cid, ckey in CITY_IDS.items():
        cty = cities.get(ckey)
        mask = ids == cid
        for h in range(1, H + 1):
            preds = {k: np.stack([p[i, h - 1] * sd for i in range(len(test_ts))]) for k, p in model_preds.items()}
            preds["persistence"] = np.stack([fb.persistence(anom, t, h) for t in test_ts])
            preds["damped_persistence"] = np.stack([fb.damped_persistence(anom, t, h, alphas[h]) for t in test_ts])
            obs = np.stack([anom[t + h] for t in test_ts])
            seasons = np.array([cty.season(D["dates"][t + h].month) for t in test_ts])
            post = set(research.post_monsoon_steps(D["dates"], cty, n=3))
            groups = {"all": np.ones(len(test_ts), bool),
                      "post_monsoon_first3": np.array([(t + h) in post for t in test_ts])}
            groups.update({s: seasons == s for s in np.unique(seasons)})
            for g, sel in groups.items():
                if not sel.any():
                    continue
                o = obs[sel][:, mask]
                rc = fb.metrics(o, np.zeros_like(o))["rmse"]
                for k, p in preds.items():
                    m = fb.metrics(o, p[sel][:, mask])
                    rows.append({"city": ckey, "horizon_days": 8 * h, "group": g, "model": k, "n": m["n"],
                                 "rmse_c": m["rmse"], "mae_c": m["mae"], "skill": fb.skill(m["rmse"], rc)})
    return pd.DataFrame(rows)


def attention_vs_wind(model, X, D, ts, device):
    maps, on = [], []
    city_land = D["land"]
    for t in ts:
        with torch.no_grad():
            model.eval(); model(X[t - SEQ + 1: t + 1][None])
        maps.append(model.att.last_map[0, 0].cpu().numpy())
        on.append(float(D["onshore"][t][city_land].mean()))
    maps = np.array(maps)
    res = research.attention_wind_correlation(maps, np.array(on), coastal.coastal_weight(D["d_km"], DECAY_KM), city_land)
    on_b = np.array(on) > 0
    return res, (maps[on_b].mean(0) if on_b.any() else None), (maps[~on_b].mean(0) if (~on_b).any() else None)


# --- run --------------------------------------------------------------------------------
def run(seed: int = 0, epochs: int = 40, passes: int = 20, permutations: int = 199) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT.mkdir(parents=True, exist_ok=True); MODEL_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    log.info("loading local data (no downloads)")
    D = load()
    wins = make_windows(D)
    log.info("windows %s", {k: len(v) for k, v in wins.items()})

    specs = {"A_gap_filled": ("A", False, False), "C_gap_aware(M0)": ("C", False, False),
             "M3_gap_aware+coastal+attention": ("C", True, True)}
    preds, hists, models = {}, {}, {}
    for name, (variant, coast, att) in specs.items():
        log.info("training %s on %s", name, device)
        m, names, hist, X = fit(D, wins, variant, coast, att, seed=seed, epochs=epochs, device=device,
                                log_fn=lambda r, n=name: log.info("%s epoch %d loss %.4f val_skill %.3f",
                                                                 n, r["epoch"], r["train_loss"], r["val_skill"]))
        torch.save(m.state_dict(), MODEL_DIR / f"{name.split('(')[0].split('_')[0]}_{seed}.pt")
        preds[name] = predict(m, X, wins["test"], device)
        hists[name], models[name] = hist, (m, X, names)

    res = evaluate(D, preds, wins["test"])
    res.to_csv(OUT / "metrics.csv", index=False)

    # --- N1 / N2 charts
    allg = res[(res.group == "all")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    order = ["climatology", "persistence", "damped_persistence", *specs]
    for ax, ck in zip(axes, CITY_IDS.values()):
        sub = allg[allg.city == ck].pivot(index="horizon_days", columns="model", values="skill")
        sub.reindex(columns=[c for c in order if c in sub]).plot.bar(ax=ax, rot=0)
        ax.set_title(f"{cities.get(ck).name}: skill vs climatology (test 2022-25)"); ax.axhline(0, c="k", lw=.6)
        ax.set_ylabel("skill = 1 - RMSE/RMSE_clim"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "fig_skill_by_model.png", dpi=150); plt.close(fig)

    seas = res[(res.horizon_days == 8) & res.model.isin(["A_gap_filled", "C_gap_aware(M0)"])]
    piv = seas.pivot_table(index=["city", "group"], columns="model", values="skill")
    piv["gain_C_over_A"] = piv["C_gap_aware(M0)"] - piv["A_gap_filled"]
    piv.to_csv(OUT / "n1_gain_by_season.csv")
    fig, ax = plt.subplots(figsize=(8, 4))
    piv["gain_C_over_A"].unstack(0).plot.bar(ax=ax, rot=20)
    ax.axhline(0, c="k", lw=.6); ax.set_title("N1: skill gain of gap-aware (C) over gap-filling (A), 8 days ahead")
    fig.tight_layout(); fig.savefig(OUT / "fig_n1_gain_by_season.png", dpi=150); plt.close(fig)

    months = np.array([d.month for d in D["dates"]])
    vf = ga.monthly_valid_fraction(D["lst"], months, D["land"] & (D["ids"] > 0))
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.bar(list(vf), list(vf.values()), color="#3b7dd8"); ax.set_xticks(range(1, 13))
    ax.set_title("N1 motivation: share of valid MODIS LST by month (Mumbai + Navi Mumbai)"); ax.set_ylabel("valid share")
    fig.tight_layout(); fig.savefig(OUT / "fig_valid_fraction_by_month.png", dpi=150); plt.close(fig)

    m3, X3, _ = models["M3_gap_aware+coastal+attention"]
    corr, att_on, att_off = attention_vs_wind(m3, X3, D, wins["test"], device)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    for ax, img, ttl in zip(axes, [np.where(D["land"], np.exp(-D["d_km"] / DECAY_KM), np.nan), att_on, att_off],
                            ["coastal weight exp(-d/20 km)", f"attention, onshore days (r={corr['onshore']:.2f})",
                             f"attention, offshore days (r={corr['offshore']:.2f})"]):
        if img is not None:
            im = ax.imshow(np.where(D["land"], img, np.nan), cmap="viridis"); fig.colorbar(im, ax=ax, shrink=.7)
        ax.set_title(ttl, fontsize=9); ax.axis("off")
    fig.tight_layout(); fig.savefig(OUT / "fig_n2_attention_vs_wind.png", dpi=150); plt.close(fig)

    # --- N3: ensemble on the latest test window + dashboard files
    t_last = wins["test"][-1]
    x = X3[t_last - SEQ + 1: t_last + 1][None]
    ens = hn.mc_dropout_predict(m3, x, passes=passes)[:, 0].cpu().numpy() * D["sd"]   # (m, H, y, x)
    season_now = cities.get("mumbai").season(D["dates"][t_last + 1].month)
    hist_idx = [t for t in range(len(D["dates"])) if D["years"][t] in range(D["years"][t_last] - 5, D["years"][t_last])
                and cities.get("mumbai").season(D["dates"][t].month) == season_now]
    hist_mean = np.nanmean(D["anom"][hist_idx], 0)
    hland = D["land"] & np.isfinite(hist_mean)
    hist_hot = np.nan_to_num(atlas.hot_cold(np.nan_to_num(hist_mean), hland, permutations=permutations)) > 0
    latest = D["dates"][t_last]
    for cid, ckey in CITY_IDS.items():
        cl_land = D["land"]
        live.update_city(ckey, fetch=lambda c: (None, latest), predict=lambda _: ens, land=cl_land,
                         hist_hot=hist_hot.astype(float), wards=np.where(D["ids"] == cid, 0, -1),
                         permutations=permutations)
        meta_p = live.LIVE / ckey / "meta.json"
        meta = json.loads(meta_p.read_text())
        cm = (D["ids"] == cid) & cl_land
        mean = np.load(live.LIVE / ckey / "forecast_mean.npy")
        meta["mean_anomaly_h1_day"] = float(np.nanmean(mean[0][cm]))
        meta["risk"] = live.risk_level(meta["mean_anomaly_h1_day"])
        meta["forecast_dates"] = [str(D["dates"][t_last + h]) for h in range(1, H + 1)]
        meta["prototype"] = True
        meta_p.write_text(json.dumps(meta, indent=2))
    p_hot = np.load(live.LIVE / "mumbai" / "hotspot_probability_h1_day.npy")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    for ax, img, ttl, cm_, rng in [(axes[0], ens.mean(0)[0], "forecast anomaly, 8 days (C)", "RdYlBu_r", (-4, 4)),
                                   (axes[1], ens.std(0)[0], "ensemble spread (C)", "magma", (None, None)),
                                   (axes[2], p_hot, "P(hot spot), Gi* over ensemble", "Reds", (0, 1))]:
        im = ax.imshow(np.where(D["land"], img, np.nan), cmap=cm_, vmin=rng[0], vmax=rng[1])
        ax.contour(D["ids"] > 0, levels=[.5], colors="k", linewidths=.6)
        fig.colorbar(im, ax=ax, shrink=.7); ax.set_title(ttl, fontsize=9); ax.axis("off")
    fig.suptitle(f"N3: probabilistic forecast from the composite of {latest} ({passes} MC-dropout members)")
    fig.tight_layout(); fig.savefig(OUT / "fig_n3_hotspot_probability.png", dpi=150); plt.close(fig)

    summary = {"seed": seed, "epochs_max": epochs, "device": device, "minutes": round((time.time() - t0) / 60, 1),
               "windows": {k: len(v) for k, v in wins.items()}, "anomaly_sd_c": D["sd"],
               "attention_wind": corr, "epochs_run": {k: len(v) for k, v in hists.items()},
               "latest_composite": str(latest)}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    return write_report(res, piv, summary)


def write_report(res: pd.DataFrame, piv: pd.DataFrame, summary: dict) -> Path:
    def md(df):
        df = df.copy()
        for c in df.select_dtypes("number"):
            df[c] = df[c].round(3)
        cols = list(df.columns)
        return "\n".join(["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)] +
                         ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)])
    head = res[res.group == "all"].pivot_table(index=["city", "horizon_days"], columns="model", values="skill").reset_index()
    lines = [
        "# Prototype results (New SRS, small scale)", "",
        f"Seed {summary['seed']}, device {summary['device']}, {summary['minutes']} min. Windows {summary['windows']}. "
        "Data: Terra day LST 2001-2025 already on disk, Mumbai + Navi Mumbai. Targets are LST anomalies "
        f"from a 3-harmonic climatology fitted on 2003-2018 (anomaly SD {summary['anomaly_sd_c']:.2f} C). "
        "Splits: train 2003-18, validation 2019-21, test 2022-25.", "",
        "## Skill vs climatology (test, all seasons)", "Skill = 1 - RMSE / RMSE(climatology). Higher is better; 0 = no better than climatology.", "",
        md(head), "",
        "## N1: gap-aware (C) vs gap-fill-then-train (A), 8 days ahead, by season", "", md(piv.reset_index()), "",
        "## N2: does attention follow the sea breeze?",
        f"Correlation of the mean attention map with exp(-d/20 km): onshore days r = {summary['attention_wind']['onshore']:.3f} "
        f"(n={summary['attention_wind']['n_onshore']}), offshore days r = {summary['attention_wind']['offshore']:.3f} "
        f"(n={summary['attention_wind']['n_offshore']}). A higher onshore value supports N2.", "",
        "## Figures", *[f"![{p.stem}]({p.name})" for p in sorted(OUT.glob("fig_*.png"))], "",
        "## Limits of this prototype",
        "- 1 seed, 2 cities, day LST only (Terra). No night/Aqua (N5), no inland control city (N2 contrast), no 8-city transfer (N4).",
        "- ERA5 wind is a city mean, so onshore wind varies in time but not across the grid.",
        "- Hotspot probability uses 199 permutations and one model's MC-dropout members.",
    ]
    p = OUT / "report.md"
    p.write_text("\n".join(lines), encoding="utf-8")
    return p
