"""Baselines on the training cubes: persistence and LightGBM (one model per target, one row per grid cell and date)."""
import json
from pathlib import Path

import numpy as np

from ..channels import DYNAMIC, FUTURE, STATIC, TARGETS
from ..data.cube import ANOM_SCALE, last_seen_anomaly

LAGS = ["anom_aqua_day", "anom_aqua_night", "mask_aqua_day", "mask_aqua_night"]
NOW = ["stale_aqua_day", "stale_aqua_night", "doy_sin", "doy_cos", "season_day", "season_night"]
# same weather, surface and coastal inputs HeatNet gets, so the comparison is fair (Track B also adds GFS)
EXTRA = ["ndvi", "ndbi", "ndwi", "albedo", "aod", "landsat_age", "t2m", "rh", "wind_speed", "rain_log1p",
         "soil_moisture", "solar", "cloud", "blh", "onshore_day", "onshore_night", "sea_breeze", "land_sea_dt"]
PARAMS = dict(n_estimators=400, learning_rate=0.05, num_leaves=63, min_child_samples=50, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.8, objective="huber", alpha=1.5, verbose=-1)
STOPPED = dict(n_estimators=3000, learning_rate=0.02, num_leaves=31, min_child_samples=500, subsample=0.8, subsample_freq=1,
               colsample_bytree=0.5, reg_lambda=10.0, objective="huber", alpha=1.5, metric="l2", verbose=-1)
MAX_ROWS = 1_500_000
DAMPED = 4 * len(LAGS) + len(NOW)                              # first of the six damped-persistence columns


def feature_names(track):
    """Column names of features(), in the same order."""
    names = [f"{n}_lag{lag}" for lag in range(4) for n in LAGS] + NOW + [f"damped_{k}" for k in TARGETS] + list(STATIC) + EXTRA
    if track == "B":
        names += [f"{f}_h{h + 1}" for h in (0, 1) for f in FUTURE]
    return names


def features(c, t, track):
    """Rows = grid cells, for forecast date t."""
    d = c["dyn"]; cols = []
    for lag in range(4):                                       # last 4 windows of anomaly + mask
        cols += [d[t - lag, DYNAMIC.index(n)] for n in LAGS]
    cols += [d[t, DYNAMIC.index(n)] for n in NOW]
    cols += [c["damped"][t, k] for k in range(6)]
    cols += [c["static"][i] for i in range(len(STATIC))]
    cols += [d[t, DYNAMIC.index(n)] for n in EXTRA]
    if track == "B":                                           # GFS for horizons 1-2 (horizon 3 is never available)
        cols += [np.broadcast_to(c["future"][t, h, k], d.shape[2:]) for h in (0, 1) for k in range(c["future"].shape[2])]
    return np.stack([np.asarray(x, "float32").ravel() for x in cols], 1)


def _kept(c, t):
    """Cells of date t that go into a table: land, with at least one seen target."""
    return (c["static"][-1].ravel() > 0.5) & (c["w"][t].reshape(6, -1).max(0) > 0)


def table(cubes, times, max_rows, rng, track):
    X, Y, W, C = [], [], [], []
    for n, c in cubes.items():
        for t in times[n]:
            keep = _kept(c, t)
            X.append(features(c, t, track)[keep]); Y.append(c["y"][t].reshape(6, -1)[:, keep].T)
            W.append(c["w"][t].reshape(6, -1)[:, keep].T); C.append(np.full(keep.sum(), n))
    X, Y, W, C = (np.concatenate(a) for a in (X, Y, W, C))
    if max_rows and len(X) > max_rows:
        i = rng.choice(len(X), max_rows, replace=False); X, Y, W, C = X[i], Y[i], W[i], C[i]
    return X, Y, W, C


def persistence(c):
    """Last seen Aqua anomaly (deg C) at every date for the six targets, (T, 6, H, W); 0 where never seen."""
    d, out = c["dyn"], []
    for s in ("aqua_day", "aqua_night"):
        a = d[:, DYNAMIC.index(f"anom_{s}")].astype("float32") * ANOM_SCALE
        out += [last_seen_anomaly(np.where(d[:, DYNAMIC.index(f"mask_{s}")] > 0, a, np.nan))[0]] * 3
    return np.stack(out, 1)


def persistence_table(cubes, times):
    """persistence() for the same rows, in the same order, as table() without sampling."""
    out = []
    for n, c in cubes.items():
        p = persistence(c)
        out += [p[t].reshape(6, -1)[:, _kept(c, t)].T for t in times[n]]
    return np.concatenate(out)


def fit(X, Y, W, say=print, stop=None):
    """TRAINS six LightGBM models. stop = (X, Y, W) of the stopping year: then each model learns only the correction to
    damped persistence and stops adding trees when that year no longer improves, the two things HeatNet does too."""
    import lightgbm as lgb
    out = []
    for k, target in enumerate(TARGETS):
        say(f"  LightGBM target {k + 1}/6 ({target}) - {100 * k / 6:.0f}% done")
        m = W[:, k] > 0
        if stop is None:
            out.append(lgb.LGBMRegressor(**PARAMS).fit(X[m], Y[m, k], sample_weight=W[m, k]).booster_)
            continue
        Xs, Ys, Ws = stop; ms = Ws[:, k] > 0
        model = lgb.LGBMRegressor(**STOPPED).fit(
            X[m], Y[m, k] - X[m, DAMPED + k], sample_weight=W[m, k], eval_X=(Xs[ms],), eval_y=(Ys[ms, k] - Xs[ms, DAMPED + k],),
            eval_sample_weight=[Ws[ms, k]], callbacks=[lgb.early_stopping(100, verbose=False)])
        say(f"    kept {model.best_iteration_} trees")
        out.append(model.booster_)
    return out


def _saved(cfg, runs, cubes, times, max_rows, stop_times):
    """Folder of this experiment's models, and everything they depend on."""
    folder = Path(runs) / f"lightgbm_{cfg['name']}_track{cfg['track']}{'_stopped' if stop_times else ''}"
    stat = lambda n: (Path(cfg["data"]["cubes"]) / f"{n}.npz").stat()
    span = lambda times: {n: [int(t[0]), int(t[-1]), len(t)] for n, t in times.items()}
    key = {"features": feature_names(cfg["track"]), "params": STOPPED if stop_times else PARAMS, "max_rows": max_rows,
           "dates": span(times), "cubes": {n: [stat(n).st_size, stat(n).st_mtime_ns] for n in cubes}}
    if cfg["data"].get("weather", "raw") != "raw":
        key["weather"] = cfg["data"]["weather"]
    return folder, key | ({"stop": span(stop_times)} if stop_times else {})


def load(cfg, runs, cubes, times, max_rows=MAX_ROWS, stop_times=None):
    """The six saved LightGBM models, or None if there are none or something they depend on has changed."""
    import lightgbm as lgb
    folder, key = _saved(cfg, runs, cubes, times, max_rows, stop_times); meta = folder / "meta.json"
    if meta.exists() and json.loads(meta.read_text()) == key:
        return [lgb.Booster(model_file=str(folder / f"{t}.txt")) for t in TARGETS]


def load_or_fit(cfg, runs, cubes, times, say=print, max_rows=MAX_ROWS, stop_times=None):
    """The six LightGBM models of this experiment: saved ones if nothing they depend on has changed, else trained and
    saved in <runs>/lightgbm_<name>_track<X>/. Every script therefore scores and explains the same models.
    stop_times: city -> dates of the stopping year, for the stopped version (see fit; saved in ..._stopped/)."""
    folder, key = _saved(cfg, runs, cubes, times, max_rows, stop_times); meta = folder / "meta.json"
    if models := load(cfg, runs, cubes, times, max_rows, stop_times):
        say(f"  reusing the LightGBM models in {folder}")
        return models
    X, Y, W, _ = table(cubes, times, max_rows, np.random.default_rng(0), cfg["track"])
    say(f"  training LightGBM on {len(X):,} rows, {X.shape[1]} features")
    models = fit(X, Y, W, say, table(cubes, stop_times, 0, None, cfg["track"])[:3] if stop_times else None)
    folder.mkdir(parents=True, exist_ok=True); meta.unlink(missing_ok=True)
    for t, m in zip(TARGETS, models):
        m.save_model(str(folder / f"{t}.txt"))
    meta.write_text(json.dumps(key))                               # last: a half-written folder is never reused
    return models


def predict(models, X, stopped=False):
    """Forecasts (rows, 6). stopped: the models hold corrections to damped persistence."""
    p = np.stack([m.predict(X) for m in models], 1).astype("float32")
    return p + X[:, DAMPED:DAMPED + 6] if stopped else p
