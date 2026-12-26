# Cleanup and optimisation plan

25 December 2026. Order matters: each phase protects the next one. **Status: Phases 0 and 2 done (what was kept and why: DECISIONS, 25 Dec); Phase 1 done except item 7 (needs a retrain) and hotspot use of `sigma` (item 3, tested in Phase 5).** The archive is `../urban-heat-archive`.

## Where the project stands

| Check | Result |
|---|---|
| Tests | 100 pass. Two tests take 169 s of about 225 s |
| HeatNet M4 vs LightGBM, 2022-2026 | +0.046 vs +0.051 skill: a tie |
| Gate (N1), 2022-2026, E - D | -0.0002 [-0.006, +0.005]: no measurable gain |
| Upwind attention (N2), real vs shuffled wind, M4 - M5 | -0.0002 [-0.006, +0.005]: no measurable gain |
| Hotspot Brier (lower is better) | raw 0.092, calibrated 0.077, plain historical frequency 0.072: we lose to history |

## The main accuracy finding: the baseline has gone stale

Every forecast is "2003-2019 normal season + anomaly", and that normal never updates. Conditions have moved:
Mumbai daytime anomalies average -1.41 deg C in 2021 (RMSE 2.78). They averaged -0.25 in 2015-2019.

A past-only correction (add the city's mean anomaly over the previous 46 windows) was tried on 2020-2021 only:

| Skill over climatology, mean of 3 cities | 2020 | 2021 |
|---|---|---|
| damped persistence (today) | +0.013 | +0.021 |
| damped persistence + running city correction | +0.029 | +0.038 |
| HeatNet M4, 3 seeds | +0.040 (also chose its stopping epoch) | +0.004 |

Caveats: the correction was scored on slightly more dates than HeatNet; it helps Mumbai strongly, hurts Kolkata
in 2020 and Kochi in 2021; two years is little evidence. It needs shrinkage and the rolling check in Phase 5.
Cause unknown: real change, Aqua orbit drift, or both.

## Phase 0. Safety net

1. Commit the five pending edits. Tag the commit `pre-cleanup`.
2. Ignore `runs_results*.zip` (430 MB, currently one `git add .` away from a commit GitHub will reject).
3. Add `.gitattributes`: line endings currently make most of the repo look modified in some Git clients.
4. Golden check: `run_compare.py --years 2021 2021` must reproduce the current `runs/compare_main3.json` after every
   refactor step. Write to a separate folder so the saved results are not overwritten.

## Phase 1. Fix bugs (a failing test first for each)

| # | Problem | Where |
|---|---|---|
| 1 | The live update rebuilds cubes in `data/cubes`, overwriting the training data. With `--cities mumbai` it also refits the scalers on one city, so the trained model gets wrongly scaled inputs. Fix: separate live folder, frozen training scalers | `scripts/run_update.py:67`, `scripts/run_phase3.py:57` |
| 2 | Target dates are computed as `+8 x h` days, wrong across New Year because the last window of a year is short. **Affects any update run now**: 4 Jan is shown where the window starts 1 Jan | `scripts/run_update.py:120` |
| 3 | The model learns an uncertainty (`sigma`) that is thrown away. Hotspot probabilities and the dashboard's "uncertainty" use only seed and dropout spread, a likely cause of the overconfidence | `run_hotspots.py:105`, `run_update.py:102` |
| 4 | Gap filling averages over all years, including test years (small leak): albedo, AOD, cloud, boundary layer, land-sea difference | `src/cube.py:261,427,430` |
| 5 | "Persistence" is documented as the last seen anomaly but uses 0 when the newest window is cloudy | `scripts/run_baselines.py:107`, `run_test.py:99` |
| 6 | The bootstrap can never draw the last test date | `run_test.py:129`, `run_compare.py:90` |
| 7 | GFS rain and cloud are not scaled like their ERA5 equivalents. The GFS rain definition is still an open item in DECISIONS | `src/cube.py:494` |
| 8 | The report generator hard-codes "ablations were not run" and "statistically tied", though it claims no typed-in results | `scripts/make_results.py:35,46,105` |

Fixes 4 and 7 change the cubes, so they need a retrain. Do them together with Phase 5.
Also document or fix: 2015-era land cover and built-up maps are used for 2003 onward, contrary to PROTOCOL change 7.

## Phase 2. Remove stale material

| Item | Action |
|---|---|
| `legacy/` (216 tracked files, 41 MB; no references from the current code) | Remove from `main`; still available at the tag |
| `legacy/data`, `legacy/models` (1.6 GB, **not in Git**) | Keep: move to an archive folder outside the repo |
| Variants A, B, C (identical settings, refuse to run on real data) | Delete with `NEEDS_FILLED_CUBES`; record as not studied |
| `_static()` in `cube.py`, `mean_reach_km()` in `heatnet.py` (no callers) | Delete |
| `make_notebook.py`, `make_phase2_notebooks.py`, `plot_phase1.py`, `prepare_coast.py` (one-off, no callers) | Delete, except `prepare_coast.py` if the coast file must be reproducible |
| `ablation.yaml` | Delete: the ablation actually used `main3.yaml` |
| `final.yaml`, `pilot.yaml` | Merge into one `main.yaml`; keep `smoke.yaml` |
| `data/raw_*.log` | Untrack |
| `data/cubes/_tmp_links`, `runs/_atlas_links` | Clean up after each build. They are hardlinks, so little space is really used |
| Root zips | Move out of the repo after checking that they duplicate `runs/` |

## Phase 3. Professional structure

**Done 26 Dec 2026.** Differences from the sketch below: shared code is in `models/ensemble.py` (loading and predicting), `models/gbm.py` and
`data/dataset.py`; `config/` kept its name; the live update stayed a script; exact versions are in `requirements-lock.txt`. The slow
tests kept their size and are marked `slow` instead, so CI skips them.

```
pyproject.toml            package, pinned dependencies, ruff and pytest settings
src/urban_heat/
  data/       download, ee_io, grid, coast, cube, channels, splits
  models/     heatnet, baselines (LightGBM), load.py
  evaluation/ predict.py, metrics.py, bootstrap.py, hotspots.py
  train.py  live.py
scripts/      thin commands: build_grids, download, build_cubes, train, evaluate, hotspots, explain, update
configs/  app/  tests/  docs/
```

Duplicates this removes:

- Checkpoint loading: 5 copies -> `load_ensemble()`
- Model input assembly: 6 copies -> `predict()`
- LightGBM settings: 3 copies, retrained every time -> train once, save, reuse
- Block bootstrap: 2 copies -> 1
- Target names: 3 definitions -> 1
- `sys.path` edits in 16 scripts and tests -> none, because the package is installed
- `rb.TRACK`, a global changed from other files -> a normal argument

Add GitHub Actions running lint and fast tests. Shrink the two slow tests' models and grids; keep what they assert.

Ideas taken from the top-level layout of comparable projects:

| Project | Adopt |
|---|---|
| [PVNet](https://github.com/openclimatefix/PVNet) | installable package, one model loader, end-to-end test, lock file |
| [WeatherBench-X](https://github.com/google-research/weatherbenchX) | metrics, aggregation and statistical tests as separate tested modules |
| [GreenEarthNet](https://github.com/vitusbenson/greenearthnet) | separate train / test / eval; simple baselines as first-class models |
| [subseasonal_toolkit](https://github.com/microsoft/subseasonal_toolkit) | adaptive corrections of climatology and persistence, combined in an ensemble |

Not adopting Hydra, Beam, MLflow or Zarr: too heavy for three cities on one laptop.

## Phase 4. Speed

**Done 26 Dec 2026** (items 1 and 2, plus fewer GPU calls inside HeatNet). Measured on the laptop, same session, old -> new:

| Step | Old | New |
|---|---|---|
| Cut one training batch | 185-191 ms | 31-38 ms |
| One validation pass (108 dates) | 16-17 s | 0.8-1.0 s |
| HeatNet forward, one batch | 153-174 ms | 60 ms |
| `run_compare.py`, 7 variants on 2021 | 280 s | 24 s |

Training batches are bit-identical. Outputs and derivatives of every variant agree to about 1e-15 in double precision.
Items 3 and 4 were dropped: the cubes take 1.5 GB of GPU memory, so shrinking them gains nothing, and rebuilding only recent windows would
save about two minutes every 8 days at the risk of live cubes that differ from a full build.

1. Keep cubes on the GPU as float16 and cut crops there in batches. Today crops are cut one by one in Python.
2. Score validation dates in batches, not one at a time.
3. Store city-wide weather once per date, not copied to every cell. Shrinks the 1.5 GB cubes.
4. Live update: rebuild only recent windows.

Profile first. Baseline: about 27 s per epoch, 11-13 min per seed. Keep a change only if skill is unchanged.

## Phase 5. Accuracy, one change at a time

**Started 26 Dec 2026.** Done: the four folds, and experiment 1 for the baselines (see DECISIONS). `run_folds.py` also scores an equal-weight
HeatNet + LightGBM blend (experiment 2). The fold models are trained and scored (DECISIONS, 26 Dec). Experiment 4, weather as departures from normal, was tested and not adopted. Next: experiment 3, hotspots. Experiment 5 is done: LightGBM with early stopping is stronger and ties with M4.

**Selection rule first.** 2020 alone is too noisy: 2020 and 2021 rank the variants differently. Use four rolling folds
(train up to year N, stop on N+1, score N+2, scored years 2018-2021), refitting climatology and scalers in each.
Keep a change only if the paired interval excludes zero.

| Order | Experiment | Why |
|---|---|---|
| 1 | Running drift correction, shrunk per city, in the baseline for all models | Best evidence so far (above) |
| 2 | Blend HeatNet + LightGBM + corrected persistence | Standard in this field; the models are tied and may err differently |
| 3 | Hotspots: use `sigma` with spatially correlated noise, then combine with historical frequency | Directly targets the loss to history |
| 4 | Weather inputs as departures from normal, not raw values | The target is itself a departure |
| 5 | Tune LightGBM with early stopping | It has never been tuned |
| 6 | Smaller HeatNet; keep N1/N2 only if they help | No measured gain today |

Cost: one HeatNet setting = 4 folds x 3 seeds = 12 runs, about 2.5 GPU hours at today's speed if run one at a time.
Experiments 1, 3 and 5 need no HeatNet retraining for a first look.

**Test years.** 2022-2026 has been scored for the main test and the ablation. Keep those results as published. Score the
final frozen system once more, labelled as a second look, and treat new 2027 data as the clean test.

## Phase 6. Documents

- Rewrite README: it lists finished files as "not yet present", says 89 tests, and says ablations were not run.
- Record the ablation result in DECISIONS and RESULTS: **N1 and N2 show no measurable gain on this data.**
- One current spec; move superseded plans to `docs/archive/`.
- PROTOCOL promises CRPS, 80% coverage, Diebold-Mariano and Holm tests. None is reported. Add them or remove the promise.

## Done when

- All tests pass and the golden check reproduces the saved 2021 numbers after Phases 2-4.
- A fresh clone installs and runs the smoke training with the README commands.
- Every number in RESULTS.md comes from a file in `runs/`.
- Phase 5 changes are accepted or rejected by the rolling folds. Better skill is the aim, not a promise.
