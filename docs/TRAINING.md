# How training runs

Follows the master plan ("Where everything runs", "Exact recipe 3", "Running it on Kaggle").
One command trains one seed anywhere: `python scripts/run_train.py --config <yaml> --seed <k> [--variant X] [--track A|B]`.

## What "the large model" actually is

HeatNet is deliberately small: **445,392 parameters**, because only about 780 training dates exist.
What makes training expensive is not model size but the **number of runs** the protocol demands:

| Block | Runs (each up to 80 epochs) |
|---|---|
| Tuning (Phase 9 notebook) | 20 Optuna trials x 25 epochs, 3 cities |
| N1 ablation A-E (Phase 9) | 5 variants x 3 seeds = 15 |
| N2 ablation M1-M5 (Phase 10) | 5 x 3 = 15 |
| Transfer T1-T8 (Phase 11) | about 30, many short fine-tunes |
| Final model (Phase 12) | 5 seeds x 2 tracks = 10 |
| Rivals (Phase 14) | ConvLSTM, graph net, SimVP, Earthformer: 20 trials + 3 seeds x 2 tracks each |

So the plan is built around running many small jobs reliably, two at a time, with resumable checkpoints.

## Order of work (nothing trains on real data before Phase 6)

1. **Now:** Phase 1 notebook `00_*` on Kaggle CPU (final land mask). Then Phase 2 downloads (CPU, Earth Engine).
2. Phases 3-6 on Kaggle CPU produce the private dataset `uhi-cubes` with one `cubes/<city>.npz` per city
   (arrays listed at the top of `src/urban_heat/train.py`, plus `dates`).
3. Phase 7 LightGBM baselines on CPU: the score to beat, and the Track A vs B decision, before any GPU hours.
4. Phase 8: speed test on GPU, then fix the experiment budget and write it in `DECISIONS.md`.
5. Phases 9-12: the runs in the table above, on GPU.

## Kaggle (primary, free)

One-time setup:
1. Verify your phone on Kaggle (unlocks GPU and Internet).
2. Secrets (*Add-ons > Secrets*): `EE_PROJECT`, `EE_KEY` (Earth Engine), optional `WANDB_API_KEY`.
3. Zip this repo **without** `.venv/` and `.git/` and upload it as the private dataset `urban-heat-india`.
   Upload a new version whenever the code changes.
       git archive --format=zip -o urban-heat-india.zip HEAD -- . ":!graft"

Each training session (`notebooks/09_train_heatnet_kaggle.ipynb`):
1. New notebook > File > Import notebook. Accelerator **GPU T4 x2**, Internet **On**.
2. Add inputs: `urban-heat-india`, `uhi-cubes`, and your latest `uhi-models` version to resume.
3. **Save Version > Save & Run All** (runs in the background; laptop can close).
4. When done, open the version's Output and **New Dataset Version** of `uhi-models` from `/kaggle/working/runs`.
5. If the 12 h limit stopped it, rerun the same notebook with the newest `uhi-models` attached; it resumes from `last.pt`.

Limits to plan around: about 30 GPU hours a week, 12 hours a session, 2 x T4 (16 GB each, no fast bfloat16;
the loop already uses float16 autocast with a gradient scaler). Two seeds run side by side, one per GPU.

Budget rule of thumb: run `smoke.yaml` on the T4 first. It prints seconds per epoch for 50 steps; a real epoch is
200 steps. Runs per week = 30 h x 2 GPUs / (seconds per epoch x expected epochs / 3600).
For reference, the smoke test on the RTX 4060 laptop GPU took about 67 s per 50-step epoch including validation on
all 8 full grids (synthetic data); the T4 will be somewhat slower.

## Your own laptop GPU (RTX 4060, 8 GB): use it, it is free and unlimited

The smoke test already runs on it. HeatNet at batch 32 on 24 x 24 crops fits easily in 8 GB.
Good uses: Optuna tuning trials, ablation seeds overnight, debugging, anything you would otherwise queue on Kaggle.
Copy `uhi-cubes` down once (`kaggle datasets download <you>/uhi-cubes`), then:

    python scripts/run_train.py --config config/experiments/main3.yaml --variant E --seed 0 --cubes data/cubes --out runs

Keep the laptop plugged in and cool; same seed and config give the same model on either machine within float16 noise.
Record which machine ran each result in `DECISIONS.md`.

## Watching a run

    uv run scripts/monitor.py          # then open http://localhost:6006

TensorBoard curves for every run under `runs/`, live and finished, plus GPU load. It only reads `log.txt`, so it can be started and
stopped during training. Everything stays on this computer (see `IPR.md`); `run_train.py --wandb` instead uploads to Weights & Biases.

## Other options, if Kaggle hours run out

| Option | When |
|---|---|
| Google Colab (free or Pro) | Short tuning trials; sessions disconnect, rely on resume |
| Paid hourly GPU rental (e.g. RunPod, Vast.ai, Lambda) | A burst week for Phase 14 rivals, especially Earthformer (needs up to 15 GB) |
| University / department GPU server | Best if available: ask your supervisor; no session limits |

Whatever the machine: same repo version (Git tag), same cubes dataset version, same command. Never put keys in the repo.

## When things go wrong

| You see | Do this |
|---|---|
| Loss becomes NaN | Halve `lr`; check the cube for NaN |
| Validation skill falls while loss falls | Overfitting: dropout 0.30, then 32 channels |
| Skill stuck at damped persistence | Targets not shifted to t+1, or weights all zero |
| Out of memory | `batch: 16` and half the `lr` |
| GPU under 50% busy | Keep cubes in memory as float16; prepare batches in a second thread |
