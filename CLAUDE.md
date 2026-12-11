# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Current state

Milestone 1 is done: repo scaffold, `README.md`, `requirements.txt`, and the executed EDA notebook (`notebooks/01_eda.ipynb`) exist; the labeled dataset is saved to `data/processed/machine_temperature_labeled.csv` (22,683 rows, columns `timestamp,value,is_anomaly,window_id`). `src/features.py` now builds the PRD features and LSTM sequences (`build_datasets()` returns tabular train/test plus 24-step sequences; run `python -m src.features` for its assert self-check). Milestone 2 is done: baseline Isolation Forest (`notebooks/02_baseline_iforest.ipynb`), shared evaluation in `src/evaluate.py` (persistence, episode log, window recall, lead time to peak-temperature proxy, FAR, per-model `config.json` merge), artifacts in `models/` (`scaler.pkl`, `iforest.pkl`, `config.json` section `iforest`). Tests live in `tests/` (`test_features.py`, `test_evaluate.py`); run `python -m unittest discover -s tests`. No LSTM code yet — that is Milestone 3.

EDA findings to carry forward: 12 duplicate timestamps were dropped (block 2014-01-07 02:00–02:25); after deduplication the 5-minute grid is complete (0 gaps); train = 2,049 rows, test = 20,634 rows, 2,268 anomaly points (4 windows × 567).

## What this project is

ThermoGuard: semi-supervised anomaly detection on NAB's `machine_temperature_system_failure.csv` (5-minute machine temperature series). Models are trained only on normal operation, then score a later test period containing 4 known incidents. Same interface, two engines: Isolation Forest (baseline) and LSTM Autoencoder (main). A Streamlit dashboard replays the test stream and visualizes warnings.

The source of truth is [product_requirements_document_thermoguard.md](product_requirements_document_thermoguard.md). Read it before changing behavior, file names, metrics, or thresholds.

## Data

- `data/raw/machine_temperature_system_failure.csv` — columns `timestamp,value`; 22,695 rows at 5-minute cadence, `2013-12-02 21:15` → `2014-02-19 15:25`.
- `data/raw/combined_windows.json` — `{"realKnownCause/machine_temperature_system_failure.csv": [[start, end], ...]}`, 4 incident windows. The key is the NAB dataset name, not this repo's path — match on that string.
- Both files live in `data/raw/` per the PRD target layout. If you relocate them, update every reader (notebooks, `src/`, `app/`).

## Non-negotiable protocol

These come from the PRD; violating them silently invalidates results.

**Leakage boundary.** Fit the `StandardScaler` and every threshold only on data strictly before `2013-12-10 00:00:00` (train ≈ 2,049 rows). Everything from that instant on is test/simulation ≈ 20,646 rows and covers all 4 incidents. Any statistic computed over the full series before the split — rolling features, scaler, percentiles, MAE mean/std — leaks the future.

**Thresholds.**
- Isolation Forest: anomaly score is `-score_samples`; threshold is the 99.5th percentile of training-normal scores.
- LSTM Autoencoder: reconstruction MAE over 24-step (2 h) windows; threshold is `mean(train_mae) + 3*std(train_mae)`.

**Alert persistence.** Emit `WARNING` only after the score exceeds threshold for 2–3 consecutive points (10–15 min). Single-point spikes are noise, not alerts.

**Metrics.** Report window-level recall, detection lead time, and false-alarm rate. Accuracy is explicitly banned — with anomalies this rare it masks missed incidents.

**Reproducibility.** Fix `random_state=42` / `tf.random.set_seed(42)`. Inference must run on plain CPU.

## Target layout

- `src/features.py` — rolling mean/std (1 h, 6 h), `diff_1`/`diff_12`, cyclic `hour_sin`/`hour_cos`, and 3-D sequence building for the LSTM.
- `src/evaluate.py` — window-level recall, lead time, false-alarm rate. Keep this separate from UI code so it is testable.
- `app/dashboard.py` — Streamlit playback: play/pause and speed controls, date range, temperature chart with warning markers, score chart with threshold line, alert-log table.
- `models/` — `scaler.pkl`, `iforest.pkl`, `lstm_ae.keras`, `config.json` (thresholds + feature metadata). The dashboard loads these and never retrains.
- `notebooks/` — EDA and per-model exploration.

## Commands

Nothing is committed yet, so there is no build, lint, or test command to run. Once the app exists, its entry point per the PRD is `streamlit run app/dashboard.py`. Preprocessing must validate the 5-minute timestamp cadence and handle NaNs from rolling windows before scaling.
