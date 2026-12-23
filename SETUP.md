# Setup and Benchmark Reproduction

## Requirements

- 64-bit Windows with PowerShell and the built-in `tar.exe`
- An NVIDIA GPU with a driver compatible with the CUDA 12.4 build of PyTorch. Run `nvidia-smi` to check that Windows sees the GPU.
- Internet access on the first run
- About 12 GB of free disk space (environments, the 3W archive and the extracted recordings)

The neural networks, PCA, and ridge models all fit on CUDA. The timing study
measures prediction on a single CPU thread after fitting. Vargas and Fernandes
run in their original CPU model implementations to reproduce their published results.

The launcher downloads a pinned, portable Python 3.12.14 build and the historical
interpreters into `external/`. It creates its own environment even on a Windows PC
with Python 3.14 or with no Python installed. The pinned PyTorch build provides a
Windows wheel for Python 3.12. [Portable Python release](https://github.com/astral-sh/python-build-standalone/releases/tag/20260924) · [PyTorch CUDA wheel index](https://download.pytorch.org/whl/cu124/torch/)

Without CUDA, read the [technical report](docs/3W_REPORT.pdf) and inspect the
[saved predictions](docs/validation/results/sampler_overlap/predictions.csv)
and [timings](docs/results/3w_prediction_latency.json). Full reproduction needs
CUDA because it refits the project models.

## Report Tables

To verify the report tables from the saved evidence, no GPU or downloads are
needed. From the repository root with Python 3.10 or newer:

```powershell
py -3 -m src.scripts.reporting.build_report_tables --check
```

Omit `--check` to regenerate `docs/report_tables.tex`. With a local LaTeX
installation, run `pdflatex -output-directory=docs docs/3W_REPORT.tex` twice
to rebuild the PDF and resolve citations. This is separate from the CUDA
benchmark reproduction below.

## One-Step Reproduction

On GitHub, choose **Code > Download ZIP**, extract it, and double-click
[`reproduce.bat`](reproduce.bat) in the extracted folder. From PowerShell you can also run:

```powershell
powershell -ExecutionPolicy Bypass -File src/reproduce.ps1
```

[`src/reproduce.ps1`](src/reproduce.ps1) does the following, skipping anything already set up:

1. Downloads and verifies the portable Python archive, creates `.venv/`, and installs
   `requirements.txt`. It then checks that PyTorch can see the GPU.
2. Downloads the notebook and four dataset volumes pinned in
   [`data/3w_source.json`](data/3w_source.json) and checks their SHA-256 hashes.
   [The extraction script](data/prepare_dataset.py) puts
   52 real candidates and 865 simulated candidates into `data/raw/`. The benchmark
   retains 36 real recordings, and cutoff calibration uses 426 eligible simulations.
3. [Sets up the historical Python 3.6.8 and 3.8.11 interpreters](src/replays/setup_windows.py)
   inside `external/` and installs their pinned replay dependencies from
   [`3w_benchmark2_legacy_requirements.txt`](src/replays/3w_benchmark2_legacy_requirements.txt)
   and [`3w_fernandes_replay_requirements.txt`](src/replays/3w_fernandes_replay_requirements.txt),
   copies the Vargas notebook from the pinned revision, and downloads the historical STAC
   statistics module and the Fernandes notebook and published scores pinned in
   [`models/3w_fernandes_reference.json`](models/3w_fernandes_reference.json).
4. Runs the report experiments in dependency order. Each writes under `runs/`.
5. Compares every fresh output with the committed copy in `docs/` and prints
   `REPRODUCED` or `DIFFERS` for each file. Timings and file digests are excluded.
6. Copies the fresh evidence into `docs/`. It does not build or open a browser viewer.

Allow one to two hours for the first run. Local environments, raw recordings, and
intermediate runs live in Git-ignored folders. The run log is `runs/reproduce.log`.
Use `git diff docs` to see changes after the script refreshes the saved evidence. Add
`-Resume` to continue after an interruption without repeating finished steps.
If an environment already exists elsewhere, pass
its interpreter with `-Modern`, `-Replay` or `-Fernandes`.

| Experiment | Code | Saved evidence |
| --- | --- | --- |
| Vargas replay | [`replay_vargas.py`](src/replays/replay_vargas.py) | [Reference results](docs/results/3w_benchmark2_legacy.json) |
| Fernandes replay | [`replay_fernandes.py`](src/replays/replay_fernandes.py) | [LOF window decisions](docs/results/3w_fernandes_lof_predictions.csv) |
| Screened detector | [`run_flagship`](src/scripts/models/run_flagship.py), [`flagship_screen_validation`](src/scripts/studies/flagship_screen_validation.py) | [Screen checks](docs/results/3w_main_validation.json), [settings](models/3w_main_model.json) |
| Train/test overlap | [Published refits](src/validation/audit_sampler_overlap.py), [screened-detector refit](src/validation/flagship_overlap.py) | [Matched decisions and summary](docs/validation/results/sampler_overlap) |
| Final ablation | [`flagship_ablation`](src/scripts/studies/flagship_ablation.py) | [24-variant grid](docs/results/3w_final_flagship_ablation.json) |
| Score-weight audit | [`ridge_weight_selection`](src/scripts/studies/ridge_weight_selection.py) | [Weight trials](docs/results/3w_relationship_weight_audit.json) |
| Neural comparison | [`compare_architectures`](src/scripts/models/compare_architectures.py) | [Reconstruction and forecasting results](docs/results/3w_benchmark2_comparison.json) |
| Ensemble cutoff tuning | [`ensemble_overlap`](src/validation/ensemble_overlap.py) | [Calibration and real-window results](docs/validation/results/ensemble_overlap) |
| Prediction timing | [`prediction_latency`](src/scripts/studies/prediction_latency.py) | [Single-window latency](docs/results/3w_prediction_latency.json) |

## Project Files

| Folder | Contents |
| --- | --- |
| [`src/`](src) | [Detector implementation](src/oil_well_fault_detection/three_w), [experiment commands](src/scripts), [published notebook replays](src/replays), and [overlap and cutoff validation](src/validation). |
| [`data/`](data) | Pinned source manifest and dataset extraction script. |
| [`models/`](models) | Frozen configurations for the project detectors and the Fernandes replay. Models fit separately on each recording at run time. |
| [`notebooks/`](notebooks) | Reserved for course notebooks. The launcher downloads the published notebooks at their pinned revisions. |
| [`docs/`](docs) | Research report, saved results, and window audit. |

## Running One Step

Run modern commands from the repository root as modules, with `src` on `PYTHONPATH`, and the
replay files directly with their historical interpreters. For example:

```powershell
$env:PYTHONPATH = 'src'
& ./.venv/Scripts/python.exe -m src.scripts.models.run_flagship data/raw/3w-benchmark2/data
& ./external/3w-benchmark2-legacy/python36-replay/python.exe src/replays/replay_vargas.py
```

The flagship reads the Vargas replay's window decisions from `runs/`, so the replay must
have run once. The replay verifies both source checksums and checks every window
decision, the six mean and standard-deviation pairs, and the Friedman and Holm tests
against the saved notebook.

## Reproduce Inference Timing

After a successful run, refresh the timing study with:

```powershell
.\reproduce.bat -Resume -Retime
```

This reruns the two published replay timings and refits the project models on CUDA
for the timing study. Each detector then predicts the same 432 windows on a single
CPU thread. Each window contains 180 readings. The harness runs one warm-up prediction
and takes the median of three timed predictions. The table reports the median of
those 432 window medians for each model. Each timed decision is checked against the
warm-up and the benchmark decision. The log-average ensemble uses its
simulation-selected cutoff.

The timer covers standardization, feature extraction, scoring, and the alarm decision.
It starts after the recording is loaded, the window is sliced, and the model is fitted.
Keep other workloads idle while measuring. The timing procedure is repeatable, and
measured milliseconds vary with the CPU and system load.

The fresh [summary](docs/results/3w_prediction_latency.json) includes the CPU, OS,
Python and PyTorch versions, and the configured PyTorch CPU thread count. Per-window
medians are saved to `runs/3w-prediction-latency/all_windows.csv`.
