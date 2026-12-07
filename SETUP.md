# Setup and Benchmark Reproduction

## Requirements

- 64-bit Windows with PowerShell
- An NVIDIA GPU with a driver compatible with the CUDA 12.4 build of PyTorch. Run `nvidia-smi` to check that Windows sees the GPU.
- Internet access on the first run
- [64-bit Python 3.12](https://www.python.org/downloads/release/python-31210/) registered with the Windows `py` launcher. Verify it with `py -3.12 --version`.
- About 12 GB of free disk space (environments, the 3W archive and the extracted recordings)

The neural networks, PCA, and ridge models all fit on CUDA. The timing study
measures prediction on a single CPU thread after fitting. Vargas and Fernandes
run in their original CPU model implementations to reproduce their published results.

Python 3.12 is the only Python version you install. The launcher sets up the historical
interpreters inside the extracted repository. Python 3.14 can coexist with Python 3.12.
The pinned PyTorch build provides a Windows wheel for Python 3.12.
[PyTorch CUDA wheel index](https://download.pytorch.org/whl/cu124/torch/)

On a machine without CUDA, open [the benchmark explorer](docs/explorer/index.html)
to review the saved predictions and timings. Full reproduction needs the GPU because
it refits the project models. The launcher checks that PyTorch can use CUDA.

## One-Step Reproduction

Download the source ZIP from GitLab, extract it, and double-click
[`reproduce.bat`](reproduce.bat) in the extracted folder. From PowerShell you can also run:

```powershell
powershell -ExecutionPolicy Bypass -File src/reproduce.ps1
```

[`src/reproduce.ps1`](src/reproduce.ps1) does the following, skipping anything already set up:

1. Creates `.venv/` with Python 3.12 and installs `requirements.txt`, then checks that
   PyTorch can see the GPU.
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
4. Runs the experiments behind the explorer and report in dependency order. Each writes under `runs/`.
5. Compares every fresh output with the committed copy in `docs/` and prints
   `REPRODUCED` or `DIFFERS` for each file. Timings and file digests are excluded.
6. Copies the fresh evidence into `docs/`, builds
   [`docs/explorer/benchmark_data.js`](docs/explorer/benchmark_data.js) directly from the new runs, and
   opens the explorer.

Allow one to two hours for the first run. Local environments, raw recordings, and
intermediate runs live in Git-ignored folders. The run log is `runs/reproduce.log`.
Use `git diff docs` to see changes after the script refreshes the saved evidence. Add
`-Resume` to continue after an interruption without repeating finished steps, or
`-NoOpen` to skip opening the browser. If an environment already exists elsewhere, pass
its interpreter with `-Modern`, `-Replay` or `-Fernandes`.

| Step | Code | Committed result | Claims |
| --- | --- | --- | --- |
| Vargas replay | [`replay_vargas.py`](src/replays/replay_vargas.py) | [`3w_benchmark2_legacy.json`](docs/results/3w_benchmark2_legacy.json) | 1 |
| Neural comparison and four-model log average | [`compare_architectures`](src/scripts/models/compare_architectures.py) | [`3w_benchmark2_comparison.json`](docs/results/3w_benchmark2_comparison.json) | 5, 6, 8, 14 |
| Flagship | [`run_flagship`](src/scripts/models/run_flagship.py) | [`3w_main_validation.json`](docs/results/3w_main_validation.json) | 2, 4, 11 |
| GPU training summary | [`summarize_cuda_training`](src/scripts/reporting/summarize_cuda_training.py) | [`3w_cuda_training.json`](docs/results/3w_cuda_training.json) | 15 |
| Fernandes replay | [`replay_fernandes.py`](src/replays/replay_fernandes.py) | [`3w_fernandes_lof_predictions.csv`](docs/results/3w_fernandes_lof_predictions.csv) | 1 |
| Revisions 0 and 1 | [`run_sensor_dynamics`](src/scripts/models/run_sensor_dynamics.py) | [`3w_sensor_dynamics.json`](docs/results/3w_sensor_dynamics.json) | 9 |
| Revision 2 (screen) | [`sensor_change`](src/scripts/studies/sensor_change.py) | [`3w_borderline_alarm_screening.json`](docs/results/3w_borderline_alarm_screening.json) | 9 |
| Score-weight audit | [`ridge_weight_selection`](src/scripts/studies/ridge_weight_selection.py) | [`3w_relationship_weight_audit.json`](docs/results/3w_relationship_weight_audit.json) | Design rationale |
| Screen grid and final model | [`flagship_screen_validation`](src/scripts/studies/flagship_screen_validation.py) | [`3w_main_validation.json`](docs/results/3w_main_validation.json) | 2, 9, 11 |
| Factorial ablation | [`flagship_ablation`](src/scripts/studies/flagship_ablation.py), [final-settings export](src/scripts/reporting/build_demo.py#L150) | [Earlier short-window results](docs/results/3w_flagship_ablation.json), [final flagship results](docs/explorer/index.html#ablation-study) | 13 |
| Log-average ensemble cutoff tuning | [`ensemble_overlap`](src/validation/ensemble_overlap.py) | [`ensemble_overlap/`](docs/validation/results/ensemble_overlap) | 7 |
| Single-window latency | [`prediction_latency`](src/scripts/studies/prediction_latency.py) | [`3w_prediction_latency.json`](docs/results/3w_prediction_latency.json) | 12 |
| Train/test overlap audit | [`audit_sampler_overlap`](src/validation/audit_sampler_overlap.py), [`flagship_overlap`](src/validation/flagship_overlap.py), [`summarize_overlap`](src/validation/summarize_overlap.py) | [`sampler_overlap/`](docs/validation/results/sampler_overlap) | 1, 2 |
| Benchmark 1 external-recording comparison | [Vargas replay](src/replays/replay_benchmark1.py), [project detectors and adapted LOF](src/scripts/models/benchmark1.py) | [`3w_benchmark1.json`](docs/results/3w_benchmark1.json) | Follow-up evaluation |
| Explorer data | [`build_demo`](src/scripts/reporting/build_demo.py) | [`benchmark_data.js`](docs/explorer/benchmark_data.js) | — |

## Project Files

| Folder | Contents |
| --- | --- |
| [`src/`](src) | The [`oil_well_fault_detection` package](src/oil_well_fault_detection), command-line entry points, published notebook replays, audit code, and explorer assets. |
| [`data/`](data) | Pinned source manifest and dataset extraction script. |
| [`models/`](models) | Frozen configurations for the project detectors and the Fernandes replay. Models fit separately on each recording at run time. |
| [`notebooks/`](notebooks) | A reproducible analysis of the saved benchmark decisions. The historical replays download their published notebooks at pinned revisions. |
| [`videos/`](videos) | [Browser-ready recording guide](videos/recording-guide.html) and destination for the two course videos. |
| [`docs/`](docs) | Research report, saved results, window audit, and offline explorer. |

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

## Benchmark Explorer

Open [`docs/explorer/index.html`](docs/explorer/index.html) in a browser. It runs offline
from `benchmark_data.js` and needs no Python.

## Reproduce Inference Timing

After a successful run, refresh the timing study with:

```powershell
.\reproduce.bat -Resume -Retime -NoOpen
```

This reruns the two published replay timings and refits the project models on CUDA
for the timing study. Each detector then predicts the same 432 windows on a single
CPU thread. Each window contains 180 readings. The harness runs one warm-up prediction
and takes the median of three timed predictions. The table reports the median of
those 432 window medians for each model. Each timed decision is checked against the
warm-up and the benchmark decision. The log-average ensemble uses its
simulation-selected cutoff, as it does in the explorer.

The timer covers standardization, feature extraction, scoring, and the alarm decision.
It starts after the recording is loaded, the window is sliced, and the model is fitted.
Keep other workloads idle while measuring. The timing procedure is repeatable, and
measured milliseconds vary with the CPU and system load.

The fresh [summary](docs/results/3w_prediction_latency.json) includes the CPU, OS,
Python and PyTorch versions, and the configured PyTorch CPU thread count. Per-window
medians are saved to `runs/3w-prediction-latency/all_windows.csv`.
