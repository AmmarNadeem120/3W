# Setup and Benchmark Reproduction

## Requirements

- 64-bit Windows and PowerShell for the commands below
- Git
- Python 3.12 for this project's detector
- A separate 64-bit Python 3.6.8 installation for the authors' notebook
- About 315 MB for the source archive, plus space for the extracted data
  and the two Python environments

Run all commands from the repository root after cloning. The two
environments let the original notebook keep its historical dependency
versions and the new detector use current libraries. Run modern commands
as modules with `python -m benchmark.scripts.<group>.<command>`. Run the
published replay files directly with their respective historical interpreters.

## 1. Clone and Install

```powershell
git clone git@gitlab.oit.duke.edu:san53/3w-oil-well-fault-detection.git 3w-oil-well-fault-detection
cd 3w-oil-well-fault-detection
py -3.12 -m venv .venv
$modern = './.venv/Scripts/python.exe'
& $modern -m pip install -r requirements.txt
& $modern -m pip check
```

## 2. Download and Extract the Frozen 3W Source

Fetch the exact revision into the ignored `external/` directory:

```powershell
New-Item -ItemType Directory -Force external/3w_dataset | Out-Null
$source = Get-Content benchmark/configs/3w_source.json -Raw | ConvertFrom-Json
git init external/3w_dataset
git -C external/3w_dataset fetch --depth 1 $source.repository $source.commit
git -C external/3w_dataset checkout --detach FETCH_HEAD
if ((git -C external/3w_dataset rev-parse HEAD) -ne $source.commit) {
    throw '3W revision differs from benchmark/configs/3w_source.json'
}
foreach ($volume in $source.archive_volumes) {
    $actual = (Get-FileHash -Algorithm SHA256 "external/3w_dataset/$($volume.path)").Hash
    if ($actual -ne $volume.sha256) { throw "Unexpected archive hash for $($volume.path)" }
}
```

Extract the 52 real candidate recordings. A successful run prints
`candidate_instances=52` and `eligible_instances=36`.

```powershell
& $modern -m benchmark.scripts.data.prepare_dataset external/3w_dataset/data/data.7z
& $modern -m benchmark.scripts.data.audit_dataset data/raw/3w-benchmark2/data
```

Raw data are ignored by Git. The extraction command accepts the archive
prefix `data.7z` and reads the four numbered volumes.

## 3. Replay the Authors' Notebook on Python 3.6.8

Start from a full **Python 3.6.8** installation registered with the
Windows Python launcher. The replay uses the
[legacy dependency lock](benchmark/configs/3w_benchmark2_legacy_requirements.txt).

```powershell
$legacy = 'external/3w-benchmark2-legacy'
if ((py -3.6 --version) -ne 'Python 3.6.8') { throw 'The exact replay requires Python 3.6.8' }
py -3.6 -m venv "$legacy/python36-replay"
$replay = "./$legacy/python36-replay/Scripts/python.exe"
& $replay -m pip install "pip==21.3.1"
& $replay -m pip install -r benchmark/configs/3w_benchmark2_legacy_requirements.txt
& $replay -m pip check
```

Copy the notebook from the pinned revision and download the historical
STAC statistics module.

```powershell
New-Item -ItemType Directory -Force "$legacy/downloads","$legacy/stac" | Out-Null
Copy-Item external/3w_dataset/demo_2_benchmark_anomaly_detection.ipynb "$legacy/downloads/"
Invoke-WebRequest `
  -Uri 'https://raw.githubusercontent.com/citiususc/stac/afb5889c1952b52f27f78baf2061320ca075aa18/stac/nonparametric_tests.py' `
  -OutFile "$legacy/stac/nonparametric_tests.py"
& $replay benchmark/replays/replay_vargas.py
```

The runner verifies both source checksums. It compares the eligibility counts,
feature calculators, six mean and sample-standard-deviation pairs, every
window prediction, and the Friedman and Holm tests against the saved notebook.
It writes `summary.json`, `scores_by_instance.csv`,
`predictions_by_window.csv`, and `isolation_forest_scores.csv` under
`runs/3w-benchmark2-legacy/`.

## 4. Run the Flagship

```powershell
& $modern -m benchmark.scripts.models.run_flagship data/raw/3w-benchmark2/data --device cpu
```

The runner reads the published control predictions from step 3 and the
[frozen configuration](benchmark/configs/3w_main_model.json). The expected result
is 378 of 432 correct with 18 false alarms. Find all decisions and
metrics in `runs/3w-main-model/`. To reproduce the recorded GPU fit, use
`--device cuda` with CUDA-enabled PyTorch. That run writes to
`runs/3w-main-model-cuda/`.

A clean checkout reproduced the flagship result from all 2,592 matching
Python 3.6.8 replay decisions.

## Reproduce the Flagship Ablation (Optional)

From the same 3W archive, extract the simulated candidates and then
run the study after completing steps 3 and 4. The runner verifies the
eligible simulation fingerprint and all 432 flagship decisions before
reporting the matched configurations.

```powershell
& $modern -m benchmark.scripts.data.prepare_dataset external/3w_dataset/data/data.7z --simulated
& $modern -m benchmark.scripts.models.run_flagship data/raw/3w-benchmark2/data --device cpu --config benchmark/configs/3w_short_window_reference.json --output runs/3w-short-window-reference
& $modern -m benchmark.scripts.studies.flagship_ablation data/raw/3w-benchmark2/data data/raw/3w-benchmark2-simulated/data
```

Outputs go to `runs/3w-flagship-ablation/`. The
[ablation report](research/results/3w_flagship_ablation.md) explains each control
and lists the 24 configurations.

## Regenerate the Demo

Open `demo/index.html` directly in a browser. The checked-in
`demo/benchmark_data.js` works offline and includes six project models
and both published replays. The tuned four-model ensemble uses the
[saved score trace](research/results/3w_ensemble_cutoff_scores.csv) and the
108-window test subset from the validation cutoff study. The iteration tables
read historical results directly from the saved study reports. The
interactive ablation reuses the study code with the final screen settings
on the 432 real test windows and verifies every flagship decision.

```powershell
& $modern -m benchmark.scripts.reporting.build_demo data/raw/3w-benchmark2/data
```

To rebuild the export, run the legacy replay, the flagship, and the
[CUDA comparison](#train-the-project-models-on-cuda). The exporter checks
window IDs, labels, and recorded results. The browser evaluates the
exported predictions locally.

### Reproduce the Fernandes LOF result

After the flagship run, use a separate Python 3.8.11 environment.
The [replay manifest](benchmark/configs/3w_fernandes_reference.json) pins the two
downloads. The [runner](benchmark/replays/replay_fernandes.py) verifies all 36
published recording scores before writing the prediction file.

```powershell
py -3.8 -m venv external/3w-fernandes-replay
$fernandes = './external/3w-fernandes-replay/Scripts/python.exe'
& $fernandes -m pip install -r benchmark/configs/3w_fernandes_replay_requirements.txt
$source = Get-Content benchmark/configs/3w_fernandes_reference.json -Raw | ConvertFrom-Json
$notebookUrl = $source.notebook.Replace('github.com', 'raw.githubusercontent.com').Replace('/blob/', '/')
$scoresUrl = $source.published_scores.Replace('github.com', 'raw.githubusercontent.com').Replace('/blob/', '/')
Invoke-WebRequest -Uri $notebookUrl -OutFile external/3w-fernandes-replay/fernandes.ipynb
Invoke-WebRequest -Uri $scoresUrl -OutFile external/3w-fernandes-replay/published_scores.csv
& $fernandes benchmark/replays/replay_fernandes.py data/raw/3w-benchmark2/data `
    --notebook external/3w-fernandes-replay/fernandes.ipynb `
    --scores external/3w-fernandes-replay/published_scores.csv `
    --control runs/3w-main-model/predictions_by_window.csv
```

The [checked-in predictions](research/results/3w_fernandes_lof_predictions.csv)
are sufficient for regenerating the demo on the modern environment.

## Supporting Experiments

The [model inventory](research/results/3w_model_inventory.md) explains each
retained experiment's purpose. To run the standalone neural comparison
and regenerate its learning curves after the legacy replay, use:

```powershell
& $modern -m benchmark.scripts.models.compare_architectures data/raw/3w-benchmark2/data --device cpu
& $modern -m benchmark.scripts.reporting.plot_training_curves
```

The comparison writes predictions and training history to
`runs/3w-benchmark2-comparison/`. Experiments that only need the
original published control read `runs/3w-benchmark2-legacy/`.

### Train the project models on CUDA

The comparison and flagship commands automatically use CUDA when available.
On an NVIDIA GPU with CUDA-enabled PyTorch, run:

```powershell
& $modern -m benchmark.scripts.models.compare_architectures data/raw/3w-benchmark2/data --device cuda
& $modern -m benchmark.scripts.models.run_flagship data/raw/3w-benchmark2/data --device cuda
& $modern -m benchmark.scripts.reporting.summarize_cuda_training
& $modern -m benchmark.scripts.reporting.build_metric_inventory
& $modern -m benchmark.scripts.reporting.build_demo data/raw/3w-benchmark2/data
```

CUDA predictions and fit histories go to the corresponding `-cuda` run directories.
The summary verifies GPU fitting and records all six project outputs on the same
432 windows. The recorded GPU environment used PyTorch 2.5.1+cu124 and an RTX 3060.
The published notebook replays use their original CPU implementations.

### Reproduce single-window latency

After the CUDA runs and both notebook setups, create the output folder:

```powershell
New-Item -ItemType Directory -Force runs/3w-prediction-latency | Out-Null
```

Repeat the replay commands
with `--latency-output runs/3w-prediction-latency/vargas.csv` for Vargas and
`--latency-output runs/3w-prediction-latency/fernandes.csv` for Fernandes.
Keep the data root and pinned notebook inputs from their replay steps.
Run the timed commands separately to avoid contention.

```powershell
& $modern -m benchmark.scripts.studies.prediction_latency data/raw/3w-benchmark2/data
& $modern -m benchmark.scripts.reporting.build_demo data/raw/3w-benchmark2/data
```

The study checks every timed alarm decision against the corresponding
benchmark run. It saves individual measurements under
`runs/3w-prediction-latency/` and exports the eight medians to
[`research/results/3w_prediction_latency.json`](research/results/3w_prediction_latency.json).

### Reproduce the screen tuning grid

After extracting the simulations and replaying the original real benchmark:

```powershell
& $modern -m benchmark.scripts.studies.flagship_screen_validation calibrate data/raw/3w-benchmark2-simulated/data
& $modern -m benchmark.scripts.studies.flagship_screen_validation evaluate data/raw/3w-benchmark2/data
```

The first command saves the nine candidates, the 107 validation recording
IDs, and the selected settings in `runs/3w-main-validation/frozen.json`.
The second command uses those settings on the 432 real windows and writes
`summary.json` in the same directory. The explorer reads the checked-in
[validation summary](research/results/3w_main_validation.json).

### Reproduce score-ranking metrics

The Vargas replay writes `isolation_forest_scores.csv`. Repeat the
Fernandes replay with `--score-output runs/3w-score-ranking/fernandes-scores.csv`
to capture the LOF scores. After running both replays and the CUDA models:

```powershell
& $modern -m benchmark.scripts.studies.score_ranking
```

The study verifies that the continuous scores reproduce the saved alarm
decisions at their original cutoffs. It calculates ROC AUC and average
precision per recording, then averages each metric across all 36.
It also averages the recording-level ROC curves and checks that the
area under the averaged curve equals the reported AUC.

### Reproduce training-size learning curves

Repeat the published replay commands with
`--learning-curve-output runs/3w-training-size-curves/vargas.csv` and
`--learning-curve-output runs/3w-training-size-curves/fernandes.csv`,
respectively. Then run the project refits:

```powershell
& $modern -m benchmark.scripts.studies.training_size data/raw/3w-benchmark2/data
```

The experiment adds normal training windows in the same order for every
recording, starting with the first, middle, and last window. At 3, 5, 7,
and 9 windows it fits preprocessing and the detector using that subset
and scores all 432 real test windows. The nine-window point uses the
verified benchmark fit. [Measured curves](research/results/3w_training_size_curves.json)

## Submission Files

| Purpose | Checked-in files | Generated locally |
| --- | --- | --- |
| Reproduce the Vargas paper | [Data manifest](benchmark/configs/3w_source.json), [legacy lock](benchmark/configs/3w_benchmark2_legacy_requirements.txt), and [Vargas replay](benchmark/replays/replay_vargas.py) | Verified 2,592 window decisions from the original benchmark |
| Reproduce the Fernandes paper | [Replay manifest](benchmark/configs/3w_fernandes_reference.json), [dependency lock](benchmark/configs/3w_fernandes_replay_requirements.txt), and [Fernandes replay](benchmark/replays/replay_fernandes.py) | Verified all 36 published LOF recording scores and aligned 432 window decisions |
| Run the flagship | [Frozen settings](benchmark/configs/3w_main_model.json), [runner](benchmark/scripts/models/run_flagship.py), and [detector code](benchmark/src/process_sentinel/three_w) | Flagship predictions and summary |
| Inspect and record the demo | [Benchmark explorer](demo/index.html), [exporter](benchmark/scripts/reporting/build_demo.py), and [recording guide](demo/3W_VIDEO_OUTLINES.md) | The exporter can regenerate the checked-in browser data |
| Review the evaluation | [Report](research/3W_REPORT.pdf), [LaTeX source](research/3W_REPORT.tex), [metric inventory](research/results/3w_all_model_metrics.md), and [study evidence](research/3W_CLAIM_AUDIT.md) | Optional reruns of the reported comparisons |

The full metric inventory can be regenerated from the legacy, flagship,
and standalone comparison traces with
`python -m benchmark.scripts.reporting.build_metric_inventory`. It reads the other recorded
study summaries from `research/results/`. Raw sensor archives, virtual environments,
and local run outputs stay outside the Git submission.
