# Setup

## Requirements

- Windows PowerShell or an equivalent shell
- Git
- Python 3.12 for the project runs
- Enough free space for the 314 MB source archive and 122 MB selective extract

## Install

```powershell
git clone <process-sentinel-repository-url>
cd process-sentinel
git switch 3w-benchmark
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Download the Frozen 3W Source

Fetch the exact revision into the ignored `external/` directory:

```powershell
git init external/3w_dataset
git -C external/3w_dataset fetch --depth 1 https://github.com/ricardovvargas/3w_dataset.git 507442cd550cd5dfcb42948c693b20bd4bac116b
git -C external/3w_dataset checkout --detach FETCH_HEAD
```

Verify the commit and archive hashes against `configs/3w_source.json`.

## Extract Benchmark 2

The setup command reads the multipart `data.7z.001` through `.004` archive and
extracts only the 52 real instances used by Benchmark 2:

```powershell
python scripts/setup_3w_data.py external/3w_dataset/data/data.7z
```

It is safe to resume the command after an interruption. A successful run prints:

```text
candidate_instances=52
eligible_instances=36
```

Raw data are ignored by Git.

## Verify

```powershell
python -m pytest -q
python scripts/audit_3w_data.py data/raw/3w-benchmark2/data
```

## Replay the Authors' Notebook on Python 3.6.8

This replay runs the downloaded notebook's code cells as a headless Python
program. Use an isolated Python **3.6.8** interpreter and the
[legacy dependency lock](configs/3w_benchmark2_legacy_requirements.txt).
For example, create a virtual environment with a full 3.6.8 installation:

```powershell
$legacy = 'external/3w-benchmark2-legacy'
py -3.6 -m venv "$legacy/python36-replay"
$python = "$legacy/python36-replay/Scripts/python.exe"
& $python --version
& $python -m pip install "pip==21.3.1"
& $python -m pip install -r configs/3w_benchmark2_legacy_requirements.txt
& $python -m pip check
```

The existing portable Windows setup uses
`external/3w-benchmark2-legacy/python36-replay/python.exe` as the interpreter.
On Linux, use the equivalent Python 3.6.8 environment executable and
`python -m pip` with the same lock.

After extracting the data, copy the notebook from the pinned revision and
download the public historical STAC statistics module:

```powershell
New-Item -ItemType Directory -Force "$legacy/downloads","$legacy/stac" | Out-Null
Copy-Item external/3w_dataset/demo_2_benchmark_anomaly_detection.ipynb "$legacy/downloads/"
Invoke-WebRequest `
  -Uri 'https://raw.githubusercontent.com/citiususc/stac/afb5889c1952b52f27f78baf2061320ca075aa18/stac/nonparametric_tests.py' `
  -OutFile "$legacy/stac/nonparametric_tests.py"
& $python scripts/replay_3w_benchmark2_legacy.py
```

The runner verifies both source checksums. It compares the eligibility counts,
feature calculators, six mean and sample-standard-deviation pairs, every
window prediction, and the Friedman and Holm tests against the saved notebook.
It writes `summary.json`, `scores_by_instance.csv`,
`predictions_by_window.csv`, and `isolation_forest_scores.csv` under
`runs/3w-benchmark2-legacy/`.
