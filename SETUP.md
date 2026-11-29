# Setup

## Requirements

- Windows PowerShell or an equivalent shell
- Git
- Python 3.14
- Enough free space for the 314 MB source archive and 122 MB selective extract

## Install

```powershell
git clone <process-sentinel-repository-url>
cd process-sentinel
git switch 3w-benchmark
py -3.14 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Download the Frozen 3W Source

Clone outside this repository's tracked files:

```powershell
git clone --depth 1 https://github.com/ricardovvargas/3w_dataset.git external/3w_dataset
git -C external/3w_dataset checkout 507442cd550cd5dfcb42948c693b20bd4bac116b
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

## Run the Published Protocol

```powershell
python scripts/run_3w_benchmark2.py data/raw/3w-benchmark2/data `
  --json-out reports/3w_benchmark2.json `
  --csv-out reports/3w_benchmark2_rows.csv `
  --classifier-jobs 1 `
  --validate-reference
```

The result files are written before reference validation. At this checkpoint,
validation intentionally reports the documented modern-versus-legacy numerical
gap. Do not describe the run as an exact reproduction until validation passes.
