# ProcessSentinel 3W

## What It Does

This branch rebuilds ProcessSentinel around Petrobras's public 3W oil-well
sensor dataset. The first milestone reproduces the 2019 paper's Benchmark 2
anomaly-detection experiment exactly. The planned extension evaluates a causal
Temporal Convolutional Network (TCN) on physical wells that are held out from
model and threshold selection.

This is a backend-only scientific checkpoint. It intentionally contains no web
application.

## Current Status

- Official frozen source pinned to commit
  `507442cd550cd5dfcb42948c693b20bd4bac116b`.
- Selective extraction verifies 52 real candidates, 36 eligible instances, and
  16 excluded instances across 15 physical wells.
- The exact sampling, preprocessing, six paper models, and metric semantics are
  implemented and tested.
- The modern compatibility run reaches Isolation Forest micro-F1
  `0.708333 +/- 0.175368`; the saved Python 3.6.8 notebook reports
  `0.726852 +/- 0.182151`.
- The remaining reproduction task is isolated to historical estimator and/or
  tsfresh behavior. No published-result claim is made yet.
- A parameter-matched, causal dual-scale TCN and two-factor component ablation
  skeleton are implemented and unit tested, but not trained or evaluated.

See [`reports/3w_benchmark2.md`](reports/3w_benchmark2.md) for the compatibility
result and [`docs/HANDOFF.md`](docs/HANDOFF.md) for the next task.

## Scientific Boundary

There are two separate protocols:

1. **Published reproduction:** per-instance training and testing exactly as in
   the authors' notebook, with no tuning.
2. **Course extension:** grouped development, validation, and locked testing by
   physical well. Every new model will be compared with an Isolation Forest
   rerun under that same extension protocol.

Numbers from these protocols are never mixed into a direct comparison.

## Quick Start

Follow [`SETUP.md`](SETUP.md), then run:

```powershell
py -3.14 -m pytest -q
py -3.14 scripts/audit_3w_data.py data/raw/3w-benchmark2/data
py -3.14 scripts/run_3w_benchmark2.py data/raw/3w-benchmark2/data --validate-reference
```

The final command currently exits with a reference mismatch by design while
still writing its JSON and CSV diagnostics.

## Evidence Map

- Source provenance: [`configs/3w_source.json`](configs/3w_source.json)
- Scientific and rubric plan: [`docs/3W_SCIENTIFIC_PLAN.md`](docs/3W_SCIENTIFIC_PLAN.md)
- Data-quality audit: [`reports/3w_data_audit.md`](reports/3w_data_audit.md)
- Reproduction status: [`reports/3w_benchmark2.md`](reports/3w_benchmark2.md)
- Reproduction implementation: `src/process_sentinel/three_w/reproduction.py`
- Exact sampler: `src/process_sentinel/three_w/sampling.py`
- TCN architecture: `src/process_sentinel/three_w/tcn.py`
- Focused tests: `tests/test_three_w_*.py`

## Branch Isolation

The earlier project remains recoverable from `main`. This branch removes its
application, models, reports, and tests from the working tree so the 3W study
can be continued or discarded independently.
