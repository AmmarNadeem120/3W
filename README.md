# ProcessSentinel 3W

## What It Does

ProcessSentinel asks whether a detector trained on normal oil-well sensor
readings can catch more faults and raise fewer false alarms than the
original 3W Benchmark 2 Isolation Forest. The model combines recent and
longer-window levels, cross-sensor ridge predictions, and a causal ridge
forecast. It checks for unusual changes between blocks of readings
before raising a borderline alarm.

## Evaluation

| Detector on the original 432 test windows | Mean micro-F1 | Faults caught / 216 | False alarms / 216 |
| --- | ---: | ---: | ---: |
| Vargas Isolation Forest, exact replay | 72.69% | 154 | 56 |
| Screened cross-sensor ridge | 87.27% | 179 | 18 |

The exact replay matched all 2,592 saved decisions across the authors'
six detectors. Both headline rows use the original training and test
windows from the same 36 recordings across 15 wells. Each model fits on
normal windows from the recording it scores. The report discusses what
this measures, the remaining onset misses, and the prepared held-out-well
extension. [Research report](docs/3W_REPORT.pdf) · [Exact replay](reports/3w_benchmark2_legacy.md)

## Quick Start

Follow the [legacy setup](SETUP.md#replay-the-authors-notebook-on-python-368),
then run the authors' notebook replay:

```powershell
& $python scripts/replay_3w_benchmark2_legacy.py
```

The replay writes the summary, per-instance metrics, and per-window comparison
under `runs/3w-benchmark2-legacy/`.

Run the main detector with the modern project environment after the
legacy replay.

```powershell
python scripts/run_3w_main_model.py data/raw/3w-benchmark2/data
```

The command reads the [frozen main settings](configs/3w_main_model.json)
and the legacy control trace. It writes its decisions and benchmark
summary under `runs/3w-main-model/`.
The screened cross-sensor ridge detector is the single flagship. The
screened PCA version serves as a matched ablation comparator.
[Flagship development and revisions](reports/3w_comprehensive_audit.md#claim-9--two-evaluation-driven-improvements)

## Evidence Map

- Source provenance: [`configs/3w_source.json`](configs/3w_source.json)
- [Research report](docs/3W_REPORT.pdf), [LaTeX source](docs/3W_REPORT.tex), and [Category 1 claim audit](docs/3W_CLAIM_AUDIT.md)
- Held-out evaluation split: [config](configs/3w_extension_split.json) and
  [audit command](scripts/audit_3w_extension_split.py)
- Data-quality audit: [`reports/3w_data_audit.md`](reports/3w_data_audit.md)
- Legacy replay: [script](scripts/replay_3w_benchmark2_legacy.py),
  [dependency lock](configs/3w_benchmark2_legacy_requirements.txt), and
  [validated summary](reports/3w_benchmark2_legacy.json)
- Sensor dynamics: [benchmark, ablation, and preprocessing audit](reports/3w_sensor_dynamics.md)
- [Model inventory and published comparisons](reports/3w_model_inventory.md)
- [Comprehensive metrics, split, and rubric audit](reports/3w_comprehensive_audit.md)
- [Metrics across all evaluated models](reports/3w_all_model_metrics.md)
- [Controlled flagship ablation](reports/3w_flagship_ablation.md)
- [Borderline alarm screening](reports/3w_borderline_alarm_screening.md)
- [Cross-sensor ridge ablation and screening refinements](reports/3w_screen_refinement.md)
- Exact sampler: `src/process_sentinel/three_w/sampling.py`
- Focused tests: `tests/test_three_w_*.py`

## Branch Isolation

The earlier project remains recoverable from `main`. This branch removes its
application, models, reports, and tests from the working tree so the 3W study
can be continued or discarded independently.
