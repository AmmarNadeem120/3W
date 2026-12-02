# Train/test overlap audit and Claim 7 validation

The main benchmark reproduces Vargas and Fernandes on the original 432 test
windows with their published sampler. This audit checks where that sampler
lets fitting and test windows share readings, repeats the comparison with the
overlap removed, and documents the overlap-free cutoff tuning behind Claim 7.

## Original 432-window benchmark

I checked the raw row positions selected by both authors' released notebook
samplers. They agreed on the training and test positions for all 36 real
recordings. Sixteen normal test windows in 13 recordings shared readings with
the local fit. The largest overlap was 107 of 180 readings, in the first
normal test window of `2/WELL-00011_20140515110134.csv`. The ninth fitting
window used zero-based rows 588–767 and evaluation used rows 661–840.
The shared timestamps run from 11:12:35 through 11:14:21 on May 15, 2014.
An independent check used the raw CSV and saved test boundaries. Both notebook
replays also returned the same SHA-256 for the original row positions and labels,
`cba8b372826a757a995cdebca1f010599e93e649b1382d8e831a603c741a3efd`.
All fitting windows contained normal labels, and every affected test window was normal.
The project sampler produced the same digest as both notebooks across
all 324 healthy fitting windows and 432 scored windows. The default
ensemble and the four standalone models use those same windows. Each
detector fits a separate model to each scored recording and uses its
own scoring and alarm rule.
[Pinned Vargas notebook](https://github.com/ricardovvargas/3w_dataset/blob/507442cd550cd5dfcb42948c693b20bd4bac116b/demo_2_benchmark_anomaly_detection.ipynb) ·
[Pinned Fernandes notebook](https://github.com/wanderfernandesjunior/mestrado/blob/265efc54dd79a53677def8b32bd3959b494cc78c/%5BMestrado%5D%202.0%20Experimentos%20usando%20inst%C3%A2ncias%20reais%20%28sklearn%29%20com%20tsfresh.ipynb) ·
[Affected windows](results/sampler_overlap/predictions.csv)

### Alarm cutoff selection

Vargas used Isolation Forest with `contamination=0` and
`behaviour='new'`. In the replay's scikit-learn version, the cutoff is
the lowest signed score on the nine healthy fitting windows from the
recording. A new score below that cutoff raises an alarm. The released
Benchmark 2 notebook runs on real recordings and contains no simulated
cutoff selection.
[Pinned Vargas notebook](https://github.com/ricardovvargas/3w_dataset/blob/507442cd550cd5dfcb42948c693b20bd4bac116b/demo_2_benchmark_anomaly_detection.ipynb) ·
[Legacy Isolation Forest decision rule](https://scikit-learn.org/0.20/modules/generated/sklearn.ensemble.IsolationForest.html)

Fernandes tried 64 LOF configurations on simulations, varying the neighbor
count, distance metric, and contamination setting. The simulated notebook
lists the Euclidean configuration with 20 requested neighbors and
`contamination='auto'` among the best by mean micro-F1. The real notebook
uses that configuration. The library uses eight effective neighbors when
fitted on nine windows and raises an alarm when its signed LOF score falls
below the built-in offset of `-1.5`.
[Pinned Fernandes simulation notebook](https://github.com/wanderfernandesjunior/mestrado/blob/265efc54dd79a53677def8b32bd3959b494cc78c/%5BMestrado%5D%201.0%20Experimentos%20usando%20inst%C3%A2ncias%20simuladas%20%28sklearn%29%20com%20tsfresh.ipynb) ·
[Fernandes paper](https://link.springer.com/article/10.1007/s13202-023-01710-6) ·
[LOF decision rule](https://scikit-learn.org/0.24/modules/generated/sklearn.neighbors.LocalOutlierFactor.html)

The notebook's saved output lists the same 426 eligible simulated CSV
paths as Claim 7. All raw files match the authors' Git blobs after
normalizing line endings. Both samplers produced the same ordered scoring
rows and labels for all 5,112 simulated windows, with SHA-256
`ae8820a67e983dae24c23deefd5477fd2a137fede8e7c77d9e6c90ceee7bd667`.
The clean Claim 7 run kept those scoring windows and moved the healthy
fitting windows earlier where they overlapped.
It selected a single ensemble cutoff multiplier under a 5% validation
false-alarm limit. The published real-window comparison uses each method's
own alarm rule. The matched cutoff audit below applies the same simulated
windows, fitting protocol, and selection rule to all three detectors.
[Claim 7 validation scores](results/ensemble_overlap/validation_scores.csv) ·
[Frozen cutoff](results/ensemble_overlap/validation_policy.json)

### Refit with disjoint windows from the same recording

The rerun kept all 432 test windows and nine healthy fitting windows per
recording. For the 13 affected recordings, it spaced the fitting windows from
the original first start to the latest start that ends before any test
reading. The scaler and detector were refitted from those nine windows
using the original algorithms and decision rules. The original fit replay
matched all 1,296 recorded decisions across the three methods.
The feature tables passed to each notebook's test imputation routine
contained zero nonfinite values in both runs, so that routine replaced no
test feature values in these replays.

| Detector | Original mean micro-F1 | Separated mean micro-F1 | Faults caught, original → separated | False alarms, original → separated |
| --- | ---: | ---: | ---: | ---: |
| Vargas Isolation Forest | 72.69% | 70.37% | 154 → 151 | 56 → 63 |
| Fernandes LOF | 87.04% | 85.65% | 198 → 199 | 38 → 45 |
| Cross-sensor ridge | 87.50% | 87.04% | 180 → 186 | 18 → 26 |
| Four-model ensemble, default cutoff | 62.50% | 61.81% | 213 → 212 | 159 → 161 |

Ridge kept the highest mean micro-F1 and the lowest false-positive rate
after separation (12.04% vs. 20.83% for Fernandes and 29.17% for Vargas).
Fernandes caught the most fault windows. This measures sensitivity to using
earlier, disjoint fitting windows. Each fit still uses healthy history from
its own recording. The ensemble used the same replacement windows as the
paper and ridge refits. Claim 7 changed only the ensemble cutoff on the
overlap-removed scores, reaching 300 of 432 correct (69.44%) with one false
alarm and 85 fault windows caught.
[Paper audit code](../../src/validation/audit_sampler_overlap.py) ·
[Ridge audit code](../../src/validation/flagship_overlap.py) ·
[Ensemble cutoff results](results/ensemble_overlap/test_summary.json) ·
[Results](results/sampler_overlap/summary.json) · [Window decisions](results/sampler_overlap/predictions.csv)

## Matched cutoff audit

Run `reproduce.bat -FullAudit` to repeat this supplemental comparison along with
the explorer's experiments. Use `-Resume -FullAudit` after a completed explorer run.

Vargas Isolation Forest, Fernandes LOF, and the four-model ensemble each fit
on nine healthy windows from the recording they score. The audit verified
that the three fits started on the same raw rows and that all scored window
boundaries and labels agreed. Fitting ended before scoring in every recording.
The simulated and real cohorts shared zero files. The historical feature
imputation checks found only finite values in the matched runs.
[Cohort split check](results/ensemble_overlap/raw_split_check.json)

For each model, an anomaly score is expressed relative to its native cutoff.
A ratio above 1 raises an alarm under the native rule. Calibration keeps
model settings fixed and tries every score boundary on 5,112 windows
from 426 simulations. It maximizes correct decisions while allowing at
most 127 false alarms in 2,556 normal windows (5%). Ties favor fewer false
alarms and then higher fault F1. The selected multipliers were frozen
before applying them to the 432 real windows.
[Historical scoring code](../../src/validation/audit_sampler_overlap.py) ·
[Calibration and evaluation code](../../src/validation/matched_cutoffs.py) ·
[Frozen policies](results/matched_cutoffs/validation_policy.json)

| Detector | Cutoffs tried | Validation correct / 5,112 | Validation faults caught / 2,556 | Validation false alarms / 2,556 |
| --- | ---: | ---: | ---: | ---: |
| Vargas Isolation Forest | 918 | 2,870 | 436 | 122 |
| Fernandes LOF | 3,135 | 4,512 | 2,076 | 120 |
| Four-model ensemble | 3,197 | 4,715 | 2,250 | 91 |

| Detector | Real mean micro-F1, native → tuned | Faults caught, native → tuned | False alarms, native → tuned |
| --- | ---: | ---: | ---: |
| Vargas Isolation Forest | 70.37% → 69.91% | 151 → 109 | 63 → 23 |
| Fernandes LOF | 85.65% → 61.34% | 199 → 50 | 45 → 1 |
| Four-model ensemble | 61.81% → 69.44% | 212 → 85 | 161 → 1 |

All three tuned cutoffs reduced real false alarms and missed more fault
windows. At one false alarm each, the tuned ensemble caught 35 more fault
windows than tuned LOF. Tuned Vargas made the most correct decisions among
the three tuned models (302 vs. 300 for the ensemble), with 23 false alarms.
Its 10.65% real false-positive rate illustrates that the 5% cap applies to
the simulations used for cutoff selection. Native Fernandes made the most
correct decisions overall in this audit.
[Real test summary](results/matched_cutoffs/test_summary.json) ·
[Paired decisions](results/matched_cutoffs/test_predictions.csv)

## Verify overlap in the authors' notebooks

Run from the repository root after following the
[historical notebook setup](../../SETUP.md). These commands use the pinned
notebooks and verify their checksums before running them.

```powershell
$real = 'data/raw/3w-benchmark2/data'
$audit = 'src/validation'
$legacy = 'external/3w-benchmark2-legacy'
$replay = "$legacy/python36-replay/python.exe"
$fernandes = 'external/3w-fernandes-replay/python.exe'
$modern = '.venv/Scripts/python.exe'
$env:PYTHONPATH = 'src'
& $replay "$audit/audit_sampler_overlap.py" vargas "$legacy/downloads/demo_2_benchmark_anomaly_detection.ipynb" $real runs/3w-sampler-overlap/vargas.csv
& $fernandes "$audit/audit_sampler_overlap.py" fernandes external/3w-fernandes-replay/fernandes.ipynb $real runs/3w-sampler-overlap/fernandes.csv
& $modern -m src.validation.flagship_overlap $real runs/3w-main-model-cuda/predictions_by_window.csv
& $modern -m src.validation.summarize_overlap
```

Both pinned notebooks selected the same ordered raw rows and labels
on all 432 evaluation windows. Sixteen normal test windows from 13
recordings reused readings from fitting. The largest overlap was 107 of
180 readings. No fault test window shared a fitting reading.
[Example timestamps and original row digest](#original-432-window-benchmark)

## Reproduce Claim 7

The split check confirms the fitting windows precede the scored windows in all 462
recordings and that the two cohorts share no files. Calibration fits and scores the 426
simulated recordings only and freezes the cutoff multiplier. Evaluation applies it to the
432 real windows under both fitting protocols. [`src/reproduce.ps1`](../../src/reproduce.ps1)
runs these after the CUDA neural comparison; the individual commands are:

```powershell
$claim7 = 'runs/3w-claim-7'
& $modern -m src.validation.ensemble_overlap split-check data/raw/3w-benchmark2-simulated/data data/raw/3w-benchmark2/data --output $claim7
& $modern -m src.validation.ensemble_overlap calibrate data/raw/3w-benchmark2-simulated/data --output $claim7
& $modern -m src.validation.ensemble_overlap evaluate data/raw/3w-benchmark2/data --output $claim7
```
