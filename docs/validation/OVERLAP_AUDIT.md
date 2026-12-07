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

### Published alarm rules

Vargas used Isolation Forest with `contamination=0` and
`behaviour='new'`. In the replay's scikit-learn version, the cutoff is
the lowest signed score on the nine healthy fitting windows from the
recording. A new score below that cutoff raises an alarm. The released
Benchmark 2 notebook runs on real recordings and contains no simulated
cutoff selection.
[Pinned Vargas notebook](https://github.com/ricardovvargas/3w_dataset/blob/507442cd550cd5dfcb42948c693b20bd4bac116b/demo_2_benchmark_anomaly_detection.ipynb) ·
[Legacy Isolation Forest decision rule](https://scikit-learn.org/0.20/modules/generated/sklearn.ensemble.IsolationForest.html)

Fernandes's real-data notebook uses Euclidean distance, 20 requested neighbors,
and `contamination='auto'`. The library uses eight effective neighbors when
fitted on nine windows and raises an alarm when its signed LOF score falls
below the built-in offset of `-1.5`.
[Pinned Fernandes notebook](https://github.com/wanderfernandesjunior/mestrado/blob/265efc54dd79a53677def8b32bd3959b494cc78c/%5BMestrado%5D%202.0%20Experimentos%20usando%20inst%C3%A2ncias%20reais%20%28sklearn%29%20com%20tsfresh.ipynb) ·
[Fernandes paper](https://link.springer.com/article/10.1007/s13202-023-01710-6) ·
[LOF decision rule](https://scikit-learn.org/0.24/modules/generated/sklearn.neighbors.LocalOutlierFactor.html)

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
| Four-model log average, default cutoff | 62.96% | 62.50% | 212 → 212 | 156 → 158 |
| Four-model log average, tuned cutoff | 81.02% | 80.09% | 139 → 139 | 5 → 9 |

Ridge kept the highest mean micro-F1 after separation. Its false-positive
rate was 12.04%, compared with 20.83% for Fernandes and 29.17% for Vargas.
Fernandes caught the most fault windows. This measures sensitivity to using
earlier, disjoint fitting windows. Each fit still uses healthy history from
its own recording. The ensemble used the same replacement windows as the
paper and ridge refits. Claim 7 changed only the ensemble cutoff on the
overlap-removed scores, reaching 346 of 432 correct (80.09%) with nine
false alarms and 139 fault windows caught.
[Paper audit code](../../src/validation/audit_sampler_overlap.py) ·
[Ridge audit code](../../src/validation/flagship_overlap.py) ·
[Ensemble cutoff results](results/ensemble_overlap/test_summary.json) ·
[Results](results/sampler_overlap/summary.json) · [Window decisions](results/sampler_overlap/predictions.csv)

The explorer's **Fitting protocol** selector also supports PCA, the denoising autoencoder,
the LSTM, and the Transformer. Their overlap-removed decisions come from the same CUDA
refits used to rescore the ensemble. Each standalone model retains its own cutoff rule.
[Benchmark explorer](../explorer/index.html) · [Standalone and ensemble window decisions](results/ensemble_overlap/test_predictions.csv)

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

Claim 7 varies one hyperparameter, the four-model log-average ensemble's alarm cutoff multiplier.
The split check confirms the fitting windows precede the scored windows in all
462 recordings and that the two cohorts share no files. The sweep compares 3,197
cutoff values on 5,112 windows from 426 simulated recordings and freezes the selected
value before applying it to the 432 real windows. The ensemble's architecture and weights
are fixed. Candidate 672 makes the most correct decisions, 4,699 of 5,112, across the entire sweep.
Its cutoff is about 5.65 times the largest healthy fitting score. The explorer marks 5% false alarms for reference.
[Validation scores](results/ensemble_overlap/validation_scores.csv) ·
[Frozen cutoff](results/ensemble_overlap/validation_policy.json)

[`src/reproduce.ps1`](../../src/reproduce.ps1) runs these steps after the CUDA neural comparison.

```powershell
$claim7 = 'runs/3w-claim-7'
& $modern -m src.validation.ensemble_overlap split-check data/raw/3w-benchmark2-simulated/data data/raw/3w-benchmark2/data --output $claim7
& $modern -m src.validation.ensemble_overlap calibrate data/raw/3w-benchmark2-simulated/data --output $claim7
& $modern -m src.validation.ensemble_overlap evaluate data/raw/3w-benchmark2/data --output $claim7
```
