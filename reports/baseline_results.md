# Baseline Experiment Results

**Qualification status:** `no_candidate_qualified`
**Qualified development candidate:** `none`
**Development leader:** `sensor_zscore`

The locked audit partition was not loaded or scored.

## Data Contract

| Partition | Runs | Operating points | Rows | Anomalous runs |
|---|---:|---:|---:|---:|
| `calibration_normal` | 4 | 4 | 27,260 | 0 |
| `development_test` | 31 | 13 | 174,365 | 20 |
| `fit_normal` | 20 | 19 | 142,072 | 0 |
| `locked_test` | 32 | 14 | 221,347 | 26 |
| `validation_normal` | 4 | 3 | 20,112 | 0 |

## Development Comparison

| Model | Components | Validation FPR | AUPRC | Point F1 | Event recall | EDF | False alarms / 10k nominal |
|---|---:|---:|---:|---:|---:|---:|---:|
| `sensor_zscore` | - | 0.0540 | 0.3127 | 0.2621 | 0.7097 | 0.2273 | 409.03 |
| `pca_90` | 6 | 0.2065 | 0.2393 | 0.2399 | 0.6452 | 0.3000 | 654.60 |
| `pca_95` | 8 | 0.1966 | 0.2372 | 0.2535 | 0.6774 | 0.2857 | 659.58 |
| `pca_99` | 10 | 0.0789 | 0.2285 | 0.2329 | 0.1935 | 0.1667 | 40.71 |

## Selection Rule

Candidates first must keep validation-normal point false-positive rate at or below 0.02. Feasible models are ordered by event recall, early-detection frequency, AUPRC, and then lower false-alarm burden. If none pass, the report names only an unqualified development leader. This is a development decision only; no replacement or final claim is based on the locked audit set.

## Figures

- `reports/figures/baseline_precision_recall.png`
- `reports/figures/baseline_score_distributions.png`
