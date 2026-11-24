# Calibrated Score Ensemble

## Method

Each base detector's continuous score is converted to negative log10 nominal tail probability using only calibration runs. This makes z-score, reconstruction, prediction, and Mahalanobis scores comparable without labels. The search evaluates mean and maximum aggregation for every two-to-five-model subset. Five grouped operating-point folds select configurations and provide out-of-fold predictions.

## Cross-Validated Result

| Metric | Ensemble |
|---|---:|
| AUPRC | 0.3130 |
| Point F1 | 0.2967 |
| Event recall | 0.7419 |
| EDF | 0.3043 |
| ALARM/event | -10.9603 |

## Base Comparison

| Model | AUPRC | Point F1 | Event recall |
|---|---:|---:|---:|
| `zscore` | 0.3127 | 0.2621 | 0.7097 |
| `pca` | 0.2836 | 0.3264 | 0.6452 |
| `autoencoder` | 0.3211 | 0.2589 | 0.6452 |
| `transformer` | 0.2218 | 0.1960 | 0.8065 |
| `sequence` | 0.3196 | 0.3385 | 0.8710 |

## Selection

- Configuration: `mean__autoencoder_zscore`
- Members: autoencoder, zscore
- Aggregation: mean
- Validation FPR: 0.0488
- Promotion status: rejected

The ensemble is promoted only if out-of-fold AUPRC beats every base model and the selected configuration meets the 2% validation-FPR ceiling. The locked test partition was not loaded or scored.
