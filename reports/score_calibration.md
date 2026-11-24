# Stage-Aware Sensor-Residual Calibration

## Method

Every model exposes a nonnegative residual contribution for each retained sensor. The calibration pipeline applies `log1p`, learns a median and interquartile scale for each sensor within normalized batch-stage bins using nominal fit runs only, clips negative excess to zero, and aggregates the evidence by mean, maximum, top-three mean, or top-five mean.

Alert thresholds come only from the separate nominal calibration partition. Configuration selection uses five-fold grouped cross-validation by operating point and must prefer candidates meeting the 2% nominal validation false-positive target.

## Cross-Validated Comparison

| Model | Raw AUPRC | Calibrated AUPRC | Raw F1 | Calibrated F1 | Raw event recall | Calibrated event recall | Raw validation FPR | Selected validation FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `zscore` | 0.3127 | 0.2802 | 0.2621 | 0.1744 | 0.7097 | 0.5806 | 0.0540 | 0.0055 |
| `pca` | 0.2836 | 0.3087 | 0.3264 | 0.2391 | 0.6452 | 0.4516 | 0.2812 | 0.3148 |
| `autoencoder` | 0.3211 | 0.3206 | 0.2589 | 0.2407 | 0.6452 | 0.6774 | 0.0478 | 0.0980 |
| `transformer` | 0.2218 | 0.1989 | 0.1960 | 0.1172 | 0.8065 | 0.6774 | 0.1749 | 0.1192 |

## Diagnostic Calibration Choices

A configuration is promoted only when it both improves cross-validated AUPRC and satisfies the 2% nominal validation false-positive ceiling.

| Model | Configuration | Aggregation | Stage bins | Development-fit AUPRC | Validation FPR | Promoted |
|---|---|---|---:|---:|---:|---|
| `zscore` | `stage20_top5_mean` | `top5_mean` | 20 | 0.3950 | 0.0055 | no |
| `pca` | `stage1_max` | `max` | 1 | 0.3087 | 0.3148 | no |
| `autoencoder` | `stage10_max` | `max` | 10 | 0.3421 | 0.0980 | no |
| `transformer` | `stage20_mean` | `mean` | 20 | 0.2019 | 0.1192 | no |

Each model compared 16 calibration configurations. No configuration met both promotion conditions. The final test partition was not loaded or scored.
