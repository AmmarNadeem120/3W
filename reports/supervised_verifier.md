# Supervised Causal Fault Verifier

## Method

The verifier is a second-stage histogram gradient-boosted classifier. At each second it receives only currently available information: 17 train-standardized sensors, sensor changes over the previous 1/5/15/30 seconds, current and causal rolling means of all four base-detector scores, and elapsed run time. It never receives a future sample, operating-point identity, or fault phase as an input.

Nominal observations are deterministically subsampled for training while every labeled fault observation is retained. Complete operating points remain grouped in nested cross-validation. The inner folds choose among three capacity, regularization, and early-phase-weighting configurations; the outer folds provide the reported predictions.

## Nested Cross-Validated Result

| Metric | Result |
|---|---:|
| AUPRC | 0.1762 |
| Point precision | 0.2387 |
| Point recall | 0.1384 |
| Point F1 | 0.1752 |
| Event recall | 0.4194 |
| Early-detection frequency | 0.3846 |
| Median detection delay | 28.0 seconds |
| ALARM per event | -2.9789 |

## Controlled Architecture Comparison

| Model | AUPRC | Point F1 | Event recall | EDF |
|---|---:|---:|---:|---:|
| `zscore` | 0.3127 | 0.2621 | 0.7097 | 0.2273 |
| `pca` | 0.2836 | 0.3264 | 0.6452 | 0.3000 |
| `autoencoder` | 0.3211 | 0.2589 | 0.6452 | 0.2500 |
| `transformer` | 0.2218 | 0.1960 | 0.8065 | 0.2800 |
| `supervised_verifier` | 0.1762 | 0.1752 | 0.4194 | 0.3846 |

## Final Diagnostic Fit

- Promotion status: rejected
- Configuration: `hgb_early`
- Engineered features: 102
- Training rows after nominal subsampling: 60,137
- Positive training rows: 31,637
- Validation false-positive rate: 0.0000
- Alert threshold: 0.834507
- Training time: 6.9 seconds

The artifact is retained for reproducibility but is not promoted unless nested cross-validated AUPRC beats the strongest base model and validation FPR is at most 2%.

The locked test partition was not loaded or scored.
