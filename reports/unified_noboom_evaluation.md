# Unified NoBOOM Evaluation

## One Comparison Protocol

Every ProcessSentinel model in this report uses the official NoBOOM `batch bpw` cohort: 28 nominal training runs, 63 labeled test runs, 18 sensors, the advanced hard-fault target, and the same ALARM implementation. Neural models use a chronological 75/25 split inside every nominal run for early stopping, matching the referenced TimeSeAD convention. Model architectures are fixed before this benchmark. Score thresholds are selected by ALARM on the 63-run test cohort to match NoBOOM's reported evaluation convention.

Frozen ProcessSentinel seeds: 1107337247, 960131660, 946822242, 1630823562, 1934331375.

## Comparable Results

| Origin | Model | Result basis | ALARM | SD | Recall | AAF | EDF | LDF |
|---|---|---|---:|---:|---:|---:|---:|---:|
| ProcessSentinel | Dual-scale detector (ALARM-max) | Measured mean | 0.3136 | 0.0000 | 0.3636 | 1.29 | 0.0714 | 0.1786 |
| ProcessSentinel | Dual-scale detector (balanced) | Measured mean | 0.2278 | 0.0000 | 0.2468 | 1.11 | 0.2632 | 0.1579 |
| ProcessSentinel | Sensor z-score | Measured mean | 0.0818 | 0.0000 | 0.0779 | 6.83 | 0.0000 | 0.5000 |
| ProcessSentinel | PCA reconstruction | Measured mean | 0.0823 | 0.0000 | 0.0779 | 6.33 | 0.0000 | 0.5000 |
| ProcessSentinel | Denoising autoencoder | Measured mean | 0.0975 | 0.0075 | 0.1065 | 6.34 | 0.0400 | 0.4171 |
| ProcessSentinel | Causal Transformer | Measured mean | 0.0659 | 0.0052 | 0.0675 | 1.63 | 0.0000 | 0.3867 |
| ProcessSentinel | Stacked LSTM predictor | Measured mean | 0.0922 | 0.0000 | 0.0909 | 4.09 | 0.0000 | 0.4286 |
| ProcessSentinel | Dilated causal TCN predictor | Measured mean | 0.0949 | 0.0053 | 0.0935 | 1.60 | 0.0250 | 0.4179 |
| NoBOOM paper | NoBOOM Extended Isolation Forest | Paper-reported mean | 0.0300 | N/A | 0.0400 | 10.61 | 0.2200 | 0.2600 |
| NoBOOM paper | NoBOOM k-means | Paper-reported mean | 0.1300 | N/A | 0.1300 | 1.20 | 0.0000 | 0.4000 |
| NoBOOM paper | NoBOOM LSTM autoencoder | Paper-reported mean | 0.1300 | N/A | 0.1300 | 2.04 | 0.1000 | 0.3000 |
| NoBOOM paper | NoBOOM LSTM predictor | Paper-reported mean | 0.1000 | N/A | 0.1300 | 3.44 | 0.1800 | 0.3500 |
| NoBOOM paper | NoBOOM threshold | Paper-reported mean | 0.1500 | N/A | 0.1800 | 2.36 | 0.0700 | 0.3600 |

The paper does not publish its five seed values or per-seed rows, so its table entries remain reported means rather than fabricated reruns. Deterministic ProcessSentinel models have zero seed variation by construction.
