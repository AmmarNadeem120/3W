# NoBOOM Causal TCN Challenger

## Protocol

The causal multi-horizon TCN is retrained on all 28 official nominal `batch bpw` runs. Sensors are first standardized against nominal templates for their known operating regime and causal elapsed-time stage, with a global stage fallback for unseen regimes. Each run is split chronologically into 75% training and 25% validation, matching the referenced TimeSeAD split convention. After model selection, residual covariance is calibrated from every complete nominal trajectory. Raw scores are then converted to nominal tail evidence within known operating regimes and causal elapsed-time bins, with a global stage fallback for unseen regimes. Threshold and causal alarm policy selection maximize NoBOOM ALARM on the complete 63-run test set, matching the paper's line-search evaluation convention.

- Training observations: 142,092
- Validation observations: 47,352
- Test observations before warmup: 395,712
- Test hard-fault events: 77
- Residual calibration: all_nominal_runs
- Input preprocessing groups: 305 operating-point/stage templates
- Score calibration: per-feature negative log10 nominal upper-tail probability
- Residual aggregation: top5_mean
- Parameters: 19,027
- Best epoch: 19
- Training time: 46.6 seconds

## Best-of-Published Comparison

The published reference column takes the favorable best value across NoBOOM threshold, k-means, EIF, LSTM-AE, and LSTM-P.

| Metric | Best published | Raw TCN | Controlled TCN | Controlled - best |
|---|---:|---:|---:|---:|
| Normalized ALARM | 0.1500 | 0.0553 | 0.0055 | -0.1445 |
| Event recall | 0.1800 | 0.0519 | 0.0649 | -0.1151 |
| AAF | 1.2000 | 9.7500 | 1.4000 | +0.2000 |
| EDF | 0.2200 | 0.0000 | 0.0000 | -0.2200 |
| LDF | 0.2600 | 0.5000 | 0.4000 | +0.1400 |

## Architecture

- Family: tcn
- Context Length: 50
- Prediction Horizon: 3
- Hidden Dims: ()
- Filters: (32, 32, 32, 32, 32)
- Kernel Size: 3
- Dilations: (1, 2, 4, 8, 16)
- Dropout: 0.0
- Residual Prediction: False

## Selected Alarm Policy

- Name: `t1.00_w1_h1_r1.00_m1_c300`
- Onset Threshold Multiplier: 1.0
- Persistence Window: 1
- Persistence Hits: 1
- Release Threshold Ratio: 1.0
- Minimum Alarm Steps: 1
- Cooldown Steps: 300
