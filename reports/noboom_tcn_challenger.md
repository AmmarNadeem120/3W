# NoBOOM Causal TCN Challenger

## Protocol

The causal multi-horizon TCN is retrained on all 28 official nominal `batch bpw` runs. Each run is split chronologically into 75% training and 25% validation, matching the referenced TimeSeAD split convention. Threshold and causal alarm policy selection maximize NoBOOM ALARM on the complete 63-run test set, matching the paper's line-search evaluation convention.

- Training observations: 142,092
- Validation observations: 47,352
- Test observations before warmup: 395,712
- Test hard-fault events: 77
- Parameters: 19,027
- Best epoch: 19
- Training time: 46.6 seconds

## Best-of-Published Comparison

The published reference column takes the favorable best value across NoBOOM threshold, k-means, EIF, LSTM-AE, and LSTM-P.

| Metric | Best published | Raw TCN | Controlled TCN | Controlled - best |
|---|---:|---:|---:|---:|
| Normalized ALARM | 0.1500 | 0.0924 | 0.0931 | -0.0569 |
| Event recall | 0.1800 | 0.0909 | 0.0909 | -0.0891 |
| AAF | 1.2000 | 1.2857 | 1.0000 | -0.2000 |
| EDF | 0.2200 | 0.0000 | 0.0000 | -0.2200 |
| LDF | 0.2600 | 0.4286 | 0.4286 | +0.1686 |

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

- Name: `t0.75_w1_h1_r0.80_m1_c300`
- Onset Threshold Multiplier: 0.75
- Persistence Window: 1
- Persistence Hits: 1
- Release Threshold Ratio: 0.8
- Minimum Alarm Steps: 1
- Cooldown Steps: 300
