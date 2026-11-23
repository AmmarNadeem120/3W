# Sensor Z-Score Baseline

## Method

For each retained sensor, the baseline learns a mean and standard deviation from nominal training runs only. At each second it computes the absolute standardized deviation for every sensor. The anomaly score is the largest absolute sensor z-score.

```text
z[t, j] = abs((x[t, j] - training_mean[j]) / training_std[j])
score[t] = max_j z[t, j]
```

The alert threshold `6.3342` is the upper 99.0th percentile of separate nominal calibration scores.

## Data Roles

| Role | Runs | Rows | Purpose |
|---|---:|---:|---|
| Training | 20 | 142,072 | Learn sensor means and standard deviations |
| Calibration | 4 | 27,260 | Set the alert threshold |
| Validation | 4 | 20,112 | Check nominal false alarms |
| Development evaluation | 31 | 174,365 | Measure fault detection |
| Final test | 32 | 221,347 | Untouched |

## Results

**Status:** baseline only; not qualified

| Metric | Result |
|---|---:|
| Validation nominal false-positive rate | 0.0540 |
| Development AUPRC | 0.3127 |
| Development point F1 | 0.2621 |
| Development event recall | 0.7097 |
| Early detection frequency | 0.2273 |
| Median detection delay | 19.5 seconds |
| False-alarm segments per 10,000 nominal seconds | 409.03 |

The baseline detects many fault events, but its validation false-positive rate exceeds the project's 2% operational target. This result establishes the minimum performance that later temporal models must improve.

## Sensors

- Retained: LS701, T701, T702, T703, T704, T706, T708, T709, T711, T712, T705, FT703, FT704, PDI701, PDI702, PY23, FYI702
- Removed as constant in training: LS702
- Example run: `operating_point_013/test_anormal_experiment_001.csv`
- Largest deviations in that run: LS701, FT703, T703

## Figures

- `reports/figures/zscore_score_distribution.png`
- `reports/figures/zscore_example_run.png`

The final test partition was not loaded or scored.
