# NoBOOM Dataset Audit

**Dataset:** `batch_dist_ternary_1_butanol_2_propanol_water`
**Target labels:** `Label (advanced/hard fault)`
**Feasibility gate:** **PASS**

## Inventory

| Measure | Value |
|---|---:|
| Experiment runs | 91 |
| Operating points | 34 |
| Sensor features | 18 |
| Total time steps | 585,156 |
| Minimum run length | 742 |
| Median run length | 5,502.0 |
| 90th percentile run length | 11,145.0 |
| Maximum run length | 20,489 |

## Splits

| Split | Runs | Rows |
|---|---:|---:|
| `test` | 63 | 395,712 |
| `train_normal` | 28 | 189,444 |

## Data Quality

| Check | Result |
|---|---:|
| Schema variants | 1 |
| Missing feature values | 0 |
| Missing feature fraction | 0.000000% |
| Nonnumeric feature values | 0 |
| Infinite feature values | 0 |
| Duplicate timestamps within runs | 0 |
| Target-contaminated normal-training runs | 0 |
| Test runs containing target anomalies | 46 |

## Integrity Contract

- [x] `single_schema`
- [x] `normal_training_is_target_clean`
- [ ] `normal_training_is_all_advanced_clean`
- [x] `test_contains_target_anomalies`
- [x] `all_values_finite_after_numeric_conversion`

Nominal files containing non-target phased labels:
- `Label (advanced/soft fault)`: 5 run(s)

## Phased Labels

- `Label (advanced/hard fault)`: phase 0: 501,548, phase 1: 21,865, phase 2: 34,210, phase 3: 27,533
- `Label (advanced/soft fault)`: phase 0: 497,018, phase 1: 57,496, phase 2: 26,325, phase 3: 4,317
- `Label (advanced/controller fault)`: phase 0: 556,357, phase 1: 6,223, phase 2: 12,312, phase 3: 10,264

## Decision

This dataset is suitable for the first project milestone when the gate passes. The next step is to freeze a run-level development and locked-audit manifest, then reproduce a simple statistical baseline before training neural models.
