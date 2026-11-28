# Complete-Run Split Protocol

## Purpose

The custom ProcessSentinel study assigns complete physical process runs rather
than individual observations. No run appears in more than one partition.
Normal-only runs provide fitting, validation, and threshold calibration data;
fault-containing test runs are separated by operating point into development
and locked final-test roles.

## Realized Split

The source contains 91 runs and 585,156 one-second observations.

| Partition | Runs | Run ratio | Observations | Observation ratio | Role |
|---|---:|---:|---:|---:|---|
| Fit normal | 20 | 22.0% | 142,072 | 24.3% | Fit preprocessing and model parameters using fault-free data |
| Calibration normal | 4 | 4.4% | 27,260 | 4.7% | Select score thresholds without fault labels |
| Validation normal | 4 | 4.4% | 20,112 | 3.4% | Check false-positive behavior and qualification gates |
| Development test | 31 | 34.1% | 174,365 | 29.8% | Compare models and analyze faults before final selection |
| Locked test | 32 | 35.2% | 221,347 | 37.8% | One-time final evaluation after model and policy selection |

Percentages are rounded to one decimal place. The machine-readable membership,
counts, source fingerprint, seed, and split policy are stored in
`configs/splits/bpw_v1.json`.

## Leakage Controls

- Every CSV represents one complete experiment run and is assigned atomically.
- Normal source runs are rejected if the selected hard-fault target is present.
- Development and locked test runs are grouped by operating point before the
  50/50 test-role assignment, preventing the same test operating point from
  appearing in both roles.
- Fitting and standardization use `fit_normal` only. Threshold calibration uses
  `calibration_normal`; nominal qualification uses `validation_normal`.
- The locked-test rule is explicit: never score it during model, threshold, or
  policy selection. The selected artifact was committed before its one-time use.

## Separate NoBOOM Comparison

The published-value comparison is a separate protocol. It follows NoBOOM's 28
nominal-training and 63 test-file roles because the paper does not define a
separate validation cohort for its reported table. Results from that protocol
are labeled separately and are not presented as the held-out generalization
result of the custom split above.
