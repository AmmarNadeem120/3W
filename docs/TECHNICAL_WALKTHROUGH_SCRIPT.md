# Technical Walkthrough Recording Script

Use the exact duration posted on the course site. The sections below are in
priority order and include the code paths to show.

## Problem and Data Contract

- `README.md` Research Question and Evaluation sections.
- `reports/data_audit_bpw.md`: 91 runs, 585,156 rows, 18 sensors.
- `configs/splits/bpw_v1.json`: complete-run fit, validation, calibration,
  development, and locked partitions.
- `src/process_sentinel/data/runs.py` and `splits.py`: schema validation and
  leakage prevention.

## Model Progression

- `src/process_sentinel/models/baselines.py`: maximum sensor z-score.
- `src/process_sentinel/models/pca.py`: standardized PCA reconstruction residual.
- `src/process_sentinel/models/autoencoder.py`: custom denoising architecture, corruption,
  run-balanced DataLoader, regularization, scheduler, and clipping.
- `src/process_sentinel/models/temporal.py`: causal 30-second Transformer and residual prediction.
- `src/process_sentinel/models/sequence.py`: published-style LSTM-P and dilated TCN, multiple future
  predictions, and covariance-aware residual scoring.

Explain causality explicitly: every prediction at time `t` uses observations at
or before `t`; no window crosses a process-run boundary.

## Evaluation and Iteration

- `evaluation/metrics.py`: strict point and phased event metrics.
- `evaluation/alarm.py`: exact ALARM adaptation.
- `evaluation/alarm_policy.py`: persistence, hysteresis, minimum duration, and
  cooldown state machine.
- `reports/alarm_control.md`: 384-configuration grouped-CV hyperparameter search.
- Show the dual-scale component-ablation table and explain what changes when
  either evidence branch or the causal controller is removed.

## Error Analysis and Explanations

- `reports/error_analysis.md` and figure.
- `experiments/error_analysis.py`: operating-point breakdowns, phase recall,
  false-alarm stages, top-sensor agreement, and counterfactual score drop.
- State the limitation: residual attribution indicates model evidence, not
  guaranteed physical causality.

## Final Selection and Locked Audit

- `models/final_selection.json`: model, threshold, policy, and frozen gates.
- Git commit `6a7388e`: selection committed before locked access.
- `experiments/locked.py`: fingerprint/hash checks and one-run overwrite guard.
- `reports/locked_test.md`: final metrics and complete-run bootstrap intervals.

Explain why z-score won operationally while TCN remained the research leader.

## Application and Reproducibility

- `app.py`, `dashboard.py`, and `replay.py`: complete model catalog, explicit
  evaluation cohorts, cached artifacts, controlled alarms, scenario naming,
  truth/alarm timelines, threshold-normalized scores, event outcomes, and
  sensor evidence.
- `scripts/setup_noboom_data.py`: archive checksum, source fingerprint, and
  split verification on a fresh clone.
- `tests/`: 75 focused automated tests.
- `ATTRIBUTION.md`: generated, adapted, and debugged components plus external
  licenses.
