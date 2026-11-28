# Experiment Configuration

Every experiment configuration will record:

- Dataset version and selected process.
- Split-manifest identifier.
- Random seed.
- Window length and stride.
- Preprocessing and feature choices.
- Model family and hyperparameters.
- Threshold-calibration objective.
- Hardware device.
- Output directory.

Configurations will become immutable evidence once referenced by a result in `docs/RUBRIC_EVIDENCE.md`.

`unified_noboom_evaluation.yaml` is the primary comparison contract used by
the dashboard. It fixes the official 28 nominal training runs, 63 labeled test
runs, hard-fault target, and ALARM settings for z-score, PCA, the denoising
autoencoder, the causal Transformer, stacked LSTM, dilated causal TCN, and the
ideal-directed dual-scale detector. Neural early stopping uses the same
chronological 75/25 split within every nominal run as the referenced TimeSeAD
experiments. Neural models retain five actual training seeds; deterministic
models report one result.

`noboom_threshold_reproduction.yaml` is the separate paper-comparison
protocol. Its original NoBOOM train/test roles, complete published detector
grid, threshold-search resolution, and published reference metrics must remain
explicit so those results are never mixed with the earlier locked study.

`noboom_alarm_control.yaml` extends that matched score with a fully enumerated
causal alarm-policy grid. Its only selection objective is NoBOOM ALARM; the
remaining four paper metrics are reported independently.

`noboom_tcn_challenger.yaml` retrains the causal TCN under the original NoBOOM
run roles and compares it with the favorable best value across every published
`batch bpw` method for each metric.

`noboom_multiscale_ensemble.yaml` combines level and first-difference members
of the published threshold family after nominal-only rank calibration. The
controller refinement includes both raw-ALARM leaders and candidates defined
by NoBOOM's best reported ALARM, recall, EDF, and LDF values.

`noboom_balanced_refinement.yaml` is the historical focused follow-up. Its eligibility
rule is defined entirely by the favorable reported reference for each of the
five NoBOOM metrics; reference-favorable policies are ranked by normalized
ALARM. The method is deterministic, so its historical duplicate seed-labeled
rows are not interpreted as independent runs in the primary report.
