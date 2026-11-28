# Attribution

## Project Sources

### NoBOOM

The proposed primary dataset and benchmark are provided by the NoBOOM project:

- Repository: https://github.com/wagner-d/noboom
- Dataset: https://www.kaggle.com/datasets/faebs94/noboom-anomaly-detection-in-chemical-processes
- Paper: https://openreview.net/forum?id=qiLboR0ocm
- Dataset version: 1.0.0
- Dataset DOI: https://doi.org/10.26204/data/13
- Dataset license: CC BY-SA 4.0
- Helper-code revision audited: `f810947b70f37cdf8fea95aa7200c9f7769b2595`
- Helper-code license: MIT

The project initially uses the `batch_dist_ternary_1_butanol_2_propanol_water` subset. Raw data is downloaded directly from the public release and is not committed to this repository. The preprocessing and split manifests developed here will be original project work.

### ODIN Design Influence

ProcessSentinel is informed by evaluation patterns previously explored in the user's ODIN work, including complete-run splitting, chronological replay, locked audits, cost-aware alert thresholds, and persistent experiment evidence.

No ODIN production data, proprietary process information, model weights, screenshots, or source files are included in this repository. Any future code reuse must be approved, copied in a clearly separable form, and attributed to the exact source path and revision.

### Course Material

The PCA, latent-factor, autoencoder, neural-network training, and Transformer designs apply concepts from the supplied ECE 685 and ECE 387 course material. The technical walkthrough script points to each corresponding implementation.

### ALARM Metric

The ALARM implementation is adapted from the authors' MIT-licensed reference
code:

- Repository: https://github.com/wagner-d/tsadm
- Revision: `05491ba0e7180d1c1b902857ea102ee18fbb2008`
- License: MIT
- Adaptation: project naming, validation, complete-run aggregation, tests, and
  integration with the shared ProcessSentinel evaluator

### TimeSeAD Sequence Baselines

The LSTM-P and temporal-convolutional challenger designs are adapted from the
MIT-licensed TimeSeAD research implementations:

- Repository: https://github.com/wagner-d/TimeSeAD
- Revision: `bb8efa9ce17f9cfb0bab77df08c32d986de8429e`
- License: MIT
- Relevant sources: `timesead/models/prediction/lstm_prediction.py` and
  `timesead/models/prediction/tcn_prediction.py`
- Adaptation: run-balanced causal windows, train-only preprocessing,
  multi-horizon online residual alignment, locked-test guard, common project
  metrics, model selection, and artifact export

## AI Development Tools

OpenAI Codex generated or substantially drafted the following work:

- Initial repository structure, package metadata, README, setup guide, project
  plan, rubric ledger, and smoke test on November 22, 2026.
- Checksum-validating NoBOOM subset extraction, dataset audit, and associated
  tests on November 22, 2026.
- Strict run loading, deterministic split-manifest construction, the sensor
  z-score baseline, phased event metrics, development-only experiment runner,
  plots, and tests on November 23, 2026.
- Standalone sensor z-score artifact, focused report, score-distribution plot,
  and representative run replay plot on November 23, 2026.
- PCA reconstruction model, four-configuration experiment, fitted artifact,
  explained-variance and residual visualizations, and tests on November 23,
  2026.
- Custom denoising autoencoder, run-balanced training pipeline, three-candidate
  validation search, training curves, fitted artifact, score and replay
  visualizations, and tests on November 23, 2026.
- Causal window dataset, residual temporal Transformer, CPU architecture search,
  checkpoint and metadata export, timing, training and replay visualizations,
  and tests on November 23, 2026.
- Exact ALARM integration, causal alarm-control policy search, grouped
  operating-point cross-validation, portable checkpoint loading, and the
  one-command NoBOOM data verifier on November 23, 2026.
- Batch-stage/sensor residual calibration, four aggregation rules,
  operating-point cross-validation, diagnostic artifact, figures, and tests on
  November 23, 2026.
- Causal sensor-dynamics feature builder and nested grouped supervised verifier,
  including the rejected diagnostic artifact and controlled comparison, on
  November 23, 2026.
- Published-style multi-horizon LSTM-P and causal TCN architectures,
  run-balanced training, covariance-aware residual scoring, controlled
  comparison, artifacts, and tests on November 24, 2026.
- Calibration-tail normalization and grouped cross-validation across 52
  score-level model ensembles, including the rejected ensemble artifact and
  report, on November 24, 2026.
- Development-only operating-point/phase error analysis, batch-stage false
  alarm analysis, sensor attribution agreement, exact counterfactual score-drop
  validation, report, and figures on November 24, 2026.
- Responsive Streamlit chronological replay application, cached model loading,
  raw/controlled alarm views, sensor evidence, event tables, browser testing,
  and replay helper tests on November 24, 2026.
- Controlled model comparison, complete-run bootstrap confidence intervals,
  pre-test operational selection artifact, report, and figures on November 24,
  2026.
- Guarded one-time locked-test runner, complete-run locked confidence intervals,
  final comparison figure, and locked report on November 24, 2026.
- Completed rubric self-assessment, final report, and modular demo and technical
  walkthrough recording scripts on November 24, 2026.
- NoBOOM threshold-family reproduction, causal alarm-control extension,
  official-protocol TCN investigation, dual-scale level/rate-of-change search,
  five-seed reporting, and protocol-comparability documentation on November
  26-27, 2026.
- Professor-facing Streamlit model evidence dashboard, focused ten-model
  catalog, explicit NoBOOM/ProcessSentinel ownership labels, plain-language
  threshold interpretation, responsive browser verification, and dashboard
  tests on November 27, 2026.

Codex also diagnosed and revised several incorrect or incomplete initial
assumptions:

- The first audit incorrectly treated soft-fault labels in five nominal files
  as contamination. The audit was changed to make the target label explicit
  while preserving secondary labels for later analysis.
- The first split policy grouped all nominal data by operating point, making
  ordinary validation unintentionally out-of-distribution. The normal split
  was changed to preserve complete runs; operating-point holdout remains a
  separate planned OOD experiment.
- The first thresholded baselines exceeded the declared validation false-alarm
  ceiling. The report preserves that negative result rather than calling the
  development leader a qualified model.
- Test temporary paths and package import configuration were corrected so the
  suite runs reproducibly in the project workspace.

AI-assisted source files carry file-level comments at the granularity required
by the course policy.

## Third-Party Libraries and Models

Every library appears in `requirements.txt`. Pretrained models, copied algorithms, adapted snippets, and external figures will be added here with their source, license, and nature of use before they enter the project.
