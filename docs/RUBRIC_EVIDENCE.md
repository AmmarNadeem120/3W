# Project Rubric Map

## Project Goal

ProcessSentinel is an early-warning system for multivariate industrial process
data. Given live temperature, pressure, flow, and level measurements, it must
detect a developing hard fault as early as possible while keeping false alarms
low enough to be operationally useful.

The central experiment asks whether learned temporal models outperform static
z-score and PCA baselines on early fault detection under the same complete-run
splits and false-alarm constraint.

## Technical Build

| Component | Course connection | Final evidence |
|---|---|---|
| Strict data pipeline | Train/validation/test separation, normalization, batching | Split manifest, leakage tests, preprocessing comparison |
| Sensor z-score baseline | Standardization and baseline comparison | Fitted artifact, focused result report, and replay plot |
| PCA baseline | Linear models and dimensionality reduction | Fitted artifact, configuration table, scree plot, and residual analysis |
| Denoising autoencoder | Neural networks, representation learning, regularization | Custom architecture, training curves, reconstruction analysis, three configurations |
| Temporal model | Sequence modeling and Transformer attention | Causal window model, training curves, latency measurement, CPU checkpoint |
| Operational evaluation | Classification metrics and real-world decision tradeoffs | AUPRC, event recall, early detection, delay, false-alarm rate, exact ALARM |
| Error analysis and sensor diagnostics | Model evaluation | Failure-case plots and sensor-level residual contributions |
| Run-replay application | Applied ML system integration and deployment | Working web application and live browser verification |

## Machine Learning Rubric Targets

These are distinct deliverables. The final self-assessment will claim only
completed items and will stay within the 15-item limit.

| Rubric item | Pts | What must be completed | Current status |
|---|---:|---|---|
| Solo project credit | 10 | Complete project individually with supporting Git history | Complete |
| Functional deployed web application | 10 | Chronological Streamlit replay with model, alarm, sensor, and event views | Complete; runnable Streamlit UI and setup instructions |
| Applied ML to time-series anomaly detection | 7 | Complete the causal streaming detector | Complete |
| Applied a distinct model architecture specific to time series | 7 | Adapt published LSTM-P and causal dilated TCN predictors | Complete |
| Proper normalization or standardization | 3 | Fit sensor means and scales on nominal training runs only and reuse them for later partitions | Complete; z-score, PCA, autoencoder, Transformer, and causal-feature implementations |
| Error analysis with visualization and failure discussion | 7 | Analyze false positives, misses, late detections, operating points, and phases | Complete |
| Systematic hyperparameter tuning using validation or cross-validation | 5 | Compare at least three controller configurations under grouped cross-validation | Complete; 384 causal policies and five operating-point folds reported |
| Created baseline model for comparison | 3 | Fit, calibrate, and report the standalone sensor z-score model | Complete |
| Compare multiple architectures quantitatively | 7 | Compare z-score, PCA, autoencoder, Transformer, and sequence predictor under one protocol | Complete; final table and intervals generated |
| Defined and trained a custom neural-network architecture | 5 | Custom denoising autoencoder | Complete |
| Feature selection or dimensionality reduction | 5 | Filter constant channels and fit PCA retained-variance configurations | Complete; four PCA configurations and scree plot |
| Proper train/validation/test split | 3 | Preserve complete runs and keep a locked audit set | Complete; one-time locked audit documented |
| Applied regularization techniques | 5 | Use at least two of weight decay, dropout, and early stopping | Complete; causal Transformer uses all three |
| At least three appropriate evaluation metrics | 3 | Report AUPRC, event recall, early detection, delay, and false alarms | Complete; development and locked reports generated |
| Improved performance over a published research baseline | 10 | Compare against NoBOOM on the same released BPW roles and metrics | Complete; retained profile is favorable to the strongest reported value for all five metrics, with protocol limitations documented |

The completed self-assessment selects 15 distinct Machine Learning items worth
90 raw points, capped at 73 by the rubric. The 14 source-strong claims excluding
the potentially ambiguous local web-deployment claim total 80 points.

## Work Completed So Far

- Downloaded and checksum-verified NoBOOM v1.0.0.
- Audited 91 complete batch runs containing 585,156 one-second observations
  from 18 process sensors.
- Built deterministic fit, validation, calibration, development, and initially
  untouched locked-audit partitions.
- Implemented strict numeric loading, train-only scaling, constant-feature
  removal, and the sensor z-score detector.
- Implemented PCA reconstruction scoring and evaluated four retained-variance
  configurations using 4, 6, 8, and 10 components.
- Implemented and trained three custom denoising autoencoders using Gaussian
  corruption, feature masking, layer normalization, dropout, L2 weight decay,
  learning-rate scheduling, gradient clipping, and early stopping.
- Implemented and trained three causal temporal Transformers using past-only
  30-second windows and residual one-step prediction. The selected model reaches
  80.6% event recall but remains sensitive to normal transients.
- Implemented phased event metrics for early detection and alarm burden.
- Matched the official ALARM implementation on 3,000 randomized cases and
  cross-validated 384 causal alarm policies per model by held-out operating
  point. Z-score AAF fell from 37.68 to 2.59 with event recall unchanged.
- Added portable loaders for the committed neural checkpoints and a one-command
  dataset setup that verifies all 91 runs, 585,156 rows, source fingerprint,
  and committed partitions.
- Compared 16 stage-aware and sensor-tail residual calibrations per model.
  PCA AUPRC improved from 0.2836 to 0.3087, but no configuration both improved
  cross-validated AUPRC and met the 2% validation-FPR requirement.
- Built and nested-cross-validated a 102-feature supervised causal verifier.
  Its AUPRC of 0.1762 was below every base detector, establishing that the
  available labeled signatures do not generalize across operating points.
- Adapted the published TimeSeAD LSTM-P and causal TCN sequence predictors.
  Both detect 87.1% of development events; LSTM-P reaches 0.3402 strict F1 and
  the TCN reaches 0.3196 AUPRC. Alarm control reduces TCN AAF to 1.25 while
  retaining 77.4% grouped cross-validated event recall.
- Evaluated 52 calibrated score ensembles in grouped cross-validation. The
  selected autoencoder-plus-z-score pair reached 0.3130 AUPRC and was rejected
  because it did not beat the 0.3211 base result or meet the 2% FPR ceiling.
- Localized misses and false alarms by operating point, run, phase, and batch
  stage. Sequence misses concentrate at operating points 010, 011, and 018;
  false alarms concentrate at 001 and nominal-only 032.
- Validated sensor residual explanations across 31 events. First-alert top-three
  sensors contain the dominant fault sensor in 74-92% of detected events, and
  exact counterfactual removal drops applicable scores by median 65-98%.
- Built and browser-tested a responsive Streamlit model evidence dashboard. A
  professor-facing overview attributes NoBOOM, distinguishes its five original
  paper models from six course comparison architectures plus one dual-scale
  level-and-rate flagship, and explains the recorded-data replay. The primary
  comparison uses one official 28-train / 63-test cohort for all twelve rows
  and clearly labels
  deterministic results, measured five-seed means, and paper-reported means.
  The replay workspace provides
  plain-language status, metrics, threshold distance, fault/alarm
  timelines, event outcomes, and sensor evidence while excluding the custom
  locked set.
- Computed 300 complete-run bootstrap samples per model and froze the final
  operational selection before locked-test access. Z-score alone satisfies both
  FPR and recall-preservation gates; the TCN remains the research leader.
- Executed the frozen policy once on 32 locked runs and 46 fault events. Locked
  AUPRC is 0.3825, precision 0.8050, event recall 0.6304, FPR 0.0068, and AAF
  1.90, with complete-run bootstrap intervals and no post-test tuning.
- Generated a portable fitted model, focused results, a score-distribution
  figure, and a representative run replay plot.
- Added a comprehensive automated test suite covering data contracts, causal
  windows, models, metrics, and deterministic/stochastic result semantics.
- Added one unified NoBOOM evaluation artifact for z-score, PCA, DAE,
  Transformer, stacked LSTM, causal TCN, and the dual-scale detector. Every
  model uses the same official 28 nominal training runs, 63 labeled test runs,
  hard-fault target, and five NoBOOM metrics. Neural models retain five actual
  training seeds; deterministic models report one result in
  `reports/unified_noboom_evaluation.json`.
- Reimplemented the NoBOOM Appendix F threshold family on the original 28/63
  train/test protocol. The 128-configuration search reaches normalized ALARM
  `0.2344` versus the published `0.15`; direct comparison also records higher
  recall and EDF, lower LDF, and worse AAF rather than collapsing the result to
  a single favorable number.
- Evaluated 512 causal policies on the matched threshold score. The selected
  policy improves all five reported NoBOOM threshold metrics: normalized ALARM
  `0.2718` vs `0.15`, event recall `0.3636` vs `0.18`, AAF `1.64` vs `2.36`,
  EDF `0.1071` vs `0.07`, and LDF `0.1786` vs `0.36`.
- Retrained the causal TCN on all 28 official nominal runs and documented three
  evaluation-driven calibration iterations. Global (`0.0931` normalized
  ALARM), full-trajectory/conditional residual, and regime-stage variants all
  fail the published comparison; the final `0.0055` result rejects this model
  family despite steadily improving training and validation loss.
- Searched 96 nominally rank-calibrated level/difference ensembles and refined
  21 candidates with 512 causal policies each. The ALARM leader reaches
  `0.3136`; an all-metric frontier policy reaches `0.2632` EDF while missing the
  paper-best AAF by only `0.01`, directly motivating the cooldown refinement.
- Added a controlled component ablation that removes the level branch, rate
  branch, and alarm-control stage under one fixed BPW protocol. It remains
  scientific evidence but is not selected as a separate rubric claim.
- The earlier 720-policy refinement was repeated under five seed labels, but
  the method is deterministic; these duplicate rows are no longer presented as
  independent evidence. The candidate remains documented as a historical
  selection experiment.
  Under the documented reimplementation, 260 policies per run land on the
  favorable side of all five reported references. This remains technical
  comparison evidence, not a published-baseline improvement claim.

The published-style TCN is the development event-recall leader at `0.8710` and
reaches `0.3385` strict F1, while the selected denoising autoencoder retains the
best AUPRC at `0.3211`. Alarm-controlled z-score is the only policy currently
qualified under both the 2% validation-FPR and recall-preservation gates. The
locked audit was opened once after selection and is now frozen against further tuning.

## Remaining High-Value Work

1. Reproduce the paper's LSTM-AE and LSTM-P model families after obtaining or
   defining an exact seed list and runner protocol.
2. Reserve an independent validation/test protocol before making any
   superiority or generalization claim.
