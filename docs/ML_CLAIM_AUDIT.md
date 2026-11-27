# Machine Learning Claim Source Audit

## Scope

This audit inspects implementation and experiment code directly. Automated
tests are supporting checks only; they are not treated as proof that a rubric
claim is true.

The selected 15 claims total 83 raw points and are capped at 73. Fourteen claims
worth exactly 73 points are strong on direct source evidence. The remaining
10-point web-application claim is supportable, but a grader could interpret
"deployed" as requiring hosting rather than a locally runnable application.
The ML cap therefore does not depend on that interpretation.

## Direct Runtime Checks

- Git history contains one author identity across all project commits.
- The Streamlit application was opened in a live browser. The balanced NoBOOM
  mode and legacy model-comparison mode both load, selectors rerun the app, and
  replay stepping changes the current observation.
- The balanced detector was reconstructed from 28 raw nominal runs and
  evaluated on all 63 raw test runs under five frozen random seeds. All five
  output hashes, selected policies, and metric rows match: ALARM 0.2278010230,
  event recall 0.2467532468, AAF 1.1052631579, EDF 0.2631578947, and LDF
  0.1578947368. The sample standard deviation is zero for all five metrics.

## Claim Audit

| # | Claim | Pts | Verdict | Direct source finding |
|---:|---|---:|---|---|
| 1 | Solo project | 10 | Strong | `git shortlog` shows one author identity across the project history. |
| 2 | Functional deployed web application | 10 | Supportable, wording risk | `app.py` runs as a Streamlit UI and directly loads the balanced detector plus the legacy study. Both modes were browser-verified. The rubric does not explicitly require public hosting, but a grader could interpret “deployed” more narrowly than a runnable local app. |
| 3 | Applied ML to time-series anomaly detection | 7 | Strong | `models/temporal.py` implements a causal past-window predictor and `experiments/temporal.py` trains and evaluates it on phased industrial sensor sequences. This evidence is separate from the LSTM/TCN claim. |
| 4 | Distinct time-series architecture | 7 | Strong | `models/sequence.py` contains a stacked LSTM predictor and a left-padded dilated causal TCN with multi-horizon future targets. The window dataset never places target samples in the input context. |
| 5 | Properly normalized or standardized input features/data | 3 | Strong | `AutoencoderPreprocessor.fit` removes constant channels and fits `StandardScaler` only on supplied nominal training runs; `transform` reuses those stored parameters for every later partition. The same train-only pattern appears in the z-score, PCA, Transformer, and causal-feature preprocessors. |
| 6 | Error analysis with visualization and failure discussion | 7 | Strong | `experiments/error_analysis.py` computes per-operating-point behavior, event misses/delays, phase recall, and false-alarm stage locations. `reports/error_analysis.md` names concrete failure regimes and missed events. |
| 7 | Ablation of at least two independent choices | 7 | Strong | `experiments/alarm_control.py` enumerates onset multiplier, persistence window/hits, hysteresis, minimum duration, and cooldown. The original study evaluates 384 policies per model; the matched refinement separately evaluates 720 nearby policies. |
| 8 | Created baseline model for comparison | 3 | Strong | `SensorZScoreDetector` is a standalone train-only statistical anomaly baseline with a fitted artifact, calibrated threshold, focused quantitative report, and figures. Later experiments compare every learned model against it. |
| 9 | Controlled quantitative architecture comparison | 7 | Strong | `experiments/comparison.py` applies fixed policies to z-score, PCA, DAE, Transformer, and sequence predictors under one run split and computes complete-run bootstrap intervals. |
| 10 | Custom neural-network architecture | 5 | Strong | `models/autoencoder.py` defines the encoder/latent/decoder architecture and a complete training loop with corruption, run-balanced batches, AdamW, scheduling, clipping, and early stopping. It is not a pretrained pipeline. |
| 11 | Feature selection or dimensionality reduction | 5 | Strong | `models/pca.py` removes constant channels, standardizes training data, fits PCA, and scores squared reconstruction residuals. Four retained-variance configurations are compared in `reports/pca_baseline.md`. |
| 12 | Proper train/validation/test split | 3 | Strong | `data/splits.py` assigns whole runs, groups test runs by operating point, separates fit/validation/calibration/development/locked roles, and rejects duplicate assignment or target-contaminated nominal runs. This claim applies to the custom locked study, not the paper-matched search. |
| 13 | Modular code design with reusable functions and classes | 3 | Strong | The package separates data loading and split validation, feature construction, model classes, evaluation functions, experiment runners, replay helpers, and thin command-line scripts. Models share fit/score contracts and are imported by both experiments and the application. |
| 14 | At least three appropriate metrics | 3 | Strong | `evaluation/metrics.py` computes point precision/recall/F1/FPR, AUPRC, event recall, EDF, LDF, delay, and AAF; `evaluation/alarm.py` computes ALARM. |
| 15 | Inference time or computational efficiency | 3 | Strong | Autoencoder, Transformer, sequence, and supervised experiment runners time scoring with `perf_counter` and normalize elapsed time per observation in their committed JSON reports. |

## Work Separation

The claims use distinct work products where overlap could otherwise be
questioned:

- Claim 3 uses the causal Transformer application; claim 4 uses the separate
  LSTM/TCN implementations; claim 9 uses the later controlled comparison.
- Claim 5 uses train-only neural preprocessing; claim 8 uses the standalone
  sensor z-score detector as a comparison model.
- Claim 7 uses the custom-split 384-policy alarm-control ablation; claim 13
  concerns the package and command-line architecture rather than an experiment.
- Claim 10 uses the denoising autoencoder; claim 11 uses PCA.

## Audit Conclusion

The 14 source-backed claims excluding the web application total exactly 73
points, reaching the ML cap. Including the application produces 83 raw points
across the allowed 15 claims, so the submission has ten points of grading
headroom without relying on a published-performance claim.
