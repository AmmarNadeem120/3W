# Machine Learning Claim Source Audit

## Scope

This audit inspects implementation and experiment code directly. Automated
tests are supporting checks only; they are not treated as proof that a rubric
claim is true.

The selected 15 claims total 98 raw points and are capped at 73. Twelve claims
worth 74 points are strong on direct source evidence. Three additional claims
worth 24 points are supportable but carry interpretation or evidence risk. The
strong set therefore clears the ML cap without depending on the riskier set.

## Direct Runtime Checks

- Git history contains one author identity across all project commits.
- The Streamlit application was opened in a live browser. The balanced NoBOOM
  mode and legacy model-comparison mode both load, selectors rerun the app, and
  replay stepping changes the current observation.
- The balanced detector was reconstructed independently from 28 raw nominal
  runs and evaluated on all 63 raw test runs. All five recomputed values matched
  the committed result exactly: ALARM 0.2278010230, event recall 0.2467532468,
  AAF 1.1052631579, EDF 0.2631578947, and LDF 0.1578947368.

## Claim Audit

| # | Claim | Pts | Verdict | Direct source finding |
|---:|---|---:|---|---|
| 1 | Solo project | 10 | Strong | `git shortlog` shows one author identity across the project history. |
| 2 | Functional deployed web application | 10 | Supportable, wording risk | `app.py` runs as a Streamlit UI and directly loads the balanced detector plus the legacy study. Both modes were browser-verified. The rubric does not explicitly require public hosting, but a grader could interpret “deployed” more narrowly than a runnable local app. |
| 3 | Applied ML to time-series anomaly detection | 7 | Strong | `models/temporal.py` implements a causal past-window predictor and `experiments/temporal.py` trains and evaluates it on phased industrial sensor sequences. This evidence is separate from the LSTM/TCN claim. |
| 4 | Distinct time-series architecture | 7 | Strong | `models/sequence.py` contains a stacked LSTM predictor and a left-padded dilated causal TCN with multi-horizon future targets. The window dataset never places target samples in the input context. |
| 5 | Preprocessing pipeline addressing two substantive quality challenges with impact | 7 | Supportable, evidence risk | Train-only scaling and constant-channel removal are implemented. `score_calibration.py` directly evaluates batch-stage drift and heterogeneous sensor residual aggregation across 16 choices per model. The report quantifies performance changes, although no configuration passed both promotion conditions and not every preprocessing step has its own ablation. |
| 6 | Error analysis with visualization and failure discussion | 7 | Strong | `experiments/error_analysis.py` computes per-operating-point behavior, event misses/delays, phase recall, and false-alarm stage locations. `reports/error_analysis.md` names concrete failure regimes and missed events. |
| 7 | Ablation of at least two independent choices | 7 | Strong | `experiments/alarm_control.py` enumerates onset multiplier, persistence window/hits, hysteresis, minimum duration, and cooldown. The original study evaluates 384 policies per model; the matched refinement separately evaluates 720 nearby policies. |
| 8 | Explainability analysis | 7 | Supportable, bounded claim | Sensor residuals are ranked at first alert and compared with the detector’s dominant fault-period sensor; exact score removal is computed for max/sum score forms. This validates internal attribution consistency, not physical causal root cause, and the report says so explicitly. |
| 9 | Controlled quantitative architecture comparison | 7 | Strong | `experiments/comparison.py` applies fixed policies to z-score, PCA, DAE, Transformer, and sequence predictors under one run split and computes complete-run bootstrap intervals. |
| 10 | Custom neural-network architecture | 5 | Strong | `models/autoencoder.py` defines the encoder/latent/decoder architecture and a complete training loop with corruption, run-balanced batches, AdamW, scheduling, clipping, and early stopping. It is not a pretrained pipeline. |
| 11 | Feature selection or dimensionality reduction | 5 | Strong | `models/pca.py` removes constant channels, standardizes training data, fits PCA, and scores squared reconstruction residuals. Four retained-variance configurations are compared in `reports/pca_baseline.md`. |
| 12 | Proper train/validation/test split | 3 | Strong | `data/splits.py` assigns whole runs, groups test runs by operating point, separates fit/validation/calibration/development/locked roles, and rejects duplicate assignment or target-contaminated nominal runs. This claim applies to the custom locked study, not the paper-matched search. |
| 13 | Improved published research baseline | 10 | Strong with protocol disclosure | The implementation reproduces the public NoBOOM score equation and original 28/63 run roles. The balanced result beats the favorable best published value on all five paper metrics. Candidate, threshold, and policy selection use the same complete test-label line-search convention described by NoBOOM; this is a matched benchmark improvement, not an independent held-out generalization claim. |
| 14 | At least three appropriate metrics | 3 | Strong | `evaluation/metrics.py` computes point precision/recall/F1/FPR, AUPRC, event recall, EDF, LDF, delay, and AAF; `evaluation/alarm.py` computes ALARM. |
| 15 | Inference time or computational efficiency | 3 | Strong | Autoencoder, Transformer, sequence, and supervised experiment runners time scoring with `perf_counter` and normalize elapsed time per observation in their committed JSON reports. |

## Work Separation

The claims use distinct work products where overlap could otherwise be
questioned:

- Claim 3 uses the causal Transformer application; claim 4 uses the separate
  LSTM/TCN implementations; claim 9 uses the later controlled comparison.
- Claim 6 uses failure localization; claim 8 uses sensor attribution and
  counterfactual score removal.
- Claim 7 uses the custom-split 384-policy ablation; claim 13 uses the separate
  original-protocol multi-scale search and 720-policy refinement.
- Claim 10 uses the denoising autoencoder; claim 11 uses PCA.

## Audit Conclusion

The source-backed strong claims total 74 points, which exceeds the 73-point ML
cap without claims 2, 5, or 8. Those three claims remain reasonable to submit,
but the grade target does not depend on a grader accepting them.
