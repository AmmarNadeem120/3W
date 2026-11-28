# Final Project Rubric Audit

## Audit Result

The streamlined twelve-result application does not remove any rubric evidence.
Model training, controlled comparisons, ablations, error analysis, artifacts,
and the locked test remain committed independently of what is shown in the
grading interface.

| Category | Raw supported points | Category cap | Current claim |
|---|---:|---:|---:|
| Machine Learning | 91 across exactly 15 claims | 73 | 73 |
| Following Directions | 12 | 15 | 12 |
| Project Cohesion and Motivation | 16 | 15 | 15 |
| **Total** |  |  | **100 / 100** |

This is a source audit and self-assessment, not a guarantee of the grader's
judgment. Excluding the potentially ambiguous locally deployed web-app claim,
the other 14 ML claims total 81 points, still exceeding the 73-point ML cap.

## Selected ML Claims

| # | Claim | Pts | Verdict | Primary distinct evidence |
|---:|---|---:|---|---|
| 1 | Solo project | 10 | Strong | Single-author Git history |
| 2 | Functional deployed web application | 10 | Supportable; wording risk | Browser-verified `app.py` and `dashboard.py`; public hosting is not explicit in the rubric |
| 3 | Applied ML to time-series anomaly detection | 7 | Strong | Causal Transformer application and report |
| 4 | Distinct time-series architecture | 7 | Strong | Separate LSTM/TCN multi-horizon implementations |
| 5 | Proper normalization/standardization | 3 | Strong | Train-only feature filtering and `StandardScaler` parameters reused later |
| 6 | Error analysis with visualization and failure discussion | 7 | Strong | Operating-point, phase, false-alarm, miss, and explanation analysis |
| 7 | Ablation of at least two methodological choices | 7 | Strong | 384-policy persistence/hysteresis/duration/cooldown study |
| 8 | Baseline model | 3 | Strong | Standalone sensor z-score artifact, report, and figures |
| 9 | Controlled quantitative architecture comparison | 7 | Strong | Fixed-protocol comparison and complete-run bootstrap intervals |
| 10 | Custom neural-network architecture | 5 | Strong | Custom denoising autoencoder and training loop |
| 11 | Feature selection/dimensionality reduction | 5 | Strong | Constant-channel filtering and four PCA variance targets |
| 12 | Proper train/validation/test split with ratios | 3 | Strong | Complete-run manifest and explicit ratio table in `docs/SPLIT_PROTOCOL.md` |
| 13 | Interpretability/explainability analysis | 7 | Strong | First-alert sensor rankings, agreement analysis, evidence shares, and exact counterfactual score drops |
| 14 | At least three appropriate metrics | 3 | Strong | AUPRC, precision, F1, FPR, event recall, EDF/LDF, delay, AAF, and ALARM |
| 15 | Ensemble with measured impact | 7 | Strong | Dual-scale level/rate-of-change fusion improves ALARM over the reproduced single branch |

## One-Work-One-Item Check

- Claim 3 uses the causal Transformer application; claim 4 uses the separate
  LSTM/TCN architecture work; claim 9 uses the later comparison experiment.
- Claim 5 uses shared train-only preprocessing; claim 8 uses the standalone
  z-score detector; claim 11 uses PCA dimensionality reduction.
- Claim 6 uses failure localization; claim 13 uses the separate sensor
  attribution and counterfactual-removal analysis.
- Claim 7 uses the custom-split alarm-policy ablation; claim 15 uses the
  separate official-protocol dual-scale detector search.
- Claim 6 uses failure localization; claim 13 separately uses sensor
  attribution and counterfactual-removal validation.

## Following Directions

Currently supported: compliant self-assessment, `SETUP.md`, `ATTRIBUTION.md`,
accurate requirements, README What It Does, Quick Start, Evaluation, and the
self-reflection. Individual Contributions is correctly not selected for a solo
project.

Still missing:

1. Record the demo video at the course-specified length with no code shown.
2. Record the technical walkthrough at the course-specified length.
3. Replace the pending README video entries with direct links.

These missing items provide five raw points, although Following Directions is
capped at 15. The course-site duration specifications were not present in the
provided handout and must be checked before recording.

## Cohesion

The checked non-video items total 16 raw points and therefore reach the 15-point
cap: unified goal, meaningful real-world research problem, documented
problem-to-evaluation progression, justified design decisions, objective-linked
metrics, no unrelated ML components, and a modular codebase. The focused app
now exposes the five NoBOOM paper baselines, six course comparison architectures,
and one ideal-directed dual-scale flagship; rejected branches and the
single-metric selection ablation remain reproducible
evidence rather than primary UI clutter.

## Remaining Risks

- A grader could require public hosting for the word `deployed`; the ML cap does
  not depend on this claim.
- The NoBOOM comparison is correctly labeled as a reported-value
  reimplementation on the selected BPW dataset.
- Four NoBOOM paper methods currently display authors' reported metrics rather
  than independent project reruns. Reproducing them would strengthen the
  research story but is not needed for the selected 15 ML claims.
