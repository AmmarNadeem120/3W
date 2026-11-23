# Rubric Evidence Ledger

This file is the project's grading control document. Update it in the same
commit that creates each piece of evidence. A status of `Planned` or `In
progress` is not a claim of completed work.

## Claim Rules

- Submit no more than 15 Machine Learning claims.
- Claim one distinct contribution under one item only.
- Prefer the most specific or highest-value item when two descriptions overlap.
- Do not claim impact-based items until a controlled comparison exists.
- The locked audit set is opened once, after model and threshold selection.
- Every final claim needs a precise code, report, figure, or video pointer.

## Primary Machine Learning Claims

The primary plan contains 12 claims worth 74 raw points. The Machine Learning
category is capped at 73, so one point is intentionally redundant. Claims are
scoped below to avoid counting the same work twice.

| # | Planned rubric item | Pts | Distinct contribution | Completion gate | Status | Evidence pointer |
|---:|---|---:|---|---|---|---|
| 1 | Completed project individually without a partner | 10 | Solo ownership | Final Git history shows one student contributor | In progress | Git history; final self-assessment |
| 2 | Deployed model as functional web application with user interface | 10 | Streamlit replay application and accessible deployment | Another user can select and replay a run from a documented URL | Planned | App source, deployment URL, demo video |
| 3 | Implemented preprocessing pipeline addressing at least two substantive data quality challenges with documented evidence of impact | 7 | Target-relative label handling, constant-channel filtering, and train-only scaling | Controlled before/after table shows performance impact | In progress | `src/process_sentinel/data/`; preprocessing ablation report |
| 4 | Applied ML to time-series forecasting or anomaly detection | 7 | Causal streaming detector with persistence and early-warning semantics | End-to-end detector scores complete runs without future leakage | In progress | Baseline/temporal pipeline and replay evidence |
| 5 | Compared multiple model architectures or approaches quantitatively with controlled experimental setup | 7 | Final frozen bakeoff across statistical, PCA, and learned temporal approaches | Common splits, thresholds, and metrics appear in one table | In progress | `reports/baseline_results.md`; final comparison report |
| 6 | Performed error analysis with visualization and discussion of failure cases | 7 | Dedicated false-positive, false-negative, and late-detection investigation | Visualized examples explain why and where models fail | Planned | Error-analysis report and figures |
| 7 | Conducted ablation study systematically varying at least two independent design choices | 7 | Method choices such as temporal context, denoising, and persistence | Controlled summary varies at least two non-hyperparameter choices | Planned | Ablation configuration and table |
| 8 | Interpretable model design or explainability analysis | 7 | Sensor-level anomaly contributions and learned-model attribution | Attributions are validated on representative true and false alerts | Planned | Explainability module and report |
| 9 | Implemented proper train/validation/test split with documented split ratios | 3 | Immutable complete-run split manifest and locked audit contract | Automated tests prove no run overlap; ratios documented | Substantially complete | `configs/splits/bpw_v1.json`; `tests/test_splits.py` |
| 10 | Used at least three distinct and appropriate evaluation metrics | 3 | Shared operational metric implementation | AUPRC, event recall, EDF, false-alarm burden, and delay are reported | Substantially complete | `src/process_sentinel/evaluation/metrics.py`; metrics report |
| 11 | Documented a design decision where ML approaches were chosen based on technical tradeoffs with supporting evidence | 3 | Accuracy/early-warning/alarm-burden tradeoff decision | README or report cites measured evidence for the chosen model | In progress | Model-selection report; technical walkthrough |
| 12 | In ATTRIBUTION.md, substantive account of AI development tool use | 3 | AI generation, student review, debugging, and rework record | Final account names generated work and concrete corrections | In progress | `ATTRIBUTION.md` |

**Primary raw total: 74 points. Category target: 73 / 73.**

### Non-Overlap Boundaries

- Claim 3 covers data repair and transformation only. It does not claim PCA or
  model-selection credit.
- Claim 4 covers the causal time-series system and streaming semantics. It does
  not claim the individual model comparison.
- Claim 5 covers the controlled bakeoff artifact, not the implementation of
  every participating model.
- Claim 6 covers post-hoc failure investigation, while Claim 8 covers how model
  predictions are attributed to sensors.
- Claim 7 uses methodological choices, not ordinary hyperparameter values.
- Claim 9 covers split construction and leakage tests, separate from the data
  quality transformations in Claim 3.
- Claim 10 covers metric implementation and reporting, separate from the
  interpretation of failures in Claim 6.

## Contingency Claims

These are substitutes, not additions, unless the final evidence is clearly
distinct and the 15-claim limit permits them.

| Candidate rubric item | Pts | Use only when | Replaces or supports |
|---|---:|---|---|
| Conducted systematic hyperparameter tuning using at least three configurations | 5 | Three configurations are selected exclusively on validation evidence | Replace a weaker 3-point claim |
| Documented at least two iterations of model improvement driven by evaluation results | 5 | Two measured evaluation-change-improvement cycles are complete | Replace a weaker 3-point claim |
| Defined and trained a custom neural network architecture | 5 | A student-designed autoencoder or temporal network is trained and documented | Use only if not double-counted as Claim 4 |
| Implemented ensemble method with evidence of impact | 7 | A frozen ensemble materially improves validation and locked-audit results | Replace a weaker claim; do not add a pointless ensemble |
| Implemented real-time ML inference with latency constraints | 7 | Replay or live inference has declared latency limits and measured p95 evidence | Replace deployment-related overlap only if clearly distinct |

## Current Verified Milestones

- Public NoBOOM v1.0.0 release downloaded and checksum verified.
- Selected dataset audited: 91 runs, 585,156 time steps, 18 sensors.
- Complete-run manifest created with a development partition and untouched
  locked audit partition.
- Statistical z-score and PCA baselines implemented and evaluated on development
  data only.
- Current development leader is the sensor z-score baseline, but no candidate
  yet meets the 2% validation false-positive ceiling. This is recorded as an
  honest baseline result, not a qualified model.
- Seventeen automated tests pass as of November 23, 2026.

## Following Directions Checklist

The goal is to exceed the 15-point category cap so one weak item does not cost
the category maximum.

| Requirement | Pts | Status | Evidence pointer |
|---|---:|---|---|
| Self-assessment with no more than 15 ML claims and evidence | 3 | Planned | Final `.docx` |
| `SETUP.md` with tested step-by-step instructions | 1 | In progress | `SETUP.md` |
| `ATTRIBUTION.md` with sources and AI information | 1 | In progress | `ATTRIBUTION.md` |
| Accurate `requirements.txt` or `environment.yml` | 1 | In progress | `requirements.txt` |
| README What It Does section | 1 | Complete | `README.md` |
| README Quick Start section | 1 | In progress | `README.md` |
| README Video Links section | 1 | Placeholder | `README.md` |
| README Evaluation section | 1 | In progress | `README.md` and reports |
| Demo video of correct length for a non-specialist, with no code | 2 | Planned | Direct link pending |
| Technical walkthrough of correct length | 2 | Planned | Direct link pending |
| Completed self-reflection | 3 | Planned | Final self-assessment |

**Available solo-project total: 17 raw points. Category target: 15 / 15.**

## Cohesion Checklist

| Requirement | Pts | Status | Evidence pointer |
|---|---:|---|---|
| README articulates one unified research question | 3 | Complete | `README.md`; `docs/PROJECT_PLAN.md` |
| Demo communicates why the project matters in nontechnical terms | 3 | Planned | Demo video |
| Project addresses a real-world problem tied to concrete research | 3 | Complete | NoBOOM paper, DOI, and data audit |
| Walkthrough shows components working synergistically | 2 | Planned | Technical walkthrough |
| Progression from problem to approach to solution to evaluation | 2 | In progress | Project plan and final README |
| Design choices explicitly justified | 2 | In progress | Model-selection reports and videos |
| Metrics directly measure the stated objective | 2 | In progress | Early-warning and alarm-burden metrics |
| No superfluous point-collecting components | 2 | In progress | Scope-control rule |
| Clean codebase with no stale or unused files | 2 | In progress | Tests and final repository audit |

**Available total: 19 raw points. Category target: 15 / 15.**

## Submission Gate

Do not submit until all of the following are true:

1. At least 73 defensible Machine Learning points are complete without double
   counting.
2. The self-assessment contains 15 or fewer ML claims with precise pointers.
3. README, setup, requirements, attribution, videos, and reflection are final.
4. The locked audit is opened once and its result is reported without tuning.
5. Every claimed impact item has a controlled comparison.
6. The demo and walkthrough tell the same coherent story as the repository.
7. A fresh-clone rehearsal succeeds using only documented instructions.
