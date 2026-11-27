# ProcessSentinel Project Plan

## Objective

Build and evaluate a leak-resistant early-warning system for multivariate industrial process data. The project must answer one question: whether temporal context improves fault detection speed without creating an unacceptable false-alarm burden.

## Development Decision Rule

Every substantial experiment must satisfy at least one gate and should satisfy
both whenever possible:

1. **Performance:** improve an honestly held-out metric or reproduce/beat a
   published NoBOOM result under a matched dataset, target, split, and metric.
2. **Course evidence:** complete a distinct rubric capability with quantitative
   evidence, without describing the same work as two different claims.

Same-dataset, same-protocol comparisons take priority. Results from SWaT,
WADI, and Tennessee Eastman provide architectural context but are not treated
as direct leaderboard scores. GPU use is an implementation option only when it
enables a useful experiment; it is not a project objective by itself.

## Non-Negotiable Decisions

- Use only data that can legally and safely appear in a course project.
- Split complete runs before generating windows.
- Fit every transformation on training data only.
- Reserve a calibration set for alert thresholds.
- Keep the locked test set out of model and threshold selection.
- Report unadjusted event and stream metrics rather than inflated point-adjusted scores.
- Build the user interface after the evaluation pipeline is trustworthy.
- Add new model families only when they test a stated hypothesis.

## Phase 0: Data Feasibility Gate

**Decision: PASS on November 22, 2026 for the hard-fault target.**

The selected `batch_dist_ternary_1_butanol_2_propanol_water` subset contains 91 complete runs, 34 operating points, 585,156 time steps, and 18 sensor features. It has one consistent schema and no missing, nonnumeric, duplicate-time, or infinite values. All 28 nominal training runs are clean for the advanced hard-fault label, and 46 of 63 test runs contain hard-fault phases.

Five nominal files contain advanced soft-fault phases. This is intentional target-relative labeling rather than hard-fault contamination. These runs remain eligible for the primary hard-fault benchmark and provide a documented secondary-label challenge for later experiments. See `reports/data_audit_bpw.md`.

Deliverables:

- Verified NoBOOM source, version, license, and citation.
- Inventory of files, processes, runs, sensors, phases, labels, and missingness.
- Documented official split or a deterministic run-level split policy.
- Small local sample that loads without manual editing.
- Reproduction target selected from the paper or repository.
- Go or no-go decision recorded in this document.

Exit criteria:

- At least one process has enough independent normal and anomalous runs for train, validation, calibration, and test partitions.
- Run identifiers make window leakage preventable.
- Labels support detection-delay and false-alarm evaluation.
- The selected data can be redistributed by reference, even if raw files cannot be committed.

All Phase 0 exit criteria are satisfied for the primary hard-fault task.

Fallback order if the gate fails:

1. Tennessee Eastman Process benchmark with the same research question.
2. Public composite-curing imagery for a run-level defect-detection project.
3. A public autoclave thermal dataset plus a clearly documented simulator.

## Phase 1: Reproducible Data Pipeline

- Download or validate raw files with checksums where available.
- Convert source data into a common run-by-time-by-sensor contract.
- Quantify missing values, constant sensors, outliers, sampling gaps, and label imbalance.
- Create deterministic train, validation, calibration, and locked-test manifests.
- Normalize from training statistics only.
- Generate fixed windows without crossing run or phase boundaries.
- Test leakage invariants and shape contracts.

## Phase 2: Baselines

- Standalone sensor z-score baseline: complete.
- PCA reconstruction baseline with four retained-variance configurations:
  complete.
- Thresholds selected on the calibration partition under a declared false-alarm budget.
- Baseline report containing stream predictions, event metrics, detection delay, and failure examples.

The sensor z-score model is the minimum viable scientific result. Every later
model must be compared against it under the same split and metrics.

## Phase 3: Learned Models

- Denoising autoencoder trained on nominal observations: complete.
- Causal temporal Transformer with residual one-step prediction: complete.
- Training curves, early stopping, regularization, and deterministic seeds.
- At least three documented hyperparameter configurations selected on validation data.
- Optional ensemble only after individual models are frozen and only when validation evidence improves.

## Phase 4: Controlled Evaluation

- Common evaluation code for every model.
- AUPRC, event F1, false alarms per hour, and detection delay.
- Bootstrap confidence intervals at the complete-run level.
- Fault-type, process-phase, and sensor-level error analysis.
- Out-of-distribution holdout by fault type or process.
- Ablations for temporal context, whitening, and denoising.
- Qualitative replay examples showing true positives, false positives, false negatives, and late detections.
- Exact NoBOOM ALARM scoring and causal alarm-control cross-validation.
- Paper-matched NoBOOM threshold and causal alarm-control comparison.
- Multi-scale and focused causal refinements against the favorable best of all
  five published NoBOOM metrics.
- Published NoBOOM LSTM-predictor reproduction on a matched protocol.
- Preserve unsuccessful iterations when they directly motivate the next model
  or preprocessing change.

## Phase 5: Application and Delivery

- Streamlit run replay with synchronized sensor traces and anomaly score.
- Warning threshold, first-detection marker, and contributing-sensor view.
- Saved example runs for a reliable demonstration.
- Runnable Streamlit application with repository setup instructions.
- Final README, setup guide, attribution, evaluation results, videos, and self-assessment evidence pointers.

The final operational z-score policy was frozen before locked access and scored
once on November 24, 2026. It meets the 2% FPR objective on the locked set
(`0.68%`) while detecting `63.0%` of events. No post-test model or threshold
tuning is permitted.

## Scope Control

The initial scope excludes LLMs, RAG, reinforcement learning, diffusion models, and automated control actions. They do not answer the research question. The system detects and explains anomalies; it does not claim to operate a real industrial process.
