# 3W Scientific Plan

## Branch Boundary

The `3w-benchmark` branch is a scientific rewrite around the frozen 3W
repository at commit `507442cd550cd5dfcb42948c693b20bd4bac116b`. The previous
implementation remains intact on `main`. Results from the two branches must not
be mixed in one comparison table.

## Research Question

Can a causal temporal model trained without fault labels detect abnormal
three-minute oil-well sensor windows on unseen physical wells more reliably than
the published Isolation Forest baseline at a fixed false-positive operating
point?

This question determines the data split, model inputs, threshold policy, and
metrics. The locked test is not used to select any of them.

## Published Reproduction

The reproduction is a compatibility protocol, not model development. It keeps:

- the authors' 52 candidate real instances and 36-instance eligibility rule;
- the eight sensor columns and six eligible event types;
- 180-observation windows, 60/40 normal split, and 15-sample cap;
- per-instance train-only scaling and minimal tsfresh feature set;
- four One-Class SVM kernels, Isolation Forest, and the dummy detector;
- fixed seed 1 and no parameter tuning; and
- per-instance micro-F1 followed by the mean and sample standard deviation.

The acceptance target is Isolation Forest micro-F1 `0.726852` with sample
standard deviation `0.182151`, rounded to six decimals. Because this is
single-label classification, the paper's micro precision, recall, and F1 all
equal accuracy. Fault-positive metrics are reported separately and never used
to alter the reproduction.

## Claim 3: Time-Series Anomaly Detection

The evidence is the complete executable path, not the subject matter alone:

1. Validate timestamped multivariate instances with eight process sensors.
2. Preserve physical instance and well boundaries before making windows.
3. Fit imputation, sensor selection, and scaling on normal training data only.
4. Build past-only windows without crossing an instance boundary.
5. Train nominal models and produce one anomaly score per evaluation window.
6. Calibrate a threshold on validation-normal data under a declared FPR budget.
7. Select configurations on development wells and evaluate once on locked wells.
8. Report fault F1, fault recall, FPR, paper micro-F1, and uncertainty by well.

Required artifacts are the frozen instance manifest, split manifest, fitted
preprocessing metadata, model checkpoint, per-window prediction table, summary
report, and automated leakage tests.

## Claim 4: Distinct Time-Series Architecture

A Temporal Convolutional Network (TCN) applies one-dimensional convolutions
along time. Causal left padding guarantees that output at time `t` cannot use a
sample after `t`. Dilations `1, 2, 4, 8` spread kernel taps across increasingly
long histories. Residual blocks let deeper temporal layers learn corrections to
their inputs and stabilize optimization.

The proposed flagship has two causal encoders:

- a level branch receives standardized sensor values;
- a derivative branch receives causal first differences;
- their final temporal states are fused to predict future sensor values; and
- the anomaly score is derived from the strictly future forecast residual.

Claim evidence requires a diagram, parameter count, receptive-field
calculation, strict past-to-future dataset test, causal-convolution test,
training/validation curves, and grouped held-out results. Merely importing a
TCN implementation is not sufficient.

## Claim 5: Substantive Preprocessing

This claim remains provisional until the data audit quantifies both challenges.
The intended challenges are:

1. **Missing and unavailable sensors.** Compare the paper's zero fill with a
   causal forward fill plus a train-normal fallback and missingness indicators.
2. **Cross-well scale and availability shift.** Compare naive pooled scaling
   with fit-only scaling and train-only low-information sensor filtering.

The report must show missingness and scale distributions by sensor and well,
then measure downstream changes in FPR and fault recall. Implementing cleaning
without measuring its impact does not satisfy this claim.

## Claim 6: Error Analysis

The locked report will identify rather than merely count failures:

- confusion matrix and per-event-type fault recall;
- per-well FPR and fault recall;
- transition versus in-regime recall;
- representative true positive, false positive, and false negative timelines;
- score and threshold traces for each selected case; and
- sensor-residual contributions at the first alarm or strongest missed fault.

The discussion must connect failures to observable properties such as a missing
sensor, operating-scale shift, short transition, or fault type. A metric table
alone is not error analysis.

## Claim 8: Controlled Ablation

Lecture 04's depth ablation holds the parameter budget constant while changing
the component under study. We follow the same principle with a two-factor
design:

| Variant | Derivative information | Temporal dilation |
|---|---|---|
| Full flagship | present | present |
| No derivative | removed | present |
| No dilation | present | replaced by dilation 1 |
| Neither | removed | replaced by dilation 1 |

All four cells use identical well splits, seeds, epochs, optimizer, batch size,
threshold policy, and metrics. The derivative ablation keeps its encoder and
zeros its fused representation, preserving the parameter count. Changing
dilation changes receptive field but not parameter count. Main effects and the
interaction are reported across seeds with uncertainty.

This is claimable only after the full model is frozen. If the components cannot
be isolated or the controls drift between runs, the work is a model comparison,
not an ablation, and the claim will be dropped.

## Comparison Boundary

The published value is compared only with the exact reproduction. Every new
model is compared with an Isolation Forest rerun under the same grouped
extension protocol. A result from one protocol must never be labeled as a
direct numerical win in the other.
