# Benchmark, model, and rubric audit

The primary detector remains **short-window sensor dynamics with cross-sensor
ridge and borderline alarm screening**. It scored **377/432 correct
(87.27% mean micro-F1)** with **18 false alarms and 179 detected fault
windows**. The nine-setting validation sweep recovered that screen
configuration on simulations. [Main model and exact decision rule](3w_borderline_alarm_screening.md)

## Full-cohort results and metric definitions

Every row with a local result below uses the original 432 real windows
from 36 recordings. There are 216 known normal and 216 fault windows.
The benchmark's mean micro-precision, micro-recall, and micro-F1 are
equal to one another in this single-label setting. Fault precision is
the fraction of alarmed windows that were faults. Fault recall is the
fraction of fault windows alarmed on. Fault F1 combines those two
fault-positive results. False-positive rate is the fraction of normal
windows alarmed on.

**First sampled fault window** is the earliest fault-labeled window
sampled by Benchmark 2 for each recording. The “first” column counts
how many recordings alarmed on that window. Episodes caught counts
recordings with at least one correctly alarmed fault window. Delay
measures the end time of the first correctly alarmed fault window
relative to annotated onset. The median is over detected episodes.
These measurements describe the sampled windows.

| Detector | Micro-F1 | Fault precision | Fault recall | Fault F1 | FPR | Episodes caught / 36 | First / 36 | Median delay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Vargas Isolation Forest, exact replay | 72.69% | 73.33% | 71.30% | 72.30% | 25.93% | 33 | 18 | 0 s |
| Fernandes et al., published notebook | 87.04% | — | — | — | — | — | — | — |
| **Main screened cross-sensor ridge** | **87.27%** | **90.86%** | **82.87%** | **86.68%** | **8.33%** | **35** | **16** | **122 s** |
| Two-signal rescue refinement | 87.27% | 89.27% | 84.72% | 86.94% | 10.19% | 35 | 18 | 0 s |
| PCA reconstruction | 66.44% | 60.11% | 97.69% | 74.43% | 64.81% | 36 | 31 | 0 s |
| Denoising autoencoder | 59.03% | 55.04% | 98.61% | 70.65% | 80.56% | 36 | 33 | 0 s |
| Stacked LSTM | 76.16% | 71.98% | 85.65% | 78.22% | 33.33% | 35 | 26 | 0 s |
| Stacked LSTM trained on CUDA | 76.16% | 72.16% | 85.19% | 78.13% | 32.87% | 35 | 25 | 0 s |
| Causal Transformer | 72.92% | 75.92% | 67.13% | 71.25% | 21.30% | 29 | 17 | 0 s |
| Four-model ensemble | 62.50% | 57.26% | 98.61% | 72.45% | 73.61% | 36 | 33 | 0 s |
| Sensor dynamics, fixed blend | 86.34% | 90.67% | 81.02% | 85.57% | 8.33% | 35 | 15 | 122 s |
| Sensor dynamics, logistic blend | 84.49% | 93.06% | 74.54% | 82.78% | 5.56% | 34 | 11 | 310 s |
| Short-window PCA or cross-sensor ridge, before screening | 87.04% | 90.40% | 82.87% | 86.47% | 8.80% | 35 | 16 | 122 s |
| Learned fusion, momentum SGD | 86.81% | 90.77% | 81.94% | 86.13% | 8.33% | 35 | 15 | 138 s |
| Learned fusion, Adam | 86.81% | 90.77% | 81.94% | 86.13% | 8.33% | 35 | 15 | 138 s |
| Learned fusion, AdamW | 86.81% | 90.77% | 81.94% | 86.13% | 8.33% | 35 | 15 | 138 s |

The main model gained 14.58 percentage points over the Vargas replay and
one correct window over Fernandes's published score. The paired interval for
its one-window gain over its own parent includes zero.
[Vargas reproduction](3w_benchmark2_legacy.md) · [Fernandes paper](https://link.springer.com/article/10.1007/s13202-023-01710-6)
· [Main benchmark](3w_borderline_alarm_screening.md)

The [complete metrics tables](3w_all_model_metrics.md) and [CSV](3w_all_model_metrics.csv) include the repeated
experiments and ablations, all confusion counts, micro-metric standard
deviations, and recordings with any false alarm. The
[model inventory](3w_model_inventory.md) describes the architectures.
Separate subset ROC AUC and average precision are in the
[operating-point report](3w_operating_points.md#validation-only-threshold-study).

## Data splits

- **Original Benchmark 2 is Vargas's evaluation recipe for the 3W dataset.**
  For each of 36 eligible real recordings, fit a detector on nine normal
  windows. Test it on six normal and six fault windows from that same
  recording. This gives 432 test decisions. The original notebook uses
  fixed settings. The flagship uses this same per-recording fit and test
  procedure, with its alarm-screen settings calibrated separately on
  simulations. The original sampler shares some timestamps between normal
  train and test windows in 13 recordings. The real cohort has also
  informed multiple project iterations. [Exact replay](3w_benchmark2_legacy.md)
- **The optional neural score adjustment was a separate experiment.** We
  tried using a small neural network to adjust the alarm score based on
  seven existing sensor scores. Its weights and input scaler were fitted
  on 319 simulated recordings, its alarm cutoff was selected on 107 other
  simulated recordings, and it was evaluated on the 432 original real
  benchmark windows. The simulation split is by recording and stratified
  by event type. The underlying detector still fits on each recording's nine
  normal windows. The neural variant scored 86.81% on the real benchmark.
  The flagship uses the original fixed blend and alarm screen.
  [Prior experiment](#prior-optimizer-experiment)
- **The held-out-well plan asks whether one shared model works on new wells.**
  The split puts all eligible recordings from a well in a single partition.
  It assigns 7 wells and 20 recordings to training, 3 wells and 7 recordings
  to validation, and 5 wells and 9 recordings to test. The manifest was
  verified. An earlier threshold experiment used the validation and test
  wells with per-recording normal fits. Training one pooled model solely
  on the seven training wells and testing it on the five test wells is
  still pending. [Frozen split](../configs/3w_extension_split.json)

## Claim 7 — Flagship screen tuning

The separation of validation choices from real evaluation follows
Lecture 02, slide 35. The false-alarm ceiling and changing thresholds
apply Lecture 03, slides 9 and 27.

For the flagship, we fixed the four branch scores and base cutoff. We
swept two settings of its alarm screen on 107 simulated recordings
(1,284 windows). The band width controls how far above the base cutoff
an alarm can be and still require a second check. The shift ratio
threshold controls how unusual the change must be to confirm it. The
false-alarm ceiling was the existing flagship's 49 of 642 normal
validation windows.

| Band width in log-score units | Micro-F1 at ratio 1.25 | At 1.50 | At 2.00 | Correct / 1,284 | Faults caught / 642 | False alarms / 642 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.025** | **92.06%** | 92.06% | 92.06% | 1,182 | 589 | 49 |
| 0.15 | 91.98% | 91.98% | 91.98% | 1,181 | 588 | 49 |
| 0.30 | 91.82% | 91.82% | 91.82% | 1,179 | 585 | 48 |

The three shift thresholds tied on validation counts within each band
width. The tie rule selected 1.25 at width 0.025, recovering the existing
flagship configuration. We carried that selected setting to real Benchmark 2.
It scored **87.27% (377/432)**, with 179 fault windows caught and 18 false
alarms. The 91.98% and 91.82% values are simulation results for wider bands.
The 107 recordings came from the 426-recording simulation pool used for
earlier calibration. This sweep rechecks the settings on simulated data
apart from the 36 real test recordings. It reuses some of the earlier
calibration data. [Sweep and selection code](../scripts/study_3w_main_validation.py#L113)
 · [Nine-setting grid and real benchmark result](3w_main_validation.json)

The [temporal blend experiment](3w_operating_points.md#validation-only-threshold-study)
remains a supporting comparison.

## Claims 8 and 10 — Regularization and scaling

**Claim 8.** The stacked LSTM and causal Transformer use two techniques
to reduce overfitting on their small normal-training samples.

- **Dropout at 10%** randomly zeros internal activations during training,
  between the recurrent layers in the LSTM and inside the Transformer
  encoder layer. Lecture 05, page 21, explains how dropout reduces reliance
  on individual activations. [Neural model code](../src/process_sentinel/three_w/benchmark2_models.py)
- **Adam weight decay at 0.0001** penalizes large neural weights during
  training. Both flagship regressions also use **L2 ridge regularization**.
  The cross-sensor model predicts a sensor from the other channels at
  the same timestamp. The causal model forecasts its next change from
  past readings. The penalty shrinks their fitted coefficients. Lecture
  02, pages 31–34, covers L2 weight shrinkage.
  [Neural settings](../configs/3w_benchmark2_comparison.json) · [Ridge code](../src/process_sentinel/three_w/sensor_dynamics.py)

Claim 10 uses scikit-learn's `StandardScaler`. Fit one scaler per
recording on the retained sensor columns in the nine nominal training
windows, then reuse the same column-wise means and scales on the test
windows. The goal is to compare pressure, temperature, and flow without
their units dominating distances and residuals. The new learned combiner
also scales its seven input scores using simulation training rows.
[Sensor scaler code](../src/process_sentinel/three_w/features.py)

## Claim 9 — Two evaluation-driven improvements

**Iteration 1. Match the later published score.** The original full-window
blend caught 175 of 216 fault windows. Earlier error review showed that
signals near onset could be diluted in a three-minute summary. We added a
separate level score for the last 30 readings and selected a lighter
forecast weight on simulations. On the same 432 real windows, the
short-window configuration went from 373 to 376 correct decisions
(86.34% to 87.04% mean micro-F1), matching Fernandes's reported aggregate.
It caught four more fault windows and made one more false alarm. The
diagnostic comparison of the two changes
found that the reduced forecast weight drove the gain in the
levels-and-forecast experiment. [Original and short-window results](3w_sensor_dynamics.json)
· [Follow-up isolating the two changes](3w_sensor_dynamics.md#short-window-revision-diagnostic)

**Iteration 2. Clear a false alarm while preserving detections.** The
short-window model caught 179 faults and made 19 false alarms. We added
a corroboration screen for alarms just above the base cutoff. It asks
whether the sensor readings also shifted abnormally across 30-reading
blocks. The screen kept all 179 fault detections and cleared one false
alarm, moving from 376 to 377 correct decisions (**87.04% → 87.27%**).
The corrected normal window ended 191 seconds before annotated onset.
Its base ratio was 3.25043 and its shift ratio was 0.87178, so it failed
the 1.25 confirmation threshold. [Before-and-after results](3w_borderline_alarm_screening.md)

The original screened PCA configuration and the screened ridge variant
made the same 432 decisions at matched settings. The project uses screened
cross-sensor ridge as its single flagship. PCA supplies an ablation
comparison. [Relationship branch comparison](3w_screen_refinement.md#why-cross-sensor-ridge-replaced-pca)

Claim 9 uses the chronological short-window and screen revisions. Claim 7
uses the nine settings of the screen on simulated data. Claim 13 uses
the independent forecast and relationship switches as its primary
contrasts, with the additional factorial cells showing dependence on
settings. The separate [early-detection rescue](3w_screen_refinement.md#further-improvement-checks)
remains a follow-up experiment.

## Claim 12 — Inference timing

The new local study times scoring one **batch of 12 standardized windows**.
We fit each model once per recording, warmed each scorer, took the
median of five scoring repetitions, and aggregated across 36 recordings.
The timer includes each model's internal features and fusion.
CSV loading, window extraction, per-recording scaling, and fitting are
outside the timer. The CPU runtime uses one thread.

| Local detector | Median ms / 12 windows |
| --- | ---: |
| PCA | 0.165 |
| Denoising autoencoder | 0.332 |
| LSTM | 1.237 |
| Transformer | 6.558 |
| Four-model ensemble | 9.128 |
| Weighted LSTM + Transformer | 8.052 |
| Fixed sensor dynamics | 2.302 |
| Logistic sensor dynamics | 1.882 |
| Short-window PCA | 2.386 |
| Short-window cross-sensor ridge | 2.577 |
| Main screened cross-sensor ridge | 3.402 |
| Wider screen / two-signal rescue | 3.380 / 3.440 |
| Learned SGD / Adam / AdamW fusion | 3.985 / 3.981 / 4.002 |

The original saved notebook timings below measure classifier prediction
with features already prepared. The local exact legacy replay averaged
17.30 ms for Isolation Forest. The new batch timings use a different
harness and include some model-specific feature work. Clean autoencoder variants share
the same inference architecture as the denoising autoencoder. The timing
study measures representative runnable architectures and fusion policies.
[Local timing and exact Vargas controls](3w_model_timing.json) ·
[Vargas timing](3w_operating_points.md#authors-other-statistics)

| Vargas notebook model | Mean classifier ms |
| --- | ---: |
| Isolation Forest | 27.317 |
| One-class SVM, RBF | 0.440 |
| One-class SVM, polynomial | 0.485 |
| One-class SVM, sigmoid | 0.478 |
| One-class SVM, linear | 0.517 |
| Dummy | 0.057 |

## Claim 13 — Supporting ablation results

The [24-configuration flagship ablation](3w_flagship_ablation.md) directly
tests the frozen design. The tables below show the earlier experiments.

### Turn PCA and forecasting on and off

Within each detector version, we held the cutoff, fitted references, and
432 benchmark windows fixed. A disabled branch gave its weight back to
the level score. Testing each switch alone and in combination follows the
ablation example in Lecture 04, page 37.

| Detector version | Branches enabled | Correct / 432 | Mean micro-F1 | Faults caught / 216 | False alarms / 216 |
| --- | --- | ---: | ---: | ---: | ---: |
| Original full window | Levels | 371 | 85.88% | 185 | 30 |
| Original full window | Levels + PCA | 371 | 85.88% | 185 | 30 |
| Original full window | Levels + forecast | 373 | 86.34% | 175 | 18 |
| Original full window | Levels + PCA + forecast | 373 | 86.34% | 175 | 18 |
| Short window, screen off | Levels | 370 | 85.65% | 185 | 31 |
| Short window, screen off | Levels + PCA | 370 | 85.65% | 185 | 31 |
| Short window, screen off | Levels + forecast | 375 | 86.81% | 179 | 20 |
| Short window, screen off | Levels + PCA + forecast | 376 | 87.04% | 179 | 19 |

In the original blend, adding the causal forecast removed 12 false
alarms and cost 10 fault detections, a net gain of two correct decisions.
PCA changed zero decisions with forecasting on or off. In the short-window
blend, adding PCA changed one decision with forecasting enabled. The
relationship score cleared one false alarm.
[Original and short-window ablations](3w_sensor_dynamics.md#two-factor-model-ablation)

### Compare relationship branches with the screen on and off

These six runs share the short-window levels, causal forecast, base
cutoff, and real windows. An active relationship branch gets 5% of the
score. The screen asks for corroboration when an alarm is close to the
cutoff. Every variant below caught the same 179 fault windows.

| Relationship branch | Screen off, correct / 432 | Screen off, false alarms | Screen on, correct / 432 | Screen on, false alarms |
| --- | ---: | ---: | ---: | ---: |
| None | 375 (86.81%) | 20 | 376 (87.04%) | 19 |
| PCA | 376 (87.04%) | 19 | 377 (87.27%) | 18 |
| **Cross-sensor ridge** | **376 (87.04%)** | **19** | **377 (87.27%)** | **18** |

The flagship combines **full-window and last-30 levels, the causal ridge
forecast, cross-sensor ridge, and the borderline alarm screen**. Starting
from the unscreened levels-and-forecast model, adding cross-sensor ridge
cleared one normal window and adding the screen cleared another.
The relationship branch cleared sample 5 of
`2/WELL-00010_20171218200131.csv`. The screen cleared sample 5 of
`5/WELL-00017_20140319141450.csv`. Together they gained two correct
decisions, from 375 to 377. PCA and ridge made identical predictions
at matched settings, with the screen either off or on. We chose ridge
because a residual can show which sensor disagreed with the others.
[Unscreened replacement comparison](3w_pca_replacement.json) · [Screened comparison](3w_screen_refinement.md#why-cross-sensor-ridge-replaced-pca)

## Claim 14 — Training curves

We recorded mean squared error at every epoch of the earlier CPU
forecast runs and plotted the median and middle 50% across 36 recordings
for each forecaster. Over 20 epochs the median went from 0.042635 to
0.000857 for the LSTM and from 0.399103 to 0.008066 for the Transformer.
The curves describe how each forecaster learned on normal training
readings. The plotted CPU curves support claim 14. Claim 15 uses device
verification from the separate GPU run.
[Training curves and plot script](3w_benchmark2_comparison.md#training-curves)

## Flagship error analysis

![All flagship false alarms and misses by event type](figures/3w_main_errors_by_event.png)

All 55 errors are in the [error ledger](3w_main_error_windows.csv). The
18 false alarms scored above the screening band. All 37 misses scored
below the original alarm cutoff. Of those 37 misses, 34 occurred during
fault transitions. Event 6 had the largest observed miss fraction,
7/24, and Event 8 had the largest observed false-alarm fraction, 4/12.
The group counts describe all benchmark errors. The next figure reviews
three representative cases in detail.

![Three flagged examples and their positions relative to the alarm cutoff](figures/3w_main_error_cases.png)

- **Strong false alarm, Event 8.** The benchmark labeled the circled
  window normal, 85 seconds before annotated onset. A sharp pressure
  change on P-MON-CKP drove an unusually large score. The score bypassed
  the narrow screen. This can be counted as a false alarm under the
  benchmark annotation. Its physical meaning is uncertain.
- **Missed onset, Event 5.** The circled window ended at the first
  fault-labeled reading. Its three-minute base ratio was 3.040 versus
  the 3.25 cutoff. Its shift ratio was 0.977, near its normal references.
- **Borderline normal window, Event 5.** In the same recording,
  an earlier normal window barely exceeded the base cutoff at 3.25043.
  Its shift ratio of 0.872 was too typical to confirm an alarm. The screen
  corrected this single parent error.

[Case details and counts](3w_main_errors.json)

## Claim 15 — CUDA training

The existing stacked LSTM completed 36 separate 20-epoch fits on an
RTX 3060. The runner verified a CUDA gradient and a parameter update
in every fit. This training run provides the evidence for claim 15.
[Training method, metrics, and device trace](3w_lstm_cuda.md)

## Prior optimizer experiment

The main model itself fits linear ridge regressions. We tested an
optimizer-sensitive variant using the same fitted branches and a
shared shallow MLP. The MLP reads seven level, residual, and change
scores and learns a bounded correction to the existing log score.
This tests whether learned fusion can improve a model that is already
competitive. It applies the minibatch learning and momentum ideas
from Lecture 05, slides 21–23.

Each optimizer trained its own three independently initialized MLPs using
matched seeds, 30 epochs, batch size 128, learning rate 0.01, and weight
decay 0.0001. Each optimizer's inference averaged only its own three
logits. Its cutoff was selected on validation under the main model's
49-false-alarm ceiling.

| Optimizer | Mean final training BCE | Sim validation micro-F1 | Real benchmark micro-F1 | Real faults caught | Real false alarms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Momentum SGD | 0.41346 | 92.06% | 86.81% | 177 | 18 |
| Adam | 0.41135 | 92.06% | 86.81% | 177 | 18 |
| AdamW | 0.41126 | 92.06% | 86.81% | 177 | 18 |
| Frozen main model | — | 92.06% | 87.27% | 179 | 18 |

AdamW had the lowest training loss. All three optimizers tied at the
reported validation and test operating points. The learned fusion
lost two real fault detections against the main model at the same
false-alarm count. The existing two-signal rescue remains useful for
earlier detection. It caught four extra faults and added four false
alarms at the same 87.27% micro-F1.
[Three-optimizer and flag tuning results](3w_main_validation.json) ·
[Rescue experiment](3w_screen_refinement.md#further-improvement-checks)

## Reproduce the new audit

Start from the checked-in main configuration, the extracted simulated
archive, the earlier experiment reports, and the local legacy notebook
replay. The timing runner also consumes the saved logistic blend and
screen-refinement calibrations from their corresponding reports.

```powershell
python scripts/run_3w_main_model.py data/raw/3w-benchmark2/data
python scripts/study_3w_main_validation.py calibrate data/raw/3w-benchmark2-simulated/data
python scripts/study_3w_main_validation.py evaluate data/raw/3w-benchmark2/data
python scripts/study_3w_model_timing.py data/raw/3w-benchmark2/data
python scripts/analyze_3w_main_errors.py
python scripts/build_3w_metric_inventory.py
```
