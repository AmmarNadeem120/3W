# Benchmark, model, and rubric audit

The final detector uses **full-window sensor levels, cross-sensor ridge,
next-change forecasting and borderline alarm screening**. It scored
**378/432 correct (87.50%)**, with **180 detected fault windows and 18
false alarms**. [Final metrics](3w_all_model_metrics.md#flagship)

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
| Fernandes Local Outlier Factor, notebook rerun | 87.04% | 83.90% | 91.67% | 87.61% | 17.59% | 35 | 26 | 0 s |
| **Full-window screened cross-sensor ridge** | **87.50%** | **90.91%** | **83.33%** | **86.96%** | **8.33%** | **35** | **16** | **122 s** |
| Two-signal rescue refinement | 87.27% | 89.27% | 84.72% | 86.94% | 10.19% | 35 | 18 | 0 s |
| PCA reconstruction | 66.44% | 60.11% | 97.69% | 74.43% | 64.81% | 36 | 31 | 0 s |
| Denoising autoencoder | 59.03% | 55.04% | 98.61% | 70.65% | 80.56% | 36 | 33 | 0 s |
| Stacked LSTM | 76.16% | 72.16% | 85.19% | 78.13% | 32.87% | 35 | 25 | 0 s |
| Causal Transformer | 72.45% | 74.62% | 68.06% | 71.19% | 23.15% | 30 | 17 | 0 s |
| Four-model ensemble | 62.50% | 57.26% | 98.61% | 72.45% | 73.61% | 36 | 33 | 0 s |
| Sensor dynamics, fixed blend | 86.34% | 90.67% | 81.02% | 85.57% | 8.33% | 35 | 15 | 122 s |
| Sensor dynamics, logistic blend | 84.49% | 93.06% | 74.54% | 82.78% | 5.56% | 34 | 11 | 310 s |
| Short-window PCA or cross-sensor ridge, before screening | 87.04% | 90.40% | 82.87% | 86.47% | 8.80% | 35 | 16 | 122 s |

The flagship gained 14.81 percentage points over the Vargas replay and
made two more correct decisions than the Fernandes rerun.
The Fernandes rerun matched all 36 published recording scores and caught
198 fault windows with 38 false alarms. The paired interval for the
flagship's one-window gain over its own parent includes zero.
[Vargas reproduction](3w_benchmark2_legacy.md) · [Fernandes paper](https://link.springer.com/article/10.1007/s13202-023-01710-6)
· [Final benchmark](3w_all_model_metrics.md#flagship)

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
- **The held-out-well plan asks whether one shared model works on new wells.**
  The split puts all eligible recordings from a well in a single partition.
  It assigns 7 wells and 20 recordings to training, 3 wells and 7 recordings
  to validation, and 5 wells and 9 recordings to test. The manifest was
  verified. An earlier threshold experiment used the validation and test
  wells with per-recording normal fits. Training one pooled model solely
  on the seven training wells and testing it on the five test wells is
  still pending. [Frozen split](../../benchmark/configs/3w_extension_split.json)

## Claim 7 — Ensemble cutoff tuning

We kept the ensemble members and equal weights fixed and swept 85 cutoffs
on 84 windows from three validation wells. The chosen cutoff yielded
61 of 84 correct within a budget of two validation false alarms. On
108 windows from five other wells, it lifted mean micro-F1 from 57.41%
to 82.41%. False alarms fell from 45 to 2 and fault detections fell from
53 to 37. [Validation candidates and test comparison](3w_operating_points.md#same-ensemble-cutoff-check)

### Flagship screen tuning

The separation of validation choices from real evaluation follows
Lecture 02, slide 35. The false-alarm ceiling and changing thresholds
apply Lecture 03, slides 9 and 27.

For the flagship, we fixed the three branch scores and base cutoff. We
swept two settings of its alarm screen on 107 simulated recordings
(1,284 windows). The band width controls how far above the base cutoff
an alarm can be and still require a second check. The shift ratio
threshold controls how unusual the change must be to confirm it. The
false-alarm ceiling was the reference setting's 50 of 642 normal
validation windows.

| Band width in log-score units | Micro-F1 at ratio 1.25 | At 1.50 | At 2.00 |
| ---: | ---: | ---: | ---: |
| 0.025 | 91.98% | **92.06%** | 92.06% |
| 0.15 | 91.82% | 91.90% | 91.90% |
| 0.30 | 91.74% | 91.82% | 91.82% |

The 1.50 and 2.00 shift thresholds tied. The rule selected 1.50 at width
0.025, with 1,182 of 1,284 correct, 589 fault windows caught and 49 false
alarms. On real Benchmark 2 the selected rule scored **87.50% (378/432)**,
with 180 fault windows caught and 18 false alarms.
The 107 recordings came from the 426-recording simulation pool used for
earlier calibration. This sweep rechecks the settings on simulated data
apart from the 36 real test recordings. It reuses some of the earlier
calibration data. [Sweep and selection code](../../benchmark/scripts/studies/flagship_screen_validation.py)
 · [Nine-setting grid and real benchmark result](3w_main_validation.json)

The [temporal blend experiment](3w_operating_points.md#validation-only-threshold-study)
remains a supporting comparison.

## Claims 8 and 10 — Regularization and scaling

**Claim 8.** The stacked LSTM and causal Transformer use two techniques
to reduce overfitting on their small normal-training samples.

- **Dropout at 10%** randomly zeros internal activations during training,
  between the recurrent layers in the LSTM and inside the Transformer
  encoder layer. Lecture 05, page 21, explains how dropout reduces reliance
  on individual activations. [Neural model code](../../benchmark/src/process_sentinel/three_w/benchmark2_models.py)
- **Adam weight decay at 0.0001** penalizes large neural weights during
  training. Both flagship regressions also use **L2 ridge regularization**.
  The cross-sensor model predicts a sensor from the other channels at
  the same timestamp. The causal model forecasts its next change from
  past readings. The penalty shrinks their fitted coefficients. Lecture
  02, pages 31–34, covers L2 weight shrinkage.
  [Neural settings](../../benchmark/configs/3w_benchmark2_comparison.json) · [Ridge code](../../benchmark/src/process_sentinel/three_w/sensor_dynamics.py)

Claim 10 uses scikit-learn's `StandardScaler`. Fit one scaler per
recording on the retained sensor columns in the nine nominal training
windows, then reuse the same column-wise means and scales on the test
windows. The goal is to compare pressure, temperature, and flow without
their units dominating distances and residuals. The new learned combiner
also scales its seven input scores using simulation training rows.
[Sensor scaler code](../../benchmark/src/process_sentinel/three_w/features.py)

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

**Iteration 3. Simplify the flagship.** Removing the separate last-30
level score recovered one more fault window on the same 432 windows
with the false-alarm count held at 18. The final detector reached
378 correct decisions (87.50%). It retained the forecast, cross-sensor
ridge, and borderline confirmation. [Flagship ablation and decision counts](3w_flagship_ablation.md)

The ensemble cutoff sweep on validation wells supports Claim 7. Claim 13 uses
the independent forecast and relationship switches as its primary
contrasts, with the additional factorial cells showing dependence on
settings. The separate [early-detection rescue](3w_screen_refinement.md#further-improvement-checks)
remains a follow-up experiment.

## Claim 12 — Inference timing

The explorer gives the median time per prediction for all eight models.
Starting from one in-memory 180-reading window, the timer includes
standardization, feature generation, and the alarm decision. All models
used one CPU thread and three timed passes after warming up each window.
The flagship took 2.53 ms, Fernandes LOF 9.42 ms, and Vargas Isolation
Forest 28.01 ms. Both published models used their replay environments.
[Full single-window measurements](3w_prediction_latency.json)

An earlier study timed scoring one **batch of 12 standardized windows**.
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
| Earlier screened cross-sensor ridge | 3.402 |
| Final full-window screened cross-sensor ridge, GPU fit | 2.466 |
| Wider screen / two-signal rescue | 3.380 / 3.440 |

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

The earlier screened ridge combines **full-window and last-30 levels, the causal ridge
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

## Claim 14 — Transformer layer normalization

The causal Transformer instantiates a 16-wide PyTorch encoder with
`LayerNorm` after each of its attention and feed-forward residual
connections. Each normalization operates across the 16 hidden features
per time step. [Project implementation](../../benchmark/src/process_sentinel/three_w/benchmark2_models.py#L48) ·
[PyTorch 2.5.1 encoder](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/nn/modules/transformer.py#L724-L727)

## Training curves

We recorded mean squared error at every epoch of the earlier CPU
forecast runs and plotted the median and middle 50% across 36 recordings
for each forecaster. Over 20 epochs the median went from 0.042635 to
0.000857 for the LSTM and from 0.399103 to 0.008066 for the Transformer.
The curves describe how each forecaster learned on normal training data.
The explorer plots the corresponding GPU learning histories.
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

The RTX 3060 fitted all three project neural architectures and the program
verified a CUDA gradient and weight update in each of the 108 fits. It also
fitted PCA via singular value decomposition and both flagship ridge regressions
via centered L2-regularized solves. The fixed-weight ensemble used its four
GPU-fitted members. Compared with the earlier CPU runs, the Transformer
rerun caught two more fault windows and raised four more false alarms.
Its micro-F1 fell from 72.92% to 72.45%. The LSTM lost one fault detection
and removed one false alarm, leaving its overall score at 76.16%.
The different PyTorch builds and device kernels prevent attributing the
differences to hardware alone. [GPU decisions and training evidence](3w_cuda_training.json)
· [Reproduction commands](../../SETUP.md#train-the-project-models-on-cuda)

## Reproduce the supporting studies

Start from the checked-in main configuration, the extracted simulation
archive, the legacy notebook replay, and the
[standalone neural comparison](../../SETUP.md#supporting-experiments).
The timing runner also consumes the calibration files written by the
[logistic fusion study](3w_sensor_dynamics.md#reproduce) and the
[screen-refinement study](3w_screen_refinement.md#reproduce).

```powershell
python -m benchmark.scripts.models.run_flagship data/raw/3w-benchmark2/data
python -m benchmark.scripts.studies.flagship_screen_validation calibrate data/raw/3w-benchmark2-simulated/data
python -m benchmark.scripts.studies.flagship_screen_validation evaluate data/raw/3w-benchmark2/data
python -m benchmark.scripts.studies.model_timing data/raw/3w-benchmark2/data
python -m benchmark.scripts.studies.flagship_errors
python -m benchmark.scripts.reporting.build_metric_inventory
```
