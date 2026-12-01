# PCA and autoregressive anomaly detection on 3W

The detector raises a binary alarm when a three-minute sensor window looks
like an annotated undesirable event in an operating well. Benchmark 2
labels both sampled transitions into faults and sampled established faults
as positive. The six eligible types include spurious downhole safety
valve closure, rapid productivity loss, and hydrate in the production line.
The same alarm applies to each event type. Detection delay measures the
first correctly alarmed sampled window relative to the annotated onset.

The detector combines distances to normal windows with two residual models.
It fits on the nine normal training windows from each real recording.
All versions used the verified 432 real test windows.

## Architecture and calibration

- **Level prototypes.** Represent a window by six per-sensor statistics. A
  prototype is the representation of a normal training window. Divide the
  test window's average distance to normal prototypes by the median of the
  corresponding leave-one-out distances among normal prototypes.
- **PCA reconstruction.** Fit the normal subspace on standardized training
  rows. Retain half the available sensor dimensions and score how atypical
  the reconstruction residuals are using the same prototype method. PCA is
  supplementary to the lectures. [PCA residuals](https://doi.org/10.1080/00401706.1979.10489779)
- **Causal ridge forecast.** Predict the next one-step sensor increment
  from the latest observation and changes over the previous 1, 5, and 15
  observations. Build these pairs within each window. The forecast
  residuals get their own normal-window prototypes.

The first version uses a weighted sum of log distance ratios. The simulator
selected Euclidean distance to all nine normal prototypes, weights of
0.65 for levels, 0.05 for the PCA residuals, and 0.30 for forecast residuals,
with a cutoff of 3.25 on the resulting distance scale. The residual ratios
are clipped to [0.5, 3] before taking logs. The next version learns a logistic
combination using labeled simulations. Four folds keep recordings intact,
balance event types, and produce held-out simulated predictions for selecting
the regularization and threshold.

A third version also represents the end of the window at a shorter time
scale. Simulation selected the last 30 observations and a 0.15 weight
within the level branch. This preserves the full-window score and gives
recent changes more influence when a fault has just begun.

Lecture 02, slides 31 and 35, supplies L2 shrinkage and validation-based
selection. Lecture 03, slides 9, 18, and 27, supplies logistic scoring,
standardization, and the detection/false-alarm tradeoff. Lecture 04, slides
10 and 37, supplies score aggregation and controlled ablation. Lecture 09,
slide 29, motivates restricting each prediction to earlier observations.

The calibration budget allowed 225 false alarms among 2,556 normal
simulated windows (8.80%). Each version froze its
settings on the 426 simulations before scoring real windows. The later
versions were designed after seeing aggregate real results from earlier
iterations, so the follow-up results are exploratory. The original
benchmark also overlaps nominal training and test rows in 13 recordings.

## Real benchmark

| Detector | Mean micro-F1 | Pooled fault F1 | False alarms / 216 | Episodes caught / 36 |
| --- | ---: | ---: | ---: | ---: |
| Vargas Isolation Forest | 0.726852 | 0.7230 | 56 | 33 |
| Sensor-dynamics detector | 0.863426 | 0.8557 | 18 | 35 |
| Sensor-dynamics detector with logistic fusion | 0.844907 | 0.8278 | 12 | 34 |
| Sensor-dynamics detector with a short-window branch | 0.870370 | 0.8647 | 19 | 35 |

Relative to Vargas, the first detector gained 13.66 percentage points in
micro-F1 (95% paired well interval +9.28 to +19.29 points). The short-window
version gained 14.35 points (95% interval +9.52 to +20.06 points) and reduced
false alarms from 56 to 19. [Full numerical results](3w_sensor_dynamics.json)

## Short-window revision diagnostic

The original model uses full 180-reading level summaries and assigns
30% of its score to the forecast when that branch is on. In the
later short-window model, the level score mixes the full
180-reading summary with one for the final 30 readings, and the
forecast weight is 15%. Both use the same 3.25 cutoff. The following
diagnostic uses the saved branch scores and keeps PCA off throughout.

| Level summary | Forecast weight | Fault windows caught / 216 | False alarms / 216 | Mean micro-F1 |
| --- | ---: | ---: | ---: | ---: |
| 180 readings only | 30% | 175 | 18 | 0.863426 |
| 180 readings only | 15% | 180 | 20 | 0.870370 |
| 180 readings plus a separate last-30 score | 30% | 174 | 18 | 0.861111 |
| 180 readings plus a separate last-30 score | 15% | 179 | 20 | 0.868056 |

Reducing the forecast weight accounted for five additional fault detections
and two additional false alarms in this comparison. Adding the last-30
level score removed one of those detections at either forecast weight.

## Two-factor model ablation

The four variants use the original full-window configuration, fitted
training models, distances, window boundaries, and cutoff. Removing a
branch moves that branch's weight to the level score. The two independent
design choices are whether to use the normal PCA subspace and whether to
use the causal forecast.

| PCA branch | Forecast branch | Mean micro-F1 | Fault windows caught / 216 | False alarms / 216 |
| --- | --- | ---: | ---: | ---: |
| Off | Off | 0.858796 | 185 | 30 |
| On | Off | 0.858796 | 185 | 30 |
| Off | On | 0.863426 | 175 | 18 |
| On | On | 0.863426 | 175 | 18 |

The PCA branch at its selected weight changed no decisions. Adding the
forecast removed 12 false alarms and missed 10 additional fault windows
in aggregate. The fact that these two effects differ explains the slight
improvement in the benchmark metric.

### Replacing the PCA branch

PCA uses a common low-dimensional subspace. We tested a different way to
learn cross-channel relationships. For each sensor, a ridge regression
predicts that sensor from the other sensors at the same timestamp. A large
residual means one sensor disagrees with what the others imply. The
existing forecast still measures departures over time. The ridge penalty
uses the weight shrinkage from Lecture 02, slide 31.

We kept the short-window version's forecast weight, level-window mix,
distance, windows, and 3.25 cutoff fixed. We compared replacement weights
of 5%, 15%, and 30% on the same 426 simulated recordings under the original
false-positive ceiling. All three scored 92.16% mean micro-F1 with 7.79%
false positives. The frozen tie rule chose 5%, matching PCA's weight.

| Relationship branch | Mean micro-F1 | Fault windows caught / 216 | False alarms / 216 |
| --- | ---: | ---: | ---: |
| Off | 0.868056 | 179 | 20 |
| PCA | 0.870370 | 179 | 19 |
| Cross-sensor ridge | 0.870370 | 179 | 19 |

Both branches suppressed the same borderline false alarm in
`2/WELL-00010_20171218200131.csv`. Without either branch, the window scored
3.260. The ridge branch changed 194 scores relative to PCA and reproduced all
432 decisions. This follow-up was designed after seeing prior real benchmark
results. It supports a one-window effect for including a relationship branch
in this version and provides no evidence of an advantage for the replacement.
[Numerical results](3w_pca_replacement.json)

## Simulation weight comparisons

The rerun refit the detector components on the same 426 simulated
recordings and verified the cohort fingerprint against the saved
short-window calibration. It matched the original ridge grid exactly.
Each trial scored the same 5,112 windows, split evenly between fault
and normal. We held nine Euclidean neighbors, a 15% forecast weight,
a 15% share of the level branch for the last 30 readings, and the
3.25 cutoff fixed. The screen was off. The level branch received the
score weight left after accounting for the forecast and relationship
check. The audit covers the settings used to choose the weights.

| Relationship check | Weight | Correct / 5,112 | Faults caught / 2,556 | False alarms / 2,556 | Decisions different from 5% ridge |
| --- | ---: | ---: | ---: | ---: | ---: |
| Off | 0% | 4,686 | 2,354 | 224 | 25 |
| PCA | 5% | 4,711 | 2,354 | 199 | 0 |
| PCA | 15% | 4,710 | 2,353 | 199 | 1 |
| PCA | 30% | 4,709 | 2,352 | 199 | 2 |
| Cross-sensor ridge | 5% | 4,711 | 2,354 | 199 | 0 |
| Cross-sensor ridge | 15% | 4,711 | 2,354 | 199 | 0 |
| Cross-sensor ridge | 30% | 4,711 | 2,354 | 199 | 0 |

The simulation budget allowed 225 false alarms out of 2,556 normal windows
(8.80%). With either check at 5%, the detector cleared 25 more normal
windows and kept all 2,354 detections. All three ridge weights made the
same decisions, so the tie-break chose 5%, matching PCA. Cross-sensor
ridge lets us inspect which sensor disagrees with the others.

The same rerun also verified the forecast comparison. We held PCA at
5% and varied the forecast at the selected short-window settings.

| Forecast weight | Correct / 5,112 | Faults caught / 2,556 | False alarms / 2,556 |
| --- | ---: | ---: | ---: |
| 5% | 4,676 | 2,361 | 241 |
| 15% | 4,711 | 2,354 | 199 |
| 30% | 4,711 | 2,354 | 199 |

The 5% forecast exceeded the false-alarm budget. The 15% and 30%
forecasts tied at these settings. The selection rule favored the smaller
total weight outside the level branch. The final full-window detector
retained 15% forecast and 5% ridge after removing the separate last-30
score, so the remaining 80% goes to full-window levels.

[Forecast selection code](../../benchmark/src/process_sentinel/three_w/sensor_dynamics.py#L244)
· [Ridge selection code](../../benchmark/scripts/studies/ridge_weight_selection.py#L48)
· [Complete rerun results](3w_relationship_weight_audit.json)

## Error analysis

![Two benchmark errors with each branch's score contribution](figures/3w_sensor_dynamics_failures.png)

**False alarm on event 8.** The selected window was labeled normal and
ended 85 seconds before annotated onset. Its level contribution was
9.02 of the 9.41 log score. In the raw data, the lowest P-MON-CKP
reading in that window was about 6,031 training standard deviations
below its mean. The training pressure was tightly concentrated, so this
change dominated the level score. The label establishes a false alarm
for the benchmark and leaves open whether the pressure was a precursor.

**Missed first window on event 6.** This transition-labeled window ended
at the first annotated quick restriction in the production choke. Of 180
readings, 102 were labeled normal, 77 were unlabeled, and one was labeled
as a transition. Its score of 3.17 fell just below the 3.25 cutoff.
Most of the three-minute context precedes the annotation. Event 5 accounted
for 13 of 41 missed fault windows. Event 1 had the highest missed fraction
(6 of 18), and event 6 produced the most false alarms (7 of 18 total).

## Input treatment and training augmentation

The original feature-based notebook fills missing sensor values with zero
before window extraction and uses training statistics to filter sensor
channels. Large readings that survive the pipeline can still influence
the resulting features. [Vargas notebook](https://github.com/ricardovvargas/3w_dataset/blob/507442cd550cd5dfcb42948c693b20bd4bac116b/demo_2_benchmark_anomaly_detection.ipynb)

This diagnostic study keeps the frozen model settings and compares two
data treatments independently and together on the same recordings and
window boundaries. The existing missing readings and extreme sensor
values supply the test conditions. Causal fill propagates the
last observed value within the window and uses the nominal training
median until a value appears. Tail clipping uses only nominal training
rows to estimate the 1st and 99th percentiles and extends each bound by
three times that percentile span.

| Input treatment | Mean micro-F1 | False alarms / 216 |
| --- | ---: | ---: |
| Original zero fill | 0.863426 | 18 |
| Causal fill | 0.863426 | 24 |
| Tail clipping | 0.861111 | 18 |
| Both | 0.861111 | 24 |

### Audit of the missing-reading treatment

All 2,766 changed sampled cells come from the training windows of one
recording, `2/WELL-00011_20140515110134.csv`. The pressure and temperature
channels P-TPT and T-TPT were missing for the first 616 observations,
roughly ten minutes. Overlapping training windows account for repeated
cells. The number of unique changed raw cells was 1,224.

Each changed cell used the nominal training median because no previous
observation was available within its window. Across all four pressure
channels, there were 43,266 missing sampled training cells and 54,000
missing sampled test cells. For every missing pressure cell, the recording
had no earlier observed value for that channel, even before the start of its
window. Counts include repeated cells from overlapping windows. These windows
cannot establish the effect of carrying a stale pressure reading forward.
Filling with the median
changed 1,383 of 1,620 sampled training values per affected channel and
changed no test sensor values. The refitted detector alarmed on all 12
test windows in this recording, up from zero. Six were faults and six
were normal. The comparison measures the fallback's effect on the learned
baseline in one recording.

With median fill, the training pressure standard deviation fell from
about 8.03 million to 1,525 in the dataset's pressure units. The test
score ranges separate on this recording: 4.29–6.38 for normal windows
and 10.69–495.69 for faults. Both ranges exceed the frozen 3.25 cutoff.
The alarm counts therefore reflect a shifted score scale at the shared
cutoff. A validation study would be needed to quantify the performance
of a separately calibrated imputation rule. [Cell and alarm audit](3w_forward_fill_audit.json)

An independent autoencoder study tests whether Gaussian noise added to the
training input helps reconstruction-based detection. Both fits use the
same initial weights, batch order, optimizer, number of epochs, and
nominal-training cutoff rule. The augmented fit adds noise with a standard
deviation of 0.10 sensor standard deviations to the input and reconstructs
the clean targets.

| Autoencoder test conditions | Clean training | Gaussian-augmented training |
| --- | ---: | ---: |
| Original windows, mean micro-F1 | 0.590278 | 0.590278 |
| Original windows, false alarms | 175 | 175 |
| Windows with added Gaussian noise of 0.20 standard deviations, mean micro-F1 | 0.581019 | 0.581019 |
| Windows with added noise, false alarms | 179 | 179 |

Augmentation produced no change in these aggregate scores or alarm counts.
The evaluation measures its effect under both the original benchmark
and a controlled test perturbation.

## Reproduce

The original replay supplies the verified Isolation Forest control.
Use the pinned archive to extract the simulated recordings.
[Reproduction setup](../../SETUP.md#3-replay-the-authors-notebook-on-python-368)

```powershell
python -m benchmark.scripts.data.prepare_dataset external/3w_dataset/data/data.7z --simulated
python -m benchmark.scripts.models.run_sensor_dynamics calibrate data/raw/3w-benchmark2-simulated/data
python -m benchmark.scripts.models.run_sensor_dynamics evaluate data/raw/3w-benchmark2/data
python -m benchmark.scripts.models.run_sensor_dynamics calibrate-stacked runs/3w-sensor-dynamics/simulation_components.csv --output runs/3w-sensor-dynamics-stacking
python -m benchmark.scripts.models.run_sensor_dynamics evaluate-stacked data/raw/3w-benchmark2/data --output runs/3w-sensor-dynamics-stacking
python -m benchmark.scripts.models.run_sensor_dynamics calibrate data/raw/3w-benchmark2-simulated/data --multiscale --output runs/3w-sensor-dynamics-multiscale
python -m benchmark.scripts.models.run_sensor_dynamics evaluate data/raw/3w-benchmark2/data --output runs/3w-sensor-dynamics-multiscale
python -m benchmark.scripts.studies.ridge_weight_selection calibrate data/raw/3w-benchmark2-simulated/data
python -m benchmark.scripts.studies.ridge_weight_selection evaluate data/raw/3w-benchmark2/data
python -m benchmark.scripts.studies.ridge_weight_selection audit data/raw/3w-benchmark2-simulated/data --output runs/3w-weight-audit
python -m benchmark.scripts.studies.sensor_dynamics_errors
python -m benchmark.scripts.studies.sensor_input_ablation data/raw/3w-benchmark2/data
python -m benchmark.scripts.studies.forward_fill_audit data/raw/3w-benchmark2/data
```
