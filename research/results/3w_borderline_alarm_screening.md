# Earlier screened short-window model on 3W Benchmark 2

The final flagship drops the separate last-30 score and scores **87.50%
(378/432)**, with 180 fault detections and 18 false alarms. This page
documents the preceding revision and the evidence for adding screening.
[Final configuration](../../benchmark/configs/3w_main_model.json) · [Final metrics](3w_all_model_metrics.md#flagship)

The short-window detector with borderline alarm screening got **377 of 432
windows right (87.27% mean micro-F1)**. It matched all 179 fault detections
of the previous detector and reduced false alarms from 19 to 18. The
benchmark contains 216 normal and 216 fault windows across 36 real
recordings.

| Detector | Mean micro-F1 | Fault windows caught / 216 | False alarms / 216 |
| --- | ---: | ---: | ---: |
| Vargas Isolation Forest, exact local replay | 72.69% | 154 | 56 |
| Fernandes Local Outlier Factor, notebook rerun | 87.04% | 198 | 38 |
| Previous short-window detector | 87.04% | 179 | 19 |
| Short-window detector with borderline alarm screening | **87.27%** | **179** | **18** |

The detector gains 0.23 percentage points over Fernandes's published
score. The published comparison is on mean micro-F1.
[Published targets and their measurement details](3w_model_inventory.md#published-targets)

## What changed

The main model inherits the frozen short-window detector. Fit
`sklearn.preprocessing.StandardScaler`, the cross-sensor regressions,
the causal ridge forecast, and the normal references using the nine
normal training windows of each recording.
The original score is a weighted sum of log distance ratios. The
full-window level score contributes 68%, the last-30 level score 12%,
cross-sensor residuals 5%, and forecast residuals 15%. The latter two ratios are
clipped to the range 0.5–3 before taking logs. Ridge predicts the next
increment from the latest standardized readings and changes over the
past 1, 5, and 15 observations.

The cross-sensor branch fits one ridge regression per retained channel.
Each regression predicts its channel from the other sensors at the same
timestamp. Its residual measures cross-sensor disagreement. The causal
forecast instead uses earlier observations to predict the next sensor
change. The frozen screen was originally selected with PCA. Replacing
PCA with cross-sensor ridge at the same weight produced the same 432
final decisions. [Relationship branch comparison](3w_screen_refinement.md)

Split the sensor window into six consecutive blocks of 30 readings and
take each sensor's median in each block. Represent the window by the last
two block-to-block changes, the displacement between the first and last
block, and the largest absolute adjacent change. Compare those features to
the nine normal training windows. The numerator is the mean Euclidean
distance from the test feature vector to those nine reference vectors.
The denominator is the median of the nine mean distances computed
between each normal reference vector and its other eight normal
references. A shift ratio close to one means the change resembles what
was typical in those training windows.

Let `S` be the original score ratio, obtained by exponentiating the
weighted log score. Let `D` be the shift ratio. Both are dimensionless.
The screen width is how far above the base alarm cutoff a score can be
and still require the sensor-shift check. The model adds the width on its
log-score scale. The selected width of 0.025 multiplies the base ratio
cutoff by `exp(0.025)`, about 1.0253. This puts the upper edge at
`3.25 × exp(0.025) ≈ 3.33227`. A wider band sends more above-cutoff
windows through the check.

| Original score ratio `S` | Decision |
| --- | --- |
| At or below 3.25 | Clear the window |
| Above 3.25 and through the band's upper edge | Alarm only if `D > 1.25` |
| Above the band's upper edge | Alarm |

This applies the decision threshold and false-alarm tradeoff in Lecture 03,
slides 9 and 27. Feature engineering and the two-score decision rule are
project design choices.

One normal window changed. Sample 5 of
`5/WELL-00017_20140319141450.csv` ended 191 seconds before
the annotated fault. The base score was 3.25043 and the shift ratio was
0.87178. The original cutoff fired and the shift screen cleared the window.
All other 431 decisions matched the parent detector.

## Simulation and real comparison

Settings were selected from 426 simulated recordings before each new run on
the real windows. The screen made the same decisions as the parent on
simulation. The grid's tie rule selected the band and corroboration cutoff.
The real benchmark has informed
earlier project iterations, so this is an exploratory benchmark result.
The paired 95% well-bootstrap interval for the micro-F1 gain over the parent
is 0.00 to +0.71 percentage points. Against the Vargas replay the
corresponding gain is +14.58 points, with a +9.57 to +20.50 point interval.
The Fernandes notebook uses the same extraction code and sampling
settings as Vargas's. Its saved output lists the same 52 candidates and
36 inclusions. All 52 candidate CSVs match the Fernandes repository after
normalizing line endings. The real test set contains 432 windows, twelve
per recording. Fernandes et al. used 426 separate simulated recordings
to select classifier settings and report simulation results. The real
comparison uses their Local Outlier Factor model. Running their notebook
in Python 3.8.11 with scikit-learn 0.24.2 and tsfresh 0.18.0 reproduced
all 36 published recording scores and the 87.04% mean micro-F1. The
rerun caught 198 fault windows and raised 38 false alarms. The public
artifacts contain scores by recording. The confusion counts and
window decisions in the explorer come from our rerun.
[Replay code](../../benchmark/scripts/replay_3w_fernandes.py) · [Window decisions](3w_fernandes_lof_predictions.csv)
· [Fernandes paper](https://link.springer.com/article/10.1007/s13202-023-01710-6)
· [Published scores by recording](https://github.com/wanderfernandesjunior/mestrado/blob/265efc54dd79a53677def8b32bd3959b494cc78c/results/2-0_anomaly_detection_scores_reais.csv)

The original protocol fits on
nominal windows from each evaluated recording, with overlapping normal
train/test observations in 13 recordings. A grouped held-out-well study
would answer a different generalization question.

| Evidence source | Decision rule | Mean micro-F1 | Fault windows caught | False alarms |
| --- | --- | ---: | ---: | ---: |
| Changes within the window | Require evidence for a borderline alarm | 87.27% | 179 | 18 |
| Changes within the window | Recover borderline non-alarms with strong evidence | 86.81% | 180 | 21 |
| Changes within the window | Adjust the base score using change evidence | 87.04% | 179 | 19 |
| Most recent training windows | Require evidence for a borderline alarm | 87.04% | 179 | 19 |
| Most recent training windows | Recover borderline non-alarms with strong evidence | 87.04% | 179 | 19 |
| Most recent training windows | Adjust the base score using recent references | 86.81% | 177 | 18 |

[All metrics, frozen rules, and decision changes](3w_borderline_alarm_screening.json)

## Reproduce

The [main runner](../../benchmark/scripts/run_3w_main_model.py) reads the versioned
[frozen settings](../../benchmark/configs/3w_main_model.json) and the exact legacy control.
Run it after the original replay.

```powershell
python benchmark/scripts/run_3w_main_model.py data/raw/3w-benchmark2/data --config benchmark/configs/3w_short_window_reference.json --output runs/3w-short-window-reference
```

To repeat the candidate searches, start from the original multiscale
calibration and fixed Benchmark 2 control.
[Sensor-dynamics setup](3w_sensor_dynamics.md#reproduce)

```powershell
python benchmark/scripts/study_3w_sensor_change.py calibrate data/raw/3w-benchmark2-simulated/data
python benchmark/scripts/study_3w_sensor_change.py evaluate data/raw/3w-benchmark2/data
python benchmark/scripts/study_3w_sensor_change.py calibrate data/raw/3w-benchmark2-simulated/data --recent-reference --output runs/3w-recent-reference
python benchmark/scripts/study_3w_sensor_change.py evaluate data/raw/3w-benchmark2/data --output runs/3w-recent-reference
```
