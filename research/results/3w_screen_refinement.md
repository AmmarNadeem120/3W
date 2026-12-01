# Cross-sensor ridge and screening refinements

The earlier screened ridge uses `StandardScaler` fitted on normal training rows.
Its relationship branch predicts each retained sensor from the other
sensors at the same timestamp. Its causal ridge branch uses previous
observations to forecast the next sensor change. Both use L2-regularized
linear regression from Lecture 02, slide 31. The final decision applies
the [original borderline screen](3w_borderline_alarm_screening.md#what-changed).

## Why cross-sensor ridge replaced PCA

The original 180-reading detector's two-factor ablation found that adding
PCA changed zero decisions. Adding the causal forecast traded ten fault
windows for twelve fewer false alarms and gave a net gain of two correct
decisions. This result applies to the original blend.
[Two-factor ablation](3w_sensor_dynamics.md#two-factor-model-ablation)

The short-window detector uses different weights and level features.
With the screen fixed, we compared its original PCA branch against
cross-sensor ridge at the same 5% weight and against giving that weight
back to the level branch.

| Screened model | Correct windows / 432 | Mean micro-F1 | Fault windows caught / 216 | False alarms / 216 |
| --- | ---: | ---: | ---: | ---: |
| Levels and forecast | 376 | 87.04% | 179 | 19 |
| Levels, forecast, and PCA | 377 | 87.27% | 179 | 18 |
| Levels, forecast, and cross-sensor ridge | 377 | 87.27% | 179 | 18 |

PCA and ridge made the same 432 decisions. Either relationship branch
cleared one normal window that the levels-and-forecast model alarmed on.
Ridge provides a prediction and residual for each sensor, which gives us
a direct way to inspect disagreement. The final flagship retained screened
ridge and dropped the separate last-30 level score.
[Earlier configuration](../../benchmark/configs/3w_short_window_reference.json) ·
[Final configuration](../../benchmark/configs/3w_main_model.json)

## Further improvement checks

The earlier screened detector missed 37 fault windows. Of those, 34 were transition
windows and three were windows from established faults. The two
refinements below were chosen on 426 simulated recordings with the main
model's simulated false-alarm count as the ceiling. Both candidates were
then frozen before evaluating the original real windows. The real
benchmark has already informed earlier iterations.

| Candidate | Mean micro-F1 | Fault-only F1 | Fault windows caught / 216 | False alarms / 216 | Detected at first sampled fault window |
| --- | ---: | ---: | ---: | ---: | ---: |
| Main cross-sensor model | 87.27% | 86.68% | 179 | 18 | 16 / 36 |
| Require additional sustained level evidence for a wider band | 87.27% | 86.68% | 179 | 18 | 16 / 36 |
| Recover borderline misses with both short changes and block shifts | 87.27% | 86.94% | 183 | 22 | 18 / 36 |

The two-signal rescue keeps every primary-model alarm. It also checks
windows with a base score ratio above `3.25 × exp(-0.20) ≈ 2.661`
and at or below 3.25. It adds an alarm only if both change ratios exceed
1.25. The first compares five-reading changes across the last 45
readings with those in normal training windows. The second is the primary
model's shift score across 30-reading blocks.

The wider screen cleared one extra normal window in simulation and
changed no real decisions. The two-signal rule gave four extra real fault
detections and four extra false alarms. Two recovered fault windows
were the first sampled windows of their episodes. Both detectors caught
the same 35 episodes, and the median delay among those episodes fell
from 122 seconds to zero. The two-signal rule is an earlier-detection
operating point. The primary configuration retains the lower false-alarm
rate. [Frozen selections, results, and changed windows](3w_screen_refinement.json)

## Reproduce

After the original replay and simulated data extraction, run:

```powershell
python benchmark/scripts/run_3w_main_model.py data/raw/3w-benchmark2/data --device cpu --config benchmark/configs/3w_short_window_reference.json --output runs/3w-short-window-reference
python benchmark/scripts/study_3w_screen_refinement.py calibrate data/raw/3w-benchmark2-simulated/data
python benchmark/scripts/study_3w_screen_refinement.py evaluate data/raw/3w-benchmark2/data
```
