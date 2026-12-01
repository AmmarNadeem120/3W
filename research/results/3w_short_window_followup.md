# Follow-up on the short-window detector

The short-window detector starts from the 180-observation window and gives
the last 30 readings their own level score. It also scores PCA reconstruction
errors and autoregressive forecast errors. It caught 179 of 216 fault windows
and raised 19 false alarms on 216 normal windows. The resulting mean micro-F1
is 376 correct decisions out of 432, or 87.04%. One additional correct
decision would exceed the later paper's published notebook score.
[Model inventory](3w_model_inventory.md)

## Follow-up experiments

- **Refine the cutoff.** Test increments of 0.025 between 2.00 and 4.50
  for the existing detector. Simulation selected the existing cutoff of
  3.25.
- **Use recent errors in the forecast branch.** Choose how many forecast
  errors at the end of the window should enter the score, along with the
  level window, branch weight, and cutoff. Simulation selected the final
  15 forecast errors and a cutoff of 3.625. The level summary still used
  the full window plus the final 30 readings.
- **Give the stronger level score more influence.** Replace the weighted
  geometric mean of the level distances with a weighted power mean.
  This makes an unusually high score on the short window harder to
  dilute with a typical full-window score.
- **Compress extreme sensor values in the level branch.** Apply inverse
  hyperbolic sine to the standardized readings before calculating level
  statistics. This preserves sign and ordering and makes very large
  readings grow more slowly. The forecasts and PCA scores stay on the
  original inputs. Simulation selected a 60-reading window, a 30% share
  within the level branch, and a cutoff of 3.60.
- **Calibrate the forecast cap.** Keep every other setting fixed and
  adjust how much large forecast errors can raise the total score.
  Simulation selected a cap of 2.5 instead of 3.0 on the forecast distance
  ratio.
- **Balance the simulated fault types.** Give each of the four available
  types equal weight when scoring configurations. This reduces the influence
  of the single type that supplies 215 of the 426 simulated recordings.
  Keep the original simulated false-positive ceiling. The selected detector
  used a 60-reading level summary, a 30% forecast weight, and a 3.30 cutoff.

The settings for each experiment were frozen using 426 simulated recordings.
The experiments reused the original 432 real benchmark windows, which had
already informed earlier development. Treat the results as exploratory
comparisons. [Numerical results](3w_short_window_followup.json)

## Results on the original 432 windows

| Variant | Mean micro-F1 | Fault windows caught / 216 | False alarms / 216 |
| --- | ---: | ---: | ---: |
| Original short-window model | 87.04% | 179 | 19 |
| Refined cutoff | 87.04% | 179 | 19 |
| Recent forecast errors | 86.34% | 173 | 16 |
| Stronger recent level score | 87.04% | 179 | 19 |
| Compressed sensor values | 75.00% | 109 | 1 |
| Calibrated forecast cap | 87.04% | 179 | 19 |
| Equal weight across simulated fault types | 85.88% | 173 | 18 |

Across these six follow-ups, the original short-window model tied for
the highest score at 376 correct windows. A later corroboration rule
cleared one extra normal window. [Borderline alarm screening](3w_borderline_alarm_screening.md)

## Run the comparisons

Start from the frozen multiscale calibration and its simulation component
scores. [Original reproduction commands](3w_sensor_dynamics.md#reproduce)

```powershell
python benchmark/scripts/study_3w_short_window.py calibrate data/raw/3w-benchmark2-simulated/data
python benchmark/scripts/study_3w_short_window.py evaluate data/raw/3w-benchmark2/data
python benchmark/scripts/study_3w_short_window.py calibrate-pooling runs/3w-sensor-dynamics-multiscale/simulation_components.csv --output runs/3w-short-window-pooling
python benchmark/scripts/study_3w_short_window.py evaluate data/raw/3w-benchmark2/data --output runs/3w-short-window-pooling
python benchmark/scripts/study_3w_short_window.py calibrate-compressed data/raw/3w-benchmark2-simulated/data --output runs/3w-short-window-compressed
python benchmark/scripts/study_3w_short_window.py evaluate data/raw/3w-benchmark2/data --output runs/3w-short-window-compressed
python benchmark/scripts/study_3w_short_window.py calibrate-cap runs/3w-sensor-dynamics-multiscale/simulation_components.csv --output runs/3w-short-window-cap
python benchmark/scripts/study_3w_short_window.py evaluate data/raw/3w-benchmark2/data --output runs/3w-short-window-cap
python benchmark/scripts/study_3w_short_window.py calibrate-event-balanced runs/3w-sensor-dynamics-multiscale/simulation_components.csv --output runs/3w-short-window-event-balanced
python benchmark/scripts/study_3w_short_window.py evaluate data/raw/3w-benchmark2/data --output runs/3w-short-window-event-balanced
```
