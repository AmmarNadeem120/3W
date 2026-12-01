# Factorial ablation of the screened ridge detector

The [earlier screened ridge with the last-30 score](../../benchmark/configs/3w_short_window_reference.json)
made 377 of 432 real window decisions correctly. The controlled experiment
reproduced all 432 of its decisions and tested which parts account for
that result. The [runner](../../benchmark/scripts/study_3w_flagship_ablation.py)
tested 24 combinations of four architectural choices.

| Choice | Settings |
| --- | --- |
| Separate level score over the last 30 readings | Off, on |
| Causal ridge next-change forecast | Off, on |
| Relationship model | None, PCA reconstruction, cross-sensor ridge |
| Borderline block-shift screen | Off, on |

Every variant uses the same nine nominal training windows per recording,
train-only scaling, distance rule, alarm cutoff (3.25), and test windows.
Turning off a component transfers its score weight to levels. Turning
off recent levels assigns all level weight to the full-window summary.
PCA and ridge get the same relationship weight when present. The screen
uses the earlier 1.25× confirmation ratio when enabled in this report.
The [interactive ablation](../../demo/index.html#ablation-study) evaluates the
same choices with the final 1.50× setting and verifies all 432 flagship
decisions. Both follow the controlled-ablation example in Lecture 04, p. 37.

## Build-up from full-window levels

The base scores sensor levels over all 180 readings against the normal
training windows. Adding next-change forecast error moved correct decisions
from 371 to 376. Cross-sensor ridge then moved 376 to 377, and the
borderline screen moved 377 to 378. Adding a separate score for the last
30 readings enabled all components and returned the count to 377. This
path uses the earlier screen threshold and is a sequence through the
controlled variants. The revision history starts from the separate
373-correct model that already included PCA and a heavier forecast weight.

## One change at a time from the flagship

| Change | Real micro-F1 | Real faults caught / 216 | Real false alarms / 216 | Simulated faults caught / 2,556 | Simulated false alarms / 2,556 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Earlier screened ridge with all components on** | **87.27%** | **179** | **18** | **2,354** | **199** |
| Remove causal forecast | 85.65% | 184 | 30 | 2,363 | 239 |
| Remove relationship score | 87.04% | 179 | 19 | 2,354 | 206 |
| Replace ridge with PCA | 87.27% | 179 | 18 | 2,354 | 199 |
| Disable borderline screen | 87.04% | 179 | 19 | 2,354 | 199 |
| Remove separate last-30 level score | 87.50% | 180 | 18 | 2,354 | 201 |

- **Forecasting is the main reason to keep the architecture.** At the
  flagship settings it avoided 12 false alarms at a cost of five real
  fault detections, for seven more correct decisions. Forecasting improved
  accuracy and reduced false alarms in all 12 matched pairs on each cohort.
  In the flagship pair the paired well-bootstrap interval for the real
  false-alarm reduction was 1.96 to 8.59 percentage points.
- **Keep a relationship score and use ridge for sensor-level diagnosis.**
  Keeping a relationship score avoided one false alarm on the real cohort
  and seven on simulations, with identical fault counts. In the flagship
  setting PCA and ridge made identical real decisions. Ridge can report the
  residual for each individual sensor.
- **The screen has a small effect at this operating point.** It cleared
  one real false alarm and changed neither fault detections nor the
  simulation counts. In the other forecasting configurations it also
  cleared one real false alarm each, with unchanged fault detections.
- **The last-30 score is the least settled choice.** Removing it caught
  one additional real fault at the same false-alarm count. It also added
  two simulated false alarms with unchanged simulated fault detections.
  The paired interval for the real gain is 0.00 to +0.76 percentage
  points. The final flagship uses the full-window version and retains the
  separate block-shift check. [Final configuration](../../benchmark/configs/3w_main_model.json)

The 426 simulated recordings are the original calibration pool. The real
cohort is the previously inspected Benchmark 2 test set. This retrospective
ablation quantifies component contributions. A prospective held-out-well
study would test whether the differences repeat.

## Complete factorial results

Each triplet is **correct decisions / fault windows caught / false alarms**.
The real cohort contains 432 windows and the simulation pool contains 5,112.

| Last 30 | Forecast | Relationship | Screen | Real | Simulation |
| --- | --- | --- | --- | ---: | ---: |
| Off | Off | None | Off | 371 / 185 / 30 | 4,675 / 2,366 / 247 |
| Off | Off | None | On | 370 / 184 / 30 | 4,678 / 2,365 / 243 |
| Off | Off | PCA | Off | 371 / 185 / 30 | 4,674 / 2,365 / 247 |
| Off | Off | PCA | On | 370 / 184 / 30 | 4,684 / 2,363 / 235 |
| Off | Off | Cross-sensor ridge | Off | 371 / 185 / 30 | 4,674 / 2,365 / 247 |
| Off | Off | Cross-sensor ridge | On | 370 / 184 / 30 | 4,679 / 2,365 / 242 |
| Off | On | None | Off | 376 / 180 / 20 | 4,709 / 2,354 / 201 |
| Off | On | None | On | 377 / 180 / 19 | 4,709 / 2,354 / 201 |
| Off | On | PCA | Off | 377 / 180 / 19 | 4,709 / 2,354 / 201 |
| Off | On | PCA | On | 378 / 180 / 18 | 4,709 / 2,354 / 201 |
| Off | On | Cross-sensor ridge | Off | 377 / 180 / 19 | 4,709 / 2,354 / 201 |
| Off | On | Cross-sensor ridge | On | 378 / 180 / 18 | 4,709 / 2,354 / 201 |
| On | Off | None | Off | 370 / 185 / 31 | 4,669 / 2,367 / 254 |
| On | Off | None | On | 369 / 184 / 31 | 4,678 / 2,363 / 241 |
| On | Off | PCA | Off | 370 / 185 / 31 | 4,675 / 2,364 / 245 |
| On | Off | PCA | On | 370 / 184 / 30 | 4,680 / 2,361 / 237 |
| On | Off | Cross-sensor ridge | Off | 370 / 185 / 31 | 4,671 / 2,366 / 251 |
| On | Off | Cross-sensor ridge | On | 370 / 184 / 30 | 4,680 / 2,363 / 239 |
| On | On | None | Off | 375 / 179 / 20 | 4,686 / 2,354 / 224 |
| On | On | None | On | 376 / 179 / 19 | 4,704 / 2,354 / 206 |
| On | On | PCA | Off | 376 / 179 / 19 | 4,711 / 2,354 / 199 |
| On | On | PCA | On | 377 / 179 / 18 | 4,711 / 2,354 / 199 |
| On | On | Cross-sensor ridge | Off | 376 / 179 / 19 | 4,711 / 2,354 / 199 |
| **On** | **On** | **Cross-sensor ridge** | **On** | **377 / 179 / 18** | **4,711 / 2,354 / 199** |

[Saved per-configuration metrics and paired well intervals](3w_flagship_ablation.json)
 · [Standardized per-model metrics](3w_all_model_metrics.md)

## Reproduce

After the legacy replay, the frozen flagship evaluation, and extraction
of the simulated dataset:

```powershell
python benchmark/scripts/study_3w_flagship_ablation.py data/raw/3w-benchmark2/data data/raw/3w-benchmark2-simulated/data
```

The runner writes the summary and individual real-window decisions to
`runs/3w-flagship-ablation/`.
