# Model inventory on original 3W Benchmark 2

Full-cohort rows use the same 432 real test windows across 36 recordings, with
216 normal windows and 216 fault windows. The benchmark's main metric is mean
per-recording micro-F1. The fault-only F1 column pools the fault decisions
across recordings.

## Published targets

| Best detector from each paper | Mean micro-F1 | Local false alarms / 216 | Local faults caught / 216 |
| --- | ---: | ---: | ---: |
| Vargas et al. Isolation Forest, reproduced exactly | 72.69% | 56 | 154 |
| Fernandes Local Outlier Factor, notebook rerun | 87.04% | 38 | 198 |

The published Fernandes score is 0.870370. The local rerun matched all
36 recording scores and supplied the window decisions for the alarm counts.
[Vargas replay](3w_benchmark2_legacy.md)
· [Fernandes paper](https://link.springer.com/article/10.1007/s13202-023-01710-6)
· [Fernandes replay validation](3w_borderline_alarm_screening.md#simulation-and-real-comparison)

## Project models with full-cohort results

| Model | How it scores a window | Mean micro-F1 | Fault-only F1 | False alarms / 216 | Faults caught / 216 |
| --- | --- | ---: | ---: | ---: | ---: |
| PCA reconstruction | Retains half the available sensor dimensions and averages squared reconstruction errors | 66.44% | 74.43% | 140 | 211 |
| Denoising autoencoder | A symmetric GELU network with hidden width 16 reconstructs clean sensor readings from noisy inputs through a bottleneck | 59.03% | 70.65% | 174 | 213 |
| Stacked LSTM | Two recurrent layers with width 16 predict a correction to the current reading for the next step | 76.16% | 78.22% | 72 | 185 |
| [Stacked LSTM trained on CUDA](3w_lstm_cuda.md) | Same architecture and alarm rule with the fits run on an RTX 3060 | 76.16% | 78.13% | 71 | 184 |
| Causal Transformer | A width-16, two-head attention block with learned positions and a causal mask predicts the next-step correction | 72.92% | 71.25% | 46 | 145 |
| Four-model ensemble, original cutoff | Equal-weight average of the four normalized PCA, autoencoder, LSTM, and Transformer scores | 62.50% | 72.45% | 159 | 213 |
| Sensor dynamics, fixed blend | Combines distances to nine nominal level, PCA residual, and causal ridge forecast residual prototypes | 86.34% | 85.57% | 18 | 175 |
| Sensor dynamics, logistic blend | Learns the weight of the same branch scores using logistic regression on simulations | 84.49% | 82.78% | 12 | 161 |
| Sensor dynamics, short window | Adds a separate level score over the last 30 observations and retains the three original branches | 87.04% | 86.47% | 19 | 179 |
| Sensor dynamics, short window with cross-sensor ridge | Replaces PCA with regularized regressions that predict each sensor from the other sensors at the same timestamp | 87.04% | 86.47% | 19 | 179 |
| Earlier screened ridge | Adds a borderline shift check to the short-window model | 87.27% | 86.68% | 18 | 179 |
| **Flagship cross-sensor ridge** | Combines full-window levels, next-change forecast errors, and same-time ridge residuals, with a second check for borderline alarms | **87.50%** | **86.96%** | **18** | **180** |
| Two-signal rescue | Keeps the main detector's decisions and can add an alarm just below the cutoff when recent increments and block-to-block shifts both look unusual | 87.27% | 86.94% | 22 | 183 |

The two short-window models tied on all 432 decisions. They beat the original
Isolation Forest by 14.35 percentage points and reduced false alarms from
56 to 19. They matched the later paper's notebook mean.
[Controlled PCA replacement](3w_sensor_dynamics.md#replacing-the-pca-branch)

Borderline alarm screening improved on the two original short-window
models by clearing one more normal window. Its mean micro-F1 exceeds both
published scores. [Borderline alarm screening](3w_borderline_alarm_screening.md)
The original screened variant used PCA. Substituting cross-sensor ridge
at the same weight and cutoff made identical decisions. The final
flagship removed the separate last-30 score and caught one more fault window.
[Relationship comparison](3w_screen_refinement.md)

[Short-window follow-up experiments](3w_short_window_followup.md) record
the results of refining the cutoff and changing how recent or extreme
observations influence the score.

## Other builds and experiments

| Build | Status and evidence |
| --- | --- |
| Four-model ensemble, tuned cutoff | The explorer evaluates 108 test windows on five wells separate from cutoff selection. Micro-F1 rose from 57.41% to 82.41% and false alarms fell from 45 to 2 on these same windows. [Validation and test evidence](3w_operating_points.md#same-ensemble-cutoff-check) |
| Weighted LSTM + Transformer | Mixture weights and cutoffs were calibrated on validation wells. One selected policy tied Isolation Forest at 70.37% on the separate 108-window test subset. [Subset study](3w_operating_points.md#validation-only-threshold-study) |

The four neural/reconstruction baselines fitting and score combination are
recorded in the [early model comparison](3w_benchmark2_comparison.md). The
short-window variants are listed in the [refinement report](3w_short_window_followup.md)
and the [screening comparison](3w_borderline_alarm_screening.md).
