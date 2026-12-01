# Metrics for retained 3W benchmark runs

The full-cohort tables cover the same 432 real test windows across 36 recordings. Each row is a model in a named experiment. Controls repeat where they were measured with that study. The flagship uses a fixed screened cross-sensor ridge configuration.

Micro-F1 averages the paper's per-recording micro-F1. Fault precision, recall, F1, and false-positive rate (FPR) pool all the windows in the stated cohort. TP and FN count fault windows. FP and TN count normal windows. First sampled counts recordings that alarmed on the first sampled fault. Median delay is computed among recordings with a detected fault.

[Full CSV with dispersion and per-recording summary measures](3w_all_model_metrics.csv) · [Metric definitions](3w_comprehensive_audit.md#full-cohort-results-and-metric-definitions)

## Full Benchmark 2 results

### Flagship

| Detector | Micro-F1 | Fault precision | Fault recall | Fault F1 | FPR | TP / FP / FN / TN | Episodes caught | First sampled | Median delay (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full-window screened cross-sensor ridge | 87.50% | 90.91% | 83.33% | 86.96% | 8.33% | 180 / 18 / 36 / 198 | 35 | 16 | 122 |

### Alarm reliability by recording and event type

A recording counts as detected without a false alarm when at least one of its six sampled fault windows raised an alarm and all six sampled normal windows stayed clear. Macro event recall averages the six event-specific recall rates equally. These measures use the annotated windows only.

| Run | Detector | Detected without false alarm / 36 | Average recall across event types |
| --- | --- | ---: | ---: |
| Original neural comparison | Causal Transformer | 15 | 66.78% |
| Original neural comparison | Denoising autoencoder | 0 | 99.48% |
| Original neural comparison | Four-model ensemble | 2 | 99.48% |
| Original neural comparison | PCA reconstruction | 0 | 98.96% |
| Original neural comparison | Published Isolation Forest | 10 | 65.10% |
| Original neural comparison | Stacked LSTM | 10 | 86.81% |
| Vargas exact replay | Dummy | 0 | 0.00% |
| Vargas exact replay | Isolation Forest | 10 | 65.10% |
| Vargas exact replay | One Class SVM - LINEAR | 2 | 41.38% |
| Vargas exact replay | One Class SVM - POLY | 6 | 36.98% |
| Vargas exact replay | One Class SVM - RBF | 0 | 100.00% |
| Vargas exact replay | One Class SVM - SIGMOID | 4 | 62.73% |
| Fernandes notebook replay | Fernandes Local Outlier Factor | 19 | 92.71% |
| Project GPU fits | Causal Transformer | 14 | 68.06% |
| Project GPU fits | Denoising autoencoder | 0 | 99.48% |
| Project GPU fits | Four-model ensemble | 2 | 99.48% |
| Project GPU fits | Full-window screened cross-sensor ridge | 29 | 82.70% |
| Project GPU fits | PCA reconstruction | 0 | 98.96% |
| Project GPU fits | Stacked LSTM | 10 | 86.46% |

### Standalone architecture comparison

Each candidate shares the same recordings, nominal fit windows, labels, and test windows. [Experimental controls](3w_benchmark2_comparison.md#experimental-controls)

| Detector | Micro-F1 | Fault precision | Fault recall | Fault F1 | FPR | TP / FP / FN / TN | Episodes caught | First sampled | Median delay (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Causal Transformer | 72.92% | 75.92% | 67.13% | 71.25% | 21.30% | 145 / 46 / 71 / 170 | 29 | 17 | 0 |
| Denoising autoencoder | 59.03% | 55.04% | 98.61% | 70.65% | 80.56% | 213 / 174 / 3 / 42 | 36 | 33 | 0 |
| PCA reconstruction | 66.44% | 60.11% | 97.69% | 74.43% | 64.81% | 211 / 140 / 5 / 76 | 36 | 31 | 0 |
| Stacked LSTM | 76.16% | 71.98% | 85.65% | 78.22% | 33.33% | 185 / 72 / 31 / 144 | 35 | 26 | 0 |

Mean micro-precision and micro-recall equal mean micro-F1 on this single-label task. The sample SD below is the same for all three micro measures.

| Detector | Micro-F1 sample SD (percentage points) | Recordings with a false alarm / 36 |
| --- | ---: | ---: |
| Causal Transformer | 21.21 | 18 |
| Denoising autoencoder | 12.81 | 36 |
| PCA reconstruction | 14.57 | 36 |
| Stacked LSTM | 14.52 | 25 |

### PCA replacement

| Detector | Micro-F1 | Fault precision | Fault recall | Fault F1 | FPR | TP / FP / FN / TN | Episodes caught | First sampled | Median delay (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Published Isolation Forest | 72.69% | 73.33% | 71.30% | 72.30% | 25.93% | 154 / 56 / 62 / 160 | 33 | 18 | 0 |
| Short-window detector with PCA | 87.04% | 90.40% | 82.87% | 86.47% | 8.80% | 179 / 19 / 37 / 197 | 35 | 16 | 122 |
| Short-window detector with cross-sensor ridge, matched weight | 87.04% | 90.40% | 82.87% | 86.47% | 8.80% | 179 / 19 / 37 / 197 | 35 | 16 | 122 |
| Short-window detector with cross-sensor ridge, simulation-selected weight | 87.04% | 90.40% | 82.87% | 86.47% | 8.80% | 179 / 19 / 37 / 197 | 35 | 16 | 122 |
| Short-window detector with no relationship branch | 86.81% | 89.95% | 82.87% | 86.27% | 9.26% | 179 / 20 / 37 / 196 | 35 | 16 | 122 |

### Screened ridge ablation and refinements

| Detector | Micro-F1 | Fault precision | Fault recall | Fault F1 | FPR | TP / FP / FN / TN | Episodes caught | First sampled | Median delay (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Additional corroboration for borderline alarms | 87.27% | 90.86% | 82.87% | 86.68% | 8.33% | 179 / 18 / 37 / 198 | 35 | 16 | 122 |
| Published Isolation Forest | 72.69% | 73.33% | 71.30% | 72.30% | 25.93% | 154 / 56 / 62 / 160 | 33 | 18 | 0 |
| Recover missed alarms with two change signals | 87.27% | 89.27% | 84.72% | 86.94% | 10.19% | 183 / 22 / 33 / 194 | 35 | 18 | 0 |
| Screen with PCA | 87.27% | 90.86% | 82.87% | 86.68% | 8.33% | 179 / 18 / 37 / 198 | 35 | 16 | 122 |
| Screen with cross-sensor ridge | 87.27% | 90.86% | 82.87% | 86.68% | 8.33% | 179 / 18 / 37 / 198 | 35 | 16 | 122 |
| Screen with no relationship branch | 87.04% | 90.40% | 82.87% | 86.47% | 8.80% | 179 / 19 / 37 / 197 | 35 | 16 | 122 |

### CUDA training

| Detector | Micro-F1 | Fault precision | Fault recall | Fault F1 | FPR | TP / FP / FN / TN | Episodes caught | First sampled | Median delay (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stacked LSTM trained on CUDA | 76.16% | 72.16% | 85.19% | 78.13% | 32.87% | 184 / 71 / 32 / 145 | 35 | 25 | 0 |

### Flagship factorial ablation

| Detector | Micro-F1 | Fault precision | Fault recall | Fault F1 | FPR | TP / FP / FN / TN | Episodes caught | First sampled | Median delay (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Recent off, forecast off, PCA, screen off | 85.88% | 86.05% | 85.65% | 85.85% | 13.89% | 185 / 30 / 31 / 186 | 36 | 18 | 43 |
| Recent off, forecast off, PCA, screen on | 85.65% | 85.98% | 85.19% | 85.58% | 13.89% | 184 / 30 / 32 / 186 | 36 | 18 | 43 |
| Recent off, forecast off, no relationship, screen off | 85.88% | 86.05% | 85.65% | 85.85% | 13.89% | 185 / 30 / 31 / 186 | 36 | 18 | 43 |
| Recent off, forecast off, no relationship, screen on | 85.65% | 85.98% | 85.19% | 85.58% | 13.89% | 184 / 30 / 32 / 186 | 36 | 18 | 43 |
| Recent off, forecast off, ridge, screen off | 85.88% | 86.05% | 85.65% | 85.85% | 13.89% | 185 / 30 / 31 / 186 | 36 | 18 | 43 |
| Recent off, forecast off, ridge, screen on | 85.65% | 85.98% | 85.19% | 85.58% | 13.89% | 184 / 30 / 32 / 186 | 36 | 18 | 43 |
| Recent off, forecast on, PCA, screen off | 87.27% | 90.45% | 83.33% | 86.75% | 8.80% | 180 / 19 / 36 / 197 | 35 | 16 | 122 |
| Recent off, forecast on, PCA, screen on | 87.50% | 90.91% | 83.33% | 86.96% | 8.33% | 180 / 18 / 36 / 198 | 35 | 16 | 122 |
| Recent off, forecast on, no relationship, screen off | 87.04% | 90.00% | 83.33% | 86.54% | 9.26% | 180 / 20 / 36 / 196 | 35 | 16 | 122 |
| Recent off, forecast on, no relationship, screen on | 87.27% | 90.45% | 83.33% | 86.75% | 8.80% | 180 / 19 / 36 / 197 | 35 | 16 | 122 |
| Recent off, forecast on, ridge, screen off | 87.27% | 90.45% | 83.33% | 86.75% | 8.80% | 180 / 19 / 36 / 197 | 35 | 16 | 122 |
| Recent off, forecast on, ridge, screen on | 87.50% | 90.91% | 83.33% | 86.96% | 8.33% | 180 / 18 / 36 / 198 | 35 | 16 | 122 |
| Recent on, forecast off, PCA, screen off | 85.65% | 85.65% | 85.65% | 85.65% | 14.35% | 185 / 31 / 31 / 185 | 36 | 19 | 0 |
| Recent on, forecast off, PCA, screen on | 85.65% | 85.98% | 85.19% | 85.58% | 13.89% | 184 / 30 / 32 / 186 | 36 | 19 | 0 |
| Recent on, forecast off, no relationship, screen off | 85.65% | 85.65% | 85.65% | 85.65% | 14.35% | 185 / 31 / 31 / 185 | 36 | 19 | 0 |
| Recent on, forecast off, no relationship, screen on | 85.42% | 85.58% | 85.19% | 85.38% | 14.35% | 184 / 31 / 32 / 185 | 36 | 19 | 0 |
| Recent on, forecast off, ridge, screen off | 85.65% | 85.65% | 85.65% | 85.65% | 14.35% | 185 / 31 / 31 / 185 | 36 | 19 | 0 |
| Recent on, forecast off, ridge, screen on | 85.65% | 85.98% | 85.19% | 85.58% | 13.89% | 184 / 30 / 32 / 186 | 36 | 19 | 0 |
| Recent on, forecast on, PCA, screen off | 87.04% | 90.40% | 82.87% | 86.47% | 8.80% | 179 / 19 / 37 / 197 | 35 | 16 | 122 |
| Recent on, forecast on, PCA, screen on | 87.27% | 90.86% | 82.87% | 86.68% | 8.33% | 179 / 18 / 37 / 198 | 35 | 16 | 122 |
| Recent on, forecast on, no relationship, screen off | 86.81% | 89.95% | 82.87% | 86.27% | 9.26% | 179 / 20 / 37 / 196 | 35 | 16 | 122 |
| Recent on, forecast on, no relationship, screen on | 87.04% | 90.40% | 82.87% | 86.47% | 8.80% | 179 / 19 / 37 / 197 | 35 | 16 | 122 |
| Recent on, forecast on, ridge, screen off | 87.04% | 90.40% | 82.87% | 86.47% | 8.80% | 179 / 19 / 37 / 197 | 35 | 16 | 122 |
| **Short-window detector with borderline alarm screening** | **87.27%** | **90.86%** | **82.87%** | **86.68%** | **8.33%** | **179 / 18 / 37 / 198** | **35** | **16** | **122** |

### Sensor dynamics, fixed_fusion

| Detector | Micro-F1 | Fault precision | Fault recall | Fault F1 | FPR | TP / FP / FN / TN | Episodes caught | First sampled | Median delay (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Level prototypes and PCA | 85.88% | 86.05% | 85.65% | 85.85% | 13.89% | 185 / 30 / 31 / 186 | 36 | 18 | 43 |
| Level prototypes and forecast | 86.34% | 90.67% | 81.02% | 85.57% | 8.33% | 175 / 18 / 41 / 198 | 35 | 15 | 122 |
| Level prototypes only | 85.88% | 86.05% | 85.65% | 85.85% | 13.89% | 185 / 30 / 31 / 186 | 36 | 18 | 43 |
| Published Isolation Forest | 72.69% | 73.33% | 71.30% | 72.30% | 25.93% | 154 / 56 / 62 / 160 | 33 | 18 | 0 |
| Sensor-dynamics detector | 86.34% | 90.67% | 81.02% | 85.57% | 8.33% | 175 / 18 / 41 / 198 | 35 | 15 | 122 |

### Sensor dynamics, logistic_fusion

| Detector | Micro-F1 | Fault precision | Fault recall | Fault F1 | FPR | TP / FP / FN / TN | Episodes caught | First sampled | Median delay (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic sensor-dynamics detector | 84.49% | 93.06% | 74.54% | 82.78% | 5.56% | 161 / 12 / 55 / 204 | 34 | 11 | 310 |
| Published Isolation Forest | 72.69% | 73.33% | 71.30% | 72.30% | 25.93% | 154 / 56 / 62 / 160 | 33 | 18 | 0 |

### Sensor dynamics, short_window

| Detector | Micro-F1 | Fault precision | Fault recall | Fault F1 | FPR | TP / FP / FN / TN | Episodes caught | First sampled | Median delay (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Level prototypes and PCA | 85.65% | 85.65% | 85.65% | 85.65% | 14.35% | 185 / 31 / 31 / 185 | 36 | 19 | 0 |
| Level prototypes and forecast | 86.81% | 89.95% | 82.87% | 86.27% | 9.26% | 179 / 20 / 37 / 196 | 35 | 16 | 122 |
| Level prototypes only | 85.65% | 85.65% | 85.65% | 85.65% | 14.35% | 185 / 31 / 31 / 185 | 36 | 19 | 0 |
| Published Isolation Forest | 72.69% | 73.33% | 71.30% | 72.30% | 25.93% | 154 / 56 / 62 / 160 | 33 | 18 | 0 |
| Sensor-dynamics detector | 87.04% | 90.40% | 82.87% | 86.47% | 8.80% | 179 / 19 / 37 / 197 | 35 | 16 | 122 |

### Sensor dynamics, input_and_augmentation

| Detector | Micro-F1 | Fault precision | Fault recall | Fault F1 | FPR | TP / FP / FN / TN | Episodes caught | First sampled | Median delay (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Causal fill and tail clipping | 86.11% | 88.24% | 83.33% | 85.71% | 11.11% | 180 / 24 / 36 / 192 | 36 | 15 | 130 |
| Causal missing-value fill | 86.34% | 88.29% | 83.80% | 85.99% | 11.11% | 181 / 24 / 35 / 192 | 36 | 16 | 108 |
| Clean autoencoder | 59.03% | 55.01% | 99.07% | 70.74% | 81.02% | 214 / 175 / 2 / 41 | 36 | 34 | 0 |
| Gaussian-augmented autoencoder | 59.03% | 55.01% | 99.07% | 70.74% | 81.02% | 214 / 175 / 2 / 41 | 36 | 34 | 0 |
| Nominal tail clipping | 86.11% | 90.62% | 80.56% | 85.29% | 8.33% | 174 / 18 / 42 / 198 | 35 | 14 | 138 |
| Notebook zero fill | 86.34% | 90.67% | 81.02% | 85.57% | 8.33% | 175 / 18 / 41 / 198 | 35 | 15 | 122 |

### Short-window refinement, cutoff_and_recent

| Detector | Micro-F1 | Fault precision | Fault recall | Fault F1 | FPR | TP / FP / FN / TN | Episodes caught | First sampled | Median delay (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen short-window detector | 87.04% | 90.40% | 82.87% | 86.47% | 8.80% | 179 / 19 / 37 / 197 | 35 | 16 | 122 |
| Published Isolation Forest | 72.69% | 73.33% | 71.30% | 72.30% | 25.93% | 154 / 56 / 62 / 160 | 33 | 18 | 0 |
| Short-window detector with recent forecast errors | 86.34% | 91.53% | 80.09% | 85.43% | 7.41% | 173 / 16 / 43 / 200 | 35 | 15 | 138 |
| Short-window detector with refined cutoff | 87.04% | 90.40% | 82.87% | 86.47% | 8.80% | 179 / 19 / 37 / 197 | 35 | 16 | 122 |

### Short-window refinement, recent_level_pooling

| Detector | Micro-F1 | Fault precision | Fault recall | Fault F1 | FPR | TP / FP / FN / TN | Episodes caught | First sampled | Median delay (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen short-window detector | 87.04% | 90.40% | 82.87% | 86.47% | 8.80% | 179 / 19 / 37 / 197 | 35 | 16 | 122 |
| Published Isolation Forest | 72.69% | 73.33% | 71.30% | 72.30% | 25.93% | 154 / 56 / 62 / 160 | 33 | 18 | 0 |
| Short-window detector with stronger recent level evidence | 87.04% | 90.40% | 82.87% | 86.47% | 8.80% | 179 / 19 / 37 / 197 | 35 | 16 | 122 |

### Short-window refinement, compressed_values

| Detector | Micro-F1 | Fault precision | Fault recall | Fault F1 | FPR | TP / FP / FN / TN | Episodes caught | First sampled | Median delay (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen short-window detector | 87.04% | 90.40% | 82.87% | 86.47% | 8.80% | 179 / 19 / 37 / 197 | 35 | 16 | 122 |
| Published Isolation Forest | 72.69% | 73.33% | 71.30% | 72.30% | 25.93% | 154 / 56 / 62 / 160 | 33 | 18 | 0 |
| Short-window detector with compressed sensor levels | 75.00% | 99.09% | 50.46% | 66.87% | 0.46% | 109 / 1 / 107 / 215 | 24 | 5 | 251.5 |

### Short-window refinement, forecast_cap

| Detector | Micro-F1 | Fault precision | Fault recall | Fault F1 | FPR | TP / FP / FN / TN | Episodes caught | First sampled | Median delay (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen short-window detector | 87.04% | 90.40% | 82.87% | 86.47% | 8.80% | 179 / 19 / 37 / 197 | 35 | 16 | 122 |
| Published Isolation Forest | 72.69% | 73.33% | 71.30% | 72.30% | 25.93% | 154 / 56 / 62 / 160 | 33 | 18 | 0 |
| Short-window detector with calibrated forecast cap | 87.04% | 90.40% | 82.87% | 86.47% | 8.80% | 179 / 19 / 37 / 197 | 35 | 16 | 122 |

### Short-window refinement, event_balanced

| Detector | Micro-F1 | Fault precision | Fault recall | Fault F1 | FPR | TP / FP / FN / TN | Episodes caught | First sampled | Median delay (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen short-window detector | 87.04% | 90.40% | 82.87% | 86.47% | 8.80% | 179 / 19 / 37 / 197 | 35 | 16 | 122 |
| Published Isolation Forest | 72.69% | 73.33% | 71.30% | 72.30% | 25.93% | 154 / 56 / 62 / 160 | 33 | 18 | 0 |
| Short-window detector calibrated equally across fault types | 85.88% | 90.58% | 80.09% | 85.01% | 8.33% | 173 / 18 / 43 / 198 | 35 | 15 | 138 |

### Screening investigation, temporal_changes

| Detector | Micro-F1 | Fault precision | Fault recall | Fault F1 | FPR | TP / FP / FN / TN | Episodes caught | First sampled | Median delay (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen short-window detector | 87.04% | 90.40% | 82.87% | 86.47% | 8.80% | 179 / 19 / 37 / 197 | 35 | 16 | 122 |
| Published Isolation Forest | 72.69% | 73.33% | 71.30% | 72.30% | 25.93% | 154 / 56 / 62 / 160 | 33 | 18 | 0 |
| **Short-window detector with borderline alarm screening** | **87.27%** | **90.86%** | **82.87%** | **86.68%** | **8.33%** | **179 / 18 / 37 / 198** | **35** | **16** | **122** |
| Short-window detector with change score fusion | 87.04% | 90.40% | 82.87% | 86.47% | 8.80% | 179 / 19 / 37 / 197 | 35 | 16 | 122 |
| Short-window detector with shift confirmation | 86.81% | 89.55% | 83.33% | 86.33% | 9.72% | 180 / 21 / 36 / 195 | 35 | 16 | 122 |

### Screening investigation, recent_normal_references

| Detector | Micro-F1 | Fault precision | Fault recall | Fault F1 | FPR | TP / FP / FN / TN | Episodes caught | First sampled | Median delay (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen short-window detector | 87.04% | 90.40% | 82.87% | 86.47% | 8.80% | 179 / 19 / 37 / 197 | 35 | 16 | 122 |
| Published Isolation Forest | 72.69% | 73.33% | 71.30% | 72.30% | 25.93% | 154 / 56 / 62 / 160 | 33 | 18 | 0 |
| **Short-window detector with borderline alarm screening** | **87.04%** | **90.40%** | **82.87%** | **86.47%** | **8.80%** | **179 / 19 / 37 / 197** | **35** | **16** | **122** |
| Short-window detector with change score fusion | 86.81% | 90.77% | 81.94% | 86.13% | 8.33% | 177 / 18 / 39 / 198 | 35 | 15 | 138 |
| Short-window detector with shift confirmation | 87.04% | 90.40% | 82.87% | 86.47% | 8.80% | 179 / 19 / 37 / 197 | 35 | 16 | 122 |

### Original neural comparison

| Detector | Micro-F1 | Fault precision | Fault recall | Fault F1 | FPR | TP / FP / FN / TN | Episodes caught | First sampled | Median delay (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Causal Transformer | 72.92% | 75.92% | 67.13% | 71.25% | 21.30% | 145 / 46 / 71 / 170 | 29 | 17 | 0 |
| Denoising autoencoder | 59.03% | 55.04% | 98.61% | 70.65% | 80.56% | 213 / 174 / 3 / 42 | 36 | 33 | 0 |
| Four-model ensemble | 62.50% | 57.26% | 98.61% | 72.45% | 73.61% | 213 / 159 / 3 / 57 | 36 | 33 | 0 |
| PCA reconstruction | 66.44% | 60.11% | 97.69% | 74.43% | 64.81% | 211 / 140 / 5 / 76 | 36 | 31 | 0 |
| Published Isolation Forest | 72.69% | 73.33% | 71.30% | 72.30% | 25.93% | 154 / 56 / 62 / 160 | 33 | 18 | 0 |
| Stacked LSTM | 76.16% | 71.98% | 85.65% | 78.22% | 33.33% | 185 / 72 / 31 / 144 | 35 | 26 | 0 |

### Vargas exact replay

| Detector | Micro-F1 | Fault precision | Fault recall | Fault F1 | FPR | TP / FP / FN / TN | Episodes caught | First sampled | Median delay (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy | 50.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0 / 0 / 216 / 216 | 0 | 0 | — |
| Isolation Forest | 72.69% | 73.33% | 71.30% | 72.30% | 25.93% | 154 / 56 / 62 / 160 | 33 | 18 | 0 |
| One Class SVM - LINEAR | 41.44% | 40.51% | 36.57% | 38.44% | 53.70% | 79 / 116 / 137 / 100 | 23 | 14 | 0 |
| One Class SVM - POLY | 47.22% | 45.59% | 28.70% | 35.23% | 34.26% | 62 / 74 / 154 / 142 | 18 | 5 | 2123.5 |
| One Class SVM - RBF | 53.24% | 51.67% | 100.00% | 68.14% | 93.52% | 216 / 202 / 0 / 14 | 36 | 36 | 0 |
| One Class SVM - SIGMOID | 46.99% | 47.33% | 53.24% | 50.11% | 59.26% | 115 / 128 / 101 / 88 | 30 | 17 | 0 |

### Fernandes notebook replay

| Detector | Micro-F1 | Fault precision | Fault recall | Fault F1 | FPR | TP / FP / FN / TN | Episodes caught | First sampled | Median delay (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fernandes Local Outlier Factor | 87.04% | 83.90% | 91.67% | 87.61% | 17.59% | 198 / 38 / 18 / 178 | 35 | 26 | 0 |

### Project GPU fits

| Detector | Micro-F1 | Fault precision | Fault recall | Fault F1 | FPR | TP / FP / FN / TN | Episodes caught | First sampled | Median delay (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Causal Transformer | 72.45% | 74.62% | 68.06% | 71.19% | 23.15% | 147 / 50 / 69 / 166 | 30 | 17 | 0 |
| Denoising autoencoder | 59.03% | 55.04% | 98.61% | 70.65% | 80.56% | 213 / 174 / 3 / 42 | 36 | 33 | 0 |
| Four-model ensemble | 62.50% | 57.26% | 98.61% | 72.45% | 73.61% | 213 / 159 / 3 / 57 | 36 | 33 | 0 |
| Full-window screened cross-sensor ridge | 87.50% | 90.91% | 83.33% | 86.96% | 8.33% | 180 / 18 / 36 / 198 | 35 | 16 | 122 |
| PCA reconstruction | 66.44% | 60.11% | 97.69% | 74.43% | 64.81% | 211 / 140 / 5 / 76 | 36 | 31 | 0 |
| Stacked LSTM | 76.16% | 72.16% | 85.19% | 78.13% | 32.87% | 184 / 71 / 32 / 145 | 35 | 25 | 0 |

## Cutoff experiment on 108 test windows

These results use nine recordings from the five designated test wells, with 54 normal and 54 fault windows. Cutoff selection used three other wells. The per-recording model fits follow the original protocol. [Cutoff study](3w_operating_points.md#validation-only-threshold-study)

| Detector | Micro-F1 | Fault precision | Fault recall | Fault F1 | FPR | TP / FP / FN / TN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Vargas Isolation Forest, original cutoff | 70.37% | 77.50% | 57.41% | 65.96% | 16.67% | 31 / 9 / 23 / 45 |
| Four-model ensemble, original cutoff | 57.41% | 54.08% | 98.15% | 69.74% | 83.33% | 53 / 45 / 1 / 9 |
| Four-model ensemble, validation-selected cutoff | 82.41% | 94.87% | 68.52% | 79.57% | 3.70% | 37 / 2 / 17 / 52 |
| **Screened cross-sensor ridge, frozen** | **82.41%** | **79.66%** | **87.04%** | **83.19%** | **22.22%** | **47 / 12 / 7 / 42** |
| Temporal ensemble, LSTM weight 0.25 (5% validation budget) | 70.37% | 76.19% | 59.26% | 66.67% | 18.52% | 32 / 10 / 22 / 44 |
| Recalibrated Isolation Forest (5% validation budget) | 54.63% | 100.00% | 9.26% | 16.95% | 0.00% | 5 / 0 / 49 / 54 |
| Stacked LSTM (control's validation budget) | 68.52% | 67.24% | 72.22% | 69.64% | 35.19% | 39 / 19 / 15 / 35 |
| Recalibrated Isolation Forest (control's validation budget) | 66.67% | 82.14% | 42.59% | 56.10% | 9.26% | 23 / 5 / 31 / 49 |

## Published reference

Fernandes et al. reported 87.04% mean micro-F1. The Fernandes replay row uses local window decisions from the authors' notebook, checked against all 36 published recording scores. [Replay and scope](3w_borderline_alarm_screening.md#simulation-and-real-comparison)
