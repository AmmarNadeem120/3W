# 3W Oil-Well Fault Detection

I reproduced two published baselines for Petrobras 3W Benchmark 2 and built a fault detector that reached **87.50% accuracy**, compared with **87.04% for Fernandes** and **72.69% for Vargas**. All three detectors scored the same 432 labeled windows from 36 real oil-well recordings.

## Benchmark Comparison

| Detector | Accuracy, published fit | Accuracy, no overlap | Fault windows caught* | False alarms* |
| --- | ---: | ---: | ---: | ---: |
| [Vargas et al.](https://doi.org/10.1016/j.petrol.2019.106223): Isolation Forest | 72.69% | 70.37% | 154 | 56 |
| [Fernandes et al.](https://doi.org/10.1007/s13202-023-01710-6): Local Outlier Factor | 87.04% | 85.65% | **198** | 38 |
| This project: screened cross-sensor detector | **87.50%** | **87.04%** | 180 | **18** |

\* Counts use the published fit: 216 fault windows and 216 normal windows. Accuracy equals the benchmark's mean micro-F1 here.

- **Vargas:** Isolation Forest led the six classifiers in the original benchmark. The new detector made **64 more correct calls**, catching **26 more fault windows** and raising **38 fewer false alarms**.
- **Fernandes:** The replay matched the paper's **87.04%** for Local Outlier Factor. The new detector made **two more correct calls** and raised **20 fewer false alarms**, but caught **18 fewer fault windows**.

## Results Without Overlap

The [overlap audit](docs/validation/OVERLAP_AUDIT.md) found that **16 of 216 normal test windows**, across 13 recordings, shared sensor readings with fitting windows. No fault windows overlapped. I moved the affected fitting windows earlier and refit all three detectors, keeping the same 432 test windows and alarm settings.

**Our detector still had the highest accuracy: 87.04%, vs. 85.65% for Fernandes and 70.37% for Vargas.** It made **6 more correct calls than Fernandes and 72 more than Vargas**. Compared with Fernandes, it raised 19 fewer false alarms but caught 13 fewer fault windows. This tests whether the result holds without shared readings, not whether it generalizes to new wells.

## Architecture Results

| Model | Accuracy, published fit | Fault windows caught | False alarms |
| --- | ---: | ---: | ---: |
| PCA reconstruction | 66.44% | 211 | 140 |
| Denoising autoencoder | 59.03% | 213 | 174 |
| Stacked LSTM | 76.16% | 184 | 71 |
| Causal Transformer | 72.45% | 147 | 50 |
| Four-model ensemble, default cutoff | 62.96% | 212 | 156 |
| Four-model ensemble, tuned cutoff | 81.02% | 139 | 5 |
| **Screened cross-sensor detector** | **87.50%** | **180** | **18** |

The LSTM was the most accurate standalone neural model. Tuning the ensemble made it much less prone to false alarms, but it missed more faults. The final detector combines unusual sensor levels, disagreements between sensors, and next-reading forecast errors, with an extra check for borderline alarms. In the ablation, the forecast added **seven correct calls**; swapping the cross-sensor ridge component for PCA did not change overall accuracy.

[Full technical report](docs/3W_REPORT.pdf) | [Per-window predictions](docs/validation/results/sampler_overlap/predictions.csv) | [Reproduction](SETUP.md) | [Attribution](ATTRIBUTION.md)
