# 3W Oil-Well Fault Detection

I reproduced two published Petrobras 3W Benchmark 2 baselines and developed a screened cross-sensor detector that had the **highest measured accuracy under both fitting protocols**. All comparisons score the same **432 labeled windows from 36 real recordings**.

## Results

| Detector | Published fit | Fit without overlap | Fault windows caught (published fit) | False alarms (published fit) |
| --- | ---: | ---: | ---: | ---: |
| Vargas Isolation Forest | 72.69% | 70.37% | 154/216 | 56/216 |
| Fernandes Local Outlier Factor | 87.04% | 85.65% | **198/216** | 38/216 |
| Screened cross-sensor detector | **87.50%** | **87.04%** | 180/216 | **18/216** |

The percentages are accuracy, equivalent here to the benchmark's mean micro-F1. On the published fit, my detector made 64 more correct decisions than Vargas and two more than Fernandes. Compared with Fernandes, it raised 20 fewer false alarms but caught 18 fewer fault windows.

## What I Did

1. **Reproduced both paper baselines.** I reran the pinned notebooks, matched the published results, and compared the detectors on the same labeled windows. Each fit uses nine healthy windows from its own recording.
2. **Audited the split.** The published sampler reused readings in 16 normal test windows. I reran all three detectors with earlier, nonoverlapping fitting windows and kept the evaluation windows unchanged. The accuracy ranking held.
3. **Compared what actually helped.** I tested reconstruction, neural forecasting, an ensemble, and the screened detector. In the final ablation, dropping the forecasting component cost seven correct decisions; swapping the ridge relationship component for PCA did not change aggregate accuracy.

This was a within-recording benchmark, and the real recordings informed detector development. The no-overlap results address shared readings, not independent generalization to new wells or continuous monitoring.

## Evidence And Reproduction

- [Full technical report](docs/3W_REPORT.pdf): matched benchmark results, model comparisons, revision history, calibration and timing studies, and the complete factorial ablation.
- [Overlap audit](docs/validation/OVERLAP_AUDIT.md) and [per-window predictions](docs/validation/results/sampler_overlap/predictions.csv): evidence for both fitting protocols.
- [Final ablation data](docs/results/3w_final_flagship_ablation.json): counts for all 24 detector variants.
- [Setup and reproduction](SETUP.md): clone this repository or use **Code > Download ZIP** on GitHub. Run [`reproduce.bat`](reproduce.bat) on Windows with a CUDA-capable NVIDIA GPU to refit the models and check against the saved results.

This was an individual project by Ammar Nadeem. I directed the research, set the evaluation criteria, and interpreted the results. See [attribution](ATTRIBUTION.md) for published work, software, and AI assistance.

The original course presentation is preserved in the [archive](archive/README.md).
