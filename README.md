# 3W Oil-Well Fault Detection

Can we improve on the published 3W Benchmark 2 results by building and comparing different machine learning models for oil-well fault detection? I reproduced Vargas Isolation Forest and Fernandes Local Outlier Factor and compared my detectors with both on the same 432 labeled windows from real recordings.

## What it Does

The project compares PCA and autoencoder reconstruction, LSTM and Transformer forecasting, their four-model log-average ensemble, and a screened cross-sensor ridge detector. Each learns normal behavior from nine healthy windows per recording and scores three-minute windows for faults. The explorer compares their decisions with the published baselines, replays individual recordings, and shows how design choices affected the ridge detector.

## Quick Start

Open [the benchmark explorer](docs/explorer/index.html) from a local checkout. Choose a project model, a comparison model, and a fitting protocol, then click **Run evaluation**. Benchmark 1 also lets you choose the training sources. The explorer works offline.

To regenerate the results, extract the GitLab ZIP and double-click [`reproduce.bat`](reproduce.bat) on a Windows PC with Python 3.12 and a CUDA-capable NVIDIA GPU. The launcher installs the replay environments, runs the experiments, and opens the explorer. [Setup](SETUP.md)

## Video Links

- Project demo — recording pending.
- Technical walkthrough — recording pending.

The [recording guide](videos/recording-guide.html) contains both scripts and their on-screen cues.

## Evaluation

These detectors scored the same 432 windows from 36 real recordings using the published fitting windows. Mean micro-F1 equals the proportion of correct decisions on this benchmark.

| Detector | Mean micro-F1 | Fault precision | Fault recall | False-positive rate |
| --- | ---: | ---: | ---: | ---: |
| Vargas Isolation Forest | 72.69% | 73.33% | 71.30% | 25.93% |
| Fernandes Local Outlier Factor | 87.04% | 83.90% | **91.67%** | 17.59% |
| Four-model log-average ensemble | 81.02% | **96.53%** | 64.35% | **2.31%** |
| Cross-sensor ridge | **87.50%** | 90.91% | 83.33% | 8.33% |

Ridge caught 180 fault windows and raised 18 false alarms. It improved both counts against Vargas. Fernandes caught 198 fault windows and raised 38 false alarms, so ridge traded some detections for fewer false alarms. The published sampler reused readings in 16 normal test windows. After moving the affected fitting windows earlier and keeping all 432 test windows, ridge scored 87.04%, Fernandes 85.65%, and Vargas 70.37%. [Research report](docs/3W_REPORT.pdf) · [Overlap audit](docs/validation/OVERLAP_AUDIT.md)

The ensemble cutoff was selected on simulations. With earlier fitting windows to remove overlap, the tuned log-average ensemble scored 80.09%, caught 139 fault windows, and raised nine false alarms. The flagship revisions and ablation show which changes helped on the benchmark. [Explorer experiments](docs/explorer/index.html#evidence)

The explorer also compares the detectors on Vargas’s Benchmark 1 demonstration. It scores 225 windows from five held-out event-1 recordings for each of seven training-source mixes. [Benchmark 1 methodology and results](docs/validation/BENCHMARK_1.md)

## Individual Contributions

I, Ammar Nadeem, completed this project individually. I directed the research, set the evaluation criteria, and decided which experiments and conclusions to include. The attribution document credits the published work, software, and AI assistance. [Attribution](ATTRIBUTION.md)
