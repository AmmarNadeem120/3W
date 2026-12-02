# 3W Oil-Well Fault Detection

This project detects faults in oil-well pressure, temperature, and flow readings. It reproduces two published detectors and compares them with a cross-sensor ridge detector on 3W Benchmark 2.

## What it Does

The detector learns normal behavior from nine healthy windows in each recording. It scores three-minute windows using sensor levels, relationships between sensors, and changes over time. The interactive explorer compares project and published detectors on the same labeled windows, replays their decisions, and shows what changed when individual detector components were removed.

## Quick Start

Open [the benchmark explorer](docs/explorer/index.html) from a local checkout. Choose a project model and a published model, then click **Run evaluation** to compare their saved decisions. The explorer works offline.

To regenerate the results, extract the GitLab ZIP and double-click [`reproduce.bat`](reproduce.bat) on a Windows PC with Python 3.12 and a CUDA-capable NVIDIA GPU. The launcher installs the replay environments, runs the experiments, and opens the explorer. [Setup](SETUP.md)

## Video Links

- Project demo — recording pending.
- Technical walkthrough — recording pending.

## Evaluation

All three detectors scored the same 432 windows from 36 real recordings. Mean micro-F1 equals the proportion of correct decisions on this benchmark.

| Detector | Mean micro-F1 | Fault precision | Fault recall | False-positive rate |
| --- | ---: | ---: | ---: | ---: |
| Vargas Isolation Forest | 72.69% | 73.33% | 71.30% | 25.93% |
| Fernandes Local Outlier Factor | 87.04% | 83.90% | **91.67%** | 17.59% |
| Cross-sensor ridge | **87.50%** | **90.91%** | 83.33% | **8.33%** |

Ridge raised 18 false alarms and caught 180 fault windows. Fernandes caught 198 and raised 38 false alarms. The published sampler reused readings in 16 normal test windows. After moving the affected fitting windows earlier and keeping all 432 test windows, ridge scored 87.04%, Fernandes 85.65%, and Vargas 70.37%. [Research report](docs/3W_REPORT.pdf) · [Overlap audit](docs/validation/OVERLAP_AUDIT.md)
