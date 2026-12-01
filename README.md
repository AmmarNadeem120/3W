# 3W Oil-Well Fault Detection

## What it Does

We built an oil-well fault detector that learns from normal pressure,
temperature, and flow readings. It uses sensor levels, agreement
between sensors, and changes over time to decide whether a three-minute
window warrants an alarm. We reproduced two published results on
3W Benchmark 2 so we could compare our detector with theirs on the same
432 test windows. We also tested what happens when we change the alarm
cutoff or remove a part of the detector. We measured faults caught,
false alarms, and how early each detector first flagged a fault.

## Quick Start

For an offline review, open [the benchmark explorer](demo/index.html)
from a local checkout. To reproduce the results, follow [Setup](SETUP.md)
to install the Python 3.12 environment, extract
the pinned 3W recordings, and create the separate Python 3.6.8 replay
environment. From the repository root in PowerShell, run the two steps
in order. The first produces the published control predictions used by
the second.

```powershell
& ./external/3w-benchmark2-legacy/python36-replay/Scripts/python.exe benchmark/replays/replay_vargas.py
& ./.venv/Scripts/python.exe -m benchmark.scripts.models.run_flagship data/raw/3w-benchmark2/data --device cpu
```

The [replay runner](benchmark/replays/replay_vargas.py) writes
`runs/3w-benchmark2-legacy/predictions_by_window.csv`. The
[flagship runner](benchmark/scripts/models/run_flagship.py) reads that trace and the
[frozen model settings](benchmark/configs/3w_main_model.json), then writes its own
`summary.json` and `predictions_by_window.csv` under
`runs/3w-main-model/`. A successful run prints `378/432 correct`
and `18 false alarms`. The [CUDA fitting procedure](SETUP.md#train-the-project-models-on-cuda)
reproduces the GPU fit used in the saved project results. The
[Fernandes replay setup](SETUP.md#reproduce-the-fernandes-lof-result) runs
the second paper and verifies its 36 published recording scores.

## Interactive Demo

Open the [benchmark explorer](demo/index.html) in a browser from a local
checkout. Choose a model, read its architecture, then click **Run
evaluation**. Vargas Isolation Forest, Fernandes Local Outlier Factor, and
the other benchmark runs use all 432 labeled windows. The tuned four-model
ensemble uses 108 test windows from five wells. The recording view replays one
recording's decisions and shows when the fault began relative to each
window. **Model iterations** covers the flagship revisions and the
ensemble cutoff study on 108 windows from five wells. **Experiments**
includes the ensemble cutoff sweep, flagship screen settings, inference timings, and an interactive
ablation with 24 measured combinations. Expand **How we chose the score
weights** under the ablation to see the simulation trials. **Glossary**
defines the data and metrics.
[Regenerate the offline export](SETUP.md#regenerate-the-demo) ·
[Rubric evidence](research/3W_CLAIM_AUDIT.md)

## Video Links

Recordings are pending. [Demo and technical walkthrough scripts](demo/3W_VIDEO_OUTLINES.md)

## Evaluation

| Metric on the same 432 test windows | Vargas Isolation Forest, exact replay | Cross-sensor ridge |
| --- | ---: | ---: |
| Mean micro-F1 | 72.69% | **87.50%** |
| Fault precision | 73.33% | **90.91%** |
| Fault recall | 71.30% | **83.33%** |
| Fault F1 | 72.30% | **86.96%** |
| Fault windows caught / 216 | 154 | **180** |
| False alarms / 216 (false-positive rate) | 56 (25.93%) | **18 (8.33%)** |
| Episodes detected / 36 | 33 | **35** |
| Detections at the first sampled fault window / 36 | **18** | 16 |

Each recording contributes six normal and six fault test windows.
With one label per window and equal windows per recording, mean
micro-F1 equals the fraction of the 432 decisions that were correct.
The flagship detected more episodes overall, and the baseline detected
more at the first sampled fault window. [Metric definitions and detection timing](research/results/3w_comprehensive_audit.md#full-cohort-results-and-metric-definitions)
· [Metrics for retained benchmark runs](research/results/3w_all_model_metrics.md)

The flagship took a median 2.53 ms on one CPU thread to turn a single
in-memory 180-reading window into a decision, including standardization
and feature extraction. The same protocol covered all eight project and
published models. [Timing protocol and results](research/results/3w_prediction_latency.json)

The Vargas replay matched all 2,592 saved decisions across the six
published detectors. The matched comparison above uses the same 36
recordings from 15 wells. The Fernandes notebook rerun on the same windows
matched its published 87.04% mean micro-F1. It caught 198 fault windows
and raised 38 false alarms. The authors released per-recording scores.
Those alarm counts come from the rerun.
[Vargas et al.](https://doi.org/10.1016/j.petrol.2019.106223)
· [Fernandes et al.](https://doi.org/10.1007/s13202-023-01710-6)
· [Published comparison details](research/results/3w_borderline_alarm_screening.md#simulation-and-real-comparison)

Each detector fits on normal data from the recording it scores.
In 13 recordings, normal training and test windows share some readings
under the original protocol. The research report explains the scope of
the result and the proposed test on wells held out from development.
[Research report](research/3W_REPORT.pdf)
· [Proposed well split](benchmark/configs/3w_extension_split.json)
· [Split verification](benchmark/scripts/data/verify_well_split.py)

## How it Works

1. **Build and scale the windows.** The sampler preserves the original
   180-reading windows. On each recording, fit a `StandardScaler` on the
   nine normal training windows and reuse it on the test windows.
   [Window sampler](benchmark/src/process_sentinel/three_w/sampling.py#L66)
   · [Train-only scaling](benchmark/src/process_sentinel/three_w/benchmark2_comparison.py#L66)
2. **Score three views of the window.** The full-window level
   score contributes 80%. The same-time cross-sensor ridge
   residual contributes 5%. A causal ridge forecast of the next change
   contributes 15%. Each score compares distance to normal reference
   windows with their typical distance from one another.
   [Component scorer](benchmark/src/process_sentinel/three_w/sensor_dynamics.py#L97)
   · [Score weights](benchmark/src/process_sentinel/three_w/sensor_dynamics.py#L191)
3. **Confirm borderline alarms.** A base ratio at or below 3.25 clears
   the window. Above 3.25 and up to about 3.33227, an alarm requires a
   block-shift ratio above 1.50. Stronger base ratios alarm directly.
   The check cleared one false alarm and kept all 180 fault detections.
   [Decision rule](benchmark/src/process_sentinel/three_w/sensor_change.py#L109)
   · [Worked window and score definitions](research/results/3w_borderline_alarm_screening.md#what-changed)

## From Baseline to Detector

1. **Establish the control.** Replay the 3W notebook and check its saved
   window decisions before comparing our models on the same data.
   [Exact replay](research/results/3w_benchmark2_legacy.md)
2. **Measure the alarm tradeoff.** The four-model blend matched the
   autoencoder's 213 fault detections and reduced false alarms from 174
   to 159 on the 432-window benchmark. With the members and weights fixed,
   we then swept 85 cutoffs on three validation wells. On five other wells,
   the tuned cutoff cut false alarms from 45 to 2 and fault detections
   from 53 to 37 on the same 108 windows.
   [Architecture comparison](research/results/3w_all_model_metrics.md#standalone-architecture-comparison)
   · [Matched cutoff check](research/results/3w_operating_points.md#same-ensemble-cutoff-check)
   · [Neural training curves](research/results/3w_benchmark2_comparison.md#training-curves)
3. **Test the design choices.** The short-window revision and the
   borderline screen moved mean micro-F1 from 86.34% to 87.04% to 87.27%.
   Removing the separate last-30 level score improved it to 87.50%.
   In the controlled ablation on the prior screened model, forecasting
   removed 12 false alarms at a cost of five detections.
   At a 5% weight, ridge and PCA made identical decisions in the simulation
   audit and prevented 25 false alarms compared with turning off the
   relationship check. Ridge provides per-sensor residuals for diagnosis.
   [Weight audit](research/results/3w_sensor_dynamics.md#simulation-weight-comparisons)
   · [Revision history](research/results/3w_comprehensive_audit.md#claim-9--two-evaluation-driven-improvements)
   · [Controlled ablation](research/results/3w_flagship_ablation.md)

## Project Structure

| Folder | What to look for |
| --- | --- |
| [`research/`](research/) | The [research report](research/3W_REPORT.pdf), [rubric evidence](research/3W_CLAIM_AUDIT.md), and [experiment results](research/results/). |
| [`benchmark/`](benchmark/) | The [paper replays](benchmark/replays/), [project commands](benchmark/scripts/), [reusable detector code](benchmark/src/process_sentinel/three_w), [model settings](benchmark/configs/README.md), and [data instructions](benchmark/DATA.md). |
| [`demo/`](demo/) | The [interactive explorer](demo/index.html) and [recording guide](demo/3W_VIDEO_OUTLINES.md). |

| To work on | Start here |
| --- | --- |
| Reproduce the published models | [Vargas Isolation Forest](benchmark/replays/replay_vargas.py) and [Fernandes Local Outlier Factor](benchmark/replays/replay_fernandes.py) execute the authors' notebooks and validate against their saved results. |
| Prepare and verify the dataset | [Data commands](benchmark/scripts/data/) extract the data, audit it, and verify the well split. The [window sampler](benchmark/src/process_sentinel/three_w/sampling.py) implements the benchmark protocol. |
| Run the project models | [Model commands](benchmark/scripts/models/) include the [flagship runner](benchmark/scripts/models/run_flagship.py) and the architecture comparison. The flagship runner passes data and frozen settings to the [detector](benchmark/src/process_sentinel/three_w/sensor_change.py) and saves predictions and metrics under `runs/`. |
| Reproduce the experiments | [Study commands](benchmark/scripts/studies/) run the ablations, tuning, error analyses, and timing measurements. |
| Rebuild the results and demo | [Reporting commands](benchmark/scripts/reporting/) assemble the saved results and export the browser data. |
