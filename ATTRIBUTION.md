# Attribution

## 3W Dataset and Benchmark

- Repository: https://github.com/ricardovvargas/3w_dataset
- Frozen revision: `507442cd550cd5dfcb42948c693b20bd4bac116b`
- Paper: R. E. V. Vargas et al., "A realistic and public dataset with rare
  undesirable real events in oil wells," Journal of Petroleum Science and
  Engineering 181 (2019), 106223.
- DOI: https://doi.org/10.1016/j.petrol.2019.106223
- Data DOI: https://doi.org/10.17632/r7774rwc7v.1
- Repository license: MIT

The exact replay executes the authors' public
`demo_2_benchmark_anomaly_detection.ipynb` at the pinned revision.
The project detectors use independently implemented window sampling
aligned with that notebook.
The notebook's statistical tests use the [STAC library](https://github.com/citiususc/stac)
by Ismael Rodríguez-Fdez, Adrián Canosa, Manuel Mucientes, and Alberto Bugarín.
The replay downloads the BSD-2-Clause module at revision
`afb5889c1952b52f27f78baf2061320ca075aa18` and adapts the Holm call at runtime
to that revision's signature.

The later benchmark result is from W. Fernandes Jr., K. S. Komati, and
K. A. S. Gazolli, "Anomaly detection in oil-producing wells: a comparative
study of one-class classifiers in a multivariate time series dataset."
The comparison uses the published aggregate and the saved notebook
output at revision `265efc54dd79a53677def8b32bd3959b494cc78c`.
[Paper](https://doi.org/10.1007/s13202-023-01710-6) ·
[Authors' notebooks](https://github.com/wanderfernandesjunior/mestrado/tree/265efc54dd79a53677def8b32bd3959b494cc78c)

Codex wrapped the pinned real-instance notebook to capture the Local
Outlier Factor decisions and verified all 36 published recording scores.
The reported window-level counts come from that local rerun.

## Course Material

Lecture 02 informs ridge regression and validation. Lecture 03 informs
feature scaling, classification metrics, and threshold tradeoffs.
Lecture 04 informs score averaging and controlled ablation. Lecture 05
informs dropout in the neural comparison.

## AI Development Tools

OpenAI Codex substantially drafted the following work between November 28 and December 1, 2026.
Source files identify AI assistance at file scope.

- the isolated 3W benchmark workflow;
- selective multipart-data extraction and provenance records;
- canonical data validation, paper-compatible sampling, train-only scaling,
  tsfresh extraction, paper-model factories, and metrics;
- the Benchmark 2 runner, machine-readable result artifacts, and compatibility
  analysis;
- the causal dual-scale TCN, parameter-matched ablation switches, and tests;
- the data-quality audit and scientific-claim evidence plan; and
- this README, setup guide, attribution, and handoff documentation.

Codex also assembled the isolated Python 3.6.8 replay environment, wrote the
headless notebook harness and plot-marker validator, diagnosed version
differences in the detector outputs, and recorded the full replay evidence.
For the extension, Codex drafted the rubric evidence plan, proposed the
physical-well assignment using event coverage, and implemented the split audit
and leakage tests.

For the direct Benchmark 2 comparison, Codex adapted the PCA, denoising
autoencoder, Transformer, and LSTM patterns from earlier project work. It implemented the
shared nominal-only preprocessing, score fusion, replay alignment, and causal
tests. The owner directed the candidate model families and the focus on the
published metric and Category 1. Codex diagnosed and fixed a loss overflow
from a numerically constant pressure channel and a zero-component PCA edge case
before the first completed comparison.

Codex also added the validation-only threshold sweep, replayed Isolation
Forest score export, and neural timing instrumentation. It audited the shared
rows in the original sliding windows and checked that the timed neural rerun
produced byte-identical predictions and metrics.

For the sensor-dynamics experiments, Codex wrote the PCA and causal ridge
forecast architecture, simulation-only score fusion, and real benchmark
diagnostics. Codex also implemented the controlled branch, preprocessing,
and augmentation comparisons and plotted representative failures. The
project owner asked for a different architecture grounded in lecture
ideas and identified which rubric claims needed stronger evidence.
Codex traced the imputation changes to a single recording and ran a
historical Adam and momentum SGD comparison.

At the owner's request, Codex also implemented the cross-sensor regression
branch and evaluated it at the same cutoff as PCA to measure whether the
replacement improved the short-window detector.

Codex built the temporal change and recent-reference scoring rules, calibrated
them using simulated cases, and checked every changed real-window decision.
The owner set the target of one additional correct window without dropping
the benchmark comparison.

Codex then verified the frozen screen with PCA, cross-sensor ridge, and
neither relationship branch. At the owner's direction, the active
configuration switched to cross-sensor ridge and Codex tested two
independently calibrated screening refinements.

At the owner's request, Codex also implemented the three-optimizer
comparison on the flagship's scores, checked the disjoint simulated
split, refactored fit and inference into separate stages, and generated
the full-cohort metric inventory and flagship error figures.

The project owner chose the CUDA training rubric item. Codex adapted the
existing LSTM runner for CUDA, ran it on the owner's RTX 3060, and
recorded the parameter updates and benchmark metrics.
At the owner's request, Codex then extended the project training commands
to fit all three neural architectures, PCA and the flagship ridge regressions
on the GPU. Codex paired their decisions with the CPU traces and added the
hardware comparison, study tables, training plot and recording-level metrics
to the explorer.

Codex drafted the scientific report from the saved experiment records,
checked the rubric evidence, archived the untrained TCN prototype, and
extracted the reusable benchmark evaluator from the change-rule experiment.
Codex polished the LaTeX report, filled the evidence fields in the course
template, compared the two published samplers, and tested a validation-selected
cutoff for the existing four-model ensemble. It then checked the flagship on
those same test windows, audited the 15 rubric claims, and removed superseded
code and draft documents.

Codex added the matched factorial study of the frozen flagship and
generated the standardized metric tables from the saved outcomes.
Codex drafted the recording scripts and screen cues, generated the demo
chart from the saved results, and checked the documented commands and
benchmark results from an isolated checkout.
Codex also wrote the offline benchmark explorer and verified data exporter,
consolidated run-path defaults, and drafted reflection text for review.
Codex restored both published replay choices in the explorer, verified the
ensemble cutoff sweep on the saved scores, reproduced the matched PCA and
ridge weight trials, and updated the report and self-assessment evidence
for the 3W project.

Codex consolidated the submission documentation, added the benchmark-results notebook,
and extended the historical replays to verify the same simulation-only cutoff selection
on both published detectors and the four-model ensemble.

Codex updated the ZIP launcher, added the pinned Windows notebook-runtime bootstrap,
and connected the explorer's revision and overlap tables to the regenerated evidence.
The bootstrap uses CPython's Windows distribution for Python 3.6.8 and Anaconda's
Windows distribution for Python 3.8.11 with its OpenSSL and SQLite libraries. The
download URLs and hashes are recorded in
[`setup_windows.py`](src/replays/setup_windows.py).

Claude (Anthropic) independently re-derived the published sampler's
train/test overlap from the raw recordings, recomputed the Claim 7 cutoff
selection from the saved scores, revised the claim evidence text, and
reorganized the repository into the required src, data, models, notebooks,
videos and docs layout. Claude also wrote the end-to-end reproduction pipeline
(`src/reproduce.ps1`, `src/scripts/reporting/publish_results.py`,
`src/validation/summarize_overlap.py` and the Claim 7 split check) and ran it on a
clean copy of the repository.

Ammar Nadeem confirmed that this was an individual project.
The human project owner directed the paper pivot, questioned metric and split
validity, required branch isolation, corrected the intended definition of an
ablation, and retains responsibility for scientific claims and final reporting.
