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

The reproduction code is a modern rewrite of the public
`demo_2_benchmark_anomaly_detection.ipynb`. It preserves the published choices
but does not copy notebook functions verbatim. Compatibility changes are
documented beside the implementation and in the result report.

## Course Material

The TCN design applies causal convolution, model-capacity, regularization,
validation, classification-metric, and controlled-ablation principles from the
course lectures. `docs/3W_SCIENTIFIC_PLAN.md` maps those concepts to evidence.

## AI Development Tools

OpenAI Codex substantially drafted the following work on November 28-29, 2026:

- the isolated `3w-benchmark` branch design;
- selective multipart-data extraction and provenance records;
- canonical data validation, paper-compatible sampling, train-only scaling,
  tsfresh extraction, paper-model factories, and metrics;
- the Benchmark 2 runner, machine-readable result artifacts, and compatibility
  analysis;
- the causal dual-scale TCN, parameter-matched ablation switches, and tests;
- the data-quality audit and scientific-claim evidence plan; and
- this README, setup guide, attribution, and handoff documentation.

The human project owner directed the paper pivot, questioned metric and split
validity, required branch isolation, corrected the intended definition of an
ablation, and retains responsibility for scientific claims and final reporting.
