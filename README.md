# ProcessSentinel

## What It Does

ProcessSentinel is an applied machine learning project for early anomaly detection in multivariate industrial process data. It compares classical latent-factor methods, a denoising autoencoder, and temporal models under controlled evaluation protocols. The system replays process runs as if they were live and reports detection delay, false-alarm burden, and the sensors that contributed most to each warning.

## Research Question

Can statistical, reconstruction, and causal temporal models detect hard faults
in a real batch-distillation process, and can a multi-scale detector improve
NoBOOM's ALARM, event coverage, early detection, and alarm-fragmentation
tradeoff on the same official benchmark?

## Project Status

**Unified NoBOOM comparison and supporting locked study complete.** The primary
dashboard comparison evaluates six comparison architectures and one
dual-scale level-and-rate flagship with NoBOOM's official BPW data roles.
The earlier project-specific split remains supporting evidence for held-out
testing and is not mixed into the benchmark table.

## Quick Start

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts/setup_noboom_data.py
python scripts/audit_dataset.py data/raw/noboom-v1.0.0/batch_dist_ternary_1_butanol_2_propanol_water --json-out reports/data_audit_bpw.json --markdown-out reports/data_audit_bpw.md
python scripts/build_splits.py data/raw/noboom-v1.0.0/batch_dist_ternary_1_butanol_2_propanol_water --output configs/splits/bpw_v1.json
python scripts/run_zscore_baseline.py --config configs/zscore_baseline.yaml
python scripts/run_alarm_control.py --config configs/alarm_control.yaml
python scripts/run_unified_noboom_evaluation.py
python -m pytest
streamlit run app.py
```

The downloaded archive and extracted CSV files remain outside Git. The checksum-validating extractor unpacks only the selected 79 MB subset rather than the complete 7.65 GB release.

## Model Families

1. Sensor z-score statistical baseline.
2. PCA reconstruction using squared prediction error (the Q statistic).
3. Denoising autoencoder trained on normal operating windows.
4. Causal Transformer one-step predictor.
5. Stacked LSTM three-step predictor.
6. Dilated causal TCN three-step predictor.
7. Dual-scale statistical detector combining level and rate-of-change evidence.

These families cover statistical thresholding, linear and nonlinear
representation learning, recurrent sequence modeling, causal convolution,
self-attention, and measured score fusion.

## Evaluation

The primary paper comparison fixes NoBOOM's 28 nominal training runs and 63
labeled test runs for every model. Neural early stopping uses a chronological
75/25 split inside each nominal run; classical models use the complete nominal
cohort. Following NoBOOM's reported convention, score thresholds are selected
by ALARM on the labeled benchmark cohort. The separate course-style study keeps
whole physical runs in fit, validation, calibration, development, and locked
test roles.

Primary metrics are area under the precision-recall curve, event recall,
early-detection frequency, point F1, false-alarm burden, and detection delay.
Evaluation includes operating-point and phase breakdowns, controlled
ablations, complete-run confidence intervals, representative failure cases,
sensor explanations, and exact NoBOOM ALARM scoring.

### Unified NoBOOM Comparison

`reports/unified_noboom_evaluation.json` is the dashboard's single comparison
source. It contains five independent training rows for stochastic neural models
and one evaluation row for deterministic models, with summary statistics for
ProcessSentinel z-score, PCA, denoising-autoencoder, causal-Transformer,
stacked-LSTM, dilated-TCN, and dual-scale level-and-rate models. The five
NoBOOM rows are the five-seed means reported in
Appendix F, Table 7 because the paper does not publish its seed values or
per-seed rows.

| Model | Result source | ALARM mean | ALARM SD | Event recall | AAF | EDF | LDF |
|---|---|---:|---:|---:|---:|---:|---:|
| Dual-scale level-and-rate detector | Deterministic | 0.2278 | N/A | 0.2468 | 1.11 | 0.2632 | 0.1579 |
| Sensor z-score | Deterministic | 0.0818 | N/A | 0.0779 | 6.83 | 0.0000 | 0.5000 |
| PCA reconstruction | Deterministic | 0.0823 | N/A | 0.0779 | 6.33 | 0.0000 | 0.5000 |
| Denoising autoencoder | Measured | 0.0975 | 0.0075 | 0.1065 | 6.34 | 0.0400 | 0.4171 |
| Causal Transformer | Measured | 0.0659 | 0.0052 | 0.0675 | 1.63 | 0.0000 | 0.3867 |
| Stacked LSTM predictor | Measured | 0.0922 | 0.0000 | 0.0909 | 4.09 | 0.0000 | 0.4286 |
| Dilated causal TCN predictor | Measured | 0.0949 | 0.0053 | 0.0935 | 1.60 | 0.0250 | 0.4179 |
| NoBOOM threshold | Paper-reported | 0.1500 | N/A | 0.1800 | 2.36 | 0.0700 | 0.3600 |
| NoBOOM k-means | Paper-reported | 0.1300 | N/A | 0.1300 | 1.20 | 0.0000 | 0.4000 |
| NoBOOM EIF | Paper-reported | 0.0300 | N/A | 0.0400 | 10.61 | 0.2200 | 0.2600 |
| NoBOOM LSTM-AE | Paper-reported | 0.1300 | N/A | 0.1300 | 2.04 | 0.1000 | 0.3000 |
| NoBOOM LSTM-P | Paper-reported | 0.1000 | N/A | 0.1300 | 3.44 | 0.1800 | 0.3500 |

The dual-scale level-and-rate detector is favorable to the strongest
paper-reported BPW value for all five metrics: `0.2278` versus `0.1500` ALARM,
`0.2468` versus `0.1800` event recall, `1.11` versus `1.20` AAF, `0.2632`
versus `0.2200` EDF, and `0.1579` versus `0.2600` LDF. The six standalone comparison architectures remain useful
evidence but are not benchmark winners.

A separate experiment uses NoBOOM's official 28 nominal training files, 63
test files, 77 hard-fault events, and five metric definitions. It checks all
128 published moving-mean deviation configurations and selects a threshold by
ALARM line search. The selected configuration produces `0.2344` normalized
ALARM, `0.3377` event recall, `5.15` AAF, `0.1538` EDF, and `0.1923` LDF. See the
[`NoBOOM threshold comparison`](reports/noboom_threshold_reproduction.md).

A causal alarm-control extension then evaluates 512 policies against that
fixed score and selects only by NoBOOM ALARM. It reaches `0.2718` normalized
ALARM, `0.3636` event recall, `1.64` AAF, `0.1071` EDF, and `0.1786` LDF. See the
[`matched alarm-control comparison`](reports/noboom_alarm_control.md).

The official-protocol causal TCN investigation is retained as a negative
architecture branch. Its initial global residual model reached `0.0931`
normalized ALARM. Full-trajectory covariance, conditional conformal residuals,
and regime/stage input normalization were then tested; the final controlled
variant fell to `0.0055` normalized ALARM, `0.0649` event recall, `1.40` AAF,
`0.0000` EDF, and `0.4000` LDF. These measured failures rule out this TCN family
as the performance lead and motivate a complementary multi-scale statistical
ensemble instead of more temporal-model tuning. See the
[`NoBOOM TCN challenger report`](reports/noboom_tcn_challenger.md).

The multi-scale statistical challenger pairs level and first-difference
detectors after nominal-only rank calibration. Its ALARM-selected policy reaches
`0.3136` normalized ALARM, `0.3636` recall, `1.29` AAF, `0.0714` EDF, and
`0.1786` LDF. This is the current primary-metric leader. The controlled
frontier also identifies an all-metric early-warning candidate at `0.2274` ALARM,
`0.2468` recall, `1.21` AAF, `0.2632` EDF, and `0.1579` LDF, motivating the
focused cooldown refinement. See the
[`multi-scale ensemble report`](reports/noboom_multiscale_ensemble.md).

The earlier focused policy refinement evaluated 720 nearby causal policies
under five seed labels. Because the statistical ensemble has no stochastic
fitting step, those rows were identical and are no longer presented as five
independent runs. That historical candidate produced `0.2278` normalized
ALARM, `0.2468` event recall, `1.1053` AAF, `0.2632` EDF, and `0.1579` LDF.
Under our reimplementation, 260 policies land
on the favorable side of the strongest values reported across NoBOOM's methods
for all five metrics. This is not claimed as a direct leaderboard win: the
paper does not release its seed values, experiment runner, sequence ordering,
or line-search resolution. See the
[`five-metric refinement`](reports/noboom_balanced_refinement.md).

A controlled component ablation holds the same BPW files, score threshold, and
alarm policy fixed while removing model stages. The full controlled detector
reaches `0.2278` ALARM; zeroing either score branch on the original fusion scale
produces no alarms, and removing alarm control yields `0.1479`. See
the [`component-ablation report`](reports/noboom_component_ablation.md).

The exact matches and unresolved protocol differences are listed in the
[`NoBOOM comparability note`](docs/NOBOOM_PROTOCOL_COMPARABILITY.md).

### Earlier Custom-Split Development Result

The standalone sensor z-score baseline achieves `0.3127` AUPRC and `0.7097`
event recall. Its validation false-positive rate is `0.0540`, above the
project's `0.02` target, so it is a reference baseline rather than a qualified
final model. See the [`sensor z-score report`](reports/zscore_baseline.md). The
locked test partition has not been scored.

The PCA baseline evaluates 4, 6, 8, and 10 retained components. The 4-component
configuration leads PCA with `0.2836` AUPRC and `0.6452` event recall, but its
validation false-positive rate is `0.2812`. See the
[`PCA baseline report`](reports/pca_baseline.md). This confirms that dominant
linear correlations alone do not separate normal operating changes from hard
faults reliably.

The custom denoising autoencoder evaluates three validation-selected
architectures. The selected 1,313-parameter model uses a 17-16-12-8 latent
bottleneck and achieves `0.3211` AUPRC, `0.6452` event recall, and a `0.0478`
validation false-positive rate. The compact candidate reaches the best
development AUPRC (`0.3270`) but is not selected because development fault
labels do not choose the architecture. See the
[`denoising autoencoder report`](reports/denoising_autoencoder.md).

The causal temporal Transformer predicts each 17-sensor state from the previous
30 seconds only. Its residual formulation reaches the best event recall so far
(`0.8065`) but only `0.2218` AUPRC and a `0.1749` validation false-positive
rate. This shows that temporal prediction catches more fault episodes while
remaining too sensitive to normal transients. See the
[`causal Transformer report`](reports/causal_transformer.md). The same training
code automatically enables CUDA mixed precision when rerun with a CUDA PyTorch
build on the 3060 Ti.

The causal alarm-control experiment reproduces NoBOOM's ALARM metric and tests
384 persistence, hysteresis, minimum-duration, cooldown, and onset-threshold
combinations per model. In grouped operating-point cross-validation, the
z-score detector preserves `0.7097` event recall while reducing average alarm
fragments from `37.68` to `2.59`. The Transformer reduces fragments from
`67.84` to `3.09` while retaining `0.7419` event recall. ALARM remains negative,
showing that model-score calibration across operating regimes is the next
limiting factor. See the [`alarm-control report`](reports/alarm_control.md).

A follow-up preprocessing study compares 16 combinations of batch-stage bins
and sensor-tail aggregation per model. PCA AUPRC improves from `0.2836` to
`0.3087` out of fold, but its validation FPR remains `0.3148`; the other model
families do not improve AUPRC. No configuration is promoted. This rules out
residual rescaling alone and motivates a supervised causal verifier. See the
[`score-calibration report`](reports/score_calibration.md).

The supervised causal verifier combines standardized sensors, four past-only
change horizons, rolling base-detector scores, and elapsed time in a nested
operating-point evaluation. It is rejected: AUPRC is `0.1762`, F1 is `0.1752`,
and event recall is `0.4194`, despite excellent final nominal validation FPR.
The result shows that labeled fault signatures do not transfer reliably across
operating points in this small dataset. See the
[`supervised verifier report`](reports/supervised_verifier.md).

Published-style nominal sequence predictors are the strongest challengers so
far. The 50-second, three-horizon LSTM-P reaches `0.3137` AUPRC, `0.3402`
strict F1, and `0.8710` event recall. The analogous causal TCN reaches `0.3196`
AUPRC, `0.3385` F1, and the same `0.8710` event recall. Alarm control reduces
the TCN to `1.25` alarm segments per detected event while retaining `0.7742`
cross-validated event recall, but its validation FPR remains too high. See the
[`sequence predictor report`](reports/sequence_predictors.md).

Under the strict qualification gate, alarm-controlled z-score is currently the
only qualified operational policy (`0.25%` validation FPR with `0.7097`
cross-validated event recall). The TCN is retained as the strongest detector,
not mislabeled as deployment-ready.

A calibration-tail ensemble search evaluates every mean/max combination of two
to five completed detectors in grouped cross-validation. The selected
autoencoder-plus-z-score ensemble reaches `0.3130` AUPRC and `0.7419` event
recall, but neither beats the best base AUPRC nor meets the 2% validation-FPR
ceiling, so it is rejected. See the [`ensemble report`](reports/ensemble.md).

Development error analysis localizes the remaining sequence-model misses to
operating points 010, 011, and 018, while false alarms are concentrated at
operating points 001 and 032. First-alert top-three sensors contain the dominant
fault residual in `74–92%` of detected events across model families. Exact
counterfactual removal lowers applicable model scores by a median `65–98%`,
supporting sensor residuals as useful diagnostic evidence without claiming they
prove root cause. See the [`error-analysis report`](reports/error_analysis.md).

The Streamlit application now opens with a professor-facing project overview:
what ProcessSentinel does, who created the NoBOOM benchmark, the five models
evaluated in that paper, the models and extensions built here, and a direct
reported-value comparison. Its focused catalog contains twelve results: the five
original NoBOOM paper baselines, our six comparison architectures (z-score,
PCA, denoising autoencoder, causal Transformer, stacked LSTM, and dilated
causal TCN), plus the dual-scale level-and-rate flagship.
Intermediate and rejected experiments remain in the
repository but do not clutter the grading interface. **Compare results** uses
one official 28-train / 63-test table for all seven ProcessSentinel results and
the five NoBOOM paper methods. It distinguishes our
measured results from the paper-reported five-seed means rather than
mixing custom-development metrics into the benchmark. **Replay a process run** replaces filenames
with fault scenarios, states whether a fault is present and whether the alarm is
active, expresses the score as a percentage above or below its alert threshold,
and reports event outcomes and sensor evidence in plain language. Replayable
models use committed artifacts; report-only results are labeled rather than
silently omitted.

The earlier controlled comparison freezes alarm-controlled z-score as the operational
selection and the TCN sequence predictor as the research leader. Complete-run
bootstrap intervals are intentionally wide, reflecting only 31 development
runs. Z-score is selected because it alone meets both the `2%` validation-FPR
and recall-preservation gates; the decision is stored in
[`models/final_selection.json`](models/final_selection.json) before locked-test
access.

### Earlier Locked-Test Result

The frozen alarm-controlled z-score policy was evaluated once on the 32 locked
runs containing 46 hard-fault events. It achieves `0.3825` AUPRC, `0.8050`
point precision, `0.6304` event recall, `0.1724` early-detection frequency, and
`0.0068` point FPR. Alarm fragmentation falls to `1.90` segments per detected
event. Median detection delay is `212 s`, point recall is `0.0916`, and
ALARM/event remains negative (`-1.4047`), so the final conclusion is strong
selectivity with incomplete and sometimes delayed coverage. See the
[`locked-test report`](reports/locked_test.md). No post-test tuning is planned.

## Data

The primary source is [NoBOOM](https://github.com/wagner-d/noboom), a public industrial anomaly-detection benchmark introduced at NeurIPS 2025. The first experiments use `batch_dist_ternary_1_butanol_2_propanol_water`: 91 complete runs, 585,156 time steps, 18 sensors, and phased hard-, soft-, and controller-fault labels. See the [Phase 0 audit](reports/data_audit_bpw.md).

No ODIN production data, proprietary process logs, recipes, identifiers, model weights, or screenshots will be included in this repository.

## Repository Layout

```text
configs/              Experiment configuration files
data/                 Data documentation; downloaded data is ignored
docs/                 Project plan and rubric evidence ledger
src/process_sentinel/ Importable project package
tests/                Automated tests
artifacts/            Generated metrics and predictions; ignored by default
models/               Curated portable model artifacts committed to Git
runs/                 Local experiment runs; ignored by default
reports/figures/      Curated figures suitable for the final report
```

## Video Links

- Demo video: pending recording; [recording script](docs/DEMO_SCRIPT.md).
- Technical walkthrough: pending recording; [recording script](docs/TECHNICAL_WALKTHROUGH_SCRIPT.md).

## Documentation

- [Setup](SETUP.md)
- [Attribution](ATTRIBUTION.md)
- [Project plan](docs/PROJECT_PLAN.md)
- [Rubric evidence](docs/RUBRIC_EVIDENCE.md)
- [Direct ML claim audit](docs/ML_CLAIM_AUDIT.md)
- [Final rubric audit](docs/FINAL_RUBRIC_AUDIT.md)
- [Complete-run split protocol](docs/SPLIT_PROTOCOL.md)
- [NoBOOM protocol comparability](docs/NOBOOM_PROTOCOL_COMPARABILITY.md)
- [Final report](docs/FINAL_REPORT.md)
- [Completed self-assessment](deliverables/self_assessment.docx)
