# ProcessSentinel Setup

## Prerequisites

- Windows 10 or later, Linux, or macOS
- Python 3.14
- Git
- At least 8 GB of free disk space for the initial dataset audit

A CUDA-capable GPU is optional. Every baseline and the first neural model must remain runnable on CPU, although training will be slower.

## Install

From the repository root:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Linux or macOS, activate the environment with:

```bash
source .venv/bin/activate
```

## Verify the Environment

```powershell
python --version
python -m pytest
```

The smoke test should pass before dataset or experiment work begins.

## Dataset Setup

Download, extract, and verify the exact NoBOOM subset and committed split in
one command:

```powershell
python scripts/setup_noboom_data.py
```

The command reuses a valid local archive or dataset. On a fresh clone it
downloads NoBOOM v1.0.0 from the public Kaggle API, verifies the release
checksum, extracts only the selected subset, recomputes its source fingerprint,
and checks that every split matches `configs/splits/bpw_v1.json`.

The equivalent manual download command is:

```powershell
curl.exe -L --fail --output data/raw/noboom-v1.0.0.zip "https://www.kaggle.com/api/v1/datasets/download/faebs94/noboom-anomaly-detection-in-chemical-processes?datasetVersionNumber=1"
```

Then extract only the selected batch-distillation subset:

```powershell
python scripts/extract_noboom_subset.py
```

Reproduce the Phase 0 audit:

```powershell
python scripts/audit_dataset.py data/raw/noboom-v1.0.0/batch_dist_ternary_1_butanol_2_propanol_water --json-out reports/data_audit_bpw.json --markdown-out reports/data_audit_bpw.md
```

Expected release SHA-256:

```text
812153A4EF49CF84CC27581D904CC85AD7FCAD1ECB222E16CE91B605E143B40F
```

Downloaded data lives beneath `data/raw/` and must not be committed. Deterministic processed data will live beneath `data/processed/` and must be reproducible from scripts and configuration checked into Git.

## GPU Notes

The dependency file installs the standard PyTorch package. CUDA-specific installation instructions will be added only after the training environment is tested. Experiment metadata must record whether each run used CPU or CUDA.

## Reproducing the Baselines

Build the deterministic complete-run split manifest:

```powershell
python scripts/build_splits.py data/raw/noboom-v1.0.0/batch_dist_ternary_1_butanol_2_propanol_water --output configs/splits/bpw_v1.json
```

Run only the current sensor z-score milestone:

```powershell
python scripts/run_zscore_baseline.py --config configs/zscore_baseline.yaml
```

This writes a portable model artifact to `models/zscore_baseline.json`, focused
metrics and methodology under `reports/zscore_baseline.*`, and two diagnostic
figures under `reports/figures/`.

Reproduce the NoBOOM paper's complete `batch bpw` threshold experiment:

```powershell
python scripts/run_noboom_threshold_reproduction.py --config configs/noboom_threshold_reproduction.yaml
```

This experiment is independent of the project's earlier development/locked
split. It loads the original 28 `train_normal` and 63 `test` runs, checks all
128 moving-mean deviation configurations from Appendix F, selects the score
threshold by ALARM line search, and compares normalized ALARM, event recall,
AAF, EDF, and LDF directly with the published threshold row.

Optimize causal alarm control against the same five NoBOOM metrics:

```powershell
python scripts/run_noboom_alarm_control.py --config configs/noboom_alarm_control.yaml
```

This loads the immutable threshold result, evaluates 512 persistence,
hysteresis, duration, cooldown, and onset-threshold policies, and selects only
by the paper's ALARM metric. It does not use the earlier project's FPR or recall
gates.

Train the first causal TCN challenger on the original NoBOOM protocol:

```powershell
python scripts/run_noboom_tcn_challenger.py --config configs/noboom_tcn_challenger.yaml
```

The experiment splits every one of the 28 nominal runs chronologically, trains
without test labels, then performs the same NoBOOM threshold and causal-policy
search on all 63 test runs. It records full-trajectory covariance,
conditional-conformal sensor residuals, and regime/stage input normalization as
a measured negative architecture branch.

Search nominally calibrated level/difference threshold ensembles:

```powershell
python scripts/run_noboom_multiscale_ensemble.py --config configs/noboom_multiscale_ensemble.yaml
```

This maps six level and eight first-difference detectors to comparable nominal
tail evidence, evaluates 96 max/mean pairs, and applies the 512-policy causal
controller to the ALARM leaders and every candidate already on the favorable
side of four reported reference metrics.

Reproduce the focused all-five-metric refinement:

```powershell
python scripts/run_noboom_balanced_refinement.py --config configs/noboom_balanced_refinement.yaml
```

This consumes the committed multi-scale report and repeats the complete raw
reconstruction plus 720-policy search. The ensemble has no stochastic fitting
operation; the historical seed-labeled duplicate rows are not treated as
independent evidence. This is a reported-value comparison, not proof that
the unpublished NoBOOM seeds or runner were reproduced; see
`docs/NOBOOM_PROTOCOL_COMPARABILITY.md`.

Run the controlled component ablation:

```powershell
python scripts/run_noboom_component_ablation.py
```

This holds the official BPW cohort, score threshold, and controller fixed while
removing the level branch, rate branch, or causal alarm-control stage.

Run the PCA reconstruction milestone:

```powershell
python scripts/run_pca_baseline.py --config configs/pca_baseline.yaml
```

This evaluates four retained-variance configurations, writes the fitted
development-leading artifact to `models/pca_baseline.json`, and produces a
focused report plus explained-variance, score-distribution, and replay figures.

Train and evaluate the three denoising-autoencoder configurations:

```powershell
python scripts/run_denoising_autoencoder.py --config configs/denoising_autoencoder.yaml
```

This CPU experiment uses all nominal fit observations, run-balanced shuffled
mini-batches, validation-only architecture selection, and early stopping. It
writes a portable JSON model, candidate metrics, training curves, score
distributions, and an explained replay example.

Train the causal temporal Transformer architecture search:

```powershell
python scripts/run_causal_transformer.py --config configs/causal_transformer.yaml
```

Each candidate predicts the next sensor vector from the previous 30 one-second
vectors. `device: auto` uses CUDA when available and CPU otherwise;
`mixed_precision: true` activates automatic mixed precision only on CUDA. The
command writes a `.pt` checkpoint, JSON metadata and metrics, training curves,
score distributions, and an explained replay example.

Evaluate exact NoBOOM ALARM and cross-validate causal alarm-control policies
against all completed detector artifacts:

```powershell
python scripts/run_alarm_control.py --config configs/alarm_control.yaml
```

This performs inference only; it does not retrain the neural models. It tests
384 policy configurations per model, holds out complete operating points in
five folds, writes `reports/alarm_control.*`, and never loads the locked test.

Run the stage-aware, sensor-residual preprocessing comparison:

```powershell
python scripts/run_score_calibration.py --config configs/score_calibration.yaml
```

This compares 16 batch-stage and sensor-tail aggregation configurations per
model with operating-point grouped cross-validation. The resulting report
explicitly marks configurations that fail either the performance-improvement
or 2% validation-FPR requirement as unqualified.

Run the nested operating-point evaluation for the supervised causal verifier:

```powershell
python scripts/run_supervised_verifier.py --config configs/supervised_verifier.yaml
```

The verifier retains every labeled fault observation, deterministically
subsamples nominal observations, and uses nested grouped cross-validation for
candidate selection and reporting. Its artifact is retained even when rejected
so the negative comparison remains reproducible.

Train the published-style multi-horizon LSTM-P and causal TCN challengers:

```powershell
python scripts/run_sequence_predictors.py --config configs/sequence_predictors.yaml
```

The published LSTM configuration uses 50 historical seconds, hidden widths 30
and 20, and predicts three future vectors. The experiment also evaluates a
longer LSTM and two dilated TCNs, then fits covariance-aware residual scoring
from nominal calibration runs.

Evaluate all calibrated mean/max score ensembles without retraining the base
models:

```powershell
python scripts/run_ensemble.py --config configs/ensemble.yaml
```

This searches every two-to-five-model subset in five grouped folds. The
ensemble is retained only when out-of-fold AUPRC exceeds every base model and
the selected validation FPR is at most 2%.

Generate development-only error analysis and sensor-explanation validation:

```powershell
python scripts/run_error_analysis.py --config configs/error_analysis.yaml
```

This produces operating-point and phase breakdowns, batch-stage false-alarm
counts, event-level miss/late-detection rows, residual sensor rankings, and
counterfactual score-drop evidence. It does not load the locked test.

Every development command refuses a configuration that enables the locked
test.

## Run Replay Application

Start the local application from the repository root:

```powershell
streamlit run app.py
```

Open `http://127.0.0.1:8501`. Begin with **Project overview** for the project
question, NoBOOM attribution, original paper baselines, work completed here,
and reported-value comparison. Use **Compare results** to review all twelve results
on the same official 28-train / 63-test task. ProcessSentinel rows distinguish
deterministic results from actual five-seed neural means; NoBOOM rows show the
paper-reported means because per-seed values were not published. The selector
includes our stacked LSTM, dilated causal TCN, and dual-scale level-and-rate
flagship. Use
**Replay a process run** to select a friendly fault
scenario, inspect ground truth against the model alarm, see how far the anomaly
score is above or below its threshold, and review event and sensor evidence.
The earlier custom development/locked metrics are retained in reports but are
not mixed into the primary application table. The custom locked partition is
not offered by the interface.

Freeze the controlled development comparison and final selection artifact:

```powershell
python scripts/run_controlled_comparison.py --config configs/controlled_comparison.yaml
```

This computes 300 complete-run bootstrap samples per model and writes
`models/final_selection.json`. It refuses locked-test configurations.

## Locked Evaluation Status

The one-time locked evaluation has already been completed and is committed at
`reports/locked_test.*`. Do not delete that evidence or rerun the command. The
runner refuses to overwrite the existing metrics file.
