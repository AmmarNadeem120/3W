# ProcessSentinel

## What It Does

ProcessSentinel is an applied machine learning project for early anomaly detection in multivariate industrial process data. It will compare classical latent-factor methods, a denoising autoencoder, and a lightweight temporal model under one leak-resistant evaluation protocol. The final system will replay process runs as if they were live and report detection delay, false-alarm burden, and the sensors that contributed most to each warning.

## Research Question

Can a temporal anomaly detector identify industrial process faults earlier than PCA and autoencoder baselines while staying within a fixed false-alarm budget?

## Project Status

**Phase 2: classical baselines complete.** The standalone sensor z-score and
PCA reconstruction baselines are complete under one complete-run evaluation
protocol. The locked test remains untouched. Neither baseline satisfies the
project's 2% validation false-positive target, so the next milestone is the
denoising autoencoder.

## Quick Start

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
curl.exe -L --fail --output data/raw/noboom-v1.0.0.zip "https://www.kaggle.com/api/v1/datasets/download/faebs94/noboom-anomaly-detection-in-chemical-processes?datasetVersionNumber=1"
python scripts/extract_noboom_subset.py
python scripts/audit_dataset.py data/raw/noboom-v1.0.0/batch_dist_ternary_1_butanol_2_propanol_water --json-out reports/data_audit_bpw.json --markdown-out reports/data_audit_bpw.md
python scripts/build_splits.py data/raw/noboom-v1.0.0/batch_dist_ternary_1_butanol_2_propanol_water --output configs/splits/bpw_v1.json
python scripts/run_zscore_baseline.py --config configs/zscore_baseline.yaml
python -m pytest
```

The downloaded archive and extracted CSV files remain outside Git. The checksum-validating extractor unpacks only the selected 79 MB subset rather than the complete 7.65 GB release.

## Planned Models

1. Rolling statistical baseline such as z-score or EWMA.
2. PCA reconstruction using squared prediction error (the Q statistic).
3. Denoising autoencoder trained on normal operating windows.
4. Lightweight temporal convolutional network or Transformer.
5. An ensemble only if validation evidence shows a material improvement.

The four core families are intentional: statistical thresholding, linear
multivariate representation, nonlinear representation learning, and temporal
sequence learning. Additional models are out of scope unless one answers a
specific failure revealed by these experiments.

## Evaluation

All measurements from one physical run stay in the same split. Normalization,
model fitting, and threshold calibration use training or validation data only.
The locked test split is opened after model selection.

Primary metrics are area under the precision-recall curve, event recall,
early-detection frequency, point F1, false-alarm burden, and detection delay.
Evaluation will later include fault-type breakdowns, out-of-distribution
holdouts, controlled ablations, confidence intervals, and representative
failure cases.

### Current Development Result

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
models/               Trained model artifacts; ignored by default
runs/                 Local experiment runs; ignored by default
reports/figures/      Curated figures suitable for the final report
```

## Video Links

- Demo video: to be added before submission.
- Technical walkthrough: to be added before submission.

## Documentation

- [Setup](SETUP.md)
- [Attribution](ATTRIBUTION.md)
- [Project plan](docs/PROJECT_PLAN.md)
- [Rubric evidence](docs/RUBRIC_EVIDENCE.md)
