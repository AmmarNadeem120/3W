# PCA Reconstruction Baseline

## Method

The PCA baseline learns the correlated structure of standardized nominal sensor readings. Each observation is projected into the retained principal-component subspace and reconstructed. Its anomaly score is squared prediction error (SPE), also called the Q statistic.

```text
x_standardized = (x - training_mean) / training_std
x_reconstructed = inverse_PCA(PCA(x_standardized))
SPE = sum_j (x_standardized[j] - x_reconstructed[j])^2
```

Four dimensionalities were evaluated on development data. Thresholds were independently set from nominal calibration data.

## Configuration Comparison

| Configuration | Components | Variance retained | Validation FPR | AUPRC | Point F1 | Event recall | EDF | False alarms / 10k nominal |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pca_80` | 4 | 0.8307 | 0.2812 | 0.2836 | 0.3264 | 0.6452 | 0.3000 | 462.56 |
| `pca_90` | 6 | 0.9152 | 0.2065 | 0.2393 | 0.2399 | 0.6452 | 0.3000 | 654.60 |
| `pca_95` | 8 | 0.9679 | 0.1966 | 0.2372 | 0.2535 | 0.6774 | 0.2857 | 659.58 |
| `pca_99` | 10 | 0.9933 | 0.0789 | 0.2285 | 0.2329 | 0.1935 | 0.1667 | 40.71 |

## Selected PCA Configuration

**Status:** baseline only; not qualified
**Development leader:** `pca_80`
**Qualified configuration:** `none`

The development leader uses 4 components and retains 83.07% of standardized training variance. Its AUPRC is 0.2836, event recall is 0.6452, and validation false-positive rate is 0.2812.

No configuration is called qualified unless its validation false-positive rate is at most the project's 2% operational target.

## Example Explanation

- Run: `operating_point_013/test_anormal_experiment_001.csv`
- Largest squared residual contributions: FT703, FT704, T703

## Figures

- `reports/figures/pca_explained_variance.png`
- `reports/figures/pca_score_distributions.png`
- `reports/figures/pca_example_run.png`

The final test partition was not loaded or scored.
