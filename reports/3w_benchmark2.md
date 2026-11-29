# 3W Benchmark 2 Reproduction Status

## Result

The frozen 3W source contains 52 candidate real fault instances. The published
eligibility rule retains 36 and excludes 16. The implementation reproduces
that manifest, the paper's balanced window counts, per-instance preprocessing,
six untuned classifier families, seed 1, and accuracy-equivalent micro-F1.

The current Python 3.14 / scikit-learn 1.9 compatibility run does not yet match
the saved Python 3.6.8 notebook numerically.

| Classifier | Current mean F1 | Current SD | Paper mean F1 | Paper SD |
|---|---:|---:|---:|---:|
| Isolation Forest | 0.708333 | 0.175368 | 0.726852 | 0.182151 |
| One-Class SVM RBF | 0.530093 | 0.066526 | 0.532407 | 0.075271 |
| Dummy | 0.500000 | 0.000000 | 0.500000 | 0.000000 |
| One-Class SVM polynomial | 0.428241 | 0.111185 | 0.472222 | 0.187929 |
| One-Class SVM linear | 0.419192 | 0.115027 | 0.414352 | 0.194657 |
| One-Class SVM sigmoid | 0.412037 | 0.137933 | 0.469907 | 0.201338 |

Three modern linear One-Class SVM fits raise a finite-coefficient guard. The
source notebook silently converted classifier-level failures to NaN; this
implementation preserves that aggregation behavior while recording each error.

## Compatibility Finding

The original notebook used scikit-learn 0.20's removed
`behaviour='new', contamination=0` API. The modern compatibility estimator now
restores the original percentile-zero nominal score cutoff. That correction
moved Isolation Forest from `0.562500` to `0.708333`, but random-tree and
libsvm version drift remains.

Therefore this result is a **reproduction in progress**, not the published
result and not evidence of improvement. The machine-readable per-instance rows
and environment metadata are in `reports/3w_benchmark2.json` and
`reports/3w_benchmark2_rows.csv`.

## Next Reproduction Step

Run the unchanged pipeline in a legacy Python 3.6.8 environment with the
authors' package versions, then compare the 36 per-instance predictions. This
will distinguish estimator-version drift from any remaining tsfresh-version
drift without altering the benchmark methodology.
