# 3W Benchmark 2 Reproduction

The authors' notebook reproduced all **2,592 test-window predictions** across
six detectors and 36 eligible instances. The same validation passed on Windows
and Ubuntu under WSL. Isolation Forest led the benchmark with mean micro-F1
**0.726852** and sample standard deviation **0.182151**.

| Detector | Mean micro-F1 | Sample standard deviation | Prediction differences |
| --- | ---: | ---: | ---: |
| Isolation Forest | 0.726852 | 0.182151 | 0 / 432 |
| One-Class SVM, RBF | 0.532407 | 0.075271 | 0 / 432 |
| Dummy | 0.500000 | 0.000000 | 0 / 432 |
| One-Class SVM, polynomial | 0.472222 | 0.187929 | 0 / 432 |
| One-Class SVM, sigmoid | 0.469907 | 0.201338 | 0 / 432 |
| One-Class SVM, linear | 0.414352 | 0.194657 | 0 / 432 |

The replay matched the notebook's six feature calculators and eligibility
counts of 36 included and 16 excluded instances. It also matched the Friedman
p-value of `1.4454692998100427e-09` and all five raw and adjusted Holm p-values.
The Holm-adjusted Isolation Forest versus dummy p-value was
`0.00016079777816035978`. Micro-F1 is equivalent to accuracy for these
single-label predictions.

## Source and environment

The [authors' notebook](https://github.com/ricardovvargas/3w_dataset/blob/507442cd550cd5dfcb42948c693b20bd4bac116b/demo_2_benchmark_anomaly_detection.ipynb)
and all four archive volumes were verified against
[`3w_source.json`](../../benchmark/configs/3w_source.json). The replay also fingerprints the
52 extracted CSV paths and contents. The notebook records Python 3.6.8.
The compatible package set was recovered empirically and is pinned in the
[legacy dependency lock](../../benchmark/configs/3w_benchmark2_legacy_requirements.txt).

Scikit-learn 0.20.2 reproduced the six detectors as written. The replay using
0.20.4 matched Isolation Forest but differed on 16 SVM predictions. The 0.20.3
release changed the meaning of `gamma='scale'` from using the training-feature
standard deviation to using its variance. The notebook's parameter and all
other estimator arguments were kept verbatim.
[Scikit-learn release notes](https://scikit-learn.org/0.20/whats_new.html#version-0-20-3)

## Validation

The [replay script](../../benchmark/scripts/replay_3w_benchmark2_legacy.py) executes the
authors' notebook cells headlessly and compares predicted and true labels with
the orange and green markers in the notebook's 216 saved plots. It uses the
historical public STAC module with a call adapter for Holm and the same
ranking and testing computations. The Matplotlib backend and display handling
were adapted for headless execution. Validation covers the notebook's
predictions, metrics, and p-values. Wall-clock timings depend on the host.

The [saved summary](3w_benchmark2_legacy.json) records the result, data
fingerprint, and versions. The [setup](../../SETUP.md#3-replay-the-authors-notebook-on-python-368)
regenerates the per-instance scores and per-window comparison CSVs in
`runs/3w-benchmark2-legacy/`.
