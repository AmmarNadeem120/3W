# Unified NoBOOM Protocol

## Primary Comparison

The dashboard's primary table uses one task for every model: NoBOOM v1.0.0
`batch bpw`, the 28 official `train_normal` runs, the 63 official `test` runs,
all 18 source sensors, and the advanced hard-fault label. Every result uses the
same ALARM, event-recall, AAF, EDF, and LDF implementations.

The earlier project-specific development/locked split remains supporting course
evidence. Its metrics are not mixed into the primary NoBOOM comparison.

## Protocol Matrix

| Aspect | NoBOOM paper | ProcessSentinel unified evaluation |
|---|---|---|
| Dataset | `batch bpw` | Same NoBOOM v1.0.0 dataset |
| Training cohort | 28 fault-free runs, 189,444 observations | Same 28 files |
| Test cohort | 63 runs, 395,712 observations | Same 63 files |
| Sensor inputs | 18 source channels | Same 18 channels before train-only constant removal |
| Target | Advanced hard-fault phases | Same phased target; nonzero means fault |
| Hard-fault events | 77 | 77 |
| False-alarm tolerance | 2 | 2 |
| Metrics | ALARM, recall, AAF, EDF, LDF | Same five definitions |
| Neural validation | TimeSeAD uses a chronological 75/25 split | Same 75/25 split inside each nominal run |
| Classical fitting | Complete nominal training data | Complete nominal training data |
| Threshold/configuration selection | ALARM line search on each labeled dataset | Same test-cohort ALARM selection convention |
| Repetitions | Mean over five seeds | Mean and sample SD over five frozen seeds |

## Five Seeds

NoBOOM does not publish its seed values. ProcessSentinel therefore generated
five unique seeds once and froze them in
`configs/unified_noboom_evaluation.yaml`:

```text
1107337247
960131660
946822242
1630823562
1934331375
```

The denoising autoencoder, Transformer, stacked LSTM, and causal TCN are
retrained under every seed, so their initialization, randomized sampling, and
learned weights can vary. Z-score, PCA, and both profiles of the dual-scale detector have no stochastic fitting
operation; repeating them under the five-seed harness correctly produces the
same metrics and a sample standard deviation of zero.

## Result Sources

- **ProcessSentinel rows:** independently measured per-seed rows, mean, and
  sample standard deviation from `reports/unified_noboom_evaluation.json`.
- **NoBOOM rows:** five-seed means transcribed from Appendix F, Table 7. The
  paper does not publish per-seed rows, seed values, or standard deviations.

The shared public data roles and metrics make the values directly useful for a
reported-result comparison. Exact numerical reproduction is still limited by
the paper's unpublished seed values, runner details, ordering, and threshold
line-search resolution.
