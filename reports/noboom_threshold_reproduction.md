# NoBOOM Threshold Baseline Reproduction

## Matched Protocol

This experiment is separate from ProcessSentinel's earlier frozen hard-fault study. It uses NoBOOM's original 28 `train_normal` and 63 `test` files, all 18 sensor columns, the phased advanced hard-fault target, false-alarm tolerance two, and threshold selection by ALARM line search on the complete `batch bpw` test dataset.

- Training runs: 28
- Test runs: 63
- Test observations before windowing: 395,712
- Hard-fault events before windowing: 77
- Sensors: 18
- Published detector configurations searched: 128

## Direct Published Comparison

| Metric | NoBOOM threshold | Reproduction | Difference |
|---|---:|---:|---:|
| Normalized ALARM | 0.1500 | 0.2344 | +0.0844 |
| Event recall | 0.1800 | 0.3377 | +0.1577 |
| AAF | 2.3600 | 5.1538 | +2.7938 |
| EDF | 0.0700 | 0.1538 | +0.0838 |
| LDF | 0.3600 | 0.1923 | -0.1677 |

No separate project-defined performance gate is applied. The table above is the comparison.

## Selected Published Baseline Configuration

- Window: 50
- Use rolling mean: True
- Standard-deviation coefficient: 1.0
- First difference order: 0
- Absolute/two-sided input: False
- Score threshold: 4.9887646
- Predicted-positive fraction: 0.003500
- Effective events after window alignment: 77

## Leading Configurations

| Rank | Configuration | Normalized ALARM | Recall | AAF | EDF | LDF |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `w50_m1_c1_d0_a0` | 0.2344 | 0.3377 | 5.15 | 0.1538 | 0.1923 |
| 2 | `w50_m1_c1_d0_a1` | 0.2282 | 0.2987 | 5.00 | 0.1739 | 0.1304 |
| 3 | `w5_m0_c2_d1_a1` | 0.2236 | 0.2468 | 40.63 | 0.1579 | 0.1053 |
| 4 | `w5_m0_c3_d1_a1` | 0.1944 | 0.1948 | 8.53 | 0.0667 | 0.1333 |
| 5 | `w10_m1_c1_d1_a0` | 0.1908 | 0.2727 | 16.57 | 0.1905 | 0.1429 |
| 6 | `w5_m1_c1_d1_a0` | 0.1842 | 0.2727 | 20.81 | 0.1429 | 0.1905 |
| 7 | `w5_m0_c4_d1_a1` | 0.1820 | 0.1818 | 4.43 | 0.0714 | 0.0714 |
| 8 | `w10_m0_c1_d1_a0` | 0.1718 | 0.2597 | 16.15 | 0.2000 | 0.1000 |
| 9 | `w25_m1_c2_d0_a1` | 0.1713 | 0.2727 | 2.62 | 0.1429 | 0.2381 |
| 10 | `w25_m1_c2_d0_a0` | 0.1711 | 0.2727 | 2.67 | 0.1429 | 0.2381 |

## Reproduction Notes

The public NoBOOM repository specifies the score equation but does not publish the original experiment runner or exact line-search resolution. This implementation searches the complete published model grid and records its coarse-to-fine threshold grid in the result artifact. Any remaining discrepancy is therefore localized to unpublished evaluation-runner details rather than silently treated as a match.
