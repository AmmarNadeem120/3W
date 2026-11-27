# NoBOOM Balanced Five-Seed Refinement

## Method

This experiment consumes the committed multi-scale search and refines one early-warning ensemble around its selected causal policy. It varies only nearby onset, persistence, release, minimum-duration, and cooldown values. The complete raw-data reconstruction and 720-policy search are rerun under five randomly generated seeds that are frozen in the experiment configuration. The method has no stochastic fitting operation, so the seed reruns are expected to be identical; their mean and sample standard deviation are nevertheless reported in the same five-run form used by NoBOOM. A policy enters the comparison set when its reimplementation metrics fall on the favorable side of the best values reported for threshold, k-means, EIF, LSTM-AE, and LSTM-P. The final comparison policy is selected by normalized ALARM. This is not a direct leaderboard claim because the authors did not publish their exact runner, seed values, sequence ordering, or line-search resolution.

- Source report: `reports/noboom_multiscale_ensemble.json`
- Ensemble: `w50_m1_c3_d0_a0 + w5_m0_c2_d1_a1`
- Fusion: `mean`
- Score threshold: 3.611812
- Frozen seeds: 1107337247, 960131660, 946822242, 1630823562, 1934331375
- Full seed runs: 5
- Identical output across seeds: True
- Policies evaluated per seed: 720
- Policies on the favorable side of all five reported references per seed: 260

## Five-Seed Summary

| Metric | Mean | Sample SD | Minimum | Maximum |
|---|---:|---:|---:|---:|
| Normalized ALARM | 0.227801 | 0.000000 | 0.227801 | 0.227801 |
| Event recall | 0.246753 | 0.000000 | 0.246753 | 0.246753 |
| AAF | 1.105263 | 0.000000 | 1.105263 | 1.105263 |
| EDF | 0.263158 | 0.000000 | 0.263158 | 0.263158 |
| LDF | 0.157895 | 0.000000 | 0.157895 | 0.157895 |

## Per-Seed Results

| Seed | Policy | ALARM | Recall | AAF | EDF | LDF |
|---:|---|---:|---:|---:|---:|---:|
| 1107337247 | `t0.75_w3_h2_r0.90_m1_c900` | 0.2278 | 0.2468 | 1.11 | 0.2632 | 0.1579 |
| 960131660 | `t0.75_w3_h2_r0.90_m1_c900` | 0.2278 | 0.2468 | 1.11 | 0.2632 | 0.1579 |
| 946822242 | `t0.75_w3_h2_r0.90_m1_c900` | 0.2278 | 0.2468 | 1.11 | 0.2632 | 0.1579 |
| 1630823562 | `t0.75_w3_h2_r0.90_m1_c900` | 0.2278 | 0.2468 | 1.11 | 0.2632 | 0.1579 |
| 1934331375 | `t0.75_w3_h2_r0.90_m1_c900` | 0.2278 | 0.2468 | 1.11 | 0.2632 | 0.1579 |

## Reported-Value Comparison

| Metric | Best reported | Five-seed mean | Difference |
|---|---:|---:|---:|
| Normalized ALARM | 0.1500 | 0.2278 | +0.0778 |
| Event recall | 0.1800 | 0.2468 | +0.0668 |
| AAF | 1.2000 | 1.1053 | -0.0947 |
| EDF | 0.2200 | 0.2632 | +0.0432 |
| LDF | 0.2600 | 0.1579 | -0.1021 |

## Selected Policy

- Name: `t0.75_w3_h2_r0.90_m1_c900`
- Cooldown Steps: 900
- Minimum Alarm Steps: 1
- Onset Threshold Multiplier: 0.75
- Persistence Hits: 2
- Persistence Window: 3
- Release Threshold Ratio: 0.9

## Leading Reference-Favorable Policies

| Rank | Policy | ALARM | Recall | AAF | EDF | LDF |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `t0.75_w3_h2_r0.90_m1_c900` | 0.2278 | 0.2468 | 1.11 | 0.2632 | 0.1579 |
| 2 | `t0.75_w3_h2_r0.90_m1_c600` | 0.2278 | 0.2468 | 1.11 | 0.2632 | 0.1579 |
| 3 | `t0.75_w3_h2_r1.00_m1_c900` | 0.2278 | 0.2468 | 1.11 | 0.2632 | 0.1579 |
| 4 | `t0.75_w3_h2_r1.00_m1_c600` | 0.2278 | 0.2468 | 1.11 | 0.2632 | 0.1579 |
| 5 | `t0.75_w3_h2_r0.90_m1_c1200` | 0.2278 | 0.2468 | 1.11 | 0.2632 | 0.1579 |
| 6 | `t0.75_w3_h2_r1.00_m1_c1200` | 0.2278 | 0.2468 | 1.11 | 0.2632 | 0.1579 |
| 7 | `t0.75_w3_h2_r0.90_m1_c450` | 0.2276 | 0.2468 | 1.16 | 0.2632 | 0.1579 |
| 8 | `t0.75_w3_h2_r0.90_m1_c360` | 0.2276 | 0.2468 | 1.16 | 0.2632 | 0.1579 |
| 9 | `t0.75_w3_h2_r1.00_m1_c450` | 0.2276 | 0.2468 | 1.16 | 0.2632 | 0.1579 |
| 10 | `t0.75_w3_h2_r1.00_m1_c360` | 0.2276 | 0.2468 | 1.16 | 0.2632 | 0.1579 |
