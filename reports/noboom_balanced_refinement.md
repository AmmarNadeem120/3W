# NoBOOM Balanced Five-Metric Refinement

## Method

This experiment consumes the committed multi-scale search and refines one early-warning ensemble around its selected causal policy. It varies only nearby onset, persistence, release, minimum-duration, and cooldown values. A policy is eligible only when it meets or beats the favorable best published value across threshold, k-means, EIF, LSTM-AE, and LSTM-P for all five NoBOOM metrics. The final eligible policy is selected by normalized ALARM.

- Source report: `reports/noboom_multiscale_ensemble.json`
- Ensemble: `w50_m1_c3_d0_a0 + w5_m0_c2_d1_a1`
- Fusion: `mean`
- Score threshold: 3.611812
- Policies evaluated: 720
- Policies beating all five best-published values: 260

## Best-of-Published Comparison

| Metric | Best published | Balanced refinement | Difference |
|---|---:|---:|---:|
| Normalized ALARM | 0.1500 | 0.2278 | +0.0778 |
| Event recall | 0.1800 | 0.2468 | +0.0668 |
| AAF | 1.2000 | 1.1053 | -0.0947 |
| EDF | 0.2200 | 0.2632 | +0.0432 |
| LDF | 0.2600 | 0.1579 | -0.1021 |

## Selected Policy

- Name: `t0.75_w3_h2_r0.90_m1_c900`
- Onset Threshold Multiplier: 0.75
- Persistence Window: 3
- Persistence Hits: 2
- Release Threshold Ratio: 0.9
- Minimum Alarm Steps: 1
- Cooldown Steps: 900

## Leading Eligible Policies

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
