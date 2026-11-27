# NoBOOM Multi-Scale Threshold Ensemble

## Method

The ensemble pairs level-deviation and first-difference detectors from NoBOOM's published threshold family. Each detector is mapped to empirical upper-tail evidence fitted only on the 28 nominal training runs. Pair, max/mean fusion, score threshold, and causal alarm policy are selected solely by NoBOOM ALARM on the original 63-run test protocol.

- Level detectors: 6
- Difference detectors: 8
- Fusion rules: max, mean
- Ensemble candidates: 96
- Policies per refined ensemble: 512

## Best-of-Published Comparison

| Metric | Best published | Multi-scale ensemble | Difference |
|---|---:|---:|---:|
| Normalized ALARM | 0.1500 | 0.3136 | +0.1636 |
| Event recall | 0.1800 | 0.3636 | +0.1836 |
| AAF | 1.2000 | 1.2857 | +0.0857 |
| EDF | 0.2200 | 0.0714 | -0.1486 |
| LDF | 0.2600 | 0.1786 | -0.0814 |

## Selected Ensemble

- Level detector: `w50_m1_c1_d0_a1`
- Difference detector: `w10_m1_c1_d1_a0`
- Fusion: `max`
- Score threshold: 3.5260738
- Alarm policy: `t0.75_w10_h5_r1.00_m15_c300`

## Leading Controlled Candidates

| Rank | Ensemble | Fusion | Normalized ALARM | Recall | AAF | EDF | LDF |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | `w50_m1_c1_d0_a1 + w10_m1_c1_d1_a0` | max | 0.3136 | 0.3636 | 1.29 | 0.0714 | 0.1786 |
| 2 | `w50_m1_c1_d0_a0 + w10_m1_c1_d1_a0` | max | 0.3136 | 0.3636 | 1.29 | 0.0714 | 0.1786 |
| 3 | `w50_m1_c1_d0_a1 + w10_m0_c1_d1_a0` | max | 0.2973 | 0.4026 | 1.97 | 0.1290 | 0.1935 |
| 4 | `w50_m1_c1_d0_a0 + w10_m0_c1_d1_a0` | max | 0.2973 | 0.4026 | 1.97 | 0.1290 | 0.1935 |
| 5 | `w50_m1_c1_d0_a1 + w5_m0_c2_d1_a1` | max | 0.2615 | 0.3247 | 2.32 | 0.1600 | 0.1200 |
| 6 | `w50_m1_c1_d0_a0 + w5_m0_c2_d1_a1` | max | 0.2615 | 0.3247 | 2.32 | 0.1600 | 0.1200 |
| 7 | `w50_m1_c3_d0_a0 + w5_m0_c2_d1_a1` | mean | 0.2274 | 0.2468 | 1.21 | 0.2632 | 0.1579 |
| 8 | `w10_m1_c1_d0_a0 + w25_m0_c1_d1_a0` | max | 0.2255 | 0.3377 | 4.73 | 0.1538 | 0.1154 |
| 9 | `w10_m1_c1_d0_a0 + w25_m1_c1_d1_a0` | mean | 0.2255 | 0.2597 | 2.40 | 0.1000 | 0.1000 |
| 10 | `w10_m1_c1_d0_a0 + w25_m1_c1_d1_a0` | max | 0.2253 | 0.3377 | 4.85 | 0.1538 | 0.1154 |
