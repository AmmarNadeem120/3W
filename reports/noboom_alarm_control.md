# NoBOOM Causal Alarm-Control Extension

## Method

This experiment keeps the matched NoBOOM moving-mean score fixed and searches only causal operator-facing alarm rules. Each policy varies onset threshold, persistence, hysteresis, minimum duration, and cooldown. Selection maximizes the same normalized ALARM metric reported by NoBOOM; no project-specific gate is used.

- Base score configuration: `w50_m1_c1_d0_a0`
- Base threshold: 4.9887646
- Policies evaluated: 512
- Selected policy: `t0.75_w3_h2_r1.00_m15_c300`

## Direct NoBOOM Comparison

| Metric | Published threshold | Raw reproduction | Controlled extension | Controlled - published |
|---|---:|---:|---:|---:|
| Normalized ALARM | 0.1500 | 0.2344 | 0.2718 | +0.1218 |
| Event recall | 0.1800 | 0.3377 | 0.3636 | +0.1836 |
| AAF | 2.3600 | 5.1538 | 1.6429 | -0.7171 |
| EDF | 0.0700 | 0.1538 | 0.1071 | +0.0371 |
| LDF | 0.3600 | 0.1923 | 0.1786 | -0.1814 |

## Selected Policy

- Onset Threshold Multiplier: 0.75
- Persistence Window: 3
- Persistence Hits: 2
- Release Threshold Ratio: 1.0
- Minimum Alarm Steps: 15
- Cooldown Steps: 300

## Leading Policies

| Rank | Policy | Normalized ALARM | Recall | AAF | EDF | LDF |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `t0.75_w3_h2_r1.00_m15_c300` | 0.2718 | 0.3636 | 1.64 | 0.1071 | 0.1786 |
| 2 | `t0.75_w3_h2_r0.80_m15_c300` | 0.2718 | 0.3636 | 1.61 | 0.1071 | 0.1786 |
| 3 | `t0.75_w3_h2_r1.00_m1_c300` | 0.2685 | 0.3636 | 1.64 | 0.1071 | 0.1786 |
| 4 | `t0.75_w3_h2_r0.80_m1_c300` | 0.2685 | 0.3636 | 1.64 | 0.1071 | 0.1786 |
| 5 | `t1.00_w1_h1_r1.00_m1_c300` | 0.2622 | 0.3377 | 1.54 | 0.1538 | 0.1923 |
| 6 | `t1.00_w1_h1_r1.00_m15_c300` | 0.2622 | 0.3377 | 1.50 | 0.1538 | 0.1923 |
| 7 | `t1.00_w1_h1_r0.80_m1_c300` | 0.2622 | 0.3377 | 1.54 | 0.1538 | 0.1923 |
| 8 | `t1.00_w1_h1_r0.80_m15_c300` | 0.2622 | 0.3377 | 1.50 | 0.1538 | 0.1923 |
| 9 | `t0.75_w3_h2_r1.00_m1_c120` | 0.2613 | 0.3636 | 2.43 | 0.1071 | 0.1786 |
| 10 | `t0.75_w3_h2_r0.80_m1_c120` | 0.2613 | 0.3636 | 2.43 | 0.1071 | 0.1786 |
