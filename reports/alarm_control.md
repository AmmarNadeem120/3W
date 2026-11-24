# Causal Alarm Control

## Purpose

The model score and the operator-facing alarm are separate. This experiment applies only causal rules: persistence rejects isolated spikes, hysteresis uses a lower release threshold, minimum duration prevents immediate clearing, and cooldown suppresses rapid retriggering. No future observation changes an earlier alarm.

The implementation reproduces the official ALARM metric. Policy selection uses grouped cross-validation by operating point. Each fold selects on the other development runs plus the separate nominal validation partition, then reports predictions only on held-out operating points.

## Cross-Validated Results

| Model | Raw F1 | Controlled F1 | Raw event recall | Controlled event recall | Raw EDF | Controlled EDF | Raw ALARM/event | Controlled ALARM/event | Raw AAF | Controlled AAF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `zscore` | 0.2621 | 0.1746 | 0.7097 | 0.7097 | 0.2273 | 0.1364 | -94.1268 | -4.0313 | 37.68 | 2.59 |
| `pca` | 0.3264 | 0.1020 | 0.6452 | 0.2258 | 0.3000 | 0.1429 | -106.4073 | -0.2549 | 68.00 | 2.43 |
| `autoencoder` | 0.2589 | 0.2060 | 0.6452 | 0.5161 | 0.2500 | 0.1875 | -83.0520 | -3.3782 | 37.20 | 3.06 |
| `transformer` | 0.1960 | 0.1029 | 0.8065 | 0.7419 | 0.2800 | 0.1304 | -148.9399 | -5.6763 | 67.84 | 3.09 |

AUPRC does not change because alarm control transforms thresholded decisions, not the underlying continuous ranking scores.

## Final Policies for Locked Evaluation

These policies are fitted after cross-validation and frozen for the eventual one-time locked-test evaluation.

| Model | Policy | Validation FPR | Development event recall | Development ALARM/event | Development AAF |
|---|---|---:|---:|---:|---:|
| `zscore` | `t1.00_w1_h1_r0.80_m1_c300` | 0.0025 | 0.7097 | -4.0313 | 2.59 |
| `pca` | `t3.00_w10_h5_r1.00_m1_c300` | 0.0002 | 0.1613 | -0.1953 | 3.00 |
| `autoencoder` | `t1.00_w1_h1_r0.80_m1_c300` | 0.0047 | 0.6129 | -3.6101 | 2.95 |
| `transformer` | `t1.00_w1_h1_r0.80_m1_c120` | 0.0117 | 0.7742 | -10.1129 | 5.67 |

## Evidence

- Policies tested per model: 256
- Grouped folds: 5
- Figure: `reports/figures/alarm_control_comparison.png`
- Locked test loaded or scored: no
