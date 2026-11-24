# Causal Alarm Control

## Purpose

The model score and the operator-facing alarm are separate. This experiment applies only causal rules: persistence rejects isolated spikes, hysteresis uses a lower release threshold, minimum duration prevents immediate clearing, and cooldown suppresses rapid retriggering. No future observation changes an earlier alarm.

The implementation reproduces the official ALARM metric. Policy selection uses grouped cross-validation by operating point. Each fold selects on the other development runs plus the separate nominal validation partition, then reports predictions only on held-out operating points.

## Cross-Validated Results

| Model | Raw F1 | Controlled F1 | Raw event recall | Controlled event recall | Raw EDF | Controlled EDF | Raw ALARM/event | Controlled ALARM/event | Raw AAF | Controlled AAF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `zscore` | 0.2621 | 0.2664 | 0.7097 | 0.5484 | 0.2273 | 0.1176 | -94.1268 | -25.3659 | 37.68 | 14.65 |
| `pca` | 0.3264 | 0.3130 | 0.6452 | 0.6774 | 0.3000 | 0.2857 | -106.4073 | -16.2743 | 68.00 | 7.76 |
| `autoencoder` | 0.2589 | 0.2570 | 0.6452 | 0.5484 | 0.2500 | 0.1176 | -83.0520 | -23.8114 | 37.20 | 13.65 |
| `transformer` | 0.1960 | 0.2118 | 0.8065 | 0.8065 | 0.2800 | 0.2000 | -148.9399 | -23.1184 | 67.84 | 11.24 |

AUPRC does not change because alarm control transforms thresholded decisions, not the underlying continuous ranking scores.

## Final Policies for Locked Evaluation

These policies are fitted after cross-validation and frozen for the eventual one-time locked-test evaluation.

| Model | Policy | Validation FPR | Development event recall | Development ALARM/event | Development AAF |
|---|---|---:|---:|---:|---:|
| `zscore` | `w1_h1_r0.80_m1_c30` | 0.0172 | 0.7097 | -26.6211 | 12.09 |
| `pca` | `w1_h1_r0.60_m15_c30` | 0.3644 | 0.6774 | -16.2743 | 7.76 |
| `autoencoder` | `w1_h1_r0.80_m1_c30` | 0.0180 | 0.6452 | -24.6833 | 12.35 |
| `transformer` | `w1_h1_r0.60_m15_c30` | 0.1613 | 0.8065 | -23.1184 | 11.24 |

## Evidence

- Policies tested per model: 81
- Grouped folds: 5
- Figure: `reports/figures/alarm_control_comparison.png`
- Locked test loaded or scored: no
