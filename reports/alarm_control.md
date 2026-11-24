# Causal Alarm Control

## Purpose

The model score and the operator-facing alarm are separate. This experiment applies only causal rules: persistence rejects isolated spikes, hysteresis uses a lower release threshold, minimum duration prevents immediate clearing, and cooldown suppresses rapid retriggering. No future observation changes an earlier alarm.

The implementation reproduces the official ALARM metric. Policy selection uses grouped cross-validation by operating point. Each fold selects on the other development runs plus the separate nominal validation partition, then reports predictions only on held-out operating points.

## Cross-Validated Results

| Model | Raw F1 | Controlled F1 | Raw event recall | Controlled event recall | Raw EDF | Controlled EDF | Raw ALARM/event | Controlled ALARM/event | Raw AAF | Controlled AAF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `zscore` | 0.2621 | 0.1746 | 0.7097 | 0.7097 | 0.2273 | 0.1364 | -94.1268 | -4.0313 | 37.68 | 2.59 |
| `pca` | 0.3264 | 0.0560 | 0.6452 | 0.1290 | 0.3000 | 0.2500 | -106.4073 | -0.0616 | 68.00 | 5.25 |
| `autoencoder` | 0.2589 | 0.2060 | 0.6452 | 0.5161 | 0.2500 | 0.1875 | -83.0520 | -3.3782 | 37.20 | 3.06 |
| `transformer` | 0.1960 | 0.1029 | 0.8065 | 0.7419 | 0.2800 | 0.1304 | -148.9399 | -5.6763 | 67.84 | 3.09 |
| `sequence` | 0.3385 | 0.3450 | 0.8710 | 0.7742 | 0.3704 | 0.3750 | -15.4209 | -1.0692 | 9.00 | 1.25 |
| `sequence_diagonal` | 0.3113 | 0.1011 | 0.6774 | 0.0645 | 0.2381 | 0.5000 | -88.6697 | 0.0203 | 29.57 | 2.00 |

AUPRC does not change because alarm control transforms thresholded decisions, not the underlying continuous ranking scores.

## Diagnostic Final Policies

A policy is qualified only when its nominal validation FPR is at most 2% and grouped cross-validated event recall loses no more than the configured tolerance relative to raw thresholding.

| Model | Policy | Validation FPR | Cross-validated event recall | Development-fit ALARM/event | Development-fit AAF | Qualified |
|---|---|---:|---:|---:|---:|---|
| `zscore` | `t1.00_w1_h1_r0.80_m1_c300` | 0.0025 | 0.7097 | -4.0313 | 2.59 | yes |
| `pca` | `t10.00_w5_h3_r1.00_m1_c120` | 0.0000 | 0.1290 | 0.1000 | 3.00 | no |
| `autoencoder` | `t1.00_w1_h1_r0.80_m1_c300` | 0.0047 | 0.5161 | -3.6101 | 2.95 | no |
| `transformer` | `t1.00_w1_h1_r0.80_m1_c120` | 0.0117 | 0.7419 | -10.1129 | 5.67 | no |
| `sequence` | `t1.00_w3_h2_r0.80_m1_c300` | 0.4153 | 0.7742 | -1.2656 | 1.23 | no |
| `sequence_diagonal` | `t10.00_w10_h5_r0.80_m15_c300` | 0.0000 | 0.0645 | 0.0203 | 2.00 | no |

## Evidence

- Policies tested per model: 384
- Grouped folds: 5
- Figure: `reports/figures/alarm_control_comparison.png`
- Locked test loaded or scored: no
