# Error Analysis and Sensor Explanations

## Scope

This report analyzes development runs only. It compares raw thresholds with each model's final causal alarm policy, breaks behavior down by operating point and fault phase, locates false alarms within normalized batch stage, and validates sensor explanations at first detection.

## Model Failure Summary

| Model | Controlled event recall | Phase-1 point recall | Controlled AAF | Top-1 explanation agreement | Top-3 explanation coverage | Median exact counterfactual drop |
|---|---:|---:|---:|---:|---:|---:|
| `zscore` | 0.7097 | 0.1449 | 2.59 | 0.5455 | 0.8182 | 0.7819 |
| `pca` | 0.1613 | 0.0064 | 3.00 | 0.7000 | 0.8000 | 0.6538 |
| `autoencoder` | 0.6129 | 0.2510 | 2.95 | 0.7500 | 0.8000 | 0.7748 |
| `transformer` | 0.7742 | 0.0435 | 5.67 | 0.7200 | 0.9200 | 0.9816 |
| `sequence` | 0.8387 | 0.8207 | 1.23 | 0.5556 | 0.7407 | n/a |

## Hardest Operating Points

| Operating point | Events | Mean controlled event recall | Mean controlled FPR | False alarm segments |
|---|---:|---:|---:|---:|
| `operating_point_018` | 3 | 0.2000 | 0.0018 | 37 |
| `operating_point_021` | 2 | 0.3000 | 0.0000 | 1 |
| `operating_point_011` | 2 | 0.4000 | 0.0028 | 22 |
| `operating_point_010` | 1 | 0.4000 | 0.0017 | 22 |
| `operating_point_030` | 2 | 0.5000 | 0.0008 | 6 |

## False Alarm Hotspots

| Operating point | True events | Mean controlled FPR | False alarm segments |
|---|---:|---:|---:|
| `operating_point_032` | 0 | 0.4812 | 34 |
| `operating_point_001` | 9 | 0.2062 | 874 |
| `operating_point_014` | 3 | 0.0713 | 22 |
| `operating_point_008` | 3 | 0.0560 | 147 |
| `operating_point_007` | 1 | 0.0076 | 41 |

## Sequence Predictor Failure Cases

- Missed events after alarm control: 5 of 31
- Events first detected in recovery phase: 5
- Missed operating points: operating_point_010, operating_point_011, operating_point_018

## Interpretation

High top-three coverage means residual attribution is useful for directing attention, but imperfect top-one agreement shows that a single sensor should not be presented as a definitive root cause. Counterfactual drops are exact for max/sum/mean residual scores and are intentionally omitted for covariance-coupled sequence scores.

## Why the Models Fail

The failures are structured rather than random. Misses concentrate at operating points 010, 011, and 018, while false alarms concentrate at 001 and the nominal-only point 032. This operating-point concentration, together with the rejected stage-aware residual calibration and supervised verifier experiments, indicates that normal batch regime and stage changes shift score distributions in ways that do not transfer cleanly across operating conditions.

The sequence detector has high phase-1 recall but a high nominal validation false-positive rate, so it reacts quickly to both faults and ordinary temporal transitions. PCA shows the opposite failure mode after alarm control: very high point precision but low event recall, consistent with a conservative linear reconstruction detector that misses faults outside its strongest retained correlation structure. The operational z-score model accepts lower coverage in exchange for the only policy that clears both predeclared validation gates.

The locked test partition was not loaded or scored.
