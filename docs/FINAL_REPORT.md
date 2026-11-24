# ProcessSentinel Final Report

## Research Question

Can a causal anomaly detector identify developing hard faults in a real batch
distillation process while staying within a fixed false-alarm budget?

ProcessSentinel uses the public NoBOOM `batch bpw` process: 91 complete runs,
585,156 one-second observations, and 18 level, temperature, flow, and pressure
sensors. The primary target is the phased advanced hard-fault label. Complete
runs remain intact through fit, validation, calibration, development, and
locked-test partitions.

## Methods

The project compares five core detector families under one evaluator:

1. Maximum per-sensor z-score baseline.
2. PCA reconstruction residuals at four retained-variance targets.
3. Three custom denoising autoencoders.
4. Three causal one-step Transformers.
5. Published-style multi-horizon LSTM-P and causal TCN predictors adapted from
   TimeSeAD.

Additional controlled experiments test 384 causal alarm policies, 16
stage/sensor residual calibrations per model, a nested supervised verifier, 52
score ensembles, complete-run bootstrap intervals, and sensor-level
counterfactual explanations. Unsuccessful experiments remain in the repository
when they motivate a subsequent decision.

## Development Comparison

| Model | AUPRC | Controlled F1 | Controlled event recall | Validation FPR | AAF | Qualified |
|---|---:|---:|---:|---:|---:|---|
| Z-score | 0.3127 | 0.1746 | 0.7097 | 0.0025 | 2.59 | Yes |
| PCA | 0.2836 | 0.0493 | 0.1613 | 0.0000 | 3.00 | No |
| Denoising autoencoder | 0.3211 | 0.2063 | 0.6129 | 0.0047 | 2.95 | No |
| Causal Transformer | 0.2218 | 0.1122 | 0.7742 | 0.0117 | 5.67 | No |
| Multi-horizon TCN | 0.3196 | 0.3451 | 0.8387 | 0.4153 | 1.23 | No |

The TCN is the research leader: before the false-alarm gate it detects 87.1%
of development events and has the best strict F1. The alarm-controlled z-score
policy is the operational selection because it alone meets both predeclared
gates: validation FPR at most 2%, and no more than five percentage points of
event-recall loss under alarm control.

## Locked Result

The selected policy was committed before one-time access to 32 locked runs and
46 hard-fault events.

| Metric | Locked result | 95% run-bootstrap interval |
|---|---:|---:|
| AUPRC | 0.3825 | [0.2213, 0.5530] |
| Point precision | 0.8050 | [0.3453, 0.9740] |
| Point recall | 0.0916 | [0.0202, 0.1603] |
| Point F1 | 0.1645 | [0.0385, 0.2731] |
| Event recall | 0.6304 | [0.4367, 0.7895] |
| Early-detection frequency | 0.1724 | [0.0323, 0.3448] |
| Point false-positive rate | 0.0068 | [0.0013, 0.0171] |
| Alarm segments per detected event | 1.90 | [1.34, 2.77] |
| Median detection delay | 212 seconds | [145, 242] |
| ALARM per event | -1.4047 | [-2.8019, -0.4348] |

The operational objective generalizes: locked FPR remains below 2%, precision
is high, and alarm fragmentation approaches one coherent alarm per event. The
detector still misses 37% of events, identifies few anomalous seconds, and is
often delayed. ALARM remains negative because false alarm episodes still cost
more than the rewarded detections.

## Failure Analysis and Explanation

Sequence-model misses concentrate at operating points 010, 011, and 018.
False alarms concentrate at operating points 001 and nominal-only 032. Across
detected events, the first-alert top-three sensors contain the dominant
fault-period sensor in 74-92% of cases. Exact removal of the leading sensor
reduces applicable model scores by a median 65-98%. These residuals are useful
diagnostic evidence, but imperfect top-one agreement means they are not treated
as proof of physical root cause.

## Relation to Published Results

NoBOOM reports k-means, Extended Isolation Forest, LSTM-AE, and LSTM-P on the
full `batch bpw` task using its own split and label protocol. This project
adapts the published LSTM-P mechanics and exact ALARM implementation, but uses
a hard-fault-only target and different frozen complete-run partitions. The
numbers are therefore not presented as a direct leaderboard comparison. The
project's defensible contribution is a broader, leak-resistant controlled
study with a frozen locked audit, not a claim of state-of-the-art performance.

## Conclusion

Temporal models materially improve fault-event coverage, but normal batch
regime changes create a difficult calibration problem. Under a strict
false-alarm budget, the simple z-score policy generalizes better than the
higher-capacity models. The main next step is conditional calibration trained
from more nominal runs per operating regime, evaluated prospectively without
reusing the locked result.
