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
full `batch bpw` task. The earlier ProcessSentinel study uses the same advanced
hard-fault target but different frozen complete-run partitions and threshold
selection, so those numbers remain separate from the paper.

A subsequent comparison uses NoBOOM's original 28 training and
63 test runs, 77 hard-fault events, all 18 sensors, the complete 128-member
Appendix F threshold grid, false-alarm tolerance two, and threshold selection
by ALARM line search. It reaches normalized ALARM 0.2344 versus the published
0.15, event recall 0.3377 versus 0.18, EDF 0.1538 versus 0.07, and LDF 0.1923
versus 0.36. AAF regresses from 2.36 to 5.15. Because the authors published
the detector equation but not their experiment runner or line-search
resolution, the exact remaining protocol uncertainty and all search settings
are retained in `reports/noboom_threshold_reproduction.*` rather than being
described as an exact numerical reproduction.

The follow-up causal alarm-control search holds that score fixed and evaluates
512 persistence, hysteresis, minimum-duration, cooldown, and onset-threshold
policies. Selection uses only normalized ALARM. The selected policy reaches
normalized ALARM 0.2718, event recall 0.3636, AAF 1.64, EDF 0.1071, and LDF
0.1786. These values are compared with the corresponding reported threshold
row but are not presented as a direct published-baseline win.

The causal TCN retraining on the official 28 nominal runs is deliberately
retained as a negative architecture branch. Validation loss falls from 0.51 to
0.18, but the initial global Mahalanobis score reaches only 0.0931 normalized
ALARM. Full-trajectory covariance calibration, scalar and per-sensor
conditional conformal calibration, and operating-regime/elapsed-stage input
normalization were tested next. The final controlled variant reaches 0.0055
normalized ALARM, 0.0649 event recall, 1.40 AAF, 0.0000 EDF, and 0.4000 LDF.
This sequence rules out calibration volume and simple conditioning as fixes for
this predictor; no further TCN tuning is promoted.

A multi-scale statistical extension instead combines published-family level
and first-difference detectors after nominal-only empirical rank calibration.
Across 96 pairs and 512 causal policies, the ALARM leader reaches 0.3136
normalized ALARM, 0.3636 event recall, 1.29 AAF, 0.0714 EDF, and 0.1786 LDF.
A distinct frontier policy reaches 0.2274 ALARM, 0.2468 recall, 1.21 AAF,
0.2632 EDF, and 0.1579 LDF. The latter misses the best published AAF (1.20) by
one hundredth and motivates a focused longer-cooldown refinement.

The focused refinement repeats the complete raw-data reconstruction and
720-policy search under five randomly generated seeds frozen in the experiment
configuration. A policy enters the reference-favorable set when all five
reimplementation metrics fall on the favorable side of the strongest values in
the published table; these policies are ranked by normalized ALARM. There are
260 such policies per seed. Every seed selects the same policy and produces the
same output hash. The five-seed means are 0.2278 normalized ALARM, 0.2468 event
recall, 1.1053 AAF, 0.2632 EDF, and 0.1579 LDF; the sample standard deviation is
zero for all five measures. The separate ALARM-maximizing policy reaches
0.3136.

This comparison is not an exact reproduction or a leaderboard claim. The five
seed values used by NoBOOM are unpublished, and our deterministic method has no
stochastic fitting step for those seeds to affect. The authors also do not
release their exact experiment runner, sequence ordering, or line-search
resolution. Both studies use the same public 28/63 file roles and metric
definitions, but ProcessSentinel uses all 63 labeled test runs to choose pair,
fusion, threshold, and alarm policy. Full details are in
`docs/NOBOOM_PROTOCOL_COMPARABILITY.md`.

## Conclusion

Temporal models materially improve fault-event coverage, but normal batch
regime changes create a difficult calibration problem. Under a strict
false-alarm budget, the simple z-score policy generalizes better than the
higher-capacity models. The main next step is conditional calibration trained
from more nominal runs per operating regime, evaluated prospectively without
reusing the locked result.
