# Controlled Model Comparison and Final Selection

## Selection Rule

A deployable policy must satisfy both gates fixed before locked-test access: nominal validation FPR at most 2%, and grouped cross-validated event recall no more than five percentage points below its raw threshold result. Among qualified policies, event recall is primary, followed by strict F1 and ALARM. Continuous-score AUPRC remains a separate ranking metric.

## Development Comparison

| Model | AUPRC [95% CI] | Controlled F1 [95% CI] | Controlled event recall [95% CI] | EDF | Validation FPR | AAF | Qualified |
|---|---|---|---|---:|---:|---:|---|
| `zscore` | 0.3127 [0.1139, 0.5709] | 0.1746 [0.0274, 0.3445] | 0.7097 [0.5334, 0.8929] | 0.1364 | 0.0025 | 2.59 | yes |
| `pca` | 0.2836 [0.0852, 0.5510] | 0.0493 [0.0002, 0.1040] | 0.1613 [0.0345, 0.3294] | 0.2000 | 0.0000 | 3.00 | no |
| `autoencoder` | 0.3211 [0.0998, 0.5979] | 0.2063 [0.0224, 0.4126] | 0.6129 [0.4375, 0.8095] | 0.2105 | 0.0047 | 2.95 | no |
| `transformer` | 0.2218 [0.0790, 0.4326] | 0.1122 [0.0120, 0.2187] | 0.7742 [0.6107, 0.9273] | 0.1667 | 0.0117 | 5.67 | no |
| `sequence` | 0.3196 [0.0958, 0.5444] | 0.3451 [0.1452, 0.5129] | 0.8387 [0.6500, 1.0000] | 0.3462 | 0.4153 | 1.23 | no |

## Frozen Decision

- Operational selection: `zscore`
- Research leader: `sequence`
- Reason: Only the alarm-controlled z-score policy satisfies both the 2% nominal validation-FPR ceiling and the recall-preservation gate.

The selected z-score policy is intentionally simpler than the research-leading sequence predictor. It is the only policy satisfying both predeclared operational gates. The sequence model remains the preferred research challenger because it leads event recall, strict F1, phase-1 recall, and alarm coherence before the validation-FPR gate.

The selection artifact is frozen before locked-test access. The locked test partition was not loaded or scored in this experiment.
