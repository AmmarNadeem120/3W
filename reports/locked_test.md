# Locked-Test Evaluation

## Frozen Policy

- Model: `zscore`
- Selection artifact SHA-256: `bb455b708f5432f1f733278e7bee14e92eea9f6ad3851365773467b4cf19b042`
- Model artifact SHA-256: `2dbbdec3363ffe54e1ce46795aafd497e4c96b22da7f36d1b8ef0be84902c54d`
- Runs: 32
- Fault events: 46

## Result

| Metric | Locked result | 95% complete-run bootstrap interval | Development reference |
|---|---:|---:|---:|
| AUPRC | 0.3825 | [0.2213, 0.5530] | 0.3127 |
| Point precision | 0.8050 | [0.3453, 0.9740] | 0.4391 |
| Point recall | 0.0916 | [0.0202, 0.1603] | 0.1090 |
| Point F1 | 0.1645 | [0.0385, 0.2731] | 0.1746 |
| Event recall | 0.6304 | [0.4367, 0.7895] | 0.7097 |
| Early-detection frequency | 0.1724 | [0.0323, 0.3448] | 0.1364 |
| Late-detection frequency | 0.2414 | [0.0784, 0.4000] | 0.3182 |
| Point false-positive rate | 0.0068 | [0.0013, 0.0171] | 0.0309 |
| Alarm segments / detected event | 1.8966 | [1.3354, 2.7741] | 2.5909 |
| ALARM / event | -1.4047 | [-2.8019, -0.4348] | -4.0313 |
| Median detection delay | 212.0 s | [144.9, 242.0] | 134.5 s |

This is the only locked-partition evaluation. Model, threshold, and alarm policy were loaded from the selection artifact committed before this run. No post-test model selection or threshold tuning is performed.
