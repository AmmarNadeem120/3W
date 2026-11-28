# Dual-Scale Component Ablation

## Controlled Protocol

Every row uses the same 28 nominal BPW training files, 63 labeled BPW test files, 77 hard-fault events, sensor preprocessing, score threshold, and NoBOOM metrics. The ablation zeroes one branch on the original fusion scale or removes causal alarm control.

| Variant | Level branch | Rate branch | Alarm control | ALARM | Recall | AAF | EDF | LDF |
|---|---|---|---|---:|---:|---:|---:|---:|
| Full level + rate + control | yes | yes | yes | 0.2278 | 0.2468 | 1.11 | 0.2632 | 0.1579 |
| Rate branch zeroed | yes | no | yes | 0.0000 | 0.0000 | 0.00 | 0.0000 | 0.0000 |
| Level branch zeroed | no | yes | yes | 0.0000 | 0.0000 | 0.00 | 0.0000 | 0.0000 |
| No alarm control | yes | yes | no | 0.1479 | 0.1818 | 2.07 | 0.2857 | 0.0714 |
| Rate zeroed, raw | yes | no | no | 0.0000 | 0.0000 | 0.00 | 0.0000 | 0.0000 |
| Level zeroed, raw | no | yes | no | 0.0000 | 0.0000 | 0.00 | 0.0000 | 0.0000 |

## Findings

- Removing the rate branch changes normalized ALARM by -0.2278 and event recall by -0.2468.
- Removing the level branch changes normalized ALARM by -0.2278 and event recall by -0.2468.
- Removing alarm control changes AAF by +0.97 and normalized ALARM by -0.0799.

This is a component ablation: a model branch is set to zero on the original fusion scale, or the alarm-control stage is removed, while the evaluation protocol is held fixed. It is not a hyperparameter sweep.
