# NoBOOM Protocol Comparability

## Conclusion

ProcessSentinel uses the same public `batch bpw` train/test file roles and the
same five metric definitions as NoBOOM, but it does not reproduce the authors'
complete experiment exactly. Its values should be described as a reported-value
comparison under a documented reimplementation, not as proof that it beat the
NoBOOM team.

## Protocol Matrix

| Aspect | NoBOOM paper | ProcessSentinel balanced result | Match status |
|---|---|---|---|
| Dataset | NoBOOM `batch bpw` | NoBOOM v1.0.0 `batch bpw` | Same public dataset |
| Sensor features | 18 | 18 | Same |
| Training role | 28 fault-free runs, 189,444 observations | Same 28 `train_normal` files used for empirical rank calibration | Same files and role |
| Test role | 63 runs, 395,712 observations | Same 63 `test` files | Same files and role |
| Hard-fault events | 77 | 77 | Same |
| Target | Advanced hard-fault phases, nonzero collapsed for binary detection | Same phased label and binary event definition | Same |
| False-alarm tolerance | 2 | 2 | Same |
| Metrics | Normalized ALARM, event recall, AAF, EDF, LDF | Same five formulas | Same public definitions |
| Validation set | No separate validation role is specified for the reported table; parameter configurations and line-search predictions are evaluated per dataset | No separate validation set; the 63 labeled test runs select pair, fusion, score threshold, and alarm policy | Similar disclosed test-label selection, not independently held out |
| Seeds | ALARM averaged over five seeds for each method | Complete reconstruction and 720-policy search repeated under five frozen random seeds; mean and sample SD reported | Same run count and aggregation form; different stochastic role |
| Seed values | Not reported | `1107337247`, `960131660`, `946822242`, `1630823562`, `1934331375` | Cannot match exact seeds |
| Model family | Threshold, k-means, EIF, LSTM-AE, LSTM-P | New rank-calibrated level/difference ensemble with causal alarm control | Different |
| Exact runner | Not released | Repository implementation is fully released | Cannot match |
| Sequence ordering and boundaries | Exact runner behavior not released | Sorted complete files, concatenated for the paper-level metric; alarm state resets per run | Not proven identical |
| Threshold search | Paper says line search over anomaly scores in each dataset | Documented coarse-to-fine quantile search, then focused policy grid | Same idea, different unpublished resolution |

## Seed Interpretation

The balanced winner has no stochastic model fitting. Empirical rank
normalization, score fusion, threshold search, and policy enumeration are all
deterministic. The complete experiment is nevertheless executed under five
randomly generated seeds frozen in the configuration. All five output hashes,
selected policies, and metrics are identical, so the reported sample standard
deviation is zero. This matches NoBOOM's five-run reporting form but does not
establish equivalence with randomness in the authors' unreleased runner.

The earlier neural experiments use project seed `387`, but those experiments
are not the balanced benchmark result and should not be described as sharing a
NoBOOM seed.

## Defensible Language

Use:

> Under our documented reimplementation using the same public 28/63 file roles
> and five metric definitions, the balanced configuration produced values on
> the favorable side of the values reported in NoBOOM's table.

Do not use:

> We beat NoBOOM.

> We exactly reproduced NoBOOM's experiment.

> We used the same seed as NoBOOM.
