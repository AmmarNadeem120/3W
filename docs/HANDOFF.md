# 3W Branch Handoff

## Current Checkpoint

- Branch: `3w-benchmark`
- Source repository commit: `507442cd550cd5dfcb42948c693b20bd4bac116b`
- Selective dataset setup: 52 candidates, 36 eligible, 16 excluded
- Core 3W tests: passing
- Exact reproduction: protocol-complete but numerical compatibility still open
- Current Isolation Forest: `0.708333 +/- 0.175368`
- Published Isolation Forest: `0.726852 +/- 0.182151`

## Immediate Next Task

Create a Python 3.6.8 legacy environment using versions recovered from the
notebook date or repository history. Run `scripts/run_3w_benchmark2.py` without
changing sampling, features, labels, or model parameters. Compare
per-instance rows against the modern result before changing any compatibility
code.

## Work After Exact Reproduction

1. Freeze the exact reproduction artifact and environment lock.
2. Build a deterministic well-grouped development/validation/locked-test
   manifest from the 15 eligible physical wells.
3. Implement measured preprocessing alternatives for missing/unavailable and
   low-information sensors.
4. Train the dual-scale causal TCN only on development-normal windows.
5. Run the predeclared two-factor component ablation after freezing the full
   model.
6. Perform per-well and per-event-type error analysis on the locked result.

The exact scientific and rubric evidence requirements are in
`docs/3W_SCIENTIFIC_PLAN.md`.
