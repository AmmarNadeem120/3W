"""Complete-run bootstrap utilities for anomaly-detection metrics.

AI assistance: OpenAI Codex generated the initial implementation on November
24, 2026.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def bootstrap_run_metric(
    run_count: int,
    evaluator: Callable[[np.ndarray], float],
    *,
    samples: int,
    seed: int,
) -> dict[str, float]:
    """Bootstrap a scalar metric by resampling complete runs with replacement."""
    if run_count < 1 or samples < 2:
        raise ValueError("Bootstrap requires runs and at least two samples")
    rng = np.random.default_rng(seed)
    values = np.asarray(
        [evaluator(rng.integers(0, run_count, run_count)) for _ in range(samples)],
        dtype=np.float64,
    )
    return {
        "mean": float(np.mean(values)),
        "lower_95": float(np.quantile(values, 0.025)),
        "upper_95": float(np.quantile(values, 0.975)),
        "samples": int(samples),
    }
