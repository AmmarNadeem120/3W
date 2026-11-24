"""Tests for complete-run bootstrap summaries.

AI assistance: OpenAI Codex generated these tests on November 24, 2026.
"""

import numpy as np

from process_sentinel.evaluation import bootstrap_run_metric


def test_bootstrap_is_seeded_and_bounds_mean() -> None:
    values = np.asarray([0.0, 1.0, 2.0, 3.0])

    first = bootstrap_run_metric(
        4, lambda indexes: float(np.mean(values[indexes])), samples=100, seed=387
    )
    second = bootstrap_run_metric(
        4, lambda indexes: float(np.mean(values[indexes])), samples=100, seed=387
    )

    assert first == second
    assert first["lower_95"] <= first["mean"] <= first["upper_95"]
