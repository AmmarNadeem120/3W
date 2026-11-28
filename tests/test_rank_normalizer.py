"""Tests for nominal empirical-rank score normalization."""

import numpy as np

from process_sentinel.evaluation import EmpiricalRankNormalizer


def test_rank_normalizer_orders_scores_and_handles_tails() -> None:
    normalizer = EmpiricalRankNormalizer().fit(
        [np.asarray([-2.0, -1.0, 0.0, 1.0, 2.0])]
    )

    evidence = normalizer.transform(np.asarray([-3.0, 0.0, 3.0]))

    assert np.all(np.diff(evidence) > 0.0)
    assert evidence[0] >= 0.0
    assert evidence[-1] > evidence[1]
