"""Tests for anomaly-score ensemble normalization.

AI assistance: OpenAI Codex generated these tests on November 24, 2026.
"""

import numpy as np

from process_sentinel.evaluation import EmpiricalRankNormalizer, EmpiricalTailNormalizer


def test_tail_evidence_increases_with_anomaly_score() -> None:
    normalizer = EmpiricalTailNormalizer().fit([np.arange(100, dtype=float)])

    evidence = normalizer.transform(np.asarray([0.0, 50.0, 99.0, 200.0]))

    assert np.all(np.diff(evidence) > 0)


def test_negative_warmup_score_has_zero_evidence() -> None:
    normalizer = EmpiricalTailNormalizer().fit([np.arange(10, dtype=float)])

    assert normalizer.transform(np.asarray([-1.0]))[0] == 0.0


def test_rank_normalizer_handles_signed_detector_scores() -> None:
    normalizer = EmpiricalRankNormalizer().fit(
        [np.asarray([-10.0, -2.0, 0.0, 4.0])]
    )

    evidence = normalizer.transform(np.asarray([-20.0, -2.0, 10.0]))

    assert np.all(np.diff(evidence) > 0)
