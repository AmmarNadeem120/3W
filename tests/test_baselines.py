"""Tests for classical anomaly-detector implementations.

AI assistance: OpenAI Codex generated these tests on November 23, 2026.
"""

import numpy as np

from process_sentinel.models import SensorZScoreDetector


def test_zscore_assigns_larger_score_to_extreme_sensor_value() -> None:
    rng = np.random.default_rng(387)
    normal = rng.normal(size=(500, 4))
    detector = SensorZScoreDetector(("a", "b", "c", "d")).fit([normal])

    normal_score = detector.score(np.zeros((1, 4)))[0]
    anomaly_score = detector.score(np.asarray([[8.0, 0.0, 0.0, 0.0]]))[0]

    assert anomaly_score > normal_score


def test_zscore_feature_scores_match_maximum_detector_score() -> None:
    training = np.asarray(
        [[0.0, 5.0, 1.0], [1.0, 5.0, 2.0], [2.0, 5.0, 3.0]], dtype=float
    )
    detector = SensorZScoreDetector(("a", "constant", "b")).fit([training])
    sample = np.asarray([[3.0, 5.0, 0.0]], dtype=float)

    contributions = detector.feature_scores(sample)

    assert detector.selected_feature_names == ("a", "b")
    assert contributions.shape == (1, 2)
    assert detector.score(sample)[0] == np.max(contributions[0])
