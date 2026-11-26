"""Tests for the paper-matched NoBOOM threshold reproduction."""

import numpy as np
import torch

from process_sentinel.evaluation import (
    evaluate_noboom_benchmark,
    search_alarm_threshold,
)
from process_sentinel.models import (
    MovingMeanDifferenceConfig,
    MovingMeanDifferenceDetector,
)


def test_moving_mean_difference_matches_published_equation() -> None:
    features = np.asarray(
        [
            [0.0, 2.0],
            [1.0, 2.0],
            [2.0, 5.0],
            [4.0, 8.0],
            [8.0, 8.0],
        ]
    )
    config = MovingMeanDifferenceConfig(
        window_size=3,
        use_mean=True,
        std_coefficient=2.0,
        order=0,
        two_sided=False,
    )
    detector = MovingMeanDifferenceDetector(config)

    windows = np.lib.stride_tricks.sliding_window_view(features, 3, axis=0)
    means = np.mean(windows, axis=-1)
    standard_deviations = np.std(windows, axis=-1, ddof=1)
    expected = features[2:] - means - 2.0 * standard_deviations

    np.testing.assert_allclose(detector.feature_scores(features), expected)
    np.testing.assert_allclose(detector.score(features), np.max(expected, axis=1))


def test_first_difference_warmup_and_alignment() -> None:
    features = np.arange(16, dtype=float).reshape(8, 2)
    config = MovingMeanDifferenceConfig(5, False, 1.0, 1, True)

    scores = MovingMeanDifferenceDetector(config).score(features)

    assert config.warmup_steps == 5
    assert len(scores) == len(features) - config.warmup_steps


def test_detector_matches_public_pytorch_score_operations() -> None:
    rng = np.random.default_rng(387)
    features = rng.normal(size=(100, 4)).astype(np.float32)
    config = MovingMeanDifferenceConfig(10, True, 3.0, 1, True)
    actual = MovingMeanDifferenceDetector(config).feature_scores(features)

    values = torch.as_tensor(features)
    values = torch.abs(values[1:] - values[:-1])
    windows = values.unfold(0, 10, 1)
    expected = values[-len(windows) :]
    expected = expected - torch.mean(windows, dim=-1)
    expected = expected - 3.0 * torch.std(windows, dim=-1)

    np.testing.assert_allclose(actual, expected.numpy(), rtol=1e-4, atol=1e-4)


def test_noboom_normalization_maps_perfect_prediction_to_one() -> None:
    labels = np.asarray([0, 1, 2, 3, 0, 1, 2, 3, 0], dtype=np.int8)
    scores = (labels > 0).astype(float)

    metrics = evaluate_noboom_benchmark(labels, scores, threshold=0.5)

    assert metrics["events"] == 2
    assert metrics["event_recall"] == 1.0
    assert metrics["average_alarm_segments_per_detected_event"] == 1.0
    assert metrics["normalized_alarm"] == 1.0


def test_noboom_evaluation_accepts_controlled_alerts() -> None:
    labels = np.asarray([0, 1, 2, 3, 0], dtype=np.int8)
    scores = np.zeros(5)
    alerts = labels > 0

    metrics = evaluate_noboom_benchmark(
        labels, scores, threshold=100.0, alerts=alerts
    )

    assert metrics["normalized_alarm"] == 1.0


def test_threshold_search_optimizes_alarm_on_paper_score_rule() -> None:
    labels = np.asarray([0, 1, 2, 0, 0], dtype=np.int8)
    scores = np.asarray([0.0, 5.0, 4.0, 0.0, 0.0])

    result = search_alarm_threshold(
        labels,
        scores,
        positive_fractions=np.asarray([0.2, 0.4, 0.6]),
    )

    assert result.metrics["normalized_alarm"] == 1.0
    assert result.metrics["event_recall"] == 1.0
