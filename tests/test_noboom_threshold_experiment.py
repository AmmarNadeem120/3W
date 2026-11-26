"""Tests for the NoBOOM threshold experiment contract."""

import pytest

from process_sentinel.experiments.noboom_threshold import (
    _comparison,
    _published_configurations,
)


def test_published_threshold_grid_contains_128_unique_configurations() -> None:
    settings = {
        "window_sizes": [5, 10, 25, 50],
        "use_mean": [False, True],
        "std_coefficients": [1, 2, 3, 4],
        "orders": [0, 1],
        "two_sided": [False, True],
    }

    configurations = list(_published_configurations(settings))

    assert len(configurations) == 128
    assert len({configuration.name for configuration in configurations}) == 128


def test_published_comparison_keeps_each_metric_separate() -> None:
    metrics = {
        "normalized_alarm": 0.20,
        "event_recall": 0.30,
        "average_alarm_segments_per_detected_event": 2.0,
        "early_detection_frequency": 0.10,
        "late_detection_frequency": 0.20,
    }
    published = {
        "normalized_alarm": 0.15,
        "event_recall": 0.18,
        "average_alarm_frequency": 2.36,
        "early_detection_frequency": 0.07,
        "late_detection_frequency": 0.36,
    }

    comparison = _comparison(metrics, published)

    assert comparison["normalized_alarm"]["difference"] == pytest.approx(0.05)
    assert comparison["average_alarm_frequency"]["difference"] == pytest.approx(-0.36)
    assert comparison["late_detection_frequency"]["difference"] == pytest.approx(-0.16)
