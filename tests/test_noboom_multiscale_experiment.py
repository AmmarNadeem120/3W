"""Tests for multi-scale NoBOOM threshold fusion."""

import numpy as np

from process_sentinel.experiments.noboom_multiscale import (
    _combine,
    _configuration,
    _meets_published_frontier,
)


def test_configuration_name_round_trips_published_grid_values() -> None:
    config = _configuration("w25_m1_c2_d1_a0")

    assert config.window_size == 25
    assert config.use_mean is True
    assert config.std_coefficient == 2.0
    assert config.order == 1
    assert config.two_sided is False
    assert config.name == "w25_m1_c2_d1_a0"


def test_multiscale_fusion_supports_max_and_mean() -> None:
    first = [np.asarray([0.0, 2.0, 4.0])]
    second = [np.asarray([1.0, 3.0, 2.0])]

    np.testing.assert_array_equal(
        _combine(first, second, "max")[0], np.asarray([1.0, 3.0, 4.0])
    )
    np.testing.assert_array_equal(
        _combine(first, second, "mean")[0], np.asarray([0.5, 2.5, 3.0])
    )


def test_frontier_rule_uses_only_best_published_metrics() -> None:
    published = {
        "normalized_alarm": 0.15,
        "event_recall": 0.18,
        "average_alarm_frequency": 1.20,
        "early_detection_frequency": 0.22,
        "late_detection_frequency": 0.26,
    }
    metrics = {
        "normalized_alarm": 0.16,
        "event_recall": 0.20,
        "average_alarm_segments_per_detected_event": 50.0,
        "early_detection_frequency": 0.23,
        "late_detection_frequency": 0.10,
    }

    assert _meets_published_frontier(metrics, published)
