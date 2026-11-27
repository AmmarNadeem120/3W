"""Tests for the NoBOOM all-five-metric refinement."""

from process_sentinel.experiments.noboom_balanced import _beats_all_published


def test_all_published_metric_rule_uses_favorable_direction() -> None:
    published = {
        "normalized_alarm": 0.15,
        "event_recall": 0.18,
        "average_alarm_frequency": 1.20,
        "early_detection_frequency": 0.22,
        "late_detection_frequency": 0.26,
    }
    metrics = {
        "normalized_alarm": 0.16,
        "event_recall": 0.19,
        "average_alarm_segments_per_detected_event": 1.19,
        "early_detection_frequency": 0.23,
        "late_detection_frequency": 0.25,
    }

    assert _beats_all_published(metrics, published)
    metrics["average_alarm_segments_per_detected_event"] = 1.21
    assert not _beats_all_published(metrics, published)
