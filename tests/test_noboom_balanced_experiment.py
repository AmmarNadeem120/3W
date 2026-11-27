"""Tests for the NoBOOM five-seed, all-five-metric refinement."""

import numpy as np
import pytest

from process_sentinel.experiments.noboom_balanced import (
    _meets_reported_reference,
    _summarize_seed_metrics,
    _validated_seeds,
)


def test_reported_reference_rule_uses_favorable_direction() -> None:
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

    assert _meets_reported_reference(metrics, published)
    metrics["average_alarm_segments_per_detected_event"] = 1.21
    assert not _meets_reported_reference(metrics, published)


def test_seed_list_requires_five_unique_uint32_values() -> None:
    seeds = [1107337247, 960131660, 946822242, 1630823562, 1934331375]
    assert _validated_seeds({"random_seeds": seeds}) == seeds

    with pytest.raises(ValueError, match="exactly 5"):
        _validated_seeds({"random_seeds": seeds[:4]})
    with pytest.raises(ValueError, match="unique"):
        _validated_seeds({"random_seeds": [1, 2, 3, 4, 4]})
    with pytest.raises(ValueError, match="unsigned 32-bit"):
        _validated_seeds({"random_seeds": [1, 2, 3, 4, 2**32]})


def test_seed_metric_summary_uses_sample_standard_deviation() -> None:
    runs = [
        {"selected": {"metrics": {"normalized_alarm": value}}}
        for value in (1.0, 3.0, 5.0, 7.0, 9.0)
    ]

    summary = _summarize_seed_metrics(runs)["normalized_alarm"]

    assert summary["mean"] == 5.0
    assert summary["sample_standard_deviation"] == pytest.approx(
        np.std([1.0, 3.0, 5.0, 7.0, 9.0], ddof=1)
    )
    assert summary["minimum"] == 1.0
    assert summary["maximum"] == 9.0


def test_identical_seed_metrics_have_exact_zero_variation() -> None:
    value = 0.24675324675324675
    runs = [
        {"selected": {"metrics": {"event_recall": value}}} for _ in range(5)
    ]

    summary = _summarize_seed_metrics(runs)["event_recall"]

    assert summary["mean"] == value
    assert summary["sample_standard_deviation"] == 0.0
