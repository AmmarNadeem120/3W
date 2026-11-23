"""Tests for phased event metrics and nominal threshold calibration.

AI assistance: OpenAI Codex generated these tests on November 23, 2026. The
student review status is pending a guided code walkthrough and sign-off before
submission.
"""

import numpy as np

from process_sentinel.evaluation import (
    calibrate_threshold,
    contiguous_segments,
    evaluate_runs,
)


def test_contiguous_segments_respect_boundaries() -> None:
    mask = np.asarray([True, True, False, True, False, True, True])
    assert contiguous_segments(mask) == [(0, 2), (3, 4), (5, 7)]


def test_early_and_late_detection_are_event_based() -> None:
    labels = np.asarray([0, 1, 1, 2, 3, 0, 1, 2, 3, 0], dtype=np.int8)
    scores = np.asarray([0, 2, 0, 0, 0, 2, 0, 0, 2, 0], dtype=float)

    metrics = evaluate_runs([labels], [scores], threshold=1.0)

    assert metrics["events"] == 2
    assert metrics["detected_events"] == 2
    assert metrics["event_recall"] == 1.0
    assert metrics["early_detection_frequency"] == 0.5
    assert metrics["late_detection_frequency"] == 0.5
    assert metrics["false_alarm_segments"] == 1


def test_calibration_threshold_uses_nominal_upper_quantile() -> None:
    threshold = calibrate_threshold(
        [np.arange(100, dtype=float)], target_false_positive_rate=0.01
    )
    assert threshold == 99.0
