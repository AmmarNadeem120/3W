"""Tests for phased event metrics and nominal threshold calibration.

AI assistance: OpenAI Codex generated these tests on November 23, 2026.
"""

import numpy as np

from process_sentinel.evaluation import (
    AlarmPolicy,
    alarm_score,
    apply_alarm_policy,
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


def test_alarm_score_rewards_one_coherent_perfect_alarm() -> None:
    predictions = np.asarray([0, 1, 1, 0], dtype=np.int8)
    targets = np.asarray([0, 1, 1, 0], dtype=np.int8)

    assert alarm_score(predictions, targets) == 1.875


def test_alarm_score_penalizes_a_wholly_false_alarm() -> None:
    predictions = np.asarray([1, 1, 0], dtype=np.int8)
    targets = np.zeros(3, dtype=np.int8)

    assert alarm_score(predictions, targets) == -1.0


def test_raw_alarm_policy_matches_direct_thresholding() -> None:
    scores = np.asarray([0.0, 1.0, 2.0, 0.5, 1.5])

    assert np.array_equal(
        apply_alarm_policy(scores, 1.0, AlarmPolicy()),
        scores >= 1.0,
    )


def test_alarm_policy_combines_control_rules_causally() -> None:
    scores = np.asarray([0.0, 1.2, 0.8, 1.3, 0.7, 0.4, 1.4, 1.5, 1.6, 0.0])
    policy = AlarmPolicy(
        persistence_window=3,
        persistence_hits=2,
        release_threshold_ratio=0.5,
        minimum_alarm_steps=2,
        cooldown_steps=2,
    )

    alerts = apply_alarm_policy(scores, 1.0, policy)

    assert np.array_equal(
        alerts,
        np.asarray(
            [False, False, False, True, True, False, False, False, False, False]
        ),
    )
