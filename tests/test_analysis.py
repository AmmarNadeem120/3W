"""Tests for failure-analysis helpers.

AI assistance: OpenAI Codex generated these tests on November 24, 2026.
"""

import numpy as np

from process_sentinel.evaluation import (
    event_detection_rows,
    false_alarm_stages,
    phase_point_recall,
)


def test_phase_and_event_analysis() -> None:
    labels = np.asarray([0, 1, 1, 2, 3, 0], dtype=np.int8)
    alerts = np.asarray([0, 0, 1, 1, 0, 0], dtype=bool)

    phases = phase_point_recall([labels], [alerts])
    events = event_detection_rows(labels, alerts)

    assert phases == {"1": 0.5, "2": 1.0, "3": 0.0}
    assert events[0]["delay"] == 1
    assert events[0]["first_phase"] == 1


def test_false_alarm_stage_bins() -> None:
    labels = np.zeros(10, dtype=np.int8)
    alerts = np.asarray([1, 0, 0, 0, 0, 0, 1, 1, 0, 0], dtype=bool)

    assert false_alarm_stages([labels], [alerts], bins=2) == [1, 1]
