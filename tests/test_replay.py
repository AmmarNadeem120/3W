"""Tests for replay-facing transformations.

AI assistance: OpenAI Codex generated these tests on November 24, 2026.
"""

import numpy as np

from process_sentinel.replay import (
    normalized_sensor_traces,
    replay_event_rows,
    top_contributions,
)


def test_replay_helpers_preserve_shape_and_rank_contributions() -> None:
    features = np.arange(30, dtype=float).reshape(10, 3)
    contributions = np.asarray([[1.0, 4.0, 2.0]])

    normalized = normalized_sensor_traces(features)
    top = top_contributions(contributions, ("a", "b", "c"), 0, limit=2)

    assert normalized.shape == features.shape
    assert [row["sensor"] for row in top] == ["b", "c"]


def test_replay_event_rows_distinguish_missed_controlled_alarm() -> None:
    labels = np.asarray([0, 1, 2, 3, 0], dtype=np.int8)
    raw = np.asarray([0, 1, 0, 0, 0], dtype=bool)
    controlled = np.zeros(5, dtype=bool)

    rows = replay_event_rows(labels, raw, controlled)

    assert rows[0]["raw_delay_s"] == 0
    assert rows[0]["controlled_delay_s"] is None
    assert rows[0]["controlled_first_phase"] == "Missed"
