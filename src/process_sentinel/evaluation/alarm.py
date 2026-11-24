"""NoBOOM-compatible ALARM scoring for binary time-series predictions.

AI assistance: OpenAI Codex adapted this implementation on November 23, 2026
from the MIT-licensed reference implementation at wagner-d/tsadm revision
05491ba0e7180d1c1b902857ea102ee18fbb2008.
"""

from __future__ import annotations

import numpy as np

from .metrics import contiguous_segments


def _segment_array(mask: np.ndarray) -> np.ndarray:
    segments = contiguous_segments(mask)
    if not segments:
        return np.empty((0, 2), dtype=np.int64)
    return np.asarray(segments, dtype=np.int64)


def _false_positive_weight(count: int) -> float:
    return 1.0 - 1.0 / count if count else 0.0


def alarm_score(
    predictions: np.ndarray,
    targets: np.ndarray,
    false_alarm_tolerance: int = 2,
) -> float:
    """Return the Advanced aLignment & AccuRacy Metric (ALARM).

    The score rewards detected events and early, coherent alarms. It penalizes
    false-positive volume, wholly false alarm segments, alarms that begin
    before a labeled event, and alarms that persist beyond an event.
    """
    predicted = np.asarray(predictions)
    target = np.asarray(targets)
    if predicted.ndim != 1 or target.ndim != 1 or predicted.shape != target.shape:
        raise ValueError("ALARM requires aligned one-dimensional arrays")
    if false_alarm_tolerance < 1:
        raise ValueError("False-alarm tolerance must be a positive integer")

    predicted = predicted != 0
    target = target != 0
    if not np.any(predicted):
        return 0.0

    target_events = _segment_array(target)
    predicted_alarms = _segment_array(predicted)

    # An early alarm that flows into an event counts as one first prediction,
    # rather than one prediction for every second that it remains active.
    first_predictions = predicted.copy()
    target_positions = np.flatnonzero(target)
    if len(predicted_alarms) and len(target_positions):
        alarm_starts = predicted_alarms[:, 0]
        alarm_ends = predicted_alarms[:, 1]
        first_target = np.searchsorted(target_positions, alarm_starts, side="left")
        safe_indexes = np.minimum(first_target, len(target_positions) - 1)
        candidates = target_positions[safe_indexes]
        overlaps = (first_target < len(target_positions)) & (candidates < alarm_ends)
        if np.any(overlaps):
            difference = np.zeros(len(first_predictions) + 1, dtype=np.int32)
            left = candidates[overlaps] + 1
            right = alarm_ends[overlaps]
            np.add.at(difference, left, 1)
            np.add.at(difference, right, -1)
            first_predictions[np.cumsum(difference[:-1]) > 0] = False

    prefix = np.empty(len(first_predictions) + 1, dtype=np.int64)
    prefix[0] = 0
    np.cumsum(first_predictions, out=prefix[1:])
    detected_mask = (
        prefix[target_events[:, 1]] - prefix[target_events[:, 0]]
    ) != 0
    detected_events = target_events[detected_mask]

    np.cumsum(target, out=prefix[1:])
    wholly_false_alarms = np.count_nonzero(
        (prefix[predicted_alarms[:, 1]] - prefix[predicted_alarms[:, 0]]) == 0
    )
    false_positive_points = int(np.count_nonzero(predicted & ~target))

    score = float(len(detected_events))
    score -= float(wholly_false_alarms) / false_alarm_tolerance
    score -= _false_positive_weight(false_positive_points)

    for start, end in detected_events:
        local = predicted[start:end]
        alarm_count = int(local[0]) + int(np.count_nonzero(local[1:] & ~local[:-1]))
        positive_indexes = np.flatnonzero(local)
        alignment = np.exp2(-(positive_indexes + 1)).sum()
        score += float(np.ldexp(1.0 + alignment, -alarm_count)) / len(
            detected_events
        )

    early_overflow = 0
    if len(target_events):
        starts = target_events[:, 0]
        starts = starts[starts > 0]
        early_overflow = int(np.count_nonzero(predicted[starts - 1] & predicted[starts]))
    score -= 1.5 * early_overflow / false_alarm_tolerance

    late_overflow = 0
    if len(target_events):
        ends = target_events[:, 1]
        ends = ends[ends < len(predicted)]
        late_overflow = int(np.count_nonzero(predicted[ends - 1] & predicted[ends]))
    score -= 0.5 * late_overflow / false_alarm_tolerance
    return float(score)


def alarm_score_runs(
    predictions_by_run: list[np.ndarray],
    targets_by_run: list[np.ndarray],
    false_alarm_tolerance: int = 2,
) -> float:
    """Sum ALARM without allowing alarms or events to cross run boundaries."""
    if len(predictions_by_run) != len(targets_by_run) or not predictions_by_run:
        raise ValueError("Aligned nonempty prediction and target run lists are required")
    return float(
        sum(
            alarm_score(predictions, targets, false_alarm_tolerance)
            for predictions, targets in zip(predictions_by_run, targets_by_run)
        )
    )
