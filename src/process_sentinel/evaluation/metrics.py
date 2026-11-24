"""Point-wise and event-wise metrics for phased anomaly labels.

AI assistance: OpenAI Codex generated the initial implementation on
November 23, 2026.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score


def contiguous_segments(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return half-open intervals for every contiguous true segment."""
    values = np.asarray(mask, dtype=bool)
    if values.ndim != 1:
        raise ValueError("Segment masks must be one-dimensional")
    padded = np.pad(values.astype(np.int8), (1, 1))
    changes = np.diff(padded)
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    return list(zip(starts.tolist(), ends.tolist()))


def calibrate_threshold(
    normal_scores: list[np.ndarray], target_false_positive_rate: float
) -> float:
    """Select a train-independent upper quantile from nominal calibration data."""
    if not 0.0 < target_false_positive_rate < 1.0:
        raise ValueError("Target false-positive rate must be between zero and one")
    if not normal_scores:
        raise ValueError("Calibration scores are required")
    values = np.concatenate(normal_scores).astype(float, copy=False)
    if not len(values) or not np.all(np.isfinite(values)):
        raise ValueError("Calibration scores must be finite and nonempty")
    return float(
        np.quantile(values, 1.0 - target_false_positive_rate, method="higher")
    )


def _safe_ratio(numerator: int | float, denominator: int | float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def evaluate_runs(
    labels_by_run: list[np.ndarray],
    scores_by_run: list[np.ndarray],
    threshold: float,
    alerts_by_run: list[np.ndarray] | None = None,
    false_alarm_tolerance: int = 2,
    include_average_precision: bool = True,
) -> dict:
    """Evaluate scores without joining events across run boundaries."""
    if len(labels_by_run) != len(scores_by_run) or not labels_by_run:
        raise ValueError("Aligned nonempty label and score run lists are required")
    if alerts_by_run is not None and len(alerts_by_run) != len(labels_by_run):
        raise ValueError("Alert runs must align with labels and scores")

    all_labels: list[np.ndarray] = []
    all_scores: list[np.ndarray] = []
    true_positive = false_positive = false_negative = true_negative = 0
    events = detected_events = early_events = late_events = 0
    false_alarm_segments = 0
    event_alarm_segments = 0
    delays: list[int] = []

    evaluated_alerts: list[np.ndarray] = []
    for run_index, (labels, scores) in enumerate(zip(labels_by_run, scores_by_run)):
        labels = np.asarray(labels, dtype=np.int8)
        scores = np.asarray(scores, dtype=float)
        if labels.ndim != 1 or scores.ndim != 1 or labels.shape != scores.shape:
            raise ValueError("Every label and score run must be aligned and one-dimensional")
        if not np.all(np.isfinite(scores)):
            raise ValueError("Scores must be finite")
        truth = labels > 0
        alerts = (
            scores >= threshold
            if alerts_by_run is None
            else np.asarray(alerts_by_run[run_index], dtype=bool)
        )
        if alerts.ndim != 1 or alerts.shape != labels.shape:
            raise ValueError("Every alert run must align with its labels")
        evaluated_alerts.append(alerts)
        true_positive += int(np.sum(alerts & truth))
        false_positive += int(np.sum(alerts & ~truth))
        false_negative += int(np.sum(~alerts & truth))
        true_negative += int(np.sum(~alerts & ~truth))
        false_alarm_segments += len(contiguous_segments(alerts & ~truth))

        for start, end in contiguous_segments(truth):
            events += 1
            local_alerts = np.flatnonzero(alerts[start:end])
            if not len(local_alerts):
                continue
            detected_events += 1
            first = start + int(local_alerts[0])
            delays.append(first - start)
            first_phase = int(labels[first])
            early_events += int(first_phase == 1)
            late_events += int(first_phase == 3)
            event_alarm_segments += len(contiguous_segments(alerts[start:end]))

        all_labels.append(truth.astype(np.int8))
        all_scores.append(scores)

    labels = np.concatenate(all_labels)
    scores = np.concatenate(all_scores)
    nominal_steps = int(np.sum(labels == 0))
    average_precision = (
        float(average_precision_score(labels, scores))
        if include_average_precision and np.any(labels)
        else None
    )
    precision = _safe_ratio(true_positive, true_positive + false_positive)
    recall = _safe_ratio(true_positive, true_positive + false_negative)
    f1 = _safe_ratio(2.0 * precision * recall, precision + recall)
    from .alarm import alarm_score_runs

    alarm = alarm_score_runs(
        evaluated_alerts,
        [np.asarray(labels) > 0 for labels in labels_by_run],
        false_alarm_tolerance,
    )

    return {
        "runs": len(labels_by_run),
        "steps": int(len(labels)),
        "anomaly_steps": int(np.sum(labels)),
        "threshold": float(threshold),
        "average_precision": average_precision,
        "point_precision": precision,
        "point_recall": recall,
        "point_f1": f1,
        "point_false_positive_rate": _safe_ratio(
            false_positive, false_positive + true_negative
        ),
        "false_positive_steps_per_10000_nominal": 10000.0
        * _safe_ratio(false_positive, nominal_steps),
        "false_alarm_segments": false_alarm_segments,
        "false_alarm_segments_per_10000_nominal": 10000.0
        * _safe_ratio(false_alarm_segments, nominal_steps),
        "events": events,
        "detected_events": detected_events,
        "event_recall": _safe_ratio(detected_events, events),
        "early_detection_frequency": _safe_ratio(early_events, detected_events),
        "late_detection_frequency": _safe_ratio(late_events, detected_events),
        "mean_detection_delay_steps": float(np.mean(delays)) if delays else None,
        "median_detection_delay_steps": float(np.median(delays)) if delays else None,
        "average_alarm_segments_per_detected_event": _safe_ratio(
            event_alarm_segments, detected_events
        ),
        "alarm_score": alarm,
        "alarm_score_per_event": _safe_ratio(alarm, events),
        "confusion": {
            "true_positive": true_positive,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "true_negative": true_negative,
        },
        "score_quantiles": {
            "p50": float(np.quantile(scores, 0.50)),
            "p90": float(np.quantile(scores, 0.90)),
            "p99": float(np.quantile(scores, 0.99)),
        },
    }
