"""Paper-matched NoBOOM benchmark evaluation helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .alarm import alarm_score
from .metrics import evaluate_runs


@dataclass(frozen=True)
class ThresholdSearchResult:
    threshold: float
    positive_fraction: float
    metrics: dict


def evaluate_noboom_benchmark(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    false_alarm_tolerance: int = 2,
    alerts: np.ndarray | None = None,
) -> dict:
    """Evaluate one concatenated NoBOOM dataset using the paper's score rule."""
    labels = np.asarray(labels, dtype=np.int8)
    scores = np.asarray(scores, dtype=np.float64)
    if labels.ndim != 1 or scores.ndim != 1 or labels.shape != scores.shape:
        raise ValueError("NoBOOM labels and scores must be aligned vectors")
    alerts = scores > threshold if alerts is None else np.asarray(alerts, dtype=bool)
    if alerts.ndim != 1 or alerts.shape != labels.shape:
        raise ValueError("NoBOOM alerts must align with labels and scores")
    metrics = evaluate_runs(
        [labels],
        [scores],
        threshold,
        alerts_by_run=[alerts],
        false_alarm_tolerance=false_alarm_tolerance,
    )
    binary_labels = (labels > 0).astype(np.int8)
    maximum_alarm = alarm_score(
        binary_labels, binary_labels, false_alarm_tolerance=false_alarm_tolerance
    )
    if maximum_alarm <= 0:
        raise ValueError("The benchmark target must contain at least one anomaly event")
    metrics["maximum_alarm_score"] = maximum_alarm
    metrics["normalized_alarm"] = metrics["alarm_score"] / maximum_alarm
    return metrics


def positive_fraction_grid(
    minimum_fraction: float,
    maximum_fraction: float,
    points: int,
) -> np.ndarray:
    if not 0 < minimum_fraction <= maximum_fraction < 1:
        raise ValueError("Positive-fraction bounds must lie inside (0, 1)")
    if points < 2:
        raise ValueError("At least two threshold-search points are required")
    return np.geomspace(minimum_fraction, maximum_fraction, points)


def search_alarm_threshold(
    labels: np.ndarray,
    scores: np.ndarray,
    positive_fractions: np.ndarray,
    false_alarm_tolerance: int = 2,
) -> ThresholdSearchResult:
    """Line-search score thresholds and maximize raw ALARM exactly as reported."""
    labels = np.asarray(labels, dtype=np.int8)
    scores = np.asarray(scores, dtype=np.float64)
    fractions = np.asarray(positive_fractions, dtype=np.float64)
    if labels.shape != scores.shape or labels.ndim != 1:
        raise ValueError("Threshold search requires aligned label and score vectors")
    if not len(scores) or not np.all(np.isfinite(scores)):
        raise ValueError("Threshold search requires finite, nonempty scores")
    if np.any((fractions <= 0) | (fractions >= 1)):
        raise ValueError("Positive fractions must lie inside (0, 1)")

    thresholds = np.unique(np.quantile(scores, 1.0 - fractions, method="higher"))
    thresholds = np.append(thresholds, np.nextafter(np.max(scores), np.inf))
    binary_labels = labels > 0
    best_threshold = float(thresholds[0])
    best_alarm = -np.inf
    best_positive_fraction = 0.0
    for threshold in thresholds:
        alerts = scores > threshold
        alarm = alarm_score(
            alerts, binary_labels, false_alarm_tolerance=false_alarm_tolerance
        )
        key = (alarm, float(threshold))
        if key > (best_alarm, best_threshold):
            best_alarm = alarm
            best_threshold = float(threshold)
            best_positive_fraction = float(np.mean(alerts))

    metrics = evaluate_noboom_benchmark(
        labels,
        scores,
        best_threshold,
        false_alarm_tolerance=false_alarm_tolerance,
    )
    return ThresholdSearchResult(
        threshold=best_threshold,
        positive_fraction=best_positive_fraction,
        metrics=metrics,
    )
