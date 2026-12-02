"""Paper and fault-positive metrics for 3W Benchmark 2."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import precision_recall_fscore_support


def paper_micro_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Return the notebook's micro metrics, which equal accuracy here."""
    truth = np.asarray(y_true)
    prediction = np.asarray(y_pred)
    if truth.ndim != 1 or prediction.shape != truth.shape or not len(truth):
        raise ValueError("Aligned nonempty one-dimensional labels are required")
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, prediction, average="micro", zero_division=0
    )
    accuracy = float(np.mean(truth == prediction))
    return {
        "paper_precision": float(precision),
        "paper_recall": float(recall),
        "paper_f1": float(f1),
        "accuracy": accuracy,
    }


def fault_classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict[str, Any]:
    """Treat faults, rather than normal operation, as the positive class."""
    truth = np.asarray(y_true) == -1
    prediction = np.asarray(y_pred) == -1
    if truth.ndim != 1 or prediction.shape != truth.shape or not len(truth):
        raise ValueError("Aligned nonempty one-dimensional labels are required")
    true_positive = int(np.count_nonzero(truth & prediction))
    false_positive = int(np.count_nonzero(~truth & prediction))
    false_negative = int(np.count_nonzero(truth & ~prediction))
    true_negative = int(np.count_nonzero(~truth & ~prediction))

    def ratio(numerator: int, denominator: int) -> float:
        return float(numerator / denominator) if denominator else 0.0

    precision = ratio(true_positive, true_positive + false_positive)
    recall = ratio(true_positive, true_positive + false_negative)
    f1 = ratio(2 * precision * recall, precision + recall)
    return {
        "fault_precision": precision,
        "fault_recall": recall,
        "fault_f1": f1,
        "false_positive_rate": ratio(
            false_positive, false_positive + true_negative
        ),
        "event_detected": bool(np.any(truth & prediction)),
        "confusion": {
            "true_positive": true_positive,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "true_negative": true_negative,
        },
    }

# AI assistance: OpenAI Codex contributed to this file. See ATTRIBUTION.md.
