"""Metric semantics for the 3W reproduction and extension."""

import numpy as np

from process_sentinel.three_w.metrics import (
    fault_classification_metrics,
    paper_micro_metrics,
)


def test_paper_micro_metrics_are_accuracy_equivalent() -> None:
    truth = np.asarray([1, 1, -1, -1])
    prediction = np.asarray([1, -1, -1, 1])

    metrics = paper_micro_metrics(truth, prediction)

    assert metrics == {
        "paper_precision": 0.5,
        "paper_recall": 0.5,
        "paper_f1": 0.5,
        "accuracy": 0.5,
    }


def test_fault_metrics_treat_anomaly_as_positive() -> None:
    truth = np.asarray([1, 1, -1, -1])
    prediction = np.asarray([1, -1, -1, 1])

    metrics = fault_classification_metrics(truth, prediction)

    assert metrics["fault_precision"] == 0.5
    assert metrics["fault_recall"] == 0.5
    assert metrics["fault_f1"] == 0.5
    assert metrics["false_positive_rate"] == 0.5
    assert metrics["event_detected"] is True

# AI assistance: OpenAI Codex contributed to this file. See ATTRIBUTION.md.
