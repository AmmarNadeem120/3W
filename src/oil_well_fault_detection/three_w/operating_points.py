"""Select alarm thresholds on validation scores and summarize window decisions.

AI assistance: OpenAI Codex drafted the validation-only threshold study.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .metrics import fault_classification_metrics, paper_micro_metrics


def cutoff_sweep(scores: np.ndarray, truth: np.ndarray):
    """Yield the metrics at every cutoff that changes a validation decision."""
    if not len(scores) or not np.isfinite(scores).all():
        raise ValueError("The threshold sweep requires finite validation scores")
    thresholds = np.r_[np.nextafter(scores.min(), -np.inf), np.unique(scores)]
    for threshold in thresholds:
        labels = np.where(scores > threshold, -1, 1)
        yield float(threshold), {"micro_f1": float(np.mean(truth == labels)), **fault_classification_metrics(truth, labels)}


def summarize_decisions(
    data: pd.DataFrame, predictions: np.ndarray,
) -> dict[str, Any]:
    """Report paper metrics by instance and fault metrics on pooled windows."""
    data = data.assign(predicted=predictions)
    by_instance = []
    for _, case in data.groupby(level="instance_path"):
        truth = case["actual"].to_numpy()
        labels = case["predicted"].to_numpy()
        by_instance.append({
            "micro_f1": paper_micro_metrics(truth, labels)["paper_f1"],
            "event_detected": fault_classification_metrics(truth, labels)["event_detected"],
        })
    f1 = np.asarray([row["micro_f1"] for row in by_instance])
    truth = data["actual"].to_numpy()
    return {
        "instances": len(by_instance),
        "detected_instances": sum(row["event_detected"] for row in by_instance),
        "micro_f1": float(f1.mean()),
        "micro_f1_sample_sd": float(f1.std(ddof=1)),
        **fault_classification_metrics(truth, predictions),
    }
