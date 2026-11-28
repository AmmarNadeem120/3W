"""Helpers for comparing project metrics with NoBOOM's published table."""

from __future__ import annotations

from typing import Any


def best_published_reference(methods: dict[str, dict[str, float]]) -> dict[str, float]:
    values = list(methods.values())
    return {
        "normalized_alarm": max(item["normalized_alarm"] for item in values),
        "event_recall": max(item["event_recall"] for item in values),
        "average_alarm_frequency": min(
            item["average_alarm_frequency"] for item in values
        ),
        "early_detection_frequency": max(
            item["early_detection_frequency"] for item in values
        ),
        "late_detection_frequency": min(
            item["late_detection_frequency"] for item in values
        ),
    }


def compare_with_published(
    metrics: dict[str, Any], published: dict[str, float]
) -> dict[str, dict[str, float]]:
    mapping = {
        "normalized_alarm": "normalized_alarm",
        "event_recall": "event_recall",
        "average_alarm_frequency": "average_alarm_segments_per_detected_event",
        "early_detection_frequency": "early_detection_frequency",
        "late_detection_frequency": "late_detection_frequency",
    }
    return {
        name: {
            "best_published": float(published[name]),
            "challenger": float(metrics[key]),
            "difference": float(metrics[key] - published[name]),
        }
        for name, key in mapping.items()
    }
