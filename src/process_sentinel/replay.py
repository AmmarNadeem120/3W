"""Reusable helpers for chronological process-run replay.

AI assistance: OpenAI Codex generated the initial implementation on November
24, 2026.
"""

from __future__ import annotations

import numpy as np

from .evaluation import contiguous_segments, event_detection_rows


PHASE_NAMES = {0: "Nominal", 1: "Early fault", 2: "Manifest fault", 3: "Recovery"}


def normalized_sensor_traces(features: np.ndarray) -> np.ndarray:
    """Robustly center and scale sensor traces for a shared replay axis."""
    values = np.asarray(features, dtype=np.float64)
    median = np.median(values, axis=0)
    lower, upper = np.quantile(values, [0.25, 0.75], axis=0)
    scale = upper - lower
    scale = np.where(scale > 1e-12, scale, 1.0)
    return (values - median) / scale


def top_contributions(
    contributions: np.ndarray,
    feature_names: tuple[str, ...],
    index: int,
    limit: int = 5,
) -> list[dict]:
    """Return a stable, descending sensor-contribution table."""
    values = np.asarray(contributions[index], dtype=float)
    order = np.argsort(values)[::-1][:limit]
    total = float(np.sum(values))
    return [
        {
            "sensor": feature_names[int(sensor)],
            "contribution": float(values[sensor]),
            "share": float(values[sensor] / total) if total > 0.0 else 0.0,
        }
        for sensor in order
    ]


def replay_event_rows(
    labels: np.ndarray, raw_alerts: np.ndarray, controlled_alerts: np.ndarray
) -> list[dict]:
    """Combine raw and controlled first-detection timing for display."""
    raw = event_detection_rows(labels, raw_alerts)
    controlled = event_detection_rows(labels, controlled_alerts)
    rows = []
    for index, (raw_event, controlled_event) in enumerate(zip(raw, controlled), start=1):
        rows.append(
            {
                "event": index,
                "start_s": raw_event["start"],
                "duration_s": raw_event["duration"],
                "raw_delay_s": raw_event["delay"],
                "controlled_delay_s": controlled_event["delay"],
                "controlled_first_phase": (
                    "Missed"
                    if controlled_event["first_phase"] is None
                    else PHASE_NAMES[controlled_event["first_phase"]]
                ),
            }
        )
    return rows


def active_segments(mask: np.ndarray) -> list[tuple[int, int]]:
    return contiguous_segments(np.asarray(mask, dtype=bool))
