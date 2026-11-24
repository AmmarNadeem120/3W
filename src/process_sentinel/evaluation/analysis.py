"""Focused helpers for phase, stage, and event failure analysis.

AI assistance: OpenAI Codex generated the initial implementation on November
24, 2026.
"""

from __future__ import annotations

import numpy as np

from .metrics import contiguous_segments


def phase_point_recall(labels_by_run, alerts_by_run) -> dict[str, float]:
    """Return point recall separately for NoBOOM phases one through three."""
    result = {}
    for phase in (1, 2, 3):
        positives = hits = 0
        for labels, alerts in zip(labels_by_run, alerts_by_run):
            mask = np.asarray(labels) == phase
            positives += int(np.count_nonzero(mask))
            hits += int(np.count_nonzero(np.asarray(alerts, dtype=bool) & mask))
        result[str(phase)] = float(hits / positives) if positives else 0.0
    return result


def false_alarm_stages(
    labels_by_run, alerts_by_run, bins: int
) -> list[int]:
    """Count false alarm starts by normalized run-stage bin."""
    if bins < 1:
        raise ValueError("At least one stage bin is required")
    counts = np.zeros(bins, dtype=np.int64)
    for labels, alerts in zip(labels_by_run, alerts_by_run):
        false = np.asarray(alerts, dtype=bool) & (np.asarray(labels) == 0)
        for start, _ in contiguous_segments(false):
            stage = min(start * bins // len(false), bins - 1)
            counts[stage] += 1
    return counts.tolist()


def event_detection_rows(labels: np.ndarray, alerts: np.ndarray) -> list[dict]:
    """Describe first detection timing for every true event in one run."""
    labels = np.asarray(labels, dtype=np.int8)
    alerts = np.asarray(alerts, dtype=bool)
    rows = []
    for start, end in contiguous_segments(labels > 0):
        local = np.flatnonzero(alerts[start:end])
        first = start + int(local[0]) if len(local) else None
        rows.append(
            {
                "start": start,
                "end": end,
                "duration": end - start,
                "detected": first is not None,
                "first_detection": first,
                "delay": None if first is None else first - start,
                "first_phase": None if first is None else int(labels[first]),
            }
        )
    return rows
