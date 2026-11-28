"""Reusable helpers for chronological process-run replay.

AI assistance: OpenAI Codex generated the initial implementation on November
24, 2026.
"""

from __future__ import annotations

import numpy as np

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
