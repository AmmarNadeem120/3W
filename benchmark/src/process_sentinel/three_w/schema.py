"""Immutable schema and label definitions for the frozen 3W release."""

from __future__ import annotations

NORMAL_CLASS = 0

SENSOR_COLUMNS = (
    "P-PDG",
    "P-TPT",
    "T-TPT",
    "P-MON-CKP",
    "T-JUS-CKP",
    "P-JUS-CKGL",
    "T-JUS-CKGL",
    "QGL",
)

EXPECTED_COLUMNS = ("timestamp", *SENSOR_COLUMNS, "class")

# Benchmark 2 excludes event types without a usable initial normal period.
REAL_ANOMALY_CODES = (1, 2, 5, 6, 7, 8)

EVENT_NAMES = {
    0: "Normal",
    1: "Abrupt Increase of BSW",
    2: "Spurious Closure of DHSV",
    3: "Severe Slugging",
    4: "Flow Instability",
    5: "Rapid Productivity Loss",
    6: "Quick Restriction in PCK",
    7: "Scaling in PCK",
    8: "Hydrate in Production Line",
}


def transition_code(event_code: int) -> int:
    """Return the dataset label used for an event's transition period."""
    if event_code not in EVENT_NAMES or event_code == NORMAL_CLASS:
        raise ValueError(f"Unknown undesirable-event code: {event_code}")
    return event_code + 100

# AI assistance: OpenAI Codex contributed to this file. See ATTRIBUTION.md.
