"""Evaluation utilities shared across model families.

AI assistance: OpenAI Codex generated the initial package scaffold on
November 23, 2026.
"""

from .alarm import alarm_score, alarm_score_runs
from .alarm_policy import AlarmPolicy, apply_alarm_policy, apply_alarm_policy_runs
from .metrics import calibrate_threshold, contiguous_segments, evaluate_runs

__all__ = [
    "AlarmPolicy",
    "alarm_score",
    "alarm_score_runs",
    "apply_alarm_policy",
    "apply_alarm_policy_runs",
    "calibrate_threshold",
    "contiguous_segments",
    "evaluate_runs",
]
