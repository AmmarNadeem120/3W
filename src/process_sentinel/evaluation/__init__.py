"""Evaluation utilities shared across model families.

AI assistance: OpenAI Codex generated the initial package scaffold on
November 23, 2026.
"""

from .alarm import alarm_score, alarm_score_runs
from .alarm_policy import AlarmPolicy, apply_alarm_policy, apply_alarm_policy_runs
from .metrics import calibrate_threshold, contiguous_segments, evaluate_runs
from .noboom_benchmark import (
    ThresholdSearchResult,
    evaluate_noboom_benchmark,
    positive_fraction_grid,
    search_alarm_threshold,
)
from .score_calibration import StageResidualCalibrator, aggregate_evidence
from .ensemble import EmpiricalRankNormalizer, EmpiricalTailNormalizer
from .analysis import event_detection_rows, false_alarm_stages, phase_point_recall
from .bootstrap import bootstrap_run_metric
from .conditional_conformal import (
    ConditionalConformalCalibrator,
    ConditionalFeatureConformalCalibrator,
)

__all__ = [
    "AlarmPolicy",
    "alarm_score",
    "alarm_score_runs",
    "apply_alarm_policy",
    "apply_alarm_policy_runs",
    "calibrate_threshold",
    "contiguous_segments",
    "evaluate_runs",
    "ThresholdSearchResult",
    "evaluate_noboom_benchmark",
    "positive_fraction_grid",
    "search_alarm_threshold",
    "StageResidualCalibrator",
    "aggregate_evidence",
    "EmpiricalTailNormalizer",
    "EmpiricalRankNormalizer",
    "event_detection_rows",
    "false_alarm_stages",
    "phase_point_recall",
    "bootstrap_run_metric",
    "ConditionalConformalCalibrator",
    "ConditionalFeatureConformalCalibrator",
]
