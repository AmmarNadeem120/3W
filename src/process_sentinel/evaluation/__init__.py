"""Evaluation utilities shared across model families.

AI assistance: OpenAI Codex generated the initial package scaffold on
November 23, 2026.
"""

from .metrics import calibrate_threshold, contiguous_segments, evaluate_runs

__all__ = ["calibrate_threshold", "contiguous_segments", "evaluate_runs"]
