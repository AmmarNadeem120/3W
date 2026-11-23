"""Evaluation utilities shared across model families.

AI assistance: OpenAI Codex generated the initial package scaffold on
November 23, 2026. Student review status: pending a guided code walkthrough
and sign-off before submission.
"""

from .metrics import calibrate_threshold, contiguous_segments, evaluate_runs

__all__ = ["calibrate_threshold", "contiguous_segments", "evaluate_runs"]
