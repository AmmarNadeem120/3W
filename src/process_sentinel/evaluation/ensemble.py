"""Calibration-tail normalization for heterogeneous anomaly scores.

AI assistance: OpenAI Codex generated the initial implementation on November
24, 2026.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class EmpiricalTailNormalizer:
    """Map scores to negative log10 nominal survival probability."""

    minimum_survival: float = 1e-6

    def fit(self, score_runs: list[np.ndarray]) -> "EmpiricalTailNormalizer":
        if not score_runs:
            raise ValueError("Calibration score runs are required")
        values = np.concatenate([np.asarray(run, dtype=float) for run in score_runs])
        values = values[np.isfinite(values) & (values >= 0.0)]
        if not len(values):
            raise ValueError("Calibration scores contain no eligible values")
        self.sorted_scores_ = np.sort(values)
        return self

    def transform(self, scores: np.ndarray) -> np.ndarray:
        values = np.asarray(scores, dtype=float)
        if values.ndim != 1 or not np.all(np.isfinite(values)):
            raise ValueError("Scores must be a finite vector")
        indexes = np.searchsorted(self.sorted_scores_, values, side="left")
        survival = (len(self.sorted_scores_) - indexes + 1) / (
            len(self.sorted_scores_) + 1
        )
        evidence = -np.log10(np.maximum(survival, self.minimum_survival))
        evidence[values < 0.0] = 0.0
        return evidence

    def metadata(self) -> dict:
        return {
            "minimum_survival": self.minimum_survival,
            "calibration_rows": int(len(self.sorted_scores_)),
            "calibration_quantiles": {
                str(quantile): float(np.quantile(self.sorted_scores_, quantile))
                for quantile in (0.5, 0.9, 0.95, 0.99, 0.999)
            },
        }


@dataclass
class EmpiricalRankNormalizer:
    """Map any real-valued score to nominal upper-tail evidence."""

    minimum_survival: float = 1e-6

    def fit(self, score_runs: list[np.ndarray]) -> "EmpiricalRankNormalizer":
        if not score_runs:
            raise ValueError("Nominal score runs are required")
        values = np.concatenate([np.asarray(run, dtype=float) for run in score_runs])
        values = values[np.isfinite(values)]
        if not len(values):
            raise ValueError("Nominal scores contain no finite values")
        self.sorted_scores_ = np.sort(values)
        return self

    def transform(self, scores: np.ndarray) -> np.ndarray:
        values = np.asarray(scores, dtype=float)
        if values.ndim != 1 or not np.all(np.isfinite(values)):
            raise ValueError("Scores must be a finite vector")
        indexes = np.searchsorted(self.sorted_scores_, values, side="left")
        survival = (len(self.sorted_scores_) - indexes + 1) / (
            len(self.sorted_scores_) + 1
        )
        return -np.log10(np.maximum(survival, self.minimum_survival))

    def metadata(self) -> dict:
        return {
            "minimum_survival": self.minimum_survival,
            "nominal_rows": int(len(self.sorted_scores_)),
            "transform": "negative log10 empirical nominal upper-tail probability",
        }
