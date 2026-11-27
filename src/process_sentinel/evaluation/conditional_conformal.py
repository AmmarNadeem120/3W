"""Causal operating-regime and elapsed-stage conformal score calibration."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ConditionalConformalCalibrator:
    """Convert raw scores to nominal tail evidence within causal conditions."""

    stage_width_steps: int = 600
    minimum_group_size: int = 30

    def _stages(self, length: int) -> np.ndarray:
        return np.arange(length, dtype=np.int64) // self.stage_width_steps

    def fit(
        self,
        score_runs: list[np.ndarray],
        operating_points: list[str],
    ) -> "ConditionalConformalCalibrator":
        if self.stage_width_steps < 1 or self.minimum_group_size < 1:
            raise ValueError("Conformal stage width and group size must be positive")
        if not score_runs or len(score_runs) != len(operating_points):
            raise ValueError("Aligned nominal score runs and operating points are required")
        arrays = [np.asarray(values, dtype=np.float64) for values in score_runs]
        if any(values.ndim != 1 or not len(values) for values in arrays):
            raise ValueError("Every nominal score run must be a nonempty vector")
        if any(not np.all(np.isfinite(values)) for values in arrays):
            raise ValueError("Nominal conformal scores must be finite")

        self.global_reference_ = np.sort(np.concatenate(arrays))
        global_stages: dict[int, list[np.ndarray]] = {}
        conditional: dict[tuple[str, int], list[np.ndarray]] = {}
        for values, operating_point in zip(arrays, operating_points):
            stages = self._stages(len(values))
            for stage in np.unique(stages):
                selected = values[stages == stage]
                global_stages.setdefault(int(stage), []).append(selected)
                conditional.setdefault((str(operating_point), int(stage)), []).append(
                    selected
                )
        self.global_stages_ = {
            stage: np.sort(np.concatenate(values))
            for stage, values in global_stages.items()
        }
        self.conditional_stages_ = {
            key: np.sort(np.concatenate(values))
            for key, values in conditional.items()
            if sum(len(value) for value in values) >= self.minimum_group_size
        }
        return self

    @staticmethod
    def _tail_evidence(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
        lower = np.searchsorted(reference, values, side="left")
        tail_count = len(reference) - lower
        p_values = (tail_count + 1.0) / (len(reference) + 1.0)
        return -np.log10(p_values)

    def transform(self, scores: np.ndarray, operating_point: str) -> np.ndarray:
        values = np.asarray(scores, dtype=np.float64)
        if values.ndim != 1 or not np.all(np.isfinite(values)):
            raise ValueError("Conformal transform requires one finite score vector")
        evidence = np.empty(len(values), dtype=np.float64)
        stages = self._stages(len(values))
        for stage in np.unique(stages):
            indexes = stages == stage
            reference = self.conditional_stages_.get(
                (str(operating_point), int(stage))
            )
            if reference is None:
                reference = self.global_stages_.get(
                    int(stage), self.global_reference_
                )
            evidence[indexes] = self._tail_evidence(values[indexes], reference)
        return evidence

    def metadata(self) -> dict:
        return {
            "stage_width_steps": self.stage_width_steps,
            "minimum_group_size": self.minimum_group_size,
            "global_observations": len(self.global_reference_),
            "global_stage_groups": len(self.global_stages_),
            "operating_point_stage_groups": len(self.conditional_stages_),
            "score": "negative log10 nominal upper-tail probability",
            "fallback": "global elapsed-stage, then all nominal observations",
        }


@dataclass
class ConditionalFeatureConformalCalibrator:
    """Calibrate every residual feature within regime and elapsed stage."""

    stage_width_steps: int = 600
    minimum_group_size: int = 30

    def _stages(self, length: int) -> np.ndarray:
        return np.arange(length, dtype=np.int64) // self.stage_width_steps

    @staticmethod
    def _sorted_columns(values: np.ndarray) -> np.ndarray:
        return np.sort(values, axis=0)

    def fit(
        self,
        residual_runs: list[np.ndarray],
        operating_points: list[str],
    ) -> "ConditionalFeatureConformalCalibrator":
        if self.stage_width_steps < 1 or self.minimum_group_size < 1:
            raise ValueError("Conformal stage width and group size must be positive")
        if not residual_runs or len(residual_runs) != len(operating_points):
            raise ValueError("Aligned residual runs and operating points are required")
        arrays = [np.asarray(values, dtype=np.float64) for values in residual_runs]
        if any(values.ndim != 2 or not len(values) for values in arrays):
            raise ValueError("Every residual run must be a nonempty matrix")
        widths = {values.shape[1] for values in arrays}
        if len(widths) != 1 or any(not np.all(np.isfinite(values)) for values in arrays):
            raise ValueError("Residual runs must share one finite feature width")

        self.feature_count_ = arrays[0].shape[1]
        self.global_reference_ = self._sorted_columns(np.vstack(arrays))
        global_stages: dict[int, list[np.ndarray]] = {}
        conditional: dict[tuple[str, int], list[np.ndarray]] = {}
        for values, operating_point in zip(arrays, operating_points):
            stages = self._stages(len(values))
            for stage in np.unique(stages):
                selected = values[stages == stage]
                global_stages.setdefault(int(stage), []).append(selected)
                conditional.setdefault((str(operating_point), int(stage)), []).append(
                    selected
                )
        self.global_stages_ = {
            stage: self._sorted_columns(np.vstack(values))
            for stage, values in global_stages.items()
        }
        self.conditional_stages_ = {
            key: self._sorted_columns(np.vstack(values))
            for key, values in conditional.items()
            if sum(len(value) for value in values) >= self.minimum_group_size
        }
        return self

    @staticmethod
    def _tail_evidence(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
        evidence = np.empty_like(values, dtype=np.float64)
        for feature in range(values.shape[1]):
            lower = np.searchsorted(
                reference[:, feature], values[:, feature], side="left"
            )
            tail_count = len(reference) - lower
            p_values = (tail_count + 1.0) / (len(reference) + 1.0)
            evidence[:, feature] = -np.log10(p_values)
        return evidence

    def transform(self, residuals: np.ndarray, operating_point: str) -> np.ndarray:
        values = np.asarray(residuals, dtype=np.float64)
        if (
            values.ndim != 2
            or values.shape[1] != self.feature_count_
            or not np.all(np.isfinite(values))
        ):
            raise ValueError("Residual transform requires one aligned finite matrix")
        evidence = np.empty_like(values, dtype=np.float64)
        stages = self._stages(len(values))
        for stage in np.unique(stages):
            indexes = stages == stage
            reference = self.conditional_stages_.get(
                (str(operating_point), int(stage))
            )
            if reference is None:
                reference = self.global_stages_.get(
                    int(stage), self.global_reference_
                )
            evidence[indexes] = self._tail_evidence(values[indexes], reference)
        return evidence

    def metadata(self) -> dict:
        return {
            "stage_width_steps": self.stage_width_steps,
            "minimum_group_size": self.minimum_group_size,
            "feature_count": self.feature_count_,
            "global_observations": len(self.global_reference_),
            "global_stage_groups": len(self.global_stages_),
            "operating_point_stage_groups": len(self.conditional_stages_),
            "score": "per-feature negative log10 nominal upper-tail probability",
            "fallback": "global elapsed-stage, then all nominal observations",
        }
