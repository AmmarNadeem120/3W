"""Nominal operating-regime and elapsed-stage feature standardization."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RegimeStageStandardizer:
    """Standardize sensors against offline nominal regime/stage templates."""

    stage_width_steps: int = 600
    minimum_group_size: int = 100
    minimum_scale: float = 1e-4

    def _stages(self, length: int) -> np.ndarray:
        return np.arange(length, dtype=np.int64) // self.stage_width_steps

    @staticmethod
    def _location_scale(values: np.ndarray, minimum_scale: float):
        center = np.median(values, axis=0)
        lower, upper = np.quantile(values, [0.25, 0.75], axis=0)
        return center, np.maximum(upper - lower, minimum_scale)

    def fit(
        self,
        arrays: list[np.ndarray],
        operating_points: list[str],
    ) -> "RegimeStageStandardizer":
        if self.stage_width_steps < 1 or self.minimum_group_size < 1:
            raise ValueError("Regime stage width and group size must be positive")
        if self.minimum_scale <= 0:
            raise ValueError("Regime minimum scale must be positive")
        if not arrays or len(arrays) != len(operating_points):
            raise ValueError("Aligned nominal arrays and operating points are required")
        values = [np.asarray(array, dtype=np.float64) for array in arrays]
        if any(array.ndim != 2 or not len(array) for array in values):
            raise ValueError("Every nominal regime array must be a nonempty matrix")
        widths = {array.shape[1] for array in values}
        if len(widths) != 1 or any(not np.all(np.isfinite(array)) for array in values):
            raise ValueError("Nominal regime arrays must share one finite width")

        self.feature_count_ = values[0].shape[1]
        self.global_center_, self.global_scale_ = self._location_scale(
            np.vstack(values), self.minimum_scale
        )
        global_stages: dict[int, list[np.ndarray]] = {}
        conditional: dict[tuple[str, int], list[np.ndarray]] = {}
        for array, operating_point in zip(values, operating_points):
            stages = self._stages(len(array))
            for stage in np.unique(stages):
                selected = array[stages == stage]
                global_stages.setdefault(int(stage), []).append(selected)
                conditional.setdefault((str(operating_point), int(stage)), []).append(
                    selected
                )
        self.global_stages_ = {
            stage: self._location_scale(np.vstack(stage_values), self.minimum_scale)
            for stage, stage_values in global_stages.items()
        }
        self.conditional_stages_ = {
            key: self._location_scale(np.vstack(stage_values), self.minimum_scale)
            for key, stage_values in conditional.items()
            if sum(len(value) for value in stage_values) >= self.minimum_group_size
        }
        return self

    def transform(self, values: np.ndarray, operating_point: str) -> np.ndarray:
        array = np.asarray(values, dtype=np.float64)
        if (
            array.ndim != 2
            or array.shape[1] != self.feature_count_
            or not np.all(np.isfinite(array))
        ):
            raise ValueError("Regime transform requires one aligned finite matrix")
        result = np.empty_like(array, dtype=np.float64)
        stages = self._stages(len(array))
        for stage in np.unique(stages):
            indexes = stages == stage
            reference = self.conditional_stages_.get(
                (str(operating_point), int(stage))
            )
            if reference is None:
                reference = self.global_stages_.get(int(stage))
            if reference is None:
                reference = (self.global_center_, self.global_scale_)
            center, scale = reference
            result[indexes] = (array[indexes] - center) / scale
        return result.astype(np.float32, copy=False)

    def metadata(self) -> dict:
        return {
            "stage_width_steps": self.stage_width_steps,
            "minimum_group_size": self.minimum_group_size,
            "minimum_scale": self.minimum_scale,
            "feature_count": self.feature_count_,
            "global_stage_groups": len(self.global_stages_),
            "operating_point_stage_groups": len(self.conditional_stages_),
            "fallback": "global elapsed-stage, then all nominal observations",
        }
