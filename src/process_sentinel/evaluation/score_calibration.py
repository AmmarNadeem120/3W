"""Batch-stage and sensor-aware calibration of anomaly residuals.

AI assistance: OpenAI Codex generated the initial implementation on
November 23, 2026.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _stage_indexes(length: int, bins: int) -> np.ndarray:
    if length < 1:
        return np.empty(0, dtype=np.int64)
    return np.minimum((np.arange(length) * bins) // length, bins - 1)


def aggregate_evidence(values: np.ndarray, method: str) -> np.ndarray:
    """Aggregate calibrated sensor evidence into one score per observation."""
    evidence = np.asarray(values, dtype=np.float64)
    if evidence.ndim != 2 or evidence.shape[1] < 1:
        raise ValueError("Sensor evidence must be a nonempty matrix")
    if method == "mean":
        return np.mean(evidence, axis=1)
    if method == "max":
        return np.max(evidence, axis=1)
    if method.startswith("top") and method.endswith("_mean"):
        count = int(method.removeprefix("top").removesuffix("_mean"))
        count = min(count, evidence.shape[1])
        top = np.partition(evidence, evidence.shape[1] - count, axis=1)[:, -count:]
        return np.mean(top, axis=1)
    raise ValueError(f"Unsupported evidence aggregation: {method}")


@dataclass
class StageResidualCalibrator:
    """Robustly normalize each sensor residual within normalized batch stage."""

    bins: int
    minimum_scale: float = 1e-6

    def fit(self, arrays: list[np.ndarray]) -> "StageResidualCalibrator":
        if self.bins < 1:
            raise ValueError("At least one stage bin is required")
        if not arrays or any(array.ndim != 2 or not len(array) for array in arrays):
            raise ValueError("Calibration requires nonempty residual matrices")
        widths = {array.shape[1] for array in arrays}
        if len(widths) != 1:
            raise ValueError("Residual matrices must share one sensor width")
        if any(np.any(array < 0) or not np.all(np.isfinite(array)) for array in arrays):
            raise ValueError("Residual contributions must be finite and nonnegative")

        transformed = [np.log1p(array.astype(np.float64, copy=False)) for array in arrays]
        matrix = np.vstack(transformed)
        global_lower, global_upper = np.quantile(matrix, [0.25, 0.75], axis=0)
        global_scale = np.maximum(global_upper - global_lower, self.minimum_scale)
        centers = []
        scales = []
        for stage in range(self.bins):
            stage_values = np.vstack(
                [
                    array[_stage_indexes(len(array), self.bins) == stage]
                    for array in transformed
                ]
            )
            center = np.median(stage_values, axis=0)
            lower, upper = np.quantile(stage_values, [0.25, 0.75], axis=0)
            scale = upper - lower
            scale = np.where(scale > self.minimum_scale, scale, global_scale)
            centers.append(center)
            scales.append(scale)
        self.centers_ = np.vstack(centers)
        self.scales_ = np.vstack(scales)
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        residuals = np.asarray(values, dtype=np.float64)
        if residuals.ndim != 2 or residuals.shape[1] != self.centers_.shape[1]:
            raise ValueError("Residual matrix does not match fitted sensor width")
        if np.any(residuals < 0) or not np.all(np.isfinite(residuals)):
            raise ValueError("Residual contributions must be finite and nonnegative")
        stages = _stage_indexes(len(residuals), self.bins)
        standardized = (
            np.log1p(residuals) - self.centers_[stages]
        ) / self.scales_[stages]
        return np.maximum(standardized, 0.0)

    def score(self, values: np.ndarray, aggregation: str) -> np.ndarray:
        return aggregate_evidence(self.transform(values), aggregation)

    def metadata(self) -> dict:
        return {
            "bins": self.bins,
            "minimum_scale": self.minimum_scale,
            "transform": "positive robust log-residual excess by normalized batch stage",
            "centers": self.centers_.tolist(),
            "scales": self.scales_.tolist(),
        }
