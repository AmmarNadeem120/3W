"""Classical anomaly-detection baselines with a shared fit/score contract.

AI assistance: OpenAI Codex generated the initial implementation on
November 23, 2026.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.preprocessing import StandardScaler


MIN_VARIANCE = 1e-12


def _training_matrix(arrays: list[np.ndarray]) -> np.ndarray:
    if not arrays:
        raise ValueError("At least one training run is required")
    feature_counts = {array.shape[1] for array in arrays if array.ndim == 2}
    if len(feature_counts) != 1 or len(arrays) != sum(array.ndim == 2 for array in arrays):
        raise ValueError("Training runs must be two-dimensional with one feature schema")
    matrix = np.vstack(arrays).astype(np.float64, copy=False)
    if not np.all(np.isfinite(matrix)):
        raise ValueError("Training features must be finite")
    return matrix


@dataclass
class SensorZScoreDetector:
    """Score the largest absolute standardized sensor deviation."""

    feature_names: tuple[str, ...]
    minimum_variance: float = MIN_VARIANCE

    def fit(self, arrays: list[np.ndarray]) -> "SensorZScoreDetector":
        matrix = _training_matrix(arrays)
        if matrix.shape[1] != len(self.feature_names):
            raise ValueError("Feature-name count does not match training data")
        variances = np.var(matrix, axis=0)
        self.feature_mask_ = variances > self.minimum_variance
        if not np.any(self.feature_mask_):
            raise ValueError("No nonconstant training features remain")
        self.scaler_ = StandardScaler().fit(matrix[:, self.feature_mask_])
        return self

    def score(self, features: np.ndarray) -> np.ndarray:
        return np.max(self.feature_scores(features), axis=1)

    def feature_scores(self, features: np.ndarray) -> np.ndarray:
        """Return absolute standardized deviations for retained sensors."""
        transformed = self.scaler_.transform(features[:, self.feature_mask_])
        return np.abs(transformed)

    @property
    def selected_feature_names(self) -> tuple[str, ...]:
        return tuple(
            self.feature_names[index] for index in np.flatnonzero(self.feature_mask_)
        )

    def metadata(self) -> dict:
        selected = np.flatnonzero(self.feature_mask_)
        excluded = np.flatnonzero(~self.feature_mask_)
        return {
            "family": "sensor_zscore",
            "score": "maximum absolute standardized sensor deviation",
            "selected_features": [self.feature_names[index] for index in selected],
            "excluded_constant_features": [
                self.feature_names[index] for index in excluded
            ],
            "training_means": self.scaler_.mean_.tolist(),
            "training_scales": self.scaler_.scale_.tolist(),
        }
