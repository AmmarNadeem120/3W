"""Classical anomaly-detection baselines with a shared fit/score contract.

AI assistance: OpenAI Codex generated the initial implementation on
November 23, 2026. Student review status: pending a guided code walkthrough
and sign-off before submission.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import PCA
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
        transformed = self.scaler_.transform(features[:, self.feature_mask_])
        return np.max(np.abs(transformed), axis=1)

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
        }


@dataclass
class PCAReconstructionDetector:
    """Score standardized squared reconstruction error from a PCA subspace."""

    feature_names: tuple[str, ...]
    explained_variance_target: float = 0.95
    minimum_variance: float = MIN_VARIANCE

    def fit(self, arrays: list[np.ndarray]) -> "PCAReconstructionDetector":
        if not 0.0 < self.explained_variance_target < 1.0:
            raise ValueError("PCA explained-variance target must be between zero and one")
        matrix = _training_matrix(arrays)
        if matrix.shape[1] != len(self.feature_names):
            raise ValueError("Feature-name count does not match training data")
        variances = np.var(matrix, axis=0)
        self.feature_mask_ = variances > self.minimum_variance
        if np.count_nonzero(self.feature_mask_) < 2:
            raise ValueError("PCA requires at least two nonconstant features")
        selected = matrix[:, self.feature_mask_]
        self.scaler_ = StandardScaler().fit(selected)
        standardized = self.scaler_.transform(selected)
        self.pca_ = PCA(
            n_components=self.explained_variance_target,
            svd_solver="full",
        ).fit(standardized)
        return self

    def score(self, features: np.ndarray) -> np.ndarray:
        standardized = self.scaler_.transform(features[:, self.feature_mask_])
        latent = self.pca_.transform(standardized)
        reconstructed = self.pca_.inverse_transform(latent)
        return np.mean((standardized - reconstructed) ** 2, axis=1)

    def metadata(self) -> dict:
        selected = np.flatnonzero(self.feature_mask_)
        excluded = np.flatnonzero(~self.feature_mask_)
        return {
            "family": "pca_reconstruction",
            "score": "mean squared standardized reconstruction error",
            "explained_variance_target": self.explained_variance_target,
            "components": int(self.pca_.n_components_),
            "explained_variance_observed": float(
                np.sum(self.pca_.explained_variance_ratio_)
            ),
            "selected_features": [self.feature_names[index] for index in selected],
            "excluded_constant_features": [
                self.feature_names[index] for index in excluded
            ],
            "component_explained_variance": self.pca_.explained_variance_ratio_.tolist(),
        }
