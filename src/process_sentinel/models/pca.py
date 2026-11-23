"""Principal-component reconstruction baseline for process anomalies.

AI assistance: OpenAI Codex generated the initial implementation on
November 23, 2026.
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
    if any(array.ndim != 2 for array in arrays):
        raise ValueError("Every training run must be two-dimensional")
    feature_counts = {array.shape[1] for array in arrays}
    if len(feature_counts) != 1:
        raise ValueError("Training runs must share one feature schema")
    matrix = np.vstack(arrays).astype(np.float64, copy=False)
    if not np.all(np.isfinite(matrix)):
        raise ValueError("Training features must be finite")
    return matrix


@dataclass
class PCAReconstructionDetector:
    """Detect departures from the nominal PCA subspace using SPE.

    The squared prediction error (SPE), also called the Q statistic, is the sum
    of squared standardized residuals after projecting into and reconstructing
    from the retained principal-component subspace.
    """

    feature_names: tuple[str, ...]
    explained_variance_target: float
    minimum_variance: float = MIN_VARIANCE

    def fit(self, arrays: list[np.ndarray]) -> "PCAReconstructionDetector":
        if not 0.0 < self.explained_variance_target < 1.0:
            raise ValueError("Explained-variance target must be between zero and one")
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

    @property
    def selected_feature_names(self) -> tuple[str, ...]:
        return tuple(
            self.feature_names[index] for index in np.flatnonzero(self.feature_mask_)
        )

    def residuals(self, features: np.ndarray) -> np.ndarray:
        """Return standardized reconstruction residuals by retained sensor."""
        standardized = self.scaler_.transform(features[:, self.feature_mask_])
        reconstructed = self.pca_.inverse_transform(
            self.pca_.transform(standardized)
        )
        return standardized - reconstructed

    def feature_scores(self, features: np.ndarray) -> np.ndarray:
        """Return squared reconstruction residual contributions by sensor."""
        return self.residuals(features) ** 2

    def score(self, features: np.ndarray) -> np.ndarray:
        """Return the SPE/Q anomaly score for each observation."""
        return np.sum(self.feature_scores(features), axis=1)

    def metadata(self) -> dict:
        selected = np.flatnonzero(self.feature_mask_)
        excluded = np.flatnonzero(~self.feature_mask_)
        return {
            "family": "pca_reconstruction",
            "score": "squared prediction error (Q statistic)",
            "explained_variance_target": self.explained_variance_target,
            "components": int(self.pca_.n_components_),
            "explained_variance_observed": float(
                np.sum(self.pca_.explained_variance_ratio_)
            ),
            "selected_features": [self.feature_names[index] for index in selected],
            "excluded_constant_features": [
                self.feature_names[index] for index in excluded
            ],
            "training_means": self.scaler_.mean_.tolist(),
            "training_scales": self.scaler_.scale_.tolist(),
            "principal_components": self.pca_.components_.tolist(),
            "component_means": self.pca_.mean_.tolist(),
            "component_explained_variance": self.pca_.explained_variance_.tolist(),
            "component_explained_variance_ratio": (
                self.pca_.explained_variance_ratio_.tolist()
            ),
        }
