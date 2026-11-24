"""Past-only sensor-dynamics and detector-score features.

AI assistance: OpenAI Codex generated the initial implementation on
November 23, 2026.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.preprocessing import StandardScaler


MIN_VARIANCE = 1e-12


def _rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    prefix = np.concatenate(([0.0], np.cumsum(values, dtype=np.float64)))
    indexes = np.arange(len(values))
    starts = np.maximum(0, indexes - window + 1)
    totals = prefix[indexes + 1] - prefix[starts]
    return totals / (indexes - starts + 1)


@dataclass
class CausalFeatureBuilder:
    """Create features available at or before each replay timestamp."""

    feature_names: tuple[str, ...]
    lags: tuple[int, ...] = (1, 5, 15, 30)
    score_windows: tuple[int, ...] = (5, 15, 30)
    minimum_variance: float = MIN_VARIANCE

    def fit(self, nominal_runs: list[np.ndarray]) -> "CausalFeatureBuilder":
        if not nominal_runs or any(run.ndim != 2 for run in nominal_runs):
            raise ValueError("Nominal training runs must be nonempty matrices")
        widths = {run.shape[1] for run in nominal_runs}
        if widths != {len(self.feature_names)}:
            raise ValueError("Nominal runs do not match the feature schema")
        matrix = np.vstack(nominal_runs).astype(np.float64, copy=False)
        self.feature_mask_ = np.var(matrix, axis=0) > self.minimum_variance
        if np.count_nonzero(self.feature_mask_) < 2:
            raise ValueError("At least two nonconstant sensor features are required")
        self.scaler_ = StandardScaler().fit(matrix[:, self.feature_mask_])
        self.typical_run_length_ = float(np.median([len(run) for run in nominal_runs]))
        return self

    @property
    def selected_feature_names(self) -> tuple[str, ...]:
        return tuple(
            self.feature_names[index] for index in np.flatnonzero(self.feature_mask_)
        )

    def transform(
        self,
        sensors: np.ndarray,
        detector_scores: dict[str, np.ndarray],
    ) -> np.ndarray:
        values = np.asarray(sensors, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != len(self.feature_names):
            raise ValueError("Sensor matrix does not match the fitted schema")
        standardized = self.scaler_.transform(values[:, self.feature_mask_])
        blocks = [standardized]
        for lag in self.lags:
            differences = np.zeros_like(standardized)
            if len(standardized) > lag:
                differences[lag:] = standardized[lag:] - standardized[:-lag]
            blocks.append(differences)

        for name in sorted(detector_scores):
            score = np.asarray(detector_scores[name], dtype=np.float64)
            if score.ndim != 1 or len(score) != len(values):
                raise ValueError(f"Detector score {name!r} is not aligned")
            evidence = np.log1p(np.maximum(score, 0.0))
            blocks.append(evidence[:, None])
            for window in self.score_windows:
                blocks.append(_rolling_mean(evidence, window)[:, None])

        elapsed = np.log1p(np.arange(len(values), dtype=np.float64)) / np.log1p(
            self.typical_run_length_
        )
        blocks.append(elapsed[:, None])
        matrix = np.column_stack(blocks).astype(np.float32, copy=False)
        if not np.all(np.isfinite(matrix)):
            raise ValueError("Engineered features must be finite")
        return matrix

    def output_feature_names(self, detector_names: tuple[str, ...]) -> tuple[str, ...]:
        names = list(self.selected_feature_names)
        for lag in self.lags:
            names.extend(f"delta_{lag}s_{name}" for name in self.selected_feature_names)
        for detector in sorted(detector_names):
            names.append(f"score_{detector}")
            names.extend(
                f"score_{detector}_mean_{window}s" for window in self.score_windows
            )
        names.append("log_elapsed_time")
        return tuple(names)

    def metadata(self, detector_names: tuple[str, ...]) -> dict:
        return {
            "selected_sensor_features": list(self.selected_feature_names),
            "excluded_constant_features": [
                self.feature_names[index]
                for index in np.flatnonzero(~self.feature_mask_)
            ],
            "sensor_training_means": self.scaler_.mean_.tolist(),
            "sensor_training_scales": self.scaler_.scale_.tolist(),
            "lags_seconds": list(self.lags),
            "detector_score_windows_seconds": list(self.score_windows),
            "typical_run_length": self.typical_run_length_,
            "output_features": list(self.output_feature_names(detector_names)),
            "causal": True,
        }
