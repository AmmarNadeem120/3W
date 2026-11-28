"""Reusable multi-scale NoBOOM ensemble used by reports and the web replay."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from process_sentinel.evaluation import EmpiricalRankNormalizer

from .noboom_threshold import (
    MovingMeanDifferenceConfig,
    MovingMeanDifferenceDetector,
)


def parse_moving_mean_config(name: str) -> MovingMeanDifferenceConfig:
    """Parse a stable published-grid configuration name."""
    parsed = {value[0]: value[1:] for value in name.split("_")}
    return MovingMeanDifferenceConfig(
        window_size=int(parsed["w"]),
        use_mean=bool(int(parsed["m"])),
        std_coefficient=float(parsed["c"]),
        order=int(parsed["d"]),
        two_sided=bool(int(parsed["a"])),
    )


@dataclass
class MultiScaleNoBoomDetector:
    """Fuse nominal-rank evidence from level and first-difference branches."""

    feature_names: tuple[str, ...]
    level_config: MovingMeanDifferenceConfig
    difference_config: MovingMeanDifferenceConfig
    fusion: str = "mean"

    def __post_init__(self) -> None:
        if self.fusion not in {"max", "mean"}:
            raise ValueError("Multi-scale fusion must be max or mean")
        self.level_detector = MovingMeanDifferenceDetector(self.level_config)
        self.difference_detector = MovingMeanDifferenceDetector(
            self.difference_config
        )
        self.common_warmup = max(
            self.level_config.warmup_steps,
            self.difference_config.warmup_steps,
        )

    @property
    def selected_feature_names(self) -> tuple[str, ...]:
        return self.feature_names

    def _aligned_score(
        self, detector: MovingMeanDifferenceDetector, features: np.ndarray
    ) -> np.ndarray:
        offset = self.common_warmup - detector.config.warmup_steps
        return detector.score(features)[offset:]

    def _aligned_features(
        self, detector: MovingMeanDifferenceDetector, features: np.ndarray
    ) -> np.ndarray:
        offset = self.common_warmup - detector.config.warmup_steps
        return detector.feature_scores(features)[offset:]

    def fit(self, nominal_arrays: list[np.ndarray]) -> "MultiScaleNoBoomDetector":
        if not nominal_arrays:
            raise ValueError("Nominal arrays are required for multi-scale calibration")
        level_scores = [
            self._aligned_score(self.level_detector, values)
            for values in nominal_arrays
        ]
        difference_scores = [
            self._aligned_score(self.difference_detector, values)
            for values in nominal_arrays
        ]
        self.level_normalizer_ = EmpiricalRankNormalizer().fit(level_scores)
        self.difference_normalizer_ = EmpiricalRankNormalizer().fit(
            difference_scores
        )

        level_features = [
            self._aligned_features(self.level_detector, values)
            for values in nominal_arrays
        ]
        difference_features = [
            self._aligned_features(self.difference_detector, values)
            for values in nominal_arrays
        ]
        self.level_feature_normalizers_ = [
            EmpiricalRankNormalizer().fit([values[:, index] for values in level_features])
            for index in range(len(self.feature_names))
        ]
        self.difference_feature_normalizers_ = [
            EmpiricalRankNormalizer().fit(
                [values[:, index] for values in difference_features]
            )
            for index in range(len(self.feature_names))
        ]
        return self

    def _fuse(self, level: np.ndarray, difference: np.ndarray) -> np.ndarray:
        if level.shape != difference.shape:
            raise ValueError("Multi-scale evidence branches must align")
        if self.fusion == "max":
            return np.maximum(level, difference)
        return (level + difference) / 2.0

    def aligned_branch_scores(
        self, features: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return calibrated level and rate evidence on the shared timeline."""
        level = self.level_normalizer_.transform(
            self._aligned_score(self.level_detector, features)
        )
        difference = self.difference_normalizer_.transform(
            self._aligned_score(self.difference_detector, features)
        )
        return level, difference

    def aligned_score(self, features: np.ndarray) -> np.ndarray:
        level, difference = self.aligned_branch_scores(features)
        return self._fuse(level, difference)

    def score(self, features: np.ndarray) -> np.ndarray:
        aligned = self.aligned_score(features)
        return np.pad(aligned, (self.common_warmup, 0), constant_values=0.0)

    def aligned_feature_scores(self, features: np.ndarray) -> np.ndarray:
        level_raw = self._aligned_features(self.level_detector, features)
        difference_raw = self._aligned_features(
            self.difference_detector, features
        )
        level = np.column_stack(
            [
                normalizer.transform(level_raw[:, index])
                for index, normalizer in enumerate(
                    self.level_feature_normalizers_
                )
            ]
        )
        difference = np.column_stack(
            [
                normalizer.transform(difference_raw[:, index])
                for index, normalizer in enumerate(
                    self.difference_feature_normalizers_
                )
            ]
        )
        return self._fuse(level, difference)

    def feature_scores(self, features: np.ndarray) -> np.ndarray:
        aligned = self.aligned_feature_scores(features)
        return np.pad(
            aligned,
            ((self.common_warmup, 0), (0, 0)),
            constant_values=0.0,
        )

    def metadata(self) -> dict:
        return {
            "family": "nominal-rank multi-scale threshold ensemble",
            "level_detector": self.level_config.metadata(),
            "difference_detector": self.difference_config.metadata(),
            "fusion": self.fusion,
            "common_warmup_steps": self.common_warmup,
            "features": list(self.feature_names),
        }
