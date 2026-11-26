"""NoBOOM's moving-mean deviation baseline.

The implementation follows the public ``wagner-d/noboom`` detector and the
configuration grid in Appendix F of the NoBOOM paper.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class MovingMeanDifferenceConfig:
    """One configuration from the published NoBOOM threshold grid."""

    window_size: int
    use_mean: bool
    std_coefficient: float
    order: int
    two_sided: bool

    def validate(self) -> None:
        if self.window_size < 2:
            raise ValueError("Window size must be at least two")
        if self.std_coefficient < 0:
            raise ValueError("Standard-deviation coefficient must be nonnegative")
        if self.order not in {0, 1}:
            raise ValueError("The published grid uses only raw values or first differences")

    @property
    def warmup_steps(self) -> int:
        return self.order + self.window_size - 1

    @property
    def name(self) -> str:
        return (
            f"w{self.window_size}_m{int(self.use_mean)}_c{self.std_coefficient:g}"
            f"_d{self.order}_a{int(self.two_sided)}"
        )

    def metadata(self) -> dict:
        return {"name": self.name, **asdict(self)}


class MovingMeanDifferenceDetector:
    """Score local deviations using NoBOOM's public baseline equation."""

    def __init__(self, config: MovingMeanDifferenceConfig):
        config.validate()
        self.config = config

    def feature_scores(self, features: np.ndarray) -> np.ndarray:
        values = np.asarray(features, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] < 1:
            raise ValueError("Features must be a nonempty time-by-sensor matrix")
        if self.config.order:
            values = values[1:] - values[:-1]
        if self.config.two_sided:
            values = np.abs(values)
        window = self.config.window_size
        if len(values) < window:
            return np.empty((0, values.shape[1]), dtype=np.float64)

        prefix = np.vstack(
            [np.zeros((1, values.shape[1]), dtype=np.float64), np.cumsum(values, axis=0)]
        )
        squared_prefix = np.vstack(
            [
                np.zeros((1, values.shape[1]), dtype=np.float64),
                np.cumsum(values * values, axis=0),
            ]
        )
        totals = prefix[window:] - prefix[:-window]
        squared_totals = squared_prefix[window:] - squared_prefix[:-window]
        means = totals / window
        variance = (squared_totals - totals * totals / window) / (window - 1)
        standard_deviations = np.sqrt(np.maximum(variance, 0.0))
        reference = self.config.std_coefficient * standard_deviations
        if self.config.use_mean:
            reference = reference + means
        return values[window - 1 :] - reference

    def score(self, features: np.ndarray) -> np.ndarray:
        """Return the largest published deviation score across sensors."""
        feature_scores = self.feature_scores(features)
        if not len(feature_scores):
            return np.empty(0, dtype=np.float64)
        return np.max(feature_scores, axis=1)
