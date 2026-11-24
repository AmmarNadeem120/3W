"""Tests for causal supervised feature engineering.

AI assistance: OpenAI Codex generated these tests on November 23, 2026.
"""

import numpy as np

from process_sentinel.features import CausalFeatureBuilder


def test_feature_builder_never_uses_future_values() -> None:
    rng = np.random.default_rng(387)
    nominal = rng.normal(size=(80, 4))
    builder = CausalFeatureBuilder(("a", "b", "c", "d"), lags=(1, 5)).fit(
        [nominal]
    )
    sensors = rng.normal(size=(40, 4))
    score = rng.random(40)

    full = builder.transform(sensors, {"base": score})
    prefix = builder.transform(sensors[:25], {"base": score[:25]})

    assert np.allclose(full[:25], prefix)


def test_feature_builder_removes_constant_sensor_and_adds_dynamics() -> None:
    nominal = np.column_stack(
        [np.arange(50), np.ones(50), np.arange(50, dtype=float) ** 2]
    )
    builder = CausalFeatureBuilder(("a", "constant", "b"), lags=(1,)).fit(
        [nominal]
    )
    transformed = builder.transform(nominal, {"detector": np.arange(50)})

    assert builder.selected_feature_names == ("a", "b")
    assert transformed.shape[1] == 2 + 2 + 4 + 1
