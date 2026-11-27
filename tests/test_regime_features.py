"""Tests for nominal operating-regime feature standardization."""

import numpy as np

from process_sentinel.features import RegimeStageStandardizer


def test_regime_standardization_removes_known_stage_offsets() -> None:
    nominal = np.column_stack(
        [np.r_[np.arange(5.0), 100 + np.arange(5.0)], np.ones(10)]
    )
    standardizer = RegimeStageStandardizer(
        stage_width_steps=5, minimum_group_size=3
    ).fit([nominal], ["a"])

    transformed = standardizer.transform(nominal, "a")

    assert np.max(np.abs(np.median(transformed[:5], axis=0))) < 1e-6
    assert np.max(np.abs(np.median(transformed[5:], axis=0))) < 1e-6


def test_unseen_regime_uses_global_elapsed_stage_template() -> None:
    nominal = np.column_stack([np.arange(10.0), 10 + np.arange(10.0)])
    standardizer = RegimeStageStandardizer(
        stage_width_steps=5, minimum_group_size=3
    ).fit([nominal], ["seen"])

    transformed = standardizer.transform(nominal, "unseen")

    assert np.all(np.isfinite(transformed))
    assert transformed.shape == nominal.shape
