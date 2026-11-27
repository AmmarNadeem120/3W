"""Tests for causal conditional-conformal score calibration."""

import numpy as np

from process_sentinel.evaluation import (
    ConditionalConformalCalibrator,
    ConditionalFeatureConformalCalibrator,
)


def test_conditioning_removes_operating_point_and_elapsed_stage_scale() -> None:
    calibrator = ConditionalConformalCalibrator(
        stage_width_steps=5, minimum_group_size=3
    ).fit(
        [
            np.r_[np.arange(5), 100 + np.arange(5)],
            np.r_[1000 + np.arange(5), 2000 + np.arange(5)],
        ],
        ["a", "b"],
    )

    ordinary_a = calibrator.transform(
        np.r_[np.arange(5), 100 + np.arange(5)], "a"
    )
    ordinary_b = calibrator.transform(
        np.r_[1000 + np.arange(5), 2000 + np.arange(5)], "b"
    )
    anomalous_values = np.r_[np.arange(5), 100 + np.arange(5)].astype(float)
    anomalous_values[[4, 9]] = [50.0, 500.0]
    anomalous_a = calibrator.transform(anomalous_values, "a")

    np.testing.assert_allclose(ordinary_a, ordinary_b)
    assert anomalous_a[4] > ordinary_a[4]
    assert anomalous_a[9] > ordinary_a[9]


def test_unseen_operating_point_uses_global_stage_fallback() -> None:
    calibrator = ConditionalConformalCalibrator(
        stage_width_steps=3, minimum_group_size=2
    ).fit([np.arange(6.0)], ["seen"])

    evidence = calibrator.transform(np.asarray([0.0, 2.0, 5.0]), "unseen")

    assert np.all(np.isfinite(evidence))
    assert evidence[-1] > evidence[0]


def test_feature_calibration_preserves_sensor_specific_anomaly_evidence() -> None:
    nominal = np.column_stack([np.arange(10.0), 100 + np.arange(10.0)])
    calibrator = ConditionalFeatureConformalCalibrator(
        stage_width_steps=10, minimum_group_size=5
    ).fit([nominal], ["a"])
    test = nominal.copy()
    test[-1, 0] = 1000.0

    evidence = calibrator.transform(test, "a")

    assert evidence[-1, 0] > evidence[-1, 1]
    assert evidence[-1, 0] > evidence[0, 0]
