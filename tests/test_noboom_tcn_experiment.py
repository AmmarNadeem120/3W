"""Tests for the official-protocol NoBOOM TCN challenger."""

from types import SimpleNamespace

import numpy as np

from process_sentinel.experiments.noboom_tcn import (
    _best_published_reference,
    _chronological_split,
    _residual_calibration_arrays,
)


def test_chronological_split_preserves_every_nominal_run() -> None:
    runs = [
        SimpleNamespace(features=np.arange(40, dtype=float).reshape(10, 4)),
        SimpleNamespace(features=np.arange(44, dtype=float).reshape(11, 4)),
    ]

    training, validation = _chronological_split(runs, 0.75)

    assert [len(values) for values in training] == [8, 9]
    assert [len(values) for values in validation] == [2, 2]
    np.testing.assert_array_equal(training[0][-1], runs[0].features[7])
    np.testing.assert_array_equal(validation[0][0], runs[0].features[8])


def test_best_published_reference_uses_favorable_direction_per_metric() -> None:
    methods = {
        "a": {
            "normalized_alarm": 0.2,
            "event_recall": 0.3,
            "average_alarm_frequency": 2.0,
            "early_detection_frequency": 0.1,
            "late_detection_frequency": 0.4,
        },
        "b": {
            "normalized_alarm": 0.1,
            "event_recall": 0.2,
            "average_alarm_frequency": 1.0,
            "early_detection_frequency": 0.4,
            "late_detection_frequency": 0.2,
        },
    }

    best = _best_published_reference(methods)

    assert best == {
        "normalized_alarm": 0.2,
        "event_recall": 0.3,
        "average_alarm_frequency": 1.0,
        "early_detection_frequency": 0.4,
        "late_detection_frequency": 0.2,
    }


def test_full_nominal_residual_calibration_restores_complete_trajectories() -> None:
    runs = [
        SimpleNamespace(features=np.arange(20, dtype=float).reshape(5, 4)),
        SimpleNamespace(features=np.arange(24, dtype=float).reshape(6, 4)),
    ]
    validation = [run.features[-2:] for run in runs]

    selected = _residual_calibration_arrays(
        "all_nominal_runs", runs, validation
    )

    assert [len(values) for values in selected] == [5, 6]
    assert _residual_calibration_arrays("validation_only", runs, validation) is validation
