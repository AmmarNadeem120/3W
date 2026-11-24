"""Tests for stage-aware residual calibration.

AI assistance: OpenAI Codex generated these tests on November 23, 2026.
"""

import numpy as np

from process_sentinel.evaluation import StageResidualCalibrator, aggregate_evidence


def test_stage_calibration_removes_nominal_batch_level_shift() -> None:
    normal = np.vstack([np.ones((50, 2)), np.full((50, 2), 100.0)])
    calibrator = StageResidualCalibrator(bins=2).fit([normal])
    evidence = calibrator.transform(normal)
    anomalous = normal.copy()
    anomalous[75, 0] = 1000.0

    assert np.allclose(evidence, 0.0)
    assert calibrator.transform(anomalous)[75, 0] > 0.0


def test_sensor_tail_aggregations_are_ordered() -> None:
    evidence = np.asarray([[0.0, 1.0, 2.0, 9.0]])

    mean = aggregate_evidence(evidence, "mean")[0]
    top3 = aggregate_evidence(evidence, "top3_mean")[0]
    maximum = aggregate_evidence(evidence, "max")[0]

    assert mean < top3 < maximum
