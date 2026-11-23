"""Tests for classical anomaly-detector implementations.

AI assistance: OpenAI Codex generated these tests on November 23, 2026. The
student review status is pending a guided code walkthrough and sign-off before
submission.
"""

import numpy as np

from process_sentinel.experiments.baseline import _select_results
from process_sentinel.models import PCAReconstructionDetector, SensorZScoreDetector


def test_zscore_assigns_larger_score_to_extreme_sensor_value() -> None:
    rng = np.random.default_rng(387)
    normal = rng.normal(size=(500, 4))
    detector = SensorZScoreDetector(("a", "b", "c", "d")).fit([normal])

    normal_score = detector.score(np.zeros((1, 4)))[0]
    anomaly_score = detector.score(np.asarray([[8.0, 0.0, 0.0, 0.0]]))[0]

    assert anomaly_score > normal_score


def test_pca_reconstruction_detects_off_subspace_example() -> None:
    rng = np.random.default_rng(387)
    base = rng.normal(size=800)
    normal = np.column_stack(
        [base, base + rng.normal(scale=0.02, size=800), -base, 0.5 * base]
    )
    detector = PCAReconstructionDetector(
        ("a", "b", "c", "d"), explained_variance_target=0.95
    ).fit([normal])

    in_subspace = detector.score(np.asarray([[1.0, 1.0, -1.0, 0.5]]))[0]
    off_subspace = detector.score(np.asarray([[1.0, -4.0, -1.0, 0.5]]))[0]

    assert detector.pca_.n_components_ < 4
    assert off_subspace > in_subspace


def test_selection_reports_no_qualified_candidate_when_all_fail_fpr_gate() -> None:
    def result(validation_fpr: float, event_recall: float) -> dict:
        return {
            "validation_normal": {"point_false_positive_rate": validation_fpr},
            "development": {
                "event_recall": event_recall,
                "early_detection_frequency": 0.2,
                "average_precision": 0.3,
                "false_alarm_segments_per_10000_nominal": 10.0,
            },
        }

    leader, selected = _select_results(
        {"high_recall": result(0.05, 0.8), "lower_recall": result(0.03, 0.6)}
    )

    assert leader == "high_recall"
    assert selected is None
