"""Tests for PCA reconstruction anomaly scoring.

AI assistance: OpenAI Codex generated these tests on November 23, 2026.
"""

import numpy as np

from process_sentinel.models import PCAReconstructionDetector


def test_pca_detects_an_off_subspace_observation() -> None:
    rng = np.random.default_rng(387)
    latent = rng.normal(size=1000)
    normal = np.column_stack(
        [
            latent,
            latent + rng.normal(scale=0.02, size=1000),
            -latent + rng.normal(scale=0.02, size=1000),
            0.5 * latent + rng.normal(scale=0.02, size=1000),
        ]
    )
    detector = PCAReconstructionDetector(
        ("a", "b", "c", "d"), explained_variance_target=0.95
    ).fit([normal])

    in_subspace = np.asarray([[1.0, 1.0, -1.0, 0.5]])
    off_subspace = np.asarray([[1.0, -4.0, -1.0, 0.5]])

    assert detector.pca_.n_components_ < 4
    assert detector.score(off_subspace)[0] > detector.score(in_subspace)[0]


def test_pca_score_is_sum_of_sensor_residual_contributions() -> None:
    rng = np.random.default_rng(685)
    latent = rng.normal(size=600)
    normal = np.column_stack([latent, latent * 2.0, np.ones(600), -latent])
    detector = PCAReconstructionDetector(
        ("a", "b", "constant", "c"), explained_variance_target=0.90
    ).fit([normal])
    sample = np.asarray([[2.0, -2.0, 1.0, -2.0]])

    contributions = detector.feature_scores(sample)

    assert detector.selected_feature_names == ("a", "b", "c")
    assert detector.score(sample)[0] == np.sum(contributions[0])
    assert detector.metadata()["excluded_constant_features"] == ["constant"]
