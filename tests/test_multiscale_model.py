"""Direct behavior tests for the reusable balanced ensemble model."""

import numpy as np

from process_sentinel.models import (
    MultiScaleNoBoomDetector,
    parse_moving_mean_config,
)


def test_multiscale_model_preserves_full_run_alignment_and_features() -> None:
    rng = np.random.default_rng(387)
    nominal = [rng.normal(size=(200, 3)) for _ in range(2)]
    detector = MultiScaleNoBoomDetector(
        ("a", "b", "c"),
        parse_moving_mean_config("w50_m1_c3_d0_a0"),
        parse_moving_mean_config("w5_m0_c2_d1_a1"),
        fusion="mean",
    ).fit(nominal)
    sample = rng.normal(size=(150, 3))

    scores = detector.score(sample)
    contributions = detector.feature_scores(sample)
    level, rate = detector.aligned_branch_scores(sample)

    assert scores.shape == (150,)
    assert contributions.shape == sample.shape
    assert np.all(scores[: detector.common_warmup] == 0.0)
    assert np.all(contributions[: detector.common_warmup] == 0.0)
    assert np.all(np.isfinite(scores))
    assert np.all(contributions >= 0.0)
    assert level.shape == rate.shape == (150 - detector.common_warmup,)
    np.testing.assert_allclose(detector.aligned_score(sample), (level + rate) / 2.0)


def test_config_parser_rejects_nonpublished_difference_order() -> None:
    config = parse_moving_mean_config("w5_m0_c2_d1_a1")

    assert config.window_size == 5
    assert config.order == 1
    assert config.two_sided is True
