"""Tests for controlled dual-scale component ablation."""

import numpy as np

from process_sentinel.experiments.noboom_ablation import _variant_scores


def test_variant_scores_remove_branches_without_changing_alignment() -> None:
    level = [np.asarray([1.0, 4.0]), np.asarray([2.0])]
    rate = [np.asarray([3.0, 2.0]), np.asarray([5.0])]

    mean_variants = _variant_scores(level, rate, "mean")
    max_variants = _variant_scores(level, rate, "max")

    np.testing.assert_allclose(mean_variants["full"][0], [2.0, 3.0])
    np.testing.assert_allclose(max_variants["full"][0], [3.0, 4.0])
    np.testing.assert_allclose(mean_variants["level_only"][0], [0.5, 2.0])
    np.testing.assert_allclose(mean_variants["rate_only"][0], [1.5, 1.0])
    np.testing.assert_allclose(max_variants["level_only"][0], level[0])
    np.testing.assert_allclose(max_variants["rate_only"][0], rate[0])
