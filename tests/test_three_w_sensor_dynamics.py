import numpy as np
import pandas as pd

from process_sentinel.three_w.sensor_dynamics import (
    FORECAST_ONLY,
    FULL,
    LEVEL_ONLY,
    PCA_ONLY,
    DynamicsAlarm,
    autoregression_rows,
    component_scores,
    cross_sensor_scores,
)


def test_autoregressive_target_is_one_step_ahead_without_crossing_windows():
    windows = np.array([np.arange(20), 100 + np.arange(20)])[:, :, None]
    context, target = autoregression_rows(windows)
    np.testing.assert_array_equal(context[:, 0, :], [[15, 1, 5, 15], [115, 1, 5, 15]])
    np.testing.assert_array_equal(target, np.ones((2, 4, 1)))
    windows[:, 16] = -999
    changed_context, changed_target = autoregression_rows(windows)
    np.testing.assert_array_equal(context[:, 0], changed_context[:, 0])
    assert not np.array_equal(target[:, 0], changed_target[:, 0])


def test_ablation_holds_threshold_and_distance_metric_fixed():
    components = pd.DataFrame({
        "level_9_euclidean": [0.2], "pca_9_euclidean": [0.4], "forecast_9_euclidean": [1.0],
    })
    variants = DynamicsAlarm(9, "euclidean", 0.05, 0.30, 1.0).ablations()
    for alarm in variants.values():
        assert (alarm.neighbors, alarm.metric, alarm.log_threshold) == (9, "euclidean", 1.0)
    np.testing.assert_allclose(
        [variants[key].scores(components)[0] for key in (LEVEL_ONLY, PCA_ONLY, FORECAST_ONLY, FULL)],
        [0.2, 0.21, 0.44, 0.45],
    )


def test_short_window_contributes_only_to_the_level_score():
    components = pd.DataFrame({
        "level_9_euclidean": [0.2], "pca_9_euclidean": [0.4], "forecast_9_euclidean": [1.0],
        "level30_9_euclidean": [1.0],
    })
    alarm = DynamicsAlarm(9, "euclidean", 0.05, 0.30, 1.0, 30, 0.25)
    assert np.isclose(alarm.scores(components)[0], 0.58)
    assert np.isclose(alarm.ablations()[LEVEL_ONLY].scores(components)[0], 0.4)


def test_cross_sensor_ridge_scores_a_broken_relationship():
    rng = np.random.default_rng(17)
    signal = rng.normal(size=(11, 180))
    windows = np.stack([signal, signal], axis=-1)
    windows[10, :, 1] += 5
    scores = cross_sensor_scores(windows[:9], windows[9:], 9, "euclidean")
    assert scores[1] > scores[0]
    np.testing.assert_array_equal(
        cross_sensor_scores(windows[:9, :, :1], windows[9:, :, :1], 9, "euclidean"), [0, 0],
    )


def test_cross_sensor_model_does_not_fit_pca(monkeypatch):
    def unexpected_pca(**kwargs):
        raise AssertionError("Cross-sensor ridge must bypass PCA")

    monkeypatch.setattr("process_sentinel.three_w.sensor_dynamics.PCA", unexpected_pca)
    windows = np.random.default_rng(2).normal(size=(11, 180, 2))
    components, _, _ = component_scores(
        windows[:9], windows[9:], ((9, "euclidean"),),
        suffix_lengths=(30,), relationship_view="cross_sensor",
    )
    assert "cross_sensor_9_euclidean" in components
    scores = DynamicsAlarm(9, "euclidean", 0.05, 0.15, 1.0, 30, 0.15).scores(
        components, relationship_view="cross_sensor",
    )
    assert np.isfinite(scores).all()

# AI assistance: OpenAI Codex contributed to this file. See ATTRIBUTION.md.
