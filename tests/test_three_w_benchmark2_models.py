"""Regression checks for forecast causality and ensemble fit-only scaling.

AI assistance: OpenAI Codex drafted these regression tests.
"""

import numpy as np
import pandas as pd
import pytest
import torch

from process_sentinel.three_w.benchmark2_comparison import scaled_windows

from process_sentinel.three_w.benchmark2_models import (
    CausalTransformer,
    ComparisonSettings,
    StackedLSTM,
    equal_weight_ensemble,
    pca_window_scores,
)
from process_sentinel.three_w.sampling import BenchmarkSamples
from process_sentinel.three_w.schema import SENSOR_COLUMNS


@pytest.mark.parametrize("architecture", ["transformer", "lstm"])
def test_forecast_cannot_use_future_observations(architecture: str) -> None:
    torch.manual_seed(1)
    settings = ComparisonSettings(
        seed=1, training_epochs=1, learning_rate=0.003, weight_decay=0.0001,
        hidden_width=8, denoising_noise_std=0.1, denoising_batch_size=16,
        forecast_batch_size=2, forecast_dropout=0.1, transformer_heads=2, lstm_layers=2,
    )
    if architecture == "transformer":
        model = CausalTransformer(3, 20, settings).eval()
    else:
        model = StackedLSTM(3, settings).eval()
    original = torch.randn(2, 20, 3)
    changed = original.clone()
    changed[:, 11:] += 10

    with torch.inference_mode():
        first = model(original)
        second = model(changed)

    assert first.shape == original.shape
    torch.testing.assert_close(first[:, :11], second[:, :11])
    assert not torch.allclose(first[:, 11:], second[:, 11:])


def test_ensemble_scales_with_training_scores_only() -> None:
    train = [np.array([1.0, 2.0]), np.array([20.0, 10.0])]
    test = [np.array([6.0]), np.array([10.0])]
    combined_train, combined_test = equal_weight_ensemble(train, test)

    np.testing.assert_allclose(combined_train, [0.75, 0.75])
    np.testing.assert_allclose(combined_test, [1.75])


def test_fixed_comparison_ignores_numerically_constant_pressure() -> None:
    frame = pd.DataFrame(0.0, index=range(180), columns=list(SENSOR_COLUMNS))
    frame["id"] = 0
    frame["P-PDG"] = -1.180116e42
    frame["T-TPT"] = np.arange(180, dtype=float)
    test_frame = frame.copy()
    test_frame["P-PDG"] = 1e42
    test_frame["T-TPT"] += 10
    samples = BenchmarkSamples(
        train_long=frame, train_labels=np.array([0]), train_metadata=(),
        test_long=test_frame, test_labels=np.array([1]), test_metadata=(),
    )

    train, test, sensors = scaled_windows(samples)

    assert sensors == ("T-TPT",)
    assert train.shape == test.shape == (1, 180, 1)
    np.testing.assert_allclose(train.mean(), 0, atol=1e-14)
    assert test.mean() > 0


def test_pca_reconstructs_single_sensor_from_the_training_mean() -> None:
    train = np.array([[[0.0], [2.0]]])
    test = np.array([[[4.0], [4.0]]])

    train_score, test_score, explained, _ = pca_window_scores(train, test)

    np.testing.assert_allclose(train_score, [1.0])
    np.testing.assert_allclose(test_score, [9.0])
    assert explained == []
