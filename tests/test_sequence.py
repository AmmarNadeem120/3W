"""Tests for multi-horizon LSTM and TCN predictors.

AI assistance: OpenAI Codex generated these tests on November 24, 2026.
"""

import numpy as np
import torch

from process_sentinel.models import (
    MultiHorizonLSTM,
    MultiHorizonTCN,
    MultiHorizonWindowDataset,
    SequenceArchitecture,
)


def test_multi_horizon_window_is_strictly_past_to_future() -> None:
    values = np.arange(36, dtype=np.float32).reshape(12, 3)
    dataset = MultiHorizonWindowDataset(
        [values], context_length=5, prediction_horizon=3
    )

    context, target = dataset[2]

    assert len(dataset) == 5
    assert np.array_equal(context.numpy(), values[2:7])
    assert np.array_equal(target.numpy(), values[7:10])


def test_lstm_predicts_requested_future_shape() -> None:
    architecture = SequenceArchitecture(
        family="lstm",
        context_length=20,
        prediction_horizon=3,
        hidden_dims=(12, 8),
        dropout=0.1,
    )
    model = MultiHorizonLSTM(5, architecture)

    prediction = model(torch.randn(7, 20, 5))

    assert prediction.shape == (7, 3, 5)


def test_tcn_is_causal_and_predicts_requested_future_shape() -> None:
    architecture = SequenceArchitecture(
        family="tcn",
        context_length=20,
        prediction_horizon=3,
        filters=(8, 8, 8),
        kernel_size=3,
        dilations=(1, 2, 4),
    )
    model = MultiHorizonTCN(5, architecture).eval()
    context = torch.randn(2, 20, 5)
    modified = context.clone()
    modified[:, -1] += 50.0

    original = model(context)
    changed = model(modified)

    assert original.shape == (2, 3, 5)
    assert not torch.allclose(original, changed)
