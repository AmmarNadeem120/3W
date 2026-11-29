"""Architecture and causality tests for the planned 3W flagship."""

import numpy as np
import torch

from process_sentinel.three_w.tcn import (
    CausalConv1d,
    DualScaleTCN,
    ForecastWindowDataset,
    TCNArchitecture,
)


def _architecture() -> TCNArchitecture:
    return TCNArchitecture(
        sensor_count=8,
        context_length=16,
        prediction_horizon=2,
        channels=(8, 8, 8),
        kernel_size=3,
        dilations=(1, 2, 4),
        dropout=0.0,
    )


def test_forecast_windows_never_put_targets_in_context() -> None:
    values = np.arange(120, dtype=np.float32).reshape(30, 4)
    dataset = ForecastWindowDataset([values], 10, 3)

    context, target = dataset[5]

    assert np.array_equal(context.numpy(), values[5:15])
    assert np.array_equal(target.numpy(), values[15:18])


def test_causal_convolution_does_not_change_past_outputs() -> None:
    torch.manual_seed(387)
    layer = CausalConv1d(3, 5, kernel_size=3, dilation=2).eval()
    values = torch.randn(2, 3, 20)
    modified = values.clone()
    modified[:, :, 11:] += 100.0

    original = layer(values)
    changed = layer(modified)

    assert torch.allclose(original[:, :, :11], changed[:, :, :11])
    assert not torch.allclose(original[:, :, 11:], changed[:, :, 11:])


def test_ablation_cells_preserve_parameter_budget_and_output_shape() -> None:
    base = _architecture()
    models = [
        DualScaleTCN(base.ablation(derivative=derivative, dilation=dilation))
        for derivative in (False, True)
        for dilation in (False, True)
    ]
    parameter_counts = {
        sum(parameter.numel() for parameter in model.parameters()) for model in models
    }
    outputs = [model(torch.randn(3, 16, 8)) for model in models]

    assert parameter_counts == {next(iter(parameter_counts))}
    assert all(output.shape == (3, 2, 8) for output in outputs)
    assert base.receptive_field == 29
    assert base.ablation(derivative=True, dilation=False).receptive_field == 13
