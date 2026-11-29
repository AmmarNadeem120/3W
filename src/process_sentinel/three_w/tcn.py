"""Causal dual-scale Temporal Convolutional Network for 3W windows."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset


@dataclass(frozen=True)
class TCNArchitecture:
    """Structural choices for the flagship and its controlled ablations."""

    sensor_count: int
    context_length: int = 180
    prediction_horizon: int = 1
    channels: tuple[int, ...] = (32, 32, 32, 32)
    kernel_size: int = 3
    dilations: tuple[int, ...] = (1, 2, 4, 8)
    dropout: float = 0.1
    use_derivative_information: bool = True
    use_dilations: bool = True

    def validate(self) -> None:
        if self.sensor_count < 1 or self.context_length < 2:
            raise ValueError("Positive sensors and at least two context steps are required")
        if self.prediction_horizon < 1 or self.kernel_size < 2:
            raise ValueError("Positive horizon and a convolutional kernel are required")
        if not self.channels or len(self.channels) != len(self.dilations):
            raise ValueError("Every TCN block requires one channel width and dilation")
        if any(width < 1 for width in self.channels):
            raise ValueError("TCN channel widths must be positive")
        if any(dilation < 1 for dilation in self.dilations):
            raise ValueError("TCN dilations must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("Dropout must be in [0, 1)")

    @property
    def effective_dilations(self) -> tuple[int, ...]:
        return self.dilations if self.use_dilations else (1,) * len(self.dilations)

    @property
    def receptive_field(self) -> int:
        """Maximum history covered by two convolutions in every block."""
        return 1 + 2 * (self.kernel_size - 1) * sum(self.effective_dilations)

    def ablation(self, *, derivative: bool, dilation: bool) -> "TCNArchitecture":
        """Create one cell of the predeclared two-factor ablation."""
        return replace(
            self,
            use_derivative_information=derivative,
            use_dilations=dilation,
        )


class ForecastWindowDataset(Dataset):
    """Strictly past contexts paired with strictly future sensor targets."""

    def __init__(
        self,
        arrays: list[np.ndarray],
        context_length: int,
        prediction_horizon: int,
        stride: int = 1,
    ):
        if not arrays or stride < 1:
            raise ValueError("Arrays and a positive stride are required")
        if any(array.ndim != 2 for array in arrays):
            raise ValueError("Each run must be a time-by-sensor matrix")
        if len({array.shape[1] for array in arrays}) != 1:
            raise ValueError("Runs must share one sensor schema")
        self.arrays = arrays
        self.context_length = context_length
        self.prediction_horizon = prediction_horizon
        self.stride = stride
        self.index: list[tuple[int, int]] = []
        for run_index, array in enumerate(arrays):
            stop = len(array) - context_length - prediction_horizon + 1
            self.index.extend(
                (run_index, start) for start in range(0, max(0, stop), stride)
            )

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        run_index, start = self.index[index]
        target = start + self.context_length
        values = self.arrays[run_index]
        return (
            torch.as_tensor(values[start:target], dtype=torch.float32),
            torch.as_tensor(
                values[target : target + self.prediction_horizon],
                dtype=torch.float32,
            ),
        )


class CausalConv1d(nn.Module):
    """A convolution whose output at time t uses no value after t."""

    def __init__(
        self, in_channels: int, out_channels: int, kernel_size: int, dilation: int
    ):
        super().__init__()
        self.left_padding = (kernel_size - 1) * dilation
        self.convolution = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.convolution(F.pad(values, (self.left_padding, 0)))


class TemporalResidualBlock(nn.Module):
    """Two causal convolutions plus a shape-matched residual connection."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ):
        super().__init__()
        self.first = CausalConv1d(
            in_channels, out_channels, kernel_size, dilation
        )
        self.second = CausalConv1d(
            out_channels, out_channels, kernel_size, dilation
        )
        self.dropout = nn.Dropout(dropout)
        self.residual = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv1d(in_channels, out_channels, kernel_size=1)
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        hidden = self.dropout(F.gelu(self.first(values)))
        hidden = self.dropout(F.gelu(self.second(hidden)))
        return F.gelu(hidden + self.residual(values))


class TemporalEncoder(nn.Module):
    def __init__(self, input_channels: int, architecture: TCNArchitecture):
        super().__init__()
        blocks = []
        width = input_channels
        for output, dilation in zip(
            architecture.channels, architecture.effective_dilations
        ):
            blocks.append(
                TemporalResidualBlock(
                    width,
                    output,
                    architecture.kernel_size,
                    dilation,
                    architecture.dropout,
                )
            )
            width = output
        self.blocks = nn.ModuleList(blocks)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            values = block(values)
        return values


class DualScaleTCN(nn.Module):
    """Forecast future sensors from raw levels and causal first differences."""

    def __init__(self, architecture: TCNArchitecture):
        super().__init__()
        architecture.validate()
        self.architecture = architecture
        self.level_encoder = TemporalEncoder(
            architecture.sensor_count, architecture
        )
        self.derivative_encoder = TemporalEncoder(
            architecture.sensor_count, architecture
        )
        self.head = nn.Linear(
            2 * architecture.channels[-1],
            architecture.prediction_horizon * architecture.sensor_count,
        )

    @staticmethod
    def first_difference(context: torch.Tensor) -> torch.Tensor:
        differences = torch.zeros_like(context)
        differences[:, 1:] = context[:, 1:] - context[:, :-1]
        return differences

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        if context.ndim != 3 or context.shape[-1] != self.architecture.sensor_count:
            raise ValueError("Expected a batch-by-time-by-sensor context tensor")
        levels = context.transpose(1, 2)
        differences = self.first_difference(context).transpose(1, 2)
        level_state = self.level_encoder(levels)[:, :, -1]
        derivative_state = self.derivative_encoder(differences)[:, :, -1]
        if not self.architecture.use_derivative_information:
            # Preserve architecture and parameter count while removing the
            # derivative component's information from the full system.
            derivative_state = torch.zeros_like(derivative_state)
        prediction_delta = self.head(
            torch.cat((level_state, derivative_state), dim=1)
        ).view(
            len(context),
            self.architecture.prediction_horizon,
            self.architecture.sensor_count,
        )
        return context[:, -1:, :] + prediction_delta
