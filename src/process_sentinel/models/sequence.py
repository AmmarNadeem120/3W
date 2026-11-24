"""Nominal-only multi-horizon LSTM and causal TCN predictors.

AI assistance: OpenAI Codex adapted the initial implementation on November
24, 2026 from the MIT-licensed TimeSeAD sequence predictors at revision
bb8efa9ce17f9cfb0bab77df08c32d986de8429e.
"""

from __future__ import annotations

import bisect
from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
from sklearn.covariance import LedoitWolf
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .temporal import TemporalPreprocessor, resolve_device


@dataclass(frozen=True)
class SequenceArchitecture:
    family: str
    context_length: int
    prediction_horizon: int
    hidden_dims: tuple[int, ...] = ()
    filters: tuple[int, ...] = ()
    kernel_size: int = 3
    dilations: tuple[int, ...] = ()
    dropout: float = 0.0
    residual_prediction: bool = False

    def validate(self, input_dim: int) -> None:
        if self.family not in {"lstm", "tcn"}:
            raise ValueError("Sequence family must be lstm or tcn")
        if self.context_length < 2 or self.prediction_horizon < 1:
            raise ValueError("Context and prediction horizon must be positive")
        if input_dim < 2 or not 0.0 <= self.dropout < 1.0:
            raise ValueError("Invalid input width or dropout")
        if self.family == "lstm" and (
            not self.hidden_dims or any(width < 2 for width in self.hidden_dims)
        ):
            raise ValueError("LSTM requires positive hidden dimensions")
        if self.family == "tcn" and (
            not self.filters
            or len(self.filters) != len(self.dilations)
            or any(width < 2 for width in self.filters)
            or self.kernel_size < 2
        ):
            raise ValueError("TCN filters, kernels, and dilations are invalid")


@dataclass(frozen=True)
class SequenceTrainingSettings:
    seed: int
    batch_size: int
    max_epochs: int
    learning_rate: float
    weight_decay: float
    training_stride: int
    validation_stride: int
    early_stopping_patience: int
    early_stopping_min_delta: float
    scheduler_patience: int
    scheduler_factor: float
    gradient_clip_norm: float
    device: str
    mixed_precision: bool


class MultiHorizonWindowDataset(Dataset):
    """Past context paired with several strictly future sensor vectors."""

    def __init__(
        self,
        arrays: list[np.ndarray],
        context_length: int,
        prediction_horizon: int,
        stride: int = 1,
    ):
        if not arrays or stride < 1:
            raise ValueError("Window data and positive stride are required")
        if any(array.ndim != 2 for array in arrays):
            raise ValueError("Every window run must be a matrix")
        self.arrays = arrays
        self.context_length = context_length
        self.prediction_horizon = prediction_horizon
        self.stride = stride
        self.window_counts = [
            max(0, (len(array) - context_length - prediction_horizon) // stride + 1)
            for array in arrays
        ]
        self.cumulative = np.cumsum(self.window_counts).tolist()

    def __len__(self) -> int:
        return self.cumulative[-1] if self.cumulative else 0

    def locate(self, index: int) -> tuple[int, int, int]:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        run = bisect.bisect_right(self.cumulative, index)
        prior = 0 if run == 0 else self.cumulative[run - 1]
        start = (index - prior) * self.stride
        target = start + self.context_length
        return run, start, target

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        run, start, target = self.locate(index)
        values = self.arrays[run]
        return (
            torch.from_numpy(values[start:target]),
            torch.from_numpy(values[target : target + self.prediction_horizon]),
        )


class MultiHorizonLSTM(nn.Module):
    """TimeSeAD/Malhotra-style stacked LSTM future predictor."""

    def __init__(self, input_dim: int, architecture: SequenceArchitecture):
        super().__init__()
        architecture.validate(input_dim)
        self.input_dim = input_dim
        self.architecture = architecture
        layers = []
        width = input_dim
        for hidden in architecture.hidden_dims:
            layers.append(nn.LSTM(width, hidden, batch_first=True))
            width = hidden
        self.layers = nn.ModuleList(layers)
        self.dropout = nn.Dropout(architecture.dropout)
        self.head = nn.Linear(
            width, architecture.prediction_horizon * input_dim
        )

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        values = context
        for layer in self.layers:
            values, _ = layer(values)
            values = self.dropout(values)
        prediction = self.head(values[:, -1]).view(
            len(context), self.architecture.prediction_horizon, self.input_dim
        )
        if self.architecture.residual_prediction:
            prediction = context[:, -1, None, :] + prediction
        return prediction


class _CausalConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel: int, dilation: int):
        super().__init__()
        self.left_padding = (kernel - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel, dilation=dilation
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(values, (self.left_padding, 0)))


class MultiHorizonTCN(nn.Module):
    """Dilated causal TCN predictor adapted from TimeSeAD's TCN-S2S-P."""

    def __init__(self, input_dim: int, architecture: SequenceArchitecture):
        super().__init__()
        architecture.validate(input_dim)
        self.input_dim = input_dim
        self.architecture = architecture
        layers = []
        width = input_dim
        for filters, dilation in zip(architecture.filters, architecture.dilations):
            layers.append(_CausalConv(width, filters, architecture.kernel_size, dilation))
            width = filters
        self.layers = nn.ModuleList(layers)
        self.dropout = nn.Dropout(architecture.dropout)
        self.head = nn.Linear(
            sum(architecture.filters[-3:]),
            architecture.prediction_horizon * input_dim,
        )

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        values = context.transpose(1, 2)
        outputs = []
        for index, layer in enumerate(self.layers):
            values = self.dropout(F.gelu(layer(values)))
            if index >= len(self.layers) - 3:
                outputs.append(values[:, :, -1])
        prediction = self.head(torch.cat(outputs, dim=1)).view(
            len(context), self.architecture.prediction_horizon, self.input_dim
        )
        if self.architecture.residual_prediction:
            prediction = context[:, -1, None, :] + prediction
        return prediction


def build_sequence_model(
    input_dim: int, architecture: SequenceArchitecture
) -> nn.Module:
    if architecture.family == "lstm":
        return MultiHorizonLSTM(input_dim, architecture)
    return MultiHorizonTCN(input_dim, architecture)


@dataclass
class TrainedSequenceModel:
    model: nn.Module
    preprocessor: TemporalPreprocessor
    architecture: SequenceArchitecture
    settings: SequenceTrainingSettings
    history: list[dict[str, float]]
    best_epoch: int
    best_validation_loss: float
    stopped_early: bool
    device: str
    mixed_precision_used: bool


def _autocast(device: torch.device, enabled: bool):
    return torch.amp.autocast(device_type=device.type, enabled=enabled)


def _validation_loss(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_enabled: bool,
) -> float:
    model.eval()
    total = 0.0
    rows = 0
    with torch.no_grad():
        for context, target in loader:
            context = context.to(device)
            target = target.to(device)
            with _autocast(device, amp_enabled):
                loss = F.mse_loss(model(context), target)
            total += float(loss) * len(context)
            rows += len(context)
    return total / max(rows, 1)


def train_sequence_model(
    train_arrays: list[np.ndarray],
    validation_arrays: list[np.ndarray],
    feature_names: tuple[str, ...],
    architecture: SequenceArchitecture,
    settings: SequenceTrainingSettings,
) -> TrainedSequenceModel:
    """Train one run-balanced nominal sequence predictor."""
    torch.manual_seed(settings.seed)
    np.random.seed(settings.seed)
    device = resolve_device(settings.device)
    amp_enabled = settings.mixed_precision and device.type == "cuda"
    preprocessor = TemporalPreprocessor(feature_names).fit(train_arrays)
    train = [preprocessor.transform(array) for array in train_arrays]
    validation = [preprocessor.transform(array) for array in validation_arrays]
    training_dataset = MultiHorizonWindowDataset(
        train,
        architecture.context_length,
        architecture.prediction_horizon,
        settings.training_stride,
    )
    validation_dataset = MultiHorizonWindowDataset(
        validation,
        architecture.context_length,
        architecture.prediction_horizon,
        settings.validation_stride,
    )
    if not len(training_dataset) or not len(validation_dataset):
        raise ValueError("Sequence datasets contain no complete windows")
    weights = np.concatenate(
        [
            np.full(count, 1.0 / max(count, 1))
            for count in training_dataset.window_counts
            if count
        ]
    )
    sampler = WeightedRandomSampler(
        torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(training_dataset),
        replacement=True,
        generator=torch.Generator().manual_seed(settings.seed + 1),
    )
    train_loader = DataLoader(
        training_dataset,
        batch_size=settings.batch_size,
        sampler=sampler,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=settings.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    model = build_sequence_model(
        len(preprocessor.selected_feature_names), architecture
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=settings.learning_rate,
        weight_decay=settings.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=settings.scheduler_factor,
        patience=settings.scheduler_patience,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    best_state = deepcopy(model.state_dict())
    best_validation = float("inf")
    best_epoch = 0
    without_improvement = 0
    stopped_early = False
    history = []
    for epoch in range(1, settings.max_epochs + 1):
        model.train()
        total = 0.0
        rows = 0
        for context, target in train_loader:
            context = context.to(device, non_blocking=device.type == "cuda")
            target = target.to(device, non_blocking=device.type == "cuda")
            optimizer.zero_grad(set_to_none=True)
            with _autocast(device, amp_enabled):
                loss = F.mse_loss(model(context), target)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            clip_grad_norm_(model.parameters(), settings.gradient_clip_norm)
            scaler.step(optimizer)
            scaler.update()
            total += float(loss.detach()) * len(context)
            rows += len(context)
        train_loss = total / max(rows, 1)
        validation_loss = _validation_loss(
            model, validation_loader, device, amp_enabled
        )
        scheduler.step(validation_loss)
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
            }
        )
        if validation_loss < best_validation - settings.early_stopping_min_delta:
            best_validation = validation_loss
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
            without_improvement = 0
        else:
            without_improvement += 1
        if without_improvement >= settings.early_stopping_patience:
            stopped_early = True
            break
    model.load_state_dict(best_state)
    model.eval()
    return TrainedSequenceModel(
        model=model,
        preprocessor=preprocessor,
        architecture=architecture,
        settings=settings,
        history=history,
        best_epoch=best_epoch,
        best_validation_loss=best_validation,
        stopped_early=stopped_early,
        device=device.type,
        mixed_precision_used=amp_enabled,
    )


class MultiHorizonSequenceDetector:
    """Covariance-aware detector over causally aligned forecast residuals."""

    def __init__(self, trained: TrainedSequenceModel, batch_size: int = 2048):
        self.trained = trained
        self.batch_size = batch_size
        self.device = torch.device(trained.device)

    @property
    def selected_feature_names(self) -> tuple[str, ...]:
        return self.trained.preprocessor.selected_feature_names

    @property
    def warmup_steps(self) -> int:
        architecture = self.trained.architecture
        return architecture.context_length + architecture.prediction_horizon - 1

    def residual_vectors(self, features: np.ndarray) -> np.ndarray:
        transformed = self.trained.preprocessor.transform(features)
        architecture = self.trained.architecture
        horizon = architecture.prediction_horizon
        width = transformed.shape[1]
        residuals = np.zeros((len(transformed), horizon, width), dtype=np.float32)
        if len(transformed) < architecture.context_length + horizon:
            return residuals.reshape(len(transformed), -1)
        dataset = MultiHorizonWindowDataset(
            [transformed], architecture.context_length, horizon, stride=1
        )
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=self.device.type == "cuda",
        )
        origin = 0
        self.trained.model.eval()
        with torch.no_grad():
            for context, target in loader:
                context = context.to(self.device, non_blocking=self.device.type == "cuda")
                target = target.to(self.device, non_blocking=self.device.type == "cuda")
                with _autocast(self.device, self.trained.mixed_precision_used):
                    prediction = self.trained.model(context)
                errors = (target - prediction).float().cpu().numpy()
                for row in range(len(errors)):
                    start = origin + row + architecture.context_length
                    for step in range(horizon):
                        residuals[start + step, step] = errors[row, step]
                origin += len(errors)
        return residuals.reshape(len(transformed), horizon * width)

    def fit_residual_distribution(
        self, nominal_arrays: list[np.ndarray]
    ) -> "MultiHorizonSequenceDetector":
        values = np.vstack(
            [self.residual_vectors(array)[self.warmup_steps :] for array in nominal_arrays]
        )
        if not len(values):
            raise ValueError("Nominal residual vectors are required")
        self.residual_model_ = LedoitWolf().fit(values)
        diagonal = np.maximum(np.diag(self.residual_model_.covariance_), 1e-8)
        self.residual_scales_ = np.sqrt(diagonal).reshape(
            self.trained.architecture.prediction_horizon, -1
        )
        return self

    def score(self, features: np.ndarray) -> np.ndarray:
        residuals = self.residual_vectors(features)
        scores = np.full(len(residuals), -1.0, dtype=np.float64)
        if len(residuals) > self.warmup_steps:
            scores[self.warmup_steps :] = self.residual_model_.mahalanobis(
                residuals[self.warmup_steps :]
            )
        return scores

    def feature_scores(self, features: np.ndarray) -> np.ndarray:
        architecture = self.trained.architecture
        residuals = self.residual_vectors(features).reshape(
            len(features), architecture.prediction_horizon, -1
        )
        standardized = residuals / self.residual_scales_[None, :, :]
        contributions = np.mean(standardized**2, axis=1)
        contributions[: self.warmup_steps] = 0.0
        return contributions.astype(np.float32, copy=False)

    def metadata(self) -> dict[str, Any]:
        model = self.trained.model
        return {
            "family": f"multi_horizon_{self.trained.architecture.family}_prediction",
            "architecture": asdict(self.trained.architecture),
            "training_settings": asdict(self.trained.settings),
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "best_epoch": self.trained.best_epoch,
            "best_validation_loss": self.trained.best_validation_loss,
            "stopped_early": self.trained.stopped_early,
            "device": self.trained.device,
            "mixed_precision_used": self.trained.mixed_precision_used,
            "warmup_steps": self.warmup_steps,
            "score": "Ledoit-Wolf Mahalanobis distance of aligned multi-horizon residuals",
            "preprocessor": self.trained.preprocessor.metadata(),
            "residual_mean": self.residual_model_.location_.tolist(),
            "residual_covariance": self.residual_model_.covariance_.tolist(),
            "residual_precision": self.residual_model_.precision_.tolist(),
        }

    def state_dict_cpu(self) -> dict[str, torch.Tensor]:
        return {
            name: values.detach().cpu()
            for name, values in self.trained.model.state_dict().items()
        }
