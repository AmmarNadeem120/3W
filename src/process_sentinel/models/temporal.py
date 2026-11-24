"""Causal temporal Transformer for one-step process-state prediction.

AI assistance: OpenAI Codex generated the initial implementation on
November 23, 2026.
"""

from __future__ import annotations

import bisect
from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler


MIN_VARIANCE = 1e-12


def _matrix(arrays: list[np.ndarray]) -> np.ndarray:
    if not arrays:
        raise ValueError("At least one run is required")
    if any(array.ndim != 2 for array in arrays):
        raise ValueError("Every run must be two-dimensional")
    widths = {array.shape[1] for array in arrays}
    if len(widths) != 1:
        raise ValueError("Runs must share one feature schema")
    matrix = np.vstack(arrays).astype(np.float64, copy=False)
    if not np.all(np.isfinite(matrix)):
        raise ValueError("Features must be finite")
    return matrix


@dataclass(frozen=True)
class TemporalArchitecture:
    context_length: int
    d_model: int
    num_heads: int
    num_layers: int
    feedforward_dim: int
    dropout: float

    def validate(self, input_dim: int) -> None:
        if input_dim < 2:
            raise ValueError("Temporal model requires at least two features")
        if self.context_length < 2:
            raise ValueError("Context length must be at least two")
        if self.d_model < 4 or self.d_model % self.num_heads:
            raise ValueError("d_model must be divisible by num_heads")
        if self.num_layers < 1:
            raise ValueError("At least one Transformer layer is required")
        if self.feedforward_dim < self.d_model:
            raise ValueError("Feedforward width must be at least d_model")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("Dropout must be in [0, 1)")


@dataclass(frozen=True)
class TemporalTrainingSettings:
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


class TemporalPreprocessor:
    """Train-only constant-feature removal and standardization."""

    def __init__(
        self,
        feature_names: tuple[str, ...],
        minimum_variance: float = MIN_VARIANCE,
    ):
        self.feature_names = feature_names
        self.minimum_variance = minimum_variance

    def fit(self, arrays: list[np.ndarray]) -> "TemporalPreprocessor":
        matrix = _matrix(arrays)
        if matrix.shape[1] != len(self.feature_names):
            raise ValueError("Feature-name count does not match training data")
        self.feature_mask_ = np.var(matrix, axis=0) > self.minimum_variance
        if np.count_nonzero(self.feature_mask_) < 2:
            raise ValueError("At least two nonconstant features are required")
        self.scaler_ = StandardScaler().fit(matrix[:, self.feature_mask_])
        return self

    @property
    def selected_feature_names(self) -> tuple[str, ...]:
        return tuple(
            self.feature_names[index] for index in np.flatnonzero(self.feature_mask_)
        )

    def transform(self, values: np.ndarray) -> np.ndarray:
        return self.scaler_.transform(values[:, self.feature_mask_]).astype(
            np.float32, copy=False
        )

    def metadata(self) -> dict[str, Any]:
        excluded = np.flatnonzero(~self.feature_mask_)
        return {
            "feature_names": list(self.feature_names),
            "selected_features": list(self.selected_feature_names),
            "excluded_constant_features": [
                self.feature_names[index] for index in excluded
            ],
            "feature_mask": self.feature_mask_.tolist(),
            "training_means": self.scaler_.mean_.tolist(),
            "training_scales": self.scaler_.scale_.tolist(),
        }


class CausalWindowDataset(Dataset):
    """Map complete runs to past-only context and next-step target pairs."""

    def __init__(
        self,
        arrays: list[np.ndarray],
        context_length: int,
        stride: int = 1,
    ):
        if context_length < 2 or stride < 1:
            raise ValueError("Context and stride must be positive")
        if not arrays or any(array.ndim != 2 for array in arrays):
            raise ValueError("Window arrays must be a nonempty list of matrices")
        widths = {array.shape[1] for array in arrays}
        if len(widths) != 1:
            raise ValueError("Window arrays must share one feature width")
        self.arrays = arrays
        self.context_length = context_length
        self.stride = stride
        self.window_counts = [
            max(0, (len(array) - context_length + stride - 1) // stride)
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
        run_index = bisect.bisect_right(self.cumulative, index)
        prior = 0 if run_index == 0 else self.cumulative[run_index - 1]
        start = (index - prior) * self.stride
        target = start + self.context_length
        return run_index, start, target

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        run_index, start, target = self.locate(index)
        values = self.arrays[run_index]
        context = torch.from_numpy(values[start:target])
        next_state = torch.from_numpy(values[target])
        return context, next_state


class CausalTemporalTransformer(nn.Module):
    """Predict the next sensor state from an exclusively past context."""

    def __init__(self, input_dim: int, architecture: TemporalArchitecture):
        super().__init__()
        architecture.validate(input_dim)
        self.input_dim = input_dim
        self.architecture = architecture
        self.input_projection = nn.Linear(input_dim, architecture.d_model)
        self.position_embedding = nn.Parameter(
            torch.zeros(1, architecture.context_length, architecture.d_model)
        )
        nn.init.normal_(self.position_embedding, mean=0.0, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=architecture.d_model,
            nhead=architecture.num_heads,
            dim_feedforward=architecture.feedforward_dim,
            dropout=architecture.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=architecture.num_layers,
            norm=nn.LayerNorm(architecture.d_model),
            enable_nested_tensor=False,
        )
        self.output_head = nn.Sequential(
            nn.LayerNorm(architecture.d_model),
            nn.Linear(architecture.d_model, input_dim),
        )

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        if context.ndim != 3 or context.shape[1] != self.architecture.context_length:
            raise ValueError("Context tensor has the wrong temporal shape")
        embedded = self.input_projection(context) + self.position_embedding
        encoded = self.encoder(embedded)
        # Persistence is a strong one-step baseline across operating regimes.
        # The Transformer learns only the temporal correction to the latest
        # observed state instead of relearning every absolute process level.
        return context[:, -1] + self.output_head(encoded[:, -1])

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if requested not in {"cpu", "cuda"}:
        raise ValueError(f"Unsupported device: {requested}")
    return torch.device(requested)


@dataclass
class TrainedTemporalModel:
    model: CausalTemporalTransformer
    preprocessor: TemporalPreprocessor
    architecture: TemporalArchitecture
    settings: TemporalTrainingSettings
    history: list[dict[str, float]]
    best_epoch: int
    best_validation_loss: float
    stopped_early: bool
    device: str
    mixed_precision_used: bool


def _autocast(device: torch.device, enabled: bool):
    return torch.amp.autocast(device_type=device.type, enabled=enabled)


def _validation_loss(
    model: CausalTemporalTransformer,
    loader: DataLoader,
    loss_function: nn.Module,
    device: torch.device,
    amp_enabled: bool,
) -> float:
    model.eval()
    total = 0.0
    observations = 0
    with torch.no_grad():
        for context, target in loader:
            context = context.to(device)
            target = target.to(device)
            with _autocast(device, amp_enabled):
                prediction = model(context)
                loss = loss_function(prediction, target)
            total += float(loss) * len(context)
            observations += len(context)
    return total / max(observations, 1)


def train_temporal_transformer(
    train_arrays: list[np.ndarray],
    validation_arrays: list[np.ndarray],
    feature_names: tuple[str, ...],
    architecture: TemporalArchitecture,
    settings: TemporalTrainingSettings,
) -> TrainedTemporalModel:
    """Train one Transformer candidate with run-balanced causal windows."""
    torch.manual_seed(settings.seed)
    np.random.seed(settings.seed)
    device = resolve_device(settings.device)
    amp_enabled = settings.mixed_precision and device.type == "cuda"
    preprocessor = TemporalPreprocessor(feature_names).fit(train_arrays)
    train_transformed = [preprocessor.transform(array) for array in train_arrays]
    validation_transformed = [
        preprocessor.transform(array) for array in validation_arrays
    ]
    training_dataset = CausalWindowDataset(
        train_transformed,
        architecture.context_length,
        settings.training_stride,
    )
    validation_dataset = CausalWindowDataset(
        validation_transformed,
        architecture.context_length,
        settings.validation_stride,
    )
    if not len(training_dataset) or not len(validation_dataset):
        raise ValueError("Temporal datasets contain no causal windows")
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
    training_loader = DataLoader(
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
    model = CausalTemporalTransformer(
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
    loss_function = nn.MSELoss()
    best_state = deepcopy(model.state_dict())
    best_validation = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    stopped_early = False
    history: list[dict[str, float]] = []

    for epoch in range(1, settings.max_epochs + 1):
        model.train()
        total = 0.0
        observations = 0
        for context, target in training_loader:
            context = context.to(device, non_blocking=device.type == "cuda")
            target = target.to(device, non_blocking=device.type == "cuda")
            optimizer.zero_grad(set_to_none=True)
            with _autocast(device, amp_enabled):
                prediction = model(context)
                loss = loss_function(prediction, target)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            clip_grad_norm_(model.parameters(), settings.gradient_clip_norm)
            scaler.step(optimizer)
            scaler.update()
            total += float(loss.detach()) * len(context)
            observations += len(context)
        train_loss = total / max(observations, 1)
        validation_loss = _validation_loss(
            model,
            validation_loader,
            loss_function,
            device,
            amp_enabled,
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
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= settings.early_stopping_patience:
            stopped_early = True
            break

    model.load_state_dict(best_state)
    model.eval()
    return TrainedTemporalModel(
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


class TemporalTransformerDetector:
    """Full-run causal scoring wrapper with sensor-level residuals."""

    def __init__(self, trained: TrainedTemporalModel, batch_size: int = 2048):
        self.trained = trained
        self.batch_size = batch_size
        self.device = torch.device(trained.device)

    @property
    def selected_feature_names(self) -> tuple[str, ...]:
        return self.trained.preprocessor.selected_feature_names

    def feature_scores(self, features: np.ndarray) -> np.ndarray:
        transformed = self.trained.preprocessor.transform(features)
        context_length = self.trained.architecture.context_length
        contributions = np.zeros(
            (len(transformed), transformed.shape[1]), dtype=np.float32
        )
        if len(transformed) <= context_length:
            return contributions
        dataset = CausalWindowDataset([transformed], context_length, stride=1)
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=self.device.type == "cuda",
        )
        cursor = context_length
        self.trained.model.eval()
        with torch.no_grad():
            for context, target in loader:
                context = context.to(self.device, non_blocking=self.device.type == "cuda")
                target = target.to(self.device, non_blocking=self.device.type == "cuda")
                with _autocast(
                    self.device,
                    self.trained.mixed_precision_used,
                ):
                    prediction = self.trained.model(context)
                squared = ((target - prediction) ** 2).float().cpu().numpy()
                contributions[cursor : cursor + len(squared)] = squared
                cursor += len(squared)
        return contributions

    def score(self, features: np.ndarray) -> np.ndarray:
        contributions = self.feature_scores(features)
        scores = np.mean(contributions, axis=1)
        # Warm-up observations have no complete past context and cannot alert.
        scores[: self.trained.architecture.context_length] = -1.0
        return scores

    def metadata(self) -> dict[str, Any]:
        return {
            "family": "causal_temporal_transformer",
            "score": "mean squared one-step prediction error",
            "prediction_parameterization": "latest observation plus learned residual",
            "architecture": asdict(self.trained.architecture),
            "training_settings": asdict(self.trained.settings),
            "parameter_count": self.trained.model.parameter_count,
            "best_epoch": self.trained.best_epoch,
            "best_validation_loss": self.trained.best_validation_loss,
            "stopped_early": self.trained.stopped_early,
            "device": self.trained.device,
            "mixed_precision_used": self.trained.mixed_precision_used,
            "preprocessor": self.trained.preprocessor.metadata(),
        }

    def state_dict_cpu(self) -> dict[str, torch.Tensor]:
        return {
            name: values.detach().cpu()
            for name, values in self.trained.model.state_dict().items()
        }
