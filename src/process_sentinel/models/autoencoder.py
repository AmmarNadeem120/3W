"""Custom denoising autoencoder and deterministic training utilities.

AI assistance: OpenAI Codex generated the initial implementation on
November 23, 2026.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler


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
class AutoencoderArchitecture:
    """Network and corruption settings for one candidate."""

    hidden_dims: tuple[int, ...]
    latent_dim: int
    dropout: float
    gaussian_noise_std: float
    masking_probability: float
    layer_norm: bool = True

    def validate(self, input_dim: int) -> None:
        if input_dim < 2:
            raise ValueError("Autoencoder input must contain at least two features")
        if not self.hidden_dims or any(width < 2 for width in self.hidden_dims):
            raise ValueError("Autoencoder hidden dimensions must contain positive widths")
        if not 1 <= self.latent_dim < min(self.hidden_dims[-1], input_dim):
            raise ValueError("Latent dimension must compress the final hidden layer")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("Dropout must be in [0, 1)")
        if self.gaussian_noise_std < 0.0:
            raise ValueError("Gaussian noise standard deviation cannot be negative")
        if not 0.0 <= self.masking_probability < 1.0:
            raise ValueError("Masking probability must be in [0, 1)")


@dataclass(frozen=True)
class TrainingSettings:
    """Optimization settings shared across candidate architectures."""

    seed: int
    batch_size: int
    max_epochs: int
    learning_rate: float
    weight_decay: float
    early_stopping_patience: int
    early_stopping_min_delta: float
    scheduler_patience: int
    scheduler_factor: float
    gradient_clip_norm: float


class DenoisingAutoencoder(nn.Module):
    """Symmetric multilayer perceptron for denoising sensor observations."""

    def __init__(self, input_dim: int, architecture: AutoencoderArchitecture):
        super().__init__()
        architecture.validate(input_dim)
        self.input_dim = input_dim
        self.architecture = architecture
        encoder_layers: list[nn.Module] = []
        previous = input_dim
        for width in architecture.hidden_dims:
            encoder_layers.append(nn.Linear(previous, width))
            if architecture.layer_norm:
                encoder_layers.append(nn.LayerNorm(width))
            encoder_layers.extend([nn.GELU(), nn.Dropout(architecture.dropout)])
            previous = width
        encoder_layers.append(nn.Linear(previous, architecture.latent_dim))
        self.encoder = nn.Sequential(*encoder_layers)

        decoder_layers: list[nn.Module] = []
        previous = architecture.latent_dim
        for width in reversed(architecture.hidden_dims):
            decoder_layers.append(nn.Linear(previous, width))
            if architecture.layer_norm:
                decoder_layers.append(nn.LayerNorm(width))
            decoder_layers.extend([nn.GELU(), nn.Dropout(architecture.dropout)])
            previous = width
        decoder_layers.append(nn.Linear(previous, input_dim))
        self.decoder = nn.Sequential(*decoder_layers)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(values))

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


class AutoencoderPreprocessor:
    """Train-only feature filtering and standardization."""

    def __init__(
        self,
        feature_names: tuple[str, ...],
        minimum_variance: float = MIN_VARIANCE,
    ):
        self.feature_names = feature_names
        self.minimum_variance = minimum_variance

    def fit(self, arrays: list[np.ndarray]) -> "AutoencoderPreprocessor":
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
        transformed = self.scaler_.transform(values[:, self.feature_mask_])
        return transformed.astype(np.float32, copy=False)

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


def corrupt_batch(
    clean: torch.Tensor,
    architecture: AutoencoderArchitecture,
    generator: torch.Generator,
) -> torch.Tensor:
    """Apply Gaussian jitter and random feature masking to a clean batch."""
    noisy = clean
    if architecture.gaussian_noise_std:
        noise = torch.randn(
            clean.shape,
            generator=generator,
            dtype=clean.dtype,
            device=clean.device,
        )
        noisy = noisy + architecture.gaussian_noise_std * noise
    if architecture.masking_probability:
        mask = torch.rand(
            clean.shape,
            generator=generator,
            dtype=clean.dtype,
            device=clean.device,
        ) < architecture.masking_probability
        noisy = noisy.masked_fill(mask, 0.0)
    return noisy


@dataclass
class TrainedAutoencoder:
    model: DenoisingAutoencoder
    preprocessor: AutoencoderPreprocessor
    architecture: AutoencoderArchitecture
    settings: TrainingSettings
    history: list[dict[str, float]]
    best_epoch: int
    best_validation_loss: float
    stopped_early: bool


def _run_validation(
    model: DenoisingAutoencoder,
    loader: DataLoader,
    loss_function: nn.Module,
) -> float:
    model.eval()
    total = 0.0
    observations = 0
    with torch.no_grad():
        for (clean,) in loader:
            reconstruction = model(clean)
            loss = loss_function(reconstruction, clean)
            total += float(loss) * len(clean)
            observations += len(clean)
    return total / max(observations, 1)


def train_denoising_autoencoder(
    train_arrays: list[np.ndarray],
    validation_arrays: list[np.ndarray],
    feature_names: tuple[str, ...],
    architecture: AutoencoderArchitecture,
    settings: TrainingSettings,
) -> TrainedAutoencoder:
    """Train one candidate with run-balanced randomized mini-batches."""
    torch.manual_seed(settings.seed)
    np.random.seed(settings.seed)
    preprocessor = AutoencoderPreprocessor(feature_names).fit(train_arrays)
    train_transformed = [preprocessor.transform(array) for array in train_arrays]
    validation_transformed = [
        preprocessor.transform(array) for array in validation_arrays
    ]
    train_matrix = np.vstack(train_transformed)
    validation_matrix = np.vstack(validation_transformed)
    train_tensor = torch.from_numpy(train_matrix)
    validation_tensor = torch.from_numpy(validation_matrix)

    # Give every run equal total sampling mass so long runs do not dominate.
    weights = np.concatenate(
        [np.full(len(array), 1.0 / max(len(array), 1)) for array in train_transformed]
    )
    sampler_generator = torch.Generator().manual_seed(settings.seed + 1)
    sampler = WeightedRandomSampler(
        torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(train_tensor),
        replacement=True,
        generator=sampler_generator,
    )
    train_loader = DataLoader(
        TensorDataset(train_tensor),
        batch_size=settings.batch_size,
        sampler=sampler,
        num_workers=0,
    )
    validation_loader = DataLoader(
        TensorDataset(validation_tensor),
        batch_size=settings.batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = DenoisingAutoencoder(train_tensor.shape[1], architecture)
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
    loss_function = nn.MSELoss()
    corruption_generator = torch.Generator().manual_seed(settings.seed + 2)
    best_state = deepcopy(model.state_dict())
    best_validation = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[dict[str, float]] = []
    stopped_early = False

    for epoch in range(1, settings.max_epochs + 1):
        model.train()
        total = 0.0
        observations = 0
        for (clean,) in train_loader:
            corrupted = corrupt_batch(clean, architecture, corruption_generator)
            optimizer.zero_grad(set_to_none=True)
            reconstruction = model(corrupted)
            loss = loss_function(reconstruction, clean)
            loss.backward()
            clip_grad_norm_(model.parameters(), settings.gradient_clip_norm)
            optimizer.step()
            total += float(loss.detach()) * len(clean)
            observations += len(clean)
        train_loss = total / max(observations, 1)
        validation_loss = _run_validation(model, validation_loader, loss_function)
        scheduler.step(validation_loss)
        learning_rate = float(optimizer.param_groups[0]["lr"])
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "learning_rate": learning_rate,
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
    return TrainedAutoencoder(
        model=model,
        preprocessor=preprocessor,
        architecture=architecture,
        settings=settings,
        history=history,
        best_epoch=best_epoch,
        best_validation_loss=best_validation,
        stopped_early=stopped_early,
    )


class AutoencoderDetector:
    """Inference wrapper exposing reconstruction error and sensor contributions."""

    def __init__(self, trained: TrainedAutoencoder, batch_size: int = 4096):
        self.trained = trained
        self.batch_size = batch_size

    @property
    def selected_feature_names(self) -> tuple[str, ...]:
        return self.trained.preprocessor.selected_feature_names

    def feature_scores(self, features: np.ndarray) -> np.ndarray:
        standardized = self.trained.preprocessor.transform(features)
        tensor = torch.from_numpy(standardized)
        contributions = []
        self.trained.model.eval()
        with torch.no_grad():
            for start in range(0, len(tensor), self.batch_size):
                clean = tensor[start : start + self.batch_size]
                reconstruction = self.trained.model(clean)
                contributions.append(((clean - reconstruction) ** 2).cpu().numpy())
        return np.vstack(contributions)

    def score(self, features: np.ndarray) -> np.ndarray:
        return np.mean(self.feature_scores(features), axis=1)

    def artifact(self, threshold: float, dataset_fingerprint: str, target_label: str) -> dict:
        state = {
            name: values.detach().cpu().tolist()
            for name, values in self.trained.model.state_dict().items()
        }
        return {
            "schema": "process_sentinel_denoising_autoencoder_model/v1",
            "family": "denoising_autoencoder",
            "score": "mean squared standardized reconstruction error",
            "dataset_fingerprint_sha256": dataset_fingerprint,
            "target_label": target_label,
            "threshold": threshold,
            "architecture": asdict(self.trained.architecture),
            "training_settings": asdict(self.trained.settings),
            "parameter_count": self.trained.model.parameter_count,
            "best_epoch": self.trained.best_epoch,
            "best_validation_loss": self.trained.best_validation_loss,
            "stopped_early": self.trained.stopped_early,
            "preprocessor": self.trained.preprocessor.metadata(),
            "state_dict": state,
        }
