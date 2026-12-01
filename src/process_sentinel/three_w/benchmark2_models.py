"""Reconstruction and causal forecasts for a fixed 3W Benchmark 2 comparison.

AI assistance: OpenAI Codex adapted the model patterns on main and integrated
them with the Benchmark 2 windows.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from sklearn.decomposition import PCA
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


@dataclass(frozen=True)
class ComparisonSettings:
    seed: int
    training_epochs: int
    learning_rate: float
    weight_decay: float
    hidden_width: int
    denoising_noise_std: float
    denoising_batch_size: int
    forecast_batch_size: int
    forecast_dropout: float
    transformer_heads: int
    lstm_layers: int


class DenoisingAutoencoder(nn.Sequential):
    """Symmetric MLP with a compact latent representation and linear output."""

    def __init__(self, sensors: int, width: int):
        super().__init__(
            nn.Linear(sensors, width),
            nn.GELU(),
            nn.Linear(width, max(1, sensors // 2)),
            nn.Linear(max(1, sensors // 2), width),
            nn.GELU(),
            nn.Linear(width, sensors),
        )


class CausalTransformer(nn.Module):
    """Predict the next observation at every position using past-only attention."""

    def __init__(self, sensors: int, steps: int, settings: ComparisonSettings):
        super().__init__()
        width = settings.hidden_width
        self.input_projection = nn.Linear(sensors, width)
        self.positions = nn.Embedding(steps, width)
        self.encoder = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=settings.transformer_heads,
            dim_feedforward=2 * width,
            dropout=settings.forecast_dropout,
            batch_first=True,
        )
        self.head = nn.Linear(width, sensors)

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        steps = context.size(1)
        indices = torch.arange(steps, device=context.device)
        mask = indices[None, :] > indices[:, None]
        hidden = self.input_projection(context) + self.positions(indices)
        return context + self.head(self.encoder(hidden, src_mask=mask))


class StackedLSTM(nn.Module):
    """Predict the next observation with a stack of recurrent layers."""

    def __init__(self, sensors: int, settings: ComparisonSettings):
        super().__init__()
        self.recurrent = nn.LSTM(
            sensors, settings.hidden_width, num_layers=settings.lstm_layers,
            batch_first=True, dropout=settings.forecast_dropout,
        )
        self.head = nn.Linear(settings.hidden_width, sensors)

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        sequence, _ = self.recurrent(context)
        return context + self.head(sequence)


def fit_pca_window_scorer(train: np.ndarray, *, device: str = "cpu", score_on_cpu: bool = False):
    """Fit the PCA subspace and return the reconstruction error scorer."""
    sensors = train.shape[-1]
    if device == "cuda":
        nominal = torch.as_tensor(train.reshape(-1, sensors), dtype=torch.float64, device=device)
        center = nominal.mean(0)
        _, singular, axes = torch.linalg.svd(nominal - center, full_matrices=False, driver="gesvd")
        basis = axes[:sensors // 2]
        variance_ratio = (singular.square() / singular.square().sum())[:sensors // 2].tolist()
        if score_on_cpu:
            center, basis = center.cpu().numpy(), basis.cpu().numpy()
    else:
        pca = PCA(n_components=sensors // 2, svd_solver="full").fit(train.reshape(-1, sensors))
        variance_ratio = pca.explained_variance_ratio_.tolist()

    def score(windows: np.ndarray) -> np.ndarray:
        if device == "cuda":
            if score_on_cpu:
                centered = windows - center
                return np.square(centered - (centered @ basis.T) @ basis).mean(axis=(1, 2))
            centered = torch.as_tensor(windows, dtype=torch.float64, device=device) - center
            return (centered - (centered @ basis.T) @ basis).square().mean((1, 2)).cpu().numpy()
        values = windows.reshape(-1, sensors)
        # The empty projection for a one-sensor window reconstructs the
        # training mean. Matrix multiplication handles zero components.
        projection = pca.transform(values)
        reconstructed = (projection @ pca.components_ + pca.mean_).reshape(windows.shape)
        return np.square(windows - reconstructed).mean(axis=(1, 2))

    return score, variance_ratio


def pca_window_scores(
    train: np.ndarray, test: np.ndarray, *, device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray, list[float], dict[str, float]]:
    """Measure standardized squared reconstruction error for each window."""
    start = perf_counter()
    score, variance_ratio = fit_pca_window_scorer(train, device=device)
    train_scores = score(train)
    training_seconds = perf_counter() - start
    start = perf_counter()
    test_scores = score(test)
    return train_scores, test_scores, variance_ratio, {
        "training_seconds": training_seconds,
        "testing_seconds": perf_counter() - start,
    }


def train_neural_detector(
    model: nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    settings: ComparisonSettings,
    batch_size: int,
    noise_std: float = 0.0,
    *,
    noise_generator: torch.Generator | None = None,
) -> list[float]:
    """Fit on normal training examples using shuffled minibatches and MSE."""
    random = torch.Generator().manual_seed(settings.seed)
    noise_random = noise_generator if noise_generator is not None else random
    loader = DataLoader(
        TensorDataset(inputs, targets), batch_size=batch_size, shuffle=True,
        generator=random,
    )
    optimizer = torch.optim.Adam(
        model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay
    )
    device = next(model.parameters()).device
    losses = []
    model.train()
    for _ in range(settings.training_epochs):
        total = 0.0
        for clean, target in loader:
            if noise_std:
                clean = clean + noise_std * torch.randn(clean.shape, generator=noise_random)
            reconstruction = model(clean.to(device))
            loss = nn.functional.mse_loss(reconstruction, target.to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(clean)
        losses.append(total / len(inputs))
    return losses


def neural_window_scores(
    model: nn.Module, windows: np.ndarray, *, forecast: bool
) -> np.ndarray:
    """Use one MSE score per notebook window, with states reset at its boundary."""
    inputs = windows[:, :-1] if forecast else windows
    target = windows[:, 1:] if forecast else windows
    # Bound inputs for float32 inference. Compute residuals against the original
    # float64 observations so unusually large readings still contribute.
    inputs = torch.from_numpy(np.clip(inputs, -1e12, 1e12).astype(np.float32))
    model.eval()
    device = next(model.parameters()).device
    with torch.inference_mode():
        prediction = model(inputs.to(device)).cpu().numpy().astype(np.float64)
    return np.square(target - prediction).mean(axis=(1, 2))


def equal_weight_ensemble(
    train: list[np.ndarray], test: list[np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """Combine anomaly scores in units of each model's maximum nominal score."""
    denominator = np.maximum(np.max(train, axis=1, keepdims=True), 1e-12)
    return (np.asarray(train) / denominator).mean(0), (np.asarray(test) / denominator).mean(0)
