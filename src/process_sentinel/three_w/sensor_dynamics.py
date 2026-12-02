"""Normal-window prototype detector with PCA and causal forecast residuals.

AI assistance: OpenAI Codex implemented the detector and its selection logic.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from itertools import product
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist

from .detection_evaluation import window_features


FULL = "Sensor-dynamics detector"
LEVEL_ONLY = "Level prototypes only"
PCA_ONLY = "Level prototypes and PCA"
FORECAST_ONLY = "Level prototypes and forecast"
LAGS = (1, 5, 15)
DISTANCE_SETTINGS = ((3, "euclidean"), (9, "euclidean"), (9, "cityblock"))
WEIGHTS = (0.05, 0.15, 0.30)
THRESHOLDS = np.concatenate([np.arange(0.80, 3.001, 0.05), [3.25, 3.5, 4, 5, 6]])
VIEWS = ("level", "pca", "forecast")
SUFFIX_LENGTHS = (30, 60)


def autoregression_rows(windows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Predict the next increment from levels and recent, strictly past changes."""
    history = max(LAGS) + 1
    stop = windows.shape[1]
    previous = windows[:, history - 1:stop - 1]
    changes = [
        previous - windows[:, history - 1 - lag:stop - 1 - lag]
        for lag in LAGS
    ]
    predictors = np.concatenate([previous, *changes], axis=2)
    increments = windows[:, history:] - previous
    return predictors, increments


def _fit_prototypes(train: np.ndarray, neighbors: int, metric: str):
    nominal = cdist(train, train, metric=metric)
    np.fill_diagonal(nominal, np.inf)
    k_reference = min(neighbors, len(train) - 1)
    typical = np.median(np.sort(nominal, axis=1)[:, :k_reference].mean(axis=1))
    def score(test: np.ndarray) -> np.ndarray:
        nearest = np.sort(cdist(test, train, metric=metric), axis=1)[:, :neighbors]
        ratio = nearest.mean(axis=1) / max(typical, 1e-12)
        return np.log(np.clip(ratio, 1e-12, 1e12))

    return score


def _prototype_scores(train: np.ndarray, test: np.ndarray, neighbors: int, metric: str) -> np.ndarray:
    return _fit_prototypes(train, neighbors, metric)(test)


def _require_gpu(device: str) -> str:
    if device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Detector fitting runs on a CUDA GPU")
    return device


def _fit_ridge(inputs: np.ndarray, targets: np.ndarray, device: str = "cuda"):
    """Fit L2-penalized regression with an unpenalized intercept on the GPU."""
    alpha = 0.01 * len(inputs)
    device = _require_gpu(device)
    x = torch.as_tensor(inputs, dtype=torch.float64, device=device)
    y = torch.as_tensor(targets, dtype=torch.float64, device=device)
    x_mean, y_mean = x.mean(0), y.mean(0)
    centered = x - x_mean
    gram = centered.T @ centered
    gram.diagonal().add_(alpha)
    weights = torch.linalg.solve(gram, centered.T @ (y - y_mean))
    # Feature summaries and prototype distances use NumPy after fitting.
    slopes = weights.cpu().numpy()
    bias = (y_mean - x_mean @ weights).cpu().numpy()
    return lambda values: values @ slopes + bias


def _fit_pca(flat: np.ndarray, components: int, device: str = "cuda"):
    """Principal subspace of the normal readings, fitted on the GPU in double precision."""
    x = torch.as_tensor(flat, dtype=torch.float64, device=_require_gpu(device))
    mean = x.mean(0)
    _, _, basis = torch.linalg.svd(x - mean, full_matrices=False, driver="gesvd")
    basis, mean = basis[:components].cpu().numpy(), mean.cpu().numpy()
    return lambda values: (values - mean) @ basis.T @ basis + mean


def _fit_cross_sensor_residuals(train: np.ndarray, device: str = "cuda"):
    channels = train.shape[-1]
    if channels == 1:
        return np.zeros_like

    nominal = train.reshape(-1, channels)
    regressions = []
    for target in range(channels):
        inputs = np.arange(channels) != target
        predict = _fit_ridge(nominal[:, inputs], nominal[:, target], device)
        regressions.append((inputs, predict))

    def residuals(windows):
        observed = windows.reshape(-1, channels)
        errors = np.empty_like(observed)
        for target, (inputs, predict) in enumerate(regressions):
            errors[:, target] = observed[:, target] - predict(observed[:, inputs])
        return errors.reshape(windows.shape)

    return residuals


def cross_sensor_scores(train: np.ndarray, test: np.ndarray, neighbors: int, metric: str) -> np.ndarray:
    """Score reconstruction errors when each channel is predicted from the other channels."""
    if train.shape[-1] == 1:
        return np.zeros(len(test))
    residuals = _fit_cross_sensor_residuals(train)
    return _prototype_scores(window_features(residuals(train)), window_features(residuals(test)), neighbors, metric)


def fit_component_scorer(
    train: np.ndarray,
    settings: tuple[tuple[int, str], ...] = DISTANCE_SETTINGS,
    *, suffix_lengths: tuple[int, ...] = (), relationship_view: str = "pca", device: str = "cuda",
):
    """Fit the normal manifold, residual models, and prototypes once."""
    channels = train.shape[2]
    flat_train = train.reshape(-1, channels)
    if relationship_view not in {"pca", "cross_sensor", "none"}:
        raise ValueError(f"Unknown sensor relationship view: {relationship_view}")
    pca = _fit_pca(flat_train, channels // 2, device) if relationship_view == "pca" else None
    relationship_residuals = _fit_cross_sensor_residuals(train, device) if relationship_view == "cross_sensor" else None
    inputs, increments = autoregression_rows(train)
    flat_inputs = inputs.reshape(-1, inputs.shape[-1])
    forecast = _fit_ridge(flat_inputs, increments.reshape(-1, channels), device)

    def representations(windows: np.ndarray) -> dict[str, np.ndarray]:
        x, dy = autoregression_rows(windows)
        predicted = forecast(x.reshape(-1, x.shape[-1])).reshape(dy.shape)
        residuals = dy - predicted
        views = {
            "level": window_features(windows),
            "forecast": window_features(residuals),
            **{f"level{length}": window_features(windows[:, -length:]) for length in suffix_lengths},
        }
        if pca is not None:
            reconstructed = pca(windows.reshape(-1, channels))
            views["pca"] = window_features(windows - reconstructed.reshape(windows.shape))
        if relationship_residuals is not None and channels > 1:
            views["cross_sensor"] = window_features(relationship_residuals(windows))
        return views

    nominal = representations(train)
    fitted = {
        (view, k, metric): _fit_prototypes(values, k, metric)
        for view, values in nominal.items() for k, metric in settings
    }

    def score(test: np.ndarray) -> pd.DataFrame:
        observed = representations(test)
        values = {
            f"{view}_{k}_{metric}": calculate(observed[view])
            for (view, k, metric), calculate in fitted.items()
        }
        if relationship_view == "cross_sensor" and channels == 1:
            for k, metric in settings:
                values[f"cross_sensor_{k}_{metric}"] = np.zeros(len(test))
        return pd.DataFrame(values)

    return score


def component_scores(
    train: np.ndarray, test: np.ndarray,
    settings: tuple[tuple[int, str], ...] = DISTANCE_SETTINGS,
    *, suffix_lengths: tuple[int, ...] = (), relationship_view: str = "pca",
) -> tuple[pd.DataFrame, float, float]:
    start = perf_counter()
    score = fit_component_scorer(train, settings, suffix_lengths=suffix_lengths, relationship_view=relationship_view)
    fitted = perf_counter()
    scores = score(test)
    return scores, fitted - start, perf_counter() - fitted


@dataclass(frozen=True)
class DynamicsAlarm:
    neighbors: int
    metric: str
    pca_weight: float
    forecast_weight: float
    log_threshold: float
    suffix_seconds: int = 0
    suffix_weight: float = 0.0

    def scores(self, components: pd.DataFrame, *, relationship_view: str = "pca") -> np.ndarray:
        suffix = f"{self.neighbors}_{self.metric}"
        level = components[f"level_{suffix}"].to_numpy()
        if self.suffix_seconds:
            recent = components[f"level{self.suffix_seconds}_{suffix}"].to_numpy()
            level = (1 - self.suffix_weight) * level + self.suffix_weight * recent
        relationship = (
            np.clip(components[f"{relationship_view}_{suffix}"], np.log(0.5), np.log(3)).to_numpy()
            if self.pca_weight else 0.0
        )
        forecast = np.clip(components[f"forecast_{suffix}"], np.log(0.5), np.log(3)).to_numpy()
        return (1 - self.pca_weight - self.forecast_weight) * level + (
            self.pca_weight * relationship + self.forecast_weight * forecast
        )

    def ablations(self) -> dict[str, DynamicsAlarm]:
        return {
            LEVEL_ONLY: replace(self, pca_weight=0, forecast_weight=0),
            PCA_ONLY: replace(self, forecast_weight=0),
            FORECAST_ONLY: replace(self, pca_weight=0),
            FULL: self,
        }


def select_alarm(components: pd.DataFrame, fpr_budget: float, *, multiscale: bool = False) -> dict:
    """Choose the complete architecture using only labeled simulated windows."""
    fault = components["actual"].to_numpy() == -1
    weights = 1 / components.groupby("instance_path")["actual"].transform("size").to_numpy()
    weights /= weights.sum()
    cutoffs = np.log(THRESHOLDS)
    grid = []
    suffix_settings = tuple(product(SUFFIX_LENGTHS, (0.15, 0.30))) if multiscale else ((0, 0.0),)
    for (neighbors, metric), pca_weight, forecast_weight, (length, suffix_weight) in product(
        DISTANCE_SETTINGS, WEIGHTS, WEIGHTS, suffix_settings,
    ):
        alarm = DynamicsAlarm(neighbors, metric, pca_weight, forecast_weight, 0.0, length, suffix_weight)
        alarms = alarm.scores(components)[None, :] > cutoffs[:, None]
        correct = (alarms == fault) @ weights
        false_positive_rates = alarms[:, ~fault].mean(axis=1)
        for threshold, f1, fpr in zip(cutoffs, correct, false_positive_rates):
            grid.append({
                **asdict(alarm),
                "log_threshold": float(threshold),
                "mean_micro_f1": float(f1),
                "false_positive_rate": float(fpr),
            })
    feasible = [row for row in grid if row["false_positive_rate"] <= fpr_budget]
    if not feasible:
        raise ValueError("No architecture setting meets the simulated false-positive budget")
    best = min(feasible, key=lambda row: (
        -round(row["mean_micro_f1"], 12), row["false_positive_rate"],
        row["pca_weight"] + row["forecast_weight"],
    ))
    return {"false_positive_rate_budget": fpr_budget, "selected": best, "grid": grid}
