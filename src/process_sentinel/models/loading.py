"""Portable loaders for committed neural-model artifacts.

AI assistance: OpenAI Codex generated the initial implementation on
November 23, 2026.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from .autoencoder import (
    AutoencoderArchitecture,
    AutoencoderDetector,
    AutoencoderPreprocessor,
    DenoisingAutoencoder,
    TrainedAutoencoder,
    TrainingSettings,
)
from .temporal import (
    CausalTemporalTransformer,
    TemporalArchitecture,
    TemporalPreprocessor,
    TemporalTrainingSettings,
    TemporalTransformerDetector,
    TrainedTemporalModel,
)
from .sequence import (
    MultiHorizonSequenceDetector,
    SequenceArchitecture,
    SequenceTrainingSettings,
    TrainedSequenceModel,
    build_sequence_model,
)
from sklearn.covariance import LedoitWolf


def _restore_scaler(metadata: dict[str, Any]) -> StandardScaler:
    mean = np.asarray(metadata["training_means"], dtype=np.float64)
    scale = np.asarray(metadata["training_scales"], dtype=np.float64)
    if mean.ndim != 1 or scale.shape != mean.shape or np.any(scale <= 0):
        raise ValueError("Artifact contains invalid standardization statistics")
    scaler = StandardScaler()
    scaler.mean_ = mean
    scaler.scale_ = scale
    scaler.var_ = scale**2
    scaler.n_features_in_ = len(mean)
    scaler.n_samples_seen_ = 1
    return scaler


def _restore_preprocessor(
    metadata: dict[str, Any], preprocessor_type: type
):
    preprocessor = preprocessor_type(tuple(metadata["feature_names"]))
    preprocessor.feature_mask_ = np.asarray(metadata["feature_mask"], dtype=bool)
    if int(np.count_nonzero(preprocessor.feature_mask_)) != len(
        metadata["training_means"]
    ):
        raise ValueError("Artifact feature mask and scaler width disagree")
    preprocessor.scaler_ = _restore_scaler(metadata)
    return preprocessor


def _tensor_state(
    serialized: dict[str, Any], expected: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    if serialized.keys() != expected.keys():
        raise ValueError("Artifact state dictionary does not match the architecture")
    return {
        name: torch.as_tensor(serialized[name], dtype=template.dtype)
        for name, template in expected.items()
    }


def load_autoencoder_artifact(path: Path) -> AutoencoderDetector:
    """Load the JSON denoising-autoencoder artifact for CPU inference."""
    artifact = json.loads(path.read_text(encoding="utf-8"))
    if artifact.get("schema") != "process_sentinel_denoising_autoencoder_model/v1":
        raise ValueError("Unsupported autoencoder artifact schema")
    architecture_values = dict(artifact["architecture"])
    architecture_values["hidden_dims"] = tuple(architecture_values["hidden_dims"])
    architecture = AutoencoderArchitecture(**architecture_values)
    settings = TrainingSettings(**artifact["training_settings"])
    preprocessor = _restore_preprocessor(
        artifact["preprocessor"], AutoencoderPreprocessor
    )
    model = DenoisingAutoencoder(
        len(preprocessor.selected_feature_names), architecture
    )
    model.load_state_dict(_tensor_state(artifact["state_dict"], model.state_dict()))
    model.eval()
    trained = TrainedAutoencoder(
        model=model,
        preprocessor=preprocessor,
        architecture=architecture,
        settings=settings,
        history=[],
        best_epoch=int(artifact["best_epoch"]),
        best_validation_loss=float(artifact["best_validation_loss"]),
        stopped_early=bool(artifact["stopped_early"]),
    )
    return AutoencoderDetector(trained)


def load_temporal_checkpoint(
    path: Path, device: str = "cpu"
) -> TemporalTransformerDetector:
    """Load a causal Transformer checkpoint on CPU or CUDA."""
    resolved_device = torch.device(device)
    if resolved_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    checkpoint = torch.load(path, map_location=resolved_device, weights_only=True)
    if checkpoint.get("schema") != "process_sentinel_causal_transformer_model/v1":
        raise ValueError("Unsupported temporal checkpoint schema")
    metadata = checkpoint["metadata"]
    architecture = TemporalArchitecture(**metadata["architecture"])
    settings = TemporalTrainingSettings(**metadata["training_settings"])
    preprocessor = _restore_preprocessor(
        metadata["preprocessor"], TemporalPreprocessor
    )
    model = CausalTemporalTransformer(
        len(preprocessor.selected_feature_names), architecture
    ).to(resolved_device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    trained = TrainedTemporalModel(
        model=model,
        preprocessor=preprocessor,
        architecture=architecture,
        settings=settings,
        history=[],
        best_epoch=int(metadata["best_epoch"]),
        best_validation_loss=float(metadata["best_validation_loss"]),
        stopped_early=bool(metadata["stopped_early"]),
        device=resolved_device.type,
        mixed_precision_used=False,
    )
    return TemporalTransformerDetector(trained)


def load_sequence_checkpoint(
    path: Path, device: str = "cpu"
) -> MultiHorizonSequenceDetector:
    """Load a multi-horizon LSTM/TCN checkpoint for inference."""
    resolved_device = torch.device(device)
    if resolved_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    checkpoint = torch.load(path, map_location=resolved_device, weights_only=True)
    if checkpoint.get("schema") != "process_sentinel_sequence_predictor_model/v1":
        raise ValueError("Unsupported sequence checkpoint schema")
    metadata = checkpoint["metadata"]
    architecture_values = dict(metadata["architecture"])
    for key in ("hidden_dims", "filters", "dilations"):
        architecture_values[key] = tuple(architecture_values.get(key, ()))
    architecture = SequenceArchitecture(**architecture_values)
    settings = SequenceTrainingSettings(**metadata["training_settings"])
    preprocessor = _restore_preprocessor(
        metadata["preprocessor"], TemporalPreprocessor
    )
    model = build_sequence_model(
        len(preprocessor.selected_feature_names), architecture
    ).to(resolved_device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    trained = TrainedSequenceModel(
        model=model,
        preprocessor=preprocessor,
        architecture=architecture,
        settings=settings,
        history=[],
        best_epoch=int(metadata["best_epoch"]),
        best_validation_loss=float(metadata["best_validation_loss"]),
        stopped_early=bool(metadata["stopped_early"]),
        device=resolved_device.type,
        mixed_precision_used=False,
    )
    detector = MultiHorizonSequenceDetector(trained)
    residual = LedoitWolf()
    residual.location_ = np.asarray(metadata["residual_mean"], dtype=np.float64)
    residual.covariance_ = np.asarray(
        metadata["residual_covariance"], dtype=np.float64
    )
    residual.precision_ = np.asarray(
        metadata["residual_precision"], dtype=np.float64
    )
    residual.n_features_in_ = len(residual.location_)
    detector.residual_model_ = residual
    detector.residual_scales_ = np.sqrt(
        np.maximum(np.diag(residual.covariance_), 1e-8)
    ).reshape(architecture.prediction_horizon, -1)
    return detector
