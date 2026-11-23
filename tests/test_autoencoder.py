"""Tests for the custom denoising autoencoder.

AI assistance: OpenAI Codex generated these tests on November 23, 2026.
"""

import numpy as np
import torch

from process_sentinel.models import (
    AutoencoderArchitecture,
    AutoencoderDetector,
    DenoisingAutoencoder,
    TrainingSettings,
    train_denoising_autoencoder,
)


def test_autoencoder_has_compressed_latent_shape_and_reconstructs_input_shape() -> None:
    architecture = AutoencoderArchitecture(
        hidden_dims=(10, 6),
        latent_dim=3,
        dropout=0.1,
        gaussian_noise_std=0.1,
        masking_probability=0.1,
    )
    model = DenoisingAutoencoder(input_dim=8, architecture=architecture)
    values = torch.randn(5, 8)

    latent = model.encoder(values)
    reconstructed = model(values)

    assert latent.shape == (5, 3)
    assert reconstructed.shape == values.shape
    assert model.parameter_count > 0


def test_autoencoder_training_and_detector_score_smoke() -> None:
    rng = np.random.default_rng(387)
    latent = rng.normal(size=(500, 2))
    weights = rng.normal(size=(2, 5))
    normal = latent @ weights + rng.normal(scale=0.02, size=(500, 5))
    train = [normal[:350], normal[350:425]]
    validation = [normal[425:]]
    architecture = AutoencoderArchitecture(
        hidden_dims=(8, 6),
        latent_dim=2,
        dropout=0.05,
        gaussian_noise_std=0.05,
        masking_probability=0.05,
    )
    settings = TrainingSettings(
        seed=387,
        batch_size=64,
        max_epochs=5,
        learning_rate=0.005,
        weight_decay=0.0001,
        early_stopping_patience=3,
        early_stopping_min_delta=0.0,
        scheduler_patience=1,
        scheduler_factor=0.5,
        gradient_clip_norm=1.0,
    )

    trained = train_denoising_autoencoder(
        train,
        validation,
        ("a", "b", "c", "d", "e"),
        architecture,
        settings,
    )
    detector = AutoencoderDetector(trained)
    normal_score = float(np.median(detector.score(validation[0])))
    anomalous = validation[0].copy()
    anomalous[:, 0] += 12.0
    anomaly_score = float(np.median(detector.score(anomalous)))

    assert len(trained.history) >= 1
    assert trained.best_epoch >= 1
    assert anomaly_score > normal_score
    artifact = detector.artifact(1.0, "fingerprint", "label")
    assert artifact["architecture"]["latent_dim"] == 2
    assert artifact["state_dict"]
