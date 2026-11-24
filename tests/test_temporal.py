"""Tests for causal windowing and the temporal Transformer.

AI assistance: OpenAI Codex generated these tests on November 23, 2026.
"""

import numpy as np
import torch

from process_sentinel.models import (
    CausalTemporalTransformer,
    CausalWindowDataset,
    TemporalArchitecture,
    TemporalTrainingSettings,
    TemporalTransformerDetector,
    train_temporal_transformer,
)


def test_causal_window_excludes_target_from_context() -> None:
    values = np.arange(24, dtype=np.float32).reshape(8, 3)
    dataset = CausalWindowDataset([values], context_length=4, stride=1)

    context, target = dataset[2]

    assert len(dataset) == 4
    assert torch.equal(context, torch.from_numpy(values[2:6]))
    assert torch.equal(target, torch.from_numpy(values[6]))
    assert not torch.any(torch.all(context == target.unsqueeze(0), dim=1))


def test_temporal_transformer_predicts_one_sensor_vector() -> None:
    architecture = TemporalArchitecture(
        context_length=12,
        d_model=16,
        num_heads=4,
        num_layers=1,
        feedforward_dim=32,
        dropout=0.1,
    )
    model = CausalTemporalTransformer(input_dim=5, architecture=architecture)
    context = torch.randn(7, 12, 5)

    prediction = model(context)

    assert prediction.shape == (7, 5)
    assert model.parameter_count > 0


def test_zeroed_temporal_correction_reduces_to_persistence() -> None:
    architecture = TemporalArchitecture(
        context_length=6,
        d_model=12,
        num_heads=3,
        num_layers=1,
        feedforward_dim=24,
        dropout=0.0,
    )
    model = CausalTemporalTransformer(input_dim=4, architecture=architecture)
    for parameter in model.parameters():
        parameter.data.zero_()
    context = torch.randn(3, 6, 4)

    prediction = model(context)

    assert torch.allclose(prediction, context[:, -1])


def test_temporal_training_and_warmup_score_smoke() -> None:
    rng = np.random.default_rng(387)
    runs = []
    for offset in (0.0, 0.2, -0.2):
        values = np.zeros((140, 4), dtype=np.float32)
        values[0] = rng.normal(scale=0.1, size=4) + offset
        for index in range(1, len(values)):
            values[index] = 0.9 * values[index - 1] + rng.normal(
                scale=0.03, size=4
            )
        runs.append(values)
    architecture = TemporalArchitecture(
        context_length=8,
        d_model=12,
        num_heads=3,
        num_layers=1,
        feedforward_dim=24,
        dropout=0.05,
    )
    settings = TemporalTrainingSettings(
        seed=387,
        batch_size=64,
        max_epochs=3,
        learning_rate=0.003,
        weight_decay=0.0001,
        training_stride=2,
        validation_stride=1,
        early_stopping_patience=2,
        early_stopping_min_delta=0.0,
        scheduler_patience=1,
        scheduler_factor=0.5,
        gradient_clip_norm=1.0,
        device="cpu",
        mixed_precision=True,
    )

    trained = train_temporal_transformer(
        runs[:2], runs[2:], ("a", "b", "c", "d"), architecture, settings
    )
    detector = TemporalTransformerDetector(trained, batch_size=64)
    scores = detector.score(runs[2])

    assert len(trained.history) >= 1
    assert trained.device == "cpu"
    assert not trained.mixed_precision_used
    assert np.all(scores[: architecture.context_length] == -1.0)
    assert np.all(scores[architecture.context_length :] >= 0.0)
