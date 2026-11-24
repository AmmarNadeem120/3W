"""Tests for the committed portable neural-model artifacts.

AI assistance: OpenAI Codex generated these tests on November 23, 2026.
"""

from pathlib import Path

import numpy as np

from process_sentinel.models import (
    load_autoencoder_artifact,
    load_sequence_checkpoint,
    load_temporal_checkpoint,
)


REPO_ROOT = Path(__file__).resolve().parent.parent


def test_committed_autoencoder_artifact_loads_and_scores() -> None:
    detector = load_autoencoder_artifact(
        REPO_ROOT / "models" / "denoising_autoencoder.json"
    )
    values = np.zeros((4, 18), dtype=np.float64)

    scores = detector.score(values)

    assert detector.trained.model.parameter_count == 1313
    assert scores.shape == (4,)
    assert np.all(np.isfinite(scores))


def test_committed_temporal_checkpoint_loads_and_scores() -> None:
    detector = load_temporal_checkpoint(
        REPO_ROOT / "models" / "causal_transformer.pt", device="cpu"
    )
    values = np.zeros((40, 18), dtype=np.float64)

    scores = detector.score(values)

    assert detector.trained.model.parameter_count == 41249
    assert scores.shape == (40,)
    assert np.all(scores[:30] == -1.0)
    assert np.all(np.isfinite(scores))


def test_committed_sequence_checkpoint_loads_and_scores() -> None:
    detector = load_sequence_checkpoint(
        REPO_ROOT / "models" / "sequence_predictor.pt", device="cpu"
    )
    values = np.zeros((70, 18), dtype=np.float64)

    scores = detector.score(values)

    assert scores.shape == (70,)
    assert np.all(scores[: detector.warmup_steps] == -1.0)
    assert np.all(np.isfinite(scores))
