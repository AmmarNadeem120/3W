"""Model implementations used by ProcessSentinel experiments.

AI assistance: OpenAI Codex generated the initial package scaffold on
November 23, 2026.
"""

from .autoencoder import (
    AutoencoderArchitecture,
    AutoencoderDetector,
    DenoisingAutoencoder,
    TrainingSettings,
    train_denoising_autoencoder,
)
from .baselines import SensorZScoreDetector
from .pca import PCAReconstructionDetector

__all__ = [
    "AutoencoderArchitecture",
    "AutoencoderDetector",
    "DenoisingAutoencoder",
    "PCAReconstructionDetector",
    "SensorZScoreDetector",
    "TrainingSettings",
    "train_denoising_autoencoder",
]
