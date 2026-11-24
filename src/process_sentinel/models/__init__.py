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
from .temporal import (
    CausalTemporalTransformer,
    CausalWindowDataset,
    TemporalArchitecture,
    TemporalTrainingSettings,
    TemporalTransformerDetector,
    train_temporal_transformer,
)

__all__ = [
    "AutoencoderArchitecture",
    "AutoencoderDetector",
    "DenoisingAutoencoder",
    "PCAReconstructionDetector",
    "SensorZScoreDetector",
    "CausalTemporalTransformer",
    "CausalWindowDataset",
    "TemporalArchitecture",
    "TemporalTrainingSettings",
    "TemporalTransformerDetector",
    "TrainingSettings",
    "train_denoising_autoencoder",
    "train_temporal_transformer",
]
