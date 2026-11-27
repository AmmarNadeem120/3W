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
from .noboom_threshold import (
    MovingMeanDifferenceConfig,
    MovingMeanDifferenceDetector,
)
from .multiscale import MultiScaleNoBoomDetector, parse_moving_mean_config
from .pca import PCAReconstructionDetector
from .loading import (
    load_autoencoder_artifact,
    load_sequence_checkpoint,
    load_temporal_checkpoint,
)
from .sequence import (
    MultiHorizonLSTM,
    MultiHorizonSequenceDetector,
    MultiHorizonTCN,
    MultiHorizonWindowDataset,
    SequenceArchitecture,
    SequenceTrainingSettings,
    train_sequence_model,
)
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
    "MovingMeanDifferenceConfig",
    "MovingMeanDifferenceDetector",
    "MultiScaleNoBoomDetector",
    "parse_moving_mean_config",
    "CausalTemporalTransformer",
    "CausalWindowDataset",
    "TemporalArchitecture",
    "TemporalTrainingSettings",
    "TemporalTransformerDetector",
    "TrainingSettings",
    "load_autoencoder_artifact",
    "load_sequence_checkpoint",
    "load_temporal_checkpoint",
    "MultiHorizonLSTM",
    "MultiHorizonSequenceDetector",
    "MultiHorizonTCN",
    "MultiHorizonWindowDataset",
    "SequenceArchitecture",
    "SequenceTrainingSettings",
    "train_sequence_model",
    "train_denoising_autoencoder",
    "train_temporal_transformer",
]
