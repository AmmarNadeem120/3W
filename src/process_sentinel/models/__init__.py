"""Model implementations used by ProcessSentinel experiments.

AI assistance: OpenAI Codex generated the initial package scaffold on
November 23, 2026. Student review status: pending a guided code walkthrough
and sign-off before submission.
"""

from .baselines import PCAReconstructionDetector, SensorZScoreDetector

__all__ = ["PCAReconstructionDetector", "SensorZScoreDetector"]
