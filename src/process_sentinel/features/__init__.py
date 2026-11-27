"""Causal feature engineering for process-fault models.

AI assistance: OpenAI Codex generated the initial package on November 23,
2026.
"""

from .causal import CausalFeatureBuilder
from .regime import RegimeStageStandardizer

__all__ = ["CausalFeatureBuilder", "RegimeStageStandardizer"]
