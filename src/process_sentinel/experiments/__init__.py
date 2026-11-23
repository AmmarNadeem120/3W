"""Reproducible experiment entry points.

AI assistance: OpenAI Codex generated the initial package scaffold on
November 23, 2026.
"""

from .pca import run_pca_baseline
from .zscore import run_zscore_baseline

__all__ = ["run_pca_baseline", "run_zscore_baseline"]
