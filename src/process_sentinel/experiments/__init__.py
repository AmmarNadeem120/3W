"""Reproducible experiment entry points.

AI assistance: OpenAI Codex generated the initial package scaffold on
November 23, 2026.
"""

from .autoencoder import run_autoencoder_experiment
from .alarm_control import run_alarm_control_experiment
from .pca import run_pca_baseline
from .score_calibration import run_score_calibration_experiment
from .temporal import run_temporal_experiment
from .supervised import run_supervised_experiment
from .sequence import run_sequence_experiment
from .ensemble import run_ensemble_experiment
from .error_analysis import run_error_analysis
from .comparison import run_controlled_comparison
from .locked import run_locked_evaluation
from .zscore import run_zscore_baseline
from .noboom_threshold import run_noboom_threshold_reproduction
from .noboom_alarm_control import run_noboom_alarm_control
from .noboom_tcn import run_noboom_tcn_challenger
from .noboom_multiscale import run_noboom_multiscale_ensemble
from .noboom_balanced import run_noboom_balanced_refinement

__all__ = [
    "run_autoencoder_experiment",
    "run_alarm_control_experiment",
    "run_pca_baseline",
    "run_score_calibration_experiment",
    "run_temporal_experiment",
    "run_supervised_experiment",
    "run_sequence_experiment",
    "run_ensemble_experiment",
    "run_error_analysis",
    "run_controlled_comparison",
    "run_locked_evaluation",
    "run_zscore_baseline",
    "run_noboom_threshold_reproduction",
    "run_noboom_alarm_control",
    "run_noboom_tcn_challenger",
    "run_noboom_multiscale_ensemble",
    "run_noboom_balanced_refinement",
]
