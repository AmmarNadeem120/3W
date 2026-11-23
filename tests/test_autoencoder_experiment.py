"""Tests for validation-only autoencoder selection.

AI assistance: OpenAI Codex generated these tests on November 23, 2026.
"""

from process_sentinel.experiments.autoencoder import _select_candidate


def _candidate(fpr: float, validation_loss: float, average_precision: float) -> dict:
    return {
        "best_validation_loss": validation_loss,
        "validation_normal": {"point_false_positive_rate": fpr},
        "development": {
            "average_precision": average_precision,
            "event_recall": 0.7,
            "early_detection_frequency": 0.3,
            "false_alarm_segments_per_10000_nominal": 20.0,
        },
    }


def test_autoencoder_selection_uses_validation_not_development_ap() -> None:
    candidates = {
        "validation_choice": _candidate(0.01, 0.10, 0.30),
        "development_choice": _candidate(0.01, 0.20, 0.90),
    }

    selected, qualified, development_leader = _select_candidate(candidates, 0.02)

    assert selected == "validation_choice"
    assert qualified
    assert development_leader == "development_choice"


def test_autoencoder_selection_can_be_unqualified() -> None:
    candidates = {
        "lowest_loss": _candidate(0.03, 0.10, 0.30),
        "other": _candidate(0.04, 0.20, 0.50),
    }

    selected, qualified, _ = _select_candidate(candidates, 0.02)

    assert selected == "lowest_loss"
    assert not qualified
