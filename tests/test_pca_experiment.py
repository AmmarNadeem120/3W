"""Tests for PCA candidate qualification and selection.

AI assistance: OpenAI Codex generated these tests on November 23, 2026.
"""

from process_sentinel.experiments.pca import _select_candidate


def _candidate(fpr: float, average_precision: float, event_recall: float) -> dict:
    return {
        "validation_normal": {"point_false_positive_rate": fpr},
        "development": {
            "average_precision": average_precision,
            "event_recall": event_recall,
            "early_detection_frequency": 0.25,
            "false_alarm_segments_per_10000_nominal": 20.0,
        },
    }


def test_pca_selection_distinguishes_leader_from_qualified_candidate() -> None:
    candidates = {
        "high_ap_unqualified": _candidate(0.05, 0.50, 0.80),
        "lower_ap_qualified": _candidate(0.01, 0.40, 0.70),
    }

    leader, selected = _select_candidate(candidates, maximum_validation_fpr=0.02)

    assert leader == "high_ap_unqualified"
    assert selected == "lower_ap_qualified"


def test_pca_selection_returns_none_when_no_configuration_qualifies() -> None:
    candidates = {
        "first": _candidate(0.05, 0.50, 0.80),
        "second": _candidate(0.03, 0.40, 0.70),
    }

    leader, selected = _select_candidate(candidates, maximum_validation_fpr=0.02)

    assert leader == "first"
    assert selected is None
