"""Tests for dashboard-facing model and replay semantics.

AI assistance: OpenAI Codex generated these tests on November 27-28, 2026.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from process_sentinel.dashboard import (
    COURSE_MODEL_KEYS,
    DUAL_SCALE_MODEL_KEYS,
    FOCAL_MODEL_KEYS,
    PAPER_MODEL_KEYS,
    current_verdict,
    event_outcomes,
    format_duration,
    load_model_catalog,
    scenario_options,
    summarize_run,
    threshold_status,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_catalog_includes_every_completed_model_family() -> None:
    catalog = load_model_catalog(REPO_ROOT)

    assert set(catalog) == {
        "dual_scale_alarm_max",
        "balanced_ensemble",
        "paper_threshold",
        "paper_kmeans",
        "paper_eif",
        "paper_lstm_ae",
        "paper_lstm_p",
        "noboom_threshold",
        "noboom_alarm_control",
        "noboom_tcn",
        "zscore",
        "pca",
        "autoencoder",
        "transformer",
        "tcn",
        "sequence",
        "lstm",
        "project_ensemble",
        "supervised_verifier",
    }
    assert catalog["zscore"].status == "Comparison architecture"
    assert catalog["zscore"].role == "Comparison architecture"
    assert catalog["zscore"].result_basis == "Measured deterministic result"
    assert catalog["zscore"].cohort == "benchmark"
    assert catalog["zscore"].cohort_label == (
        "Unified NoBOOM 28-train / 63-test protocol"
    )
    assert catalog["balanced_ensemble"].replay_available
    assert catalog["paper_kmeans"].replay_available is False
    assert catalog["paper_kmeans"].origin == "NoBOOM paper"
    assert catalog["paper_kmeans"].metrics["alarm_burden"] == 1.2
    assert len(PAPER_MODEL_KEYS) == 5
    assert COURSE_MODEL_KEYS == (
        "zscore",
        "pca",
        "autoencoder",
        "transformer",
        "lstm",
        "tcn",
    )
    assert DUAL_SCALE_MODEL_KEYS == (
        "balanced_ensemble",
    )
    assert len(FOCAL_MODEL_KEYS) == 12
    assert all(catalog[key].cohort == "benchmark" for key in FOCAL_MODEL_KEYS)
    assert catalog["balanced_ensemble"].name == (
        "Ideal-directed dual-scale detector"
    )


def test_scenario_options_replace_filenames_with_domain_labels() -> None:
    fault = SimpleNamespace(
        labels=np.asarray([0, 1, 2, 0], dtype=np.int8),
        operating_point="operating_point_007",
        path=Path("test_anormal_experiment_019.csv"),
    )
    normal = SimpleNamespace(
        labels=np.zeros(61, dtype=np.int8),
        operating_point="operating_point_032",
        path=Path("test_normal_experiment_004.csv"),
    )

    options = scenario_options({"fault.csv": fault, "normal.csv": normal})

    assert options[0]["label"].startswith("Fault scenario 01 | Test condition 7")
    assert "1 fault event" in options[0]["label"]
    assert options[1]["label"].startswith("Normal scenario 01 | Test condition 32")
    assert "test_anormal" not in options[0]["label"]


def test_current_verdict_distinguishes_detection_miss_and_false_alarm() -> None:
    labels = np.asarray([0, 1, 2, 3, 0], dtype=np.int8)

    detected = current_verdict(labels, np.asarray([0, 0, 1, 0, 0]), 2)
    missed = current_verdict(labels, np.zeros(5, dtype=bool), 2)
    false_alarm = current_verdict(labels, np.asarray([1, 0, 0, 0, 0]), 0)
    warmup = current_verdict(labels, np.zeros(5, dtype=bool), 1, warmup_steps=3)

    assert detected["title"] == "FAULT DETECTED"
    assert missed["title"] == "FAULT PRESENT - NO ALARM"
    assert false_alarm["title"] == "FALSE ALARM"
    assert warmup["title"] == "MODEL WARMUP"


def test_event_outcomes_and_run_summary_use_plain_language() -> None:
    labels = np.asarray([0, 1, 2, 0, 1, 2, 3, 0], dtype=np.int8)
    alerts = np.asarray([1, 1, 0, 0, 0, 0, 1, 0], dtype=bool)

    outcomes = event_outcomes(labels, alerts)
    summary = summarize_run(labels, alerts)

    assert outcomes[0]["Model result"] == "Caught early"
    assert outcomes[1]["Model result"] == "Caught during recovery"
    assert summary == {
        "events": 2,
        "detected": 2,
        "missed": 0,
        "false_alarm_segments": 1,
        "alarm_segments": 2,
    }
    assert format_duration(65) == "1:05"
    assert format_duration(None) == "Not detected"


def test_threshold_status_uses_plain_percentage_language() -> None:
    assert threshold_status(0.49) == "51% below threshold"
    assert threshold_status(1.0) == "At alert threshold"
    assert threshold_status(1.18) == "18% above threshold"
