"""Tests for the single-cohort, five-seed NoBOOM evaluation contract."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from process_sentinel.experiments.unified_noboom import (
    _chronological_split,
    _published_results,
    _summarize_seed_runs,
)


SEEDS = [1107337247, 960131660, 946822242, 1630823562, 1934331375]
REPO_ROOT = Path(__file__).resolve().parents[1]


def test_chronological_validation_preserves_every_nominal_run() -> None:
    runs = [
        SimpleNamespace(features=np.arange(40, dtype=float).reshape(10, 4)),
        SimpleNamespace(features=np.arange(48, dtype=float).reshape(12, 4)),
    ]

    training, validation = _chronological_split(runs, 0.75)

    assert [len(values) for values in training] == [8, 9]
    assert [len(values) for values in validation] == [2, 3]
    np.testing.assert_array_equal(training[0][-1], runs[0].features[7])
    np.testing.assert_array_equal(validation[0][0], runs[0].features[8])


def test_five_seed_summary_reports_mean_and_sample_sd() -> None:
    rows = [
        {"seed": seed, "metrics": {"normalized_alarm": float(index)}}
        for index, seed in enumerate(SEEDS, start=1)
    ]

    summary = _summarize_seed_runs(rows)["normalized_alarm"]

    assert summary["mean"] == 3.0
    assert summary["sample_standard_deviation"] == pytest.approx(
        np.std([1, 2, 3, 4, 5], ddof=1)
    )


def test_deterministic_seed_summary_has_exact_zero_sd() -> None:
    rows = [
        {"seed": seed, "metrics": {"normalized_alarm": 0.25}}
        for seed in SEEDS
    ]

    summary = _summarize_seed_runs(rows)["normalized_alarm"]

    assert summary["mean"] == 0.25
    assert summary["sample_standard_deviation"] == 0.0


def test_published_results_are_not_presented_as_local_seed_runs() -> None:
    rows = _published_results(
        {
            "threshold": {
                "name": "NoBOOM threshold",
                "architecture": "statistical rule",
                "normalized_alarm": 0.15,
                "event_recall": 0.18,
                "average_alarm_frequency": 2.36,
                "early_detection_frequency": 0.07,
                "late_detection_frequency": 0.36,
            }
        }
    )

    assert rows["threshold"]["origin"] == "NoBOOM paper"
    assert "per-seed rows unavailable" in rows["threshold"]["result_basis"]
    assert "seed_runs" not in rows["threshold"]


def test_lstm_and_tcn_configs_are_distinct_temporal_architectures() -> None:
    config = yaml.safe_load(
        (REPO_ROOT / "configs/unified_noboom_evaluation.yaml").read_text(
            encoding="utf-8"
        )
    )
    lstm = config["models"]["lstm"]["architecture"]
    tcn = config["models"]["tcn"]["architecture"]

    assert lstm["family"] == "lstm"
    assert lstm["hidden_dims"] == [30, 20]
    assert tcn["family"] == "tcn"
    assert tcn["dilations"] == [1, 2, 4, 8, 16]
    assert lstm["context_length"] == tcn["context_length"] == 50
    assert lstm["prediction_horizon"] == tcn["prediction_horizon"] == 3


def test_committed_report_keeps_every_model_on_the_official_protocol() -> None:
    report = json.loads(
        (REPO_ROOT / "reports/unified_noboom_evaluation.json").read_text(
            encoding="utf-8"
        )
    )

    assert report["dataset"] == {
        "training_runs": 28,
        "training_rows": 189444,
        "test_runs": 63,
        "test_rows": 395712,
        "events": 77,
        "features": 18,
    }
    assert report["protocol"]["seeds"] == SEEDS
    assert set(report["models"]) == {
        "dual_scale_alarm_max",
        "balanced_ensemble",
        "zscore",
        "pca",
        "autoencoder",
        "transformer",
        "lstm",
        "tcn",
    }
    assert set(report["published_methods"]) == {
        "threshold",
        "kmeans",
        "eif",
        "lstm_autoencoder",
        "lstm_predictor",
    }
    for model in report["models"].values():
        if model["stochastic_training"]:
            assert [row["seed"] for row in model["seed_runs"]] == SEEDS
        else:
            assert len(model["seed_runs"]) == 1
            assert model["seed_runs"][0]["run"] == "deterministic"
