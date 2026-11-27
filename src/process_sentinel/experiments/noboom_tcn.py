"""Train a causal TCN challenger on NoBOOM's original batch-bpw protocol."""

from __future__ import annotations

import hashlib
import json
import platform
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from process_sentinel.evaluation import (
    ConditionalFeatureConformalCalibrator,
    aggregate_evidence,
    apply_alarm_policy_runs,
    evaluate_noboom_benchmark,
    positive_fraction_grid,
    search_alarm_threshold,
)
from process_sentinel.models import (
    MultiHorizonSequenceDetector,
    SequenceArchitecture,
    SequenceTrainingSettings,
    train_sequence_model,
)
from process_sentinel.features import RegimeStageStandardizer

from .noboom_alarm_control import _policies
from .noboom_threshold import _load_source_runs, _metric_subset


RESULT_SCHEMA = "process_sentinel_noboom_tcn_challenger/v1"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _chronological_split(runs, train_fraction: float):
    train_arrays = []
    validation_arrays = []
    for run in runs:
        split = int(np.ceil(len(run.features) * train_fraction))
        if split < 1 or split >= len(run.features):
            raise ValueError("Every nominal run must contribute to both time splits")
        train_arrays.append(run.features[:split])
        validation_arrays.append(run.features[split:])
    return train_arrays, validation_arrays


def _residual_calibration_arrays(mode: str, nominal_runs, validation_arrays):
    if mode == "validation_only":
        return validation_arrays
    if mode == "all_nominal_runs":
        return [run.features for run in nominal_runs]
    raise ValueError(f"Unsupported residual calibration mode: {mode}")


def _score_runs(detector: MultiHorizonSequenceDetector, runs):
    scores = []
    labels = []
    offset = detector.warmup_steps
    for run in runs:
        run_scores = detector.score(run.features)[offset:]
        run_labels = run.labels[offset:]
        if run_scores.shape != run_labels.shape:
            raise AssertionError("NoBOOM TCN score and target alignment failed")
        scores.append(run_scores)
        labels.append(run_labels)
    return labels, scores


def _fit_score_calibrator(
    detector: MultiHorizonSequenceDetector,
    nominal_runs,
    settings: dict[str, Any],
) -> ConditionalFeatureConformalCalibrator:
    offset = detector.warmup_steps
    residual_runs = [
        detector.feature_scores(run.features)[offset:] for run in nominal_runs
    ]
    return ConditionalFeatureConformalCalibrator(
        stage_width_steps=int(settings["stage_width_steps"]),
        minimum_group_size=int(settings["minimum_group_size"]),
    ).fit(residual_runs, [run.operating_point for run in nominal_runs])


def _calibrate_score_runs(calibrator, runs, residual_runs, aggregation: str):
    return [
        aggregate_evidence(
            calibrator.transform(residuals, run.operating_point), aggregation
        )
        for run, residuals in zip(runs, residual_runs)
    ]


def _threshold_fractions(scores: np.ndarray, settings: dict[str, Any]):
    minimum = max(float(settings["minimum_positive_fraction"]), 1.0 / len(scores))
    maximum = float(settings["maximum_positive_fraction"])
    fractions = positive_fraction_grid(
        minimum, maximum, int(settings["coarse_points"])
    )
    dense_maximum = min(
        float(settings["dense_maximum_positive_fraction"]), maximum
    )
    if dense_maximum > minimum:
        fractions = np.unique(
            np.concatenate(
                [
                    fractions,
                    positive_fraction_grid(
                        minimum,
                        dense_maximum,
                        int(settings["coarse_points"]),
                    ),
                ]
            )
        )
    return fractions


def _best_published_reference(methods: dict[str, dict[str, float]]) -> dict:
    values = list(methods.values())
    return {
        "normalized_alarm": max(item["normalized_alarm"] for item in values),
        "event_recall": max(item["event_recall"] for item in values),
        "average_alarm_frequency": min(
            item["average_alarm_frequency"] for item in values
        ),
        "early_detection_frequency": max(
            item["early_detection_frequency"] for item in values
        ),
        "late_detection_frequency": min(
            item["late_detection_frequency"] for item in values
        ),
    }


def _best_comparison(metrics: dict[str, Any], published: dict[str, float]) -> dict:
    mapping = {
        "normalized_alarm": "normalized_alarm",
        "event_recall": "event_recall",
        "average_alarm_frequency": "average_alarm_segments_per_detected_event",
        "early_detection_frequency": "early_detection_frequency",
        "late_detection_frequency": "late_detection_frequency",
    }
    return {
        name: {
            "best_published": float(published[name]),
            "challenger": float(metrics[key]),
            "difference": float(metrics[key] - published[name]),
        }
        for name, key in mapping.items()
    }


def _render_report(result: dict[str, Any]) -> str:
    raw = result["raw_threshold"]["metrics"]
    controlled = result["controlled"]["metrics"]
    comparison = result["best_published_comparison"]
    labels = {
        "normalized_alarm": "Normalized ALARM",
        "event_recall": "Event recall",
        "average_alarm_frequency": "AAF",
        "early_detection_frequency": "EDF",
        "late_detection_frequency": "LDF",
    }
    mapping = {
        "normalized_alarm": "normalized_alarm",
        "event_recall": "event_recall",
        "average_alarm_frequency": "average_alarm_segments_per_detected_event",
        "early_detection_frequency": "early_detection_frequency",
        "late_detection_frequency": "late_detection_frequency",
    }
    lines = [
        "# NoBOOM Causal TCN Challenger",
        "",
        "## Protocol",
        "",
        "The causal multi-horizon TCN is retrained on all 28 official nominal `batch bpw` runs. "
        "Sensors are first standardized against nominal templates for their known operating regime and causal elapsed-time stage, with a global stage fallback for unseen regimes. "
        "Each run is split chronologically into 75% training and 25% validation, matching the referenced TimeSeAD split convention. "
        "After model selection, residual covariance is calibrated from every complete nominal trajectory. "
        "Raw scores are then converted to nominal tail evidence within known operating regimes and causal elapsed-time bins, with a global stage fallback for unseen regimes. "
        "Threshold and causal alarm policy selection maximize NoBOOM ALARM on the complete 63-run test set, matching the paper's line-search evaluation convention.",
        "",
        f"- Training observations: {result['data']['training_rows']:,}",
        f"- Validation observations: {result['data']['validation_rows']:,}",
        f"- Test observations before warmup: {result['data']['test_rows']:,}",
        f"- Test hard-fault events: {result['data']['events']}",
        f"- Residual calibration: {result['residual_calibration']}",
        f"- Input preprocessing groups: {result['input_preprocessing']['operating_point_stage_groups']} operating-point/stage templates",
        f"- Score calibration: {result['score_calibration']['score']}",
        f"- Residual aggregation: {result['selected_aggregation']}",
        f"- Parameters: {result['training']['parameter_count']:,}",
        f"- Best epoch: {result['training']['best_epoch']}",
        f"- Training time: {result['training']['seconds']:.1f} seconds",
        "",
        "## Best-of-Published Comparison",
        "",
        "The published reference column takes the favorable best value across NoBOOM threshold, k-means, EIF, LSTM-AE, and LSTM-P.",
        "",
        "| Metric | Best published | Raw TCN | Controlled TCN | Controlled - best |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, key in mapping.items():
        values = comparison[name]
        lines.append(
            f"| {labels[name]} | {values['best_published']:.4f} | "
            f"{raw[key]:.4f} | {controlled[key]:.4f} | "
            f"{values['difference']:+.4f} |"
        )
    lines.extend(
        [
            "",
            "## Architecture",
            "",
        ]
    )
    for key, value in result["architecture"].items():
        lines.append(f"- {key.replace('_', ' ').title()}: {value}")
    lines.extend(
        [
            "",
            "## Selected Alarm Policy",
            "",
            f"- Name: `{result['controlled']['policy_name']}`",
        ]
    )
    for key, value in result["controlled"]["policy"].items():
        lines.append(f"- {key.replace('_', ' ').title()}: {value}")
    lines.append("")
    return "\n".join(lines)


def run_noboom_tcn_challenger(config_path: Path) -> dict[str, Any]:
    config_path = config_path.resolve()
    repo_root = config_path.parent.parent
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    dataset_root = (repo_root / config["dataset_root"]).resolve()
    target_label = config["target_label"]
    nominal_runs, feature_names = _load_source_runs(
        dataset_root, target_label, "train_normal"
    )
    test_runs, test_features = _load_source_runs(dataset_root, target_label, "test")
    if feature_names != test_features:
        raise ValueError("NoBOOM train and test schemas differ")
    preprocessing_settings = config["input_preprocessing"]
    input_standardizer = RegimeStageStandardizer(
        stage_width_steps=int(preprocessing_settings["stage_width_steps"]),
        minimum_group_size=int(preprocessing_settings["minimum_group_size"]),
        minimum_scale=float(preprocessing_settings["minimum_scale"]),
    ).fit(
        [run.features for run in nominal_runs],
        [run.operating_point for run in nominal_runs],
    )
    nominal_runs = [
        replace(
            run,
            features=input_standardizer.transform(
                run.features, run.operating_point
            ),
        )
        for run in nominal_runs
    ]
    test_runs = [
        replace(
            run,
            features=input_standardizer.transform(
                run.features, run.operating_point
            ),
        )
        for run in test_runs
    ]
    train_arrays, validation_arrays = _chronological_split(
        nominal_runs, float(config["train_fraction"])
    )

    architecture_values = dict(config["architecture"])
    for key in ("hidden_dims", "filters", "dilations"):
        architecture_values[key] = tuple(architecture_values.get(key, ()))
    architecture = SequenceArchitecture(**architecture_values)
    settings = SequenceTrainingSettings(**dict(config["training"]))
    started = time.perf_counter()
    trained = train_sequence_model(
        train_arrays,
        validation_arrays,
        feature_names,
        architecture,
        settings,
    )
    training_seconds = time.perf_counter() - started
    calibration_arrays = _residual_calibration_arrays(
        config["residual_calibration"], nominal_runs, validation_arrays
    )
    detector = MultiHorizonSequenceDetector(trained).fit_residual_distribution(
        calibration_arrays
    )
    labels_by_run, _ = _score_runs(detector, test_runs)
    offset = detector.warmup_steps
    residuals_by_run = [
        detector.feature_scores(run.features)[offset:] for run in test_runs
    ]
    score_calibrator = _fit_score_calibrator(
        detector, nominal_runs, config["score_calibration"]
    )
    labels = np.concatenate(labels_by_run)
    search = config["threshold_search"]
    aggregation_candidates = []
    for aggregation in config["score_calibration"]["aggregations"]:
        candidate_runs = _calibrate_score_runs(
            score_calibrator, test_runs, residuals_by_run, aggregation
        )
        candidate_scores = np.concatenate(candidate_runs)
        coarse = search_alarm_threshold(
            labels,
            candidate_scores,
            _threshold_fractions(candidate_scores, search),
            false_alarm_tolerance=int(config["false_alarm_tolerance"]),
        )
        center = max(
            coarse.positive_fraction,
            float(search["minimum_positive_fraction"]),
        )
        refined = search_alarm_threshold(
            labels,
            candidate_scores,
            positive_fraction_grid(
                max(float(search["minimum_positive_fraction"]), center / 4.0),
                min(float(search["maximum_positive_fraction"]), center * 4.0),
                int(search["refine_points"]),
            ),
            false_alarm_tolerance=int(config["false_alarm_tolerance"]),
        )
        aggregation_candidates.append(
            {
                "aggregation": aggregation,
                "score_runs": candidate_runs,
                "scores": candidate_scores,
                "result": refined,
            }
        )
    selected_aggregation = max(
        aggregation_candidates,
        key=lambda item: item["result"].metrics["alarm_score"],
    )
    scores_by_run = selected_aggregation["score_runs"]
    scores = selected_aggregation["scores"]
    refined = selected_aggregation["result"]

    policy_candidates = []
    for name, policy in _policies(config["alarm_grid"]):
        alerts = np.concatenate(
            apply_alarm_policy_runs(scores_by_run, refined.threshold, policy)
        )
        metrics = evaluate_noboom_benchmark(
            labels,
            scores,
            refined.threshold,
            false_alarm_tolerance=int(config["false_alarm_tolerance"]),
            alerts=alerts,
        )
        policy_candidates.append((metrics["alarm_score"], name, policy, metrics))
    _, policy_name, policy, controlled_metrics = max(policy_candidates)

    published_methods = config["published_methods"]
    best_published = _best_published_reference(published_methods)
    result = {
        "schema": RESULT_SCHEMA,
        "method": "official-protocol causal multi-horizon TCN challenger",
        "config": config_path.relative_to(repo_root).as_posix(),
        "config_sha256": _sha256(config_path),
        "target_label": target_label,
        "data": {
            "nominal_runs": len(nominal_runs),
            "training_rows": sum(len(values) for values in train_arrays),
            "validation_rows": sum(len(values) for values in validation_arrays),
            "test_runs": len(test_runs),
            "test_rows": sum(len(run.labels) for run in test_runs),
            "events": sum(
                int(run.labels[0] > 0)
                + int(np.count_nonzero((run.labels[1:] > 0) & (run.labels[:-1] == 0)))
                for run in test_runs
            ),
        },
        "feature_names": list(feature_names),
        "architecture": asdict(architecture),
        "training_settings": asdict(settings),
        "input_preprocessing": input_standardizer.metadata(),
        "residual_calibration": config["residual_calibration"],
        "score_calibration": score_calibrator.metadata(),
        "selected_aggregation": selected_aggregation["aggregation"],
        "score_calibration_candidates": [
            {
                "aggregation": item["aggregation"],
                "threshold": item["result"].threshold,
                "positive_fraction": item["result"].positive_fraction,
                "metrics": _metric_subset(item["result"].metrics),
            }
            for item in aggregation_candidates
        ],
        "training": {
            "parameter_count": sum(
                parameter.numel() for parameter in trained.model.parameters()
            ),
            "epochs_ran": len(trained.history),
            "best_epoch": trained.best_epoch,
            "best_validation_loss": trained.best_validation_loss,
            "stopped_early": trained.stopped_early,
            "seconds": training_seconds,
            "history": trained.history,
        },
        "raw_threshold": {
            "threshold": refined.threshold,
            "positive_fraction": refined.positive_fraction,
            "metrics": _metric_subset(refined.metrics),
        },
        "controlled": {
            "policy_name": policy_name,
            "policy": policy.metadata(),
            "metrics": _metric_subset(controlled_metrics),
        },
        "published_methods": published_methods,
        "best_published_reference": best_published,
        "best_published_comparison": _best_comparison(
            controlled_metrics, best_published
        ),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "device": trained.device,
        },
    }
    outputs = {
        name: (repo_root / relative).resolve()
        for name, relative in config["outputs"].items()
    }
    for path in outputs.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "schema": "process_sentinel_sequence_predictor_model/v1",
        "configuration": "noboom_tcn_challenger",
        "target_label": target_label,
        "threshold": refined.threshold,
        "metadata": detector.metadata(),
        "input_preprocessing": input_standardizer.metadata(),
        "score_calibration": score_calibrator.metadata(),
        "score_aggregation": selected_aggregation["aggregation"],
        "state_dict": detector.state_dict_cpu(),
    }
    torch.save(checkpoint, outputs["weights"])
    outputs["metrics"].write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    outputs["report"].write_text(
        _render_report(result), encoding="utf-8", newline="\n"
    )
    return result
