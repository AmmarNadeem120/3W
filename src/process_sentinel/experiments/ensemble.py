"""Grouped cross-validation of calibrated score-level ensembles.

AI assistance: OpenAI Codex generated the initial implementation on November
24, 2026.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import yaml
from sklearn.model_selection import GroupKFold

from process_sentinel.data import load_run, load_split_manifest, partition_paths
from process_sentinel.evaluation import (
    EmpiricalTailNormalizer,
    calibrate_threshold,
    evaluate_runs,
)
from process_sentinel.experiments.score_calibration import load_completed_detectors


RESULT_SCHEMA = "process_sentinel_ensemble/v1"
MODEL_SCHEMA = "process_sentinel_ensemble_model/v1"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_partition(
    root: Path,
    manifest: dict[str, Any],
    partition: str,
    target_label: str,
    expected_features: tuple[str, ...] | None = None,
):
    runs = []
    schema = expected_features
    for path in partition_paths(root, manifest, partition):
        run = load_run(path, target_label, schema)
        schema = run.feature_names
        runs.append(run)
    return runs, schema


def _score_detectors(detectors: dict[str, dict[str, Any]], runs) -> dict[str, list[np.ndarray]]:
    return {
        name: [values["detector"].score(run.features) for run in runs]
        for name, values in detectors.items()
    }


def _normalize_scores(
    calibration: dict[str, list[np.ndarray]],
    partitions: dict[str, dict[str, list[np.ndarray]]],
) -> tuple[dict[str, EmpiricalTailNormalizer], dict[str, dict[str, list[np.ndarray]]]]:
    normalizers = {
        name: EmpiricalTailNormalizer().fit(scores)
        for name, scores in calibration.items()
    }
    normalized = {
        partition: {
            name: [normalizers[name].transform(run) for run in score_runs]
            for name, score_runs in model_scores.items()
        }
        for partition, model_scores in partitions.items()
    }
    return normalizers, normalized


def _candidate_names(model_names: tuple[str, ...], settings: dict[str, Any]):
    for size in range(
        int(settings["minimum_models"]), int(settings["maximum_models"]) + 1
    ):
        for members in itertools.combinations(model_names, size):
            for aggregation in settings["aggregations"]:
                name = f"{aggregation}__{'_'.join(members)}"
                yield name, members, aggregation


def _combine(
    normalized: dict[str, list[np.ndarray]],
    members: tuple[str, ...],
    aggregation: str,
) -> list[np.ndarray]:
    result = []
    for run_index in range(len(normalized[members[0]])):
        matrix = np.column_stack(
            [normalized[member][run_index] for member in members]
        )
        if aggregation == "mean":
            result.append(np.mean(matrix, axis=1))
        elif aggregation == "max":
            result.append(np.max(matrix, axis=1))
        else:
            raise ValueError(f"Unsupported ensemble aggregation: {aggregation}")
    return result


def _subset(values: list[np.ndarray], indexes: np.ndarray) -> list[np.ndarray]:
    return [values[int(index)] for index in indexes]


def _summary(metrics: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "average_precision",
        "point_precision",
        "point_recall",
        "point_f1",
        "point_false_positive_rate",
        "event_recall",
        "early_detection_frequency",
        "late_detection_frequency",
        "median_detection_delay_steps",
        "average_alarm_segments_per_detected_event",
        "alarm_score",
        "alarm_score_per_event",
    )
    return {key: metrics[key] for key in keys}


def _selection_key(values: dict[str, Any], maximum_fpr: float, name: str):
    metrics = values["development"]
    validation = values["validation_normal"]
    return (
        validation["point_false_positive_rate"] <= maximum_fpr,
        metrics["average_precision"],
        metrics["event_recall"],
        metrics["point_f1"],
        metrics["alarm_score_per_event"],
        name,
    )


def _build_candidates(
    normalized: dict[str, dict[str, list[np.ndarray]]],
    labels: dict[str, list[np.ndarray]],
    settings: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    candidates = {}
    model_names = tuple(sorted(normalized["calibration"]))
    target_fpr = float(settings["target_calibration_false_positive_rate"])
    for name, members, aggregation in _candidate_names(model_names, settings):
        calibration_scores = _combine(
            normalized["calibration"], members, aggregation
        )
        threshold = calibrate_threshold(calibration_scores, target_fpr)
        validation_scores = _combine(normalized["validation"], members, aggregation)
        development_scores = _combine(
            normalized["development"], members, aggregation
        )
        candidates[name] = {
            "members": list(members),
            "aggregation": aggregation,
            "threshold": threshold,
            "calibration_scores": calibration_scores,
            "validation_scores": validation_scores,
            "development_scores": development_scores,
            "validation_normal": evaluate_runs(
                labels["validation"], validation_scores, threshold
            ),
            "development": evaluate_runs(
                labels["development"], development_scores, threshold
            ),
        }
    return candidates


def _cross_validate(
    candidates: dict[str, dict[str, Any]],
    development_labels: list[np.ndarray],
    groups: np.ndarray,
    settings: dict[str, Any],
) -> dict[str, Any]:
    fold_count = min(
        int(settings["cross_validation_folds"]), len(np.unique(groups))
    )
    splitter = GroupKFold(n_splits=fold_count)
    indexes = np.arange(len(development_labels))
    out_of_fold_scores = [
        np.zeros(len(values), dtype=float) for values in development_labels
    ]
    out_of_fold_alerts = [
        np.zeros(len(values), dtype=bool) for values in development_labels
    ]
    selections = []
    fold_rows = []
    maximum_fpr = float(settings["maximum_validation_false_positive_rate"])
    for fold, (train_indexes, test_indexes) in enumerate(
        splitter.split(indexes, groups=groups), start=1
    ):
        training_metrics = {
            name: evaluate_runs(
                _subset(development_labels, train_indexes),
                _subset(values["development_scores"], train_indexes),
                values["threshold"],
            )
            for name, values in candidates.items()
        }
        selected = max(
            candidates,
            key=lambda name: _selection_key(
                {
                    "development": training_metrics[name],
                    "validation_normal": candidates[name]["validation_normal"],
                },
                maximum_fpr,
                name,
            ),
        )
        selections.append(selected)
        values = candidates[selected]
        threshold = values["threshold"]
        for index in test_indexes:
            scores = values["development_scores"][int(index)]
            out_of_fold_scores[int(index)] = scores
            out_of_fold_alerts[int(index)] = scores >= threshold
        held_out = evaluate_runs(
            _subset(development_labels, test_indexes),
            _subset(values["development_scores"], test_indexes),
            threshold,
        )
        fold_rows.append(
            {
                "fold": fold,
                "selected_configuration": selected,
                "held_out_operating_points": [
                    str(value) for value in sorted(set(groups[test_indexes]))
                ],
                "training": _summary(training_metrics[selected]),
                "validation_normal": _summary(values["validation_normal"]),
                "held_out_development": _summary(held_out),
            }
        )
    cross_validated = evaluate_runs(
        development_labels,
        out_of_fold_scores,
        threshold=0.5,
        alerts_by_run=out_of_fold_alerts,
    )
    selected = max(
        candidates,
        key=lambda name: _selection_key(candidates[name], maximum_fpr, name),
    )
    return {
        "cross_validated": cross_validated,
        "selection_counts": dict(sorted(Counter(selections).items())),
        "folds": fold_rows,
        "selected_configuration": selected,
    }


def _plot_comparison(
    base_models: dict[str, dict[str, Any]], ensemble: dict[str, Any], output: Path
) -> None:
    names = [*base_models, "ensemble"]
    labels = [name.replace("_", " ").title() for name in names]
    rows = [*(base_models[name] for name in base_models), ensemble]
    positions = np.arange(len(names))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    for axis, metric, title in zip(
        axes,
        ("average_precision", "point_f1", "event_recall"),
        ("AUPRC", "Point F1", "Event Recall"),
    ):
        axis.bar(positions, [row[metric] for row in rows], color="#457B9D")
        axis.set_title(title)
        axis.set_ylim(0.0, 1.0)
        axis.set_xticks(positions, labels, rotation=22, ha="right")
        axis.grid(axis="y", alpha=0.2)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _render_report(result: dict[str, Any]) -> str:
    ensemble = result["cross_validated"]
    lines = [
        "# Calibrated Score Ensemble",
        "",
        "## Method",
        "",
        "Each base detector's continuous score is converted to negative log10 nominal tail probability using only calibration runs. This makes z-score, reconstruction, prediction, and Mahalanobis scores comparable without labels. The search evaluates mean and maximum aggregation for every two-to-five-model subset. Five grouped operating-point folds select configurations and provide out-of-fold predictions.",
        "",
        "## Cross-Validated Result",
        "",
        "| Metric | Ensemble |",
        "|---|---:|",
        f"| AUPRC | {ensemble['average_precision']:.4f} |",
        f"| Point F1 | {ensemble['point_f1']:.4f} |",
        f"| Event recall | {ensemble['event_recall']:.4f} |",
        f"| EDF | {ensemble['early_detection_frequency']:.4f} |",
        f"| ALARM/event | {ensemble['alarm_score_per_event']:.4f} |",
        "",
        "## Base Comparison",
        "",
        "| Model | AUPRC | Point F1 | Event recall |",
        "|---|---:|---:|---:|",
    ]
    for name, values in result["base_models"].items():
        lines.append(
            f"| `{name}` | {values['average_precision']:.4f} | "
            f"{values['point_f1']:.4f} | {values['event_recall']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Selection",
            "",
            f"- Configuration: `{result['selected_configuration']}`",
            f"- Members: {', '.join(result['selected_members'])}",
            f"- Aggregation: {result['selected_aggregation']}",
            f"- Validation FPR: {result['validation_normal']['point_false_positive_rate']:.4f}",
            f"- Promotion status: {'qualified' if result['qualified'] else 'rejected'}",
            "",
            "The ensemble is promoted only if out-of-fold AUPRC beats every base model and the selected configuration meets the 2% validation-FPR ceiling. The locked test partition was not loaded or scored.",
            "",
        ]
    )
    return "\n".join(lines)


def run_ensemble_experiment(config_path: Path) -> dict[str, Any]:
    """Cross-validate score-level combinations without retraining base models."""
    config_path = config_path.resolve()
    repo_root = config_path.parent.parent
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if config.get("evaluation_partition") == "locked_test" or config.get(
        "locked_test_enabled"
    ):
        raise ValueError("The locked test is disabled during ensemble development")
    dataset_root = (repo_root / config["dataset_root"]).resolve()
    manifest_path = (repo_root / config["split_manifest"]).resolve()
    manifest = load_split_manifest(manifest_path)
    target_label = config["target_label"]
    if target_label != manifest["target_label"]:
        raise ValueError("Config target label does not match the split manifest")
    fit_runs, feature_names = _load_partition(
        dataset_root, manifest, "fit_normal", target_label
    )
    calibration_runs, _ = _load_partition(
        dataset_root, manifest, "calibration_normal", target_label, feature_names
    )
    validation_runs, _ = _load_partition(
        dataset_root, manifest, "validation_normal", target_label, feature_names
    )
    development_runs, _ = _load_partition(
        dataset_root,
        manifest,
        config["evaluation_partition"],
        target_label,
        feature_names,
    )
    labels = {
        "calibration": [run.labels for run in calibration_runs],
        "validation": [run.labels for run in validation_runs],
        "development": [run.labels for run in development_runs],
    }
    detectors = load_completed_detectors(
        repo_root,
        config,
        manifest,
        target_label,
        feature_names,
        fit_runs,
    )
    raw_scores = {
        "calibration": _score_detectors(detectors, calibration_runs),
        "validation": _score_detectors(detectors, validation_runs),
        "development": _score_detectors(detectors, development_runs),
    }
    normalizers, normalized = _normalize_scores(
        raw_scores["calibration"], raw_scores
    )
    settings = dict(config["search"])
    candidates = _build_candidates(normalized, labels, settings)
    groups = np.asarray([run.operating_point for run in development_runs])
    controlled = _cross_validate(
        candidates, labels["development"], groups, settings
    )
    selected_name = controlled["selected_configuration"]
    selected = candidates[selected_name]
    base_models = {
        name: evaluate_runs(
            labels["development"],
            raw_scores["development"][name],
            float(values["threshold"]),
        )
        for name, values in detectors.items()
    }
    best_base_auprc = max(value["average_precision"] for value in base_models.values())
    qualified = (
        controlled["cross_validated"]["average_precision"] > best_base_auprc
        and selected["validation_normal"]["point_false_positive_rate"]
        <= float(settings["maximum_validation_false_positive_rate"])
    )
    serializable_candidates = {
        name: {
            "members": values["members"],
            "aggregation": values["aggregation"],
            "threshold": values["threshold"],
            "validation_normal": _summary(values["validation_normal"]),
            "development": _summary(values["development"]),
        }
        for name, values in candidates.items()
    }
    result = {
        "schema": RESULT_SCHEMA,
        "method": "empirical-tail calibrated score ensemble",
        "config": str(config_path.relative_to(repo_root)).replace("\\", "/"),
        "config_sha256": _sha256(config_path),
        "split_manifest": str(manifest_path.relative_to(repo_root)).replace("\\", "/"),
        "split_manifest_sha256": _sha256(manifest_path),
        "dataset_fingerprint_sha256": manifest["source_fingerprint_sha256"],
        "target_label": target_label,
        "candidate_count": len(candidates),
        "selected_configuration": selected_name,
        "selected_members": selected["members"],
        "selected_aggregation": selected["aggregation"],
        "threshold": selected["threshold"],
        "validation_normal": selected["validation_normal"],
        "development_fit": selected["development"],
        "cross_validated": controlled["cross_validated"],
        "selection_counts": controlled["selection_counts"],
        "folds": controlled["folds"],
        "base_models": base_models,
        "candidates": serializable_candidates,
        "qualified": qualified,
        "locked_test_scored": False,
    }
    outputs = {
        name: (repo_root / relative).resolve()
        for name, relative in config["outputs"].items()
    }
    for path in outputs.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    _plot_comparison(base_models, controlled["cross_validated"], outputs["figure"])
    artifact = {
        "schema": MODEL_SCHEMA,
        "dataset_fingerprint_sha256": manifest["source_fingerprint_sha256"],
        "target_label": target_label,
        "configuration": selected_name,
        "members": selected["members"],
        "aggregation": selected["aggregation"],
        "threshold": selected["threshold"],
        "qualified": qualified,
        "normalizers": {
            name: normalizer.metadata() for name, normalizer in normalizers.items()
        },
    }
    outputs["model"].write_text(
        json.dumps(artifact, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    outputs["metrics"].write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    outputs["report"].write_text(
        _render_report(result), encoding="utf-8", newline="\n"
    )
    return result
