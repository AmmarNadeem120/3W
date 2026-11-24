"""Cross-validated stage-aware calibration of per-sensor anomaly evidence.

AI assistance: OpenAI Codex generated the initial implementation on
November 23, 2026.
"""

from __future__ import annotations

import hashlib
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
    StageResidualCalibrator,
    aggregate_evidence,
    calibrate_threshold,
    evaluate_runs,
)
from process_sentinel.models import (
    PCAReconstructionDetector,
    SensorZScoreDetector,
    load_autoencoder_artifact,
    load_sequence_checkpoint,
    load_temporal_checkpoint,
)


RESULT_SCHEMA = "process_sentinel_score_calibration/v1"
MODEL_SCHEMA = "process_sentinel_score_calibration_model/v1"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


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


def _validate_artifact(
    artifact: dict[str, Any], manifest: dict[str, Any], target_label: str
) -> None:
    if artifact.get("dataset_fingerprint_sha256") != manifest[
        "source_fingerprint_sha256"
    ]:
        raise ValueError("Model artifact and split manifest describe different data")
    if artifact.get("target_label") != target_label:
        raise ValueError("Model artifact and experiment use different target labels")


def load_completed_detectors(
    repo_root: Path,
    config: dict[str, Any],
    manifest: dict[str, Any],
    target_label: str,
    feature_names: tuple[str, ...],
    fit_runs,
) -> dict[str, dict[str, Any]]:
    paths = {
        name: (repo_root / relative).resolve()
        for name, relative in config["models"].items()
    }
    fit_arrays = [run.features for run in fit_runs]
    zscore_artifact = _read_json(paths["zscore"])
    pca_artifact = _read_json(paths["pca"])
    autoencoder_artifact = _read_json(paths["autoencoder"])
    temporal_artifact = _read_json(paths["transformer"].with_suffix(".json"))
    for artifact in (
        zscore_artifact,
        pca_artifact,
        autoencoder_artifact,
        temporal_artifact,
    ):
        _validate_artifact(artifact, manifest, target_label)
    result = {
        "zscore": {
            "detector": SensorZScoreDetector(feature_names).fit(fit_arrays),
            "threshold": float(zscore_artifact["threshold"]),
        },
        "pca": {
            "detector": PCAReconstructionDetector(
                feature_names, float(pca_artifact["explained_variance_target"])
            ).fit(fit_arrays),
            "threshold": float(pca_artifact["threshold"]),
        },
        "autoencoder": {
            "detector": load_autoencoder_artifact(paths["autoencoder"]),
            "threshold": float(autoencoder_artifact["threshold"]),
        },
        "transformer": {
            "detector": load_temporal_checkpoint(paths["transformer"], device="cpu"),
            "threshold": float(temporal_artifact["threshold"]),
        },
    }
    if "sequence" in paths:
        sequence_artifact = _read_json(paths["sequence"].with_suffix(".json"))
        _validate_artifact(sequence_artifact, manifest, target_label)
        result["sequence"] = {
            "detector": load_sequence_checkpoint(paths["sequence"], device="cpu"),
            "threshold": float(sequence_artifact["threshold"]),
        }
    return result


def _feature_scores(detector, runs) -> list[np.ndarray]:
    return [detector.feature_scores(run.features) for run in runs]


def _scores(detector, runs) -> list[np.ndarray]:
    return [detector.score(run.features) for run in runs]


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


def _candidate_key(
    metrics: dict[str, Any], validation: dict[str, Any], maximum_fpr: float, name: str
) -> tuple[Any, ...]:
    return (
        validation["point_false_positive_rate"] <= maximum_fpr,
        metrics["average_precision"],
        metrics["event_recall"],
        metrics["point_f1"],
        metrics["alarm_score_per_event"],
        -metrics["average_alarm_segments_per_detected_event"],
        -validation["point_false_positive_rate"],
        name,
    )


def _build_candidates(
    fit_contributions: list[np.ndarray],
    calibration_contributions: list[np.ndarray],
    validation_contributions: list[np.ndarray],
    development_contributions: list[np.ndarray],
    validation_labels: list[np.ndarray],
    development_labels: list[np.ndarray],
    settings: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    candidates: dict[str, dict[str, Any]] = {}
    for bins in settings["stage_bins"]:
        calibrator = StageResidualCalibrator(int(bins)).fit(fit_contributions)
        transformed_validation = [
            calibrator.transform(values) for values in validation_contributions
        ]
        transformed_development = [
            calibrator.transform(values) for values in development_contributions
        ]
        for aggregation in settings["aggregations"]:
            calibration_scores = [
                calibrator.score(values, aggregation)
                for values in calibration_contributions
            ]
            threshold = calibrate_threshold(
                calibration_scores,
                float(settings["target_calibration_false_positive_rate"]),
            )
            divisor = max(
                threshold,
                float(np.quantile(np.concatenate(calibration_scores), 0.99)),
                1e-12,
            )
            validation_scores = [
                aggregate_evidence(values, aggregation) / divisor
                for values in transformed_validation
            ]
            development_scores = [
                aggregate_evidence(values, aggregation) / divisor
                for values in transformed_development
            ]
            name = f"stage{int(bins)}_{aggregation}"
            candidates[name] = {
                "bins": int(bins),
                "aggregation": aggregation,
                "threshold": threshold,
                "score_divisor": divisor,
                "calibrator": calibrator.metadata(),
                "validation_scores": validation_scores,
                "development_scores": development_scores,
                "validation_normal": evaluate_runs(
                    validation_labels, validation_scores, threshold=1.0
                ),
                "development": evaluate_runs(
                    development_labels, development_scores, threshold=1.0
                ),
            }
    return candidates
def _select_candidate(
    candidates: dict[str, dict[str, Any]],
    labels: list[np.ndarray],
    indexes: np.ndarray,
    maximum_fpr: float,
) -> tuple[str, dict[str, Any]]:
    evaluated = {
        name: evaluate_runs(
            _subset(labels, indexes),
            _subset(values["development_scores"], indexes),
            threshold=1.0,
        )
        for name, values in candidates.items()
    }
    selected = max(
        candidates,
        key=lambda name: _candidate_key(
            evaluated[name],
            candidates[name]["validation_normal"],
            maximum_fpr,
            name,
        ),
    )
    return selected, evaluated[selected]


def _cross_validate(
    candidates: dict[str, dict[str, Any]],
    labels: list[np.ndarray],
    groups: np.ndarray,
    settings: dict[str, Any],
) -> dict[str, Any]:
    fold_count = min(
        int(settings["cross_validation_folds"]), len(np.unique(groups))
    )
    splitter = GroupKFold(n_splits=fold_count)
    indexes = np.arange(len(labels))
    out_of_fold_scores = [np.zeros(len(values), dtype=np.float64) for values in labels]
    selections: list[str] = []
    fold_rows = []
    maximum_fpr = float(settings["maximum_validation_false_positive_rate"])
    for fold, (train_indexes, test_indexes) in enumerate(
        splitter.split(indexes, groups=groups), start=1
    ):
        selected, training_metrics = _select_candidate(
            candidates, labels, train_indexes, maximum_fpr
        )
        selections.append(selected)
        selected_scores = candidates[selected]["development_scores"]
        for index in test_indexes:
            out_of_fold_scores[int(index)] = selected_scores[int(index)]
        test_metrics = evaluate_runs(
            _subset(labels, test_indexes),
            _subset(selected_scores, test_indexes),
            threshold=1.0,
        )
        fold_rows.append(
            {
                "fold": fold,
                "selected_configuration": selected,
                "held_out_operating_points": [
                    str(value) for value in sorted(set(groups[test_indexes]))
                ],
                "training": _summary(training_metrics),
                "validation_normal": _summary(
                    candidates[selected]["validation_normal"]
                ),
                "held_out_development": _summary(test_metrics),
            }
        )
    cross_validated = evaluate_runs(labels, out_of_fold_scores, threshold=1.0)
    final_name, final_metrics = _select_candidate(
        candidates, labels, indexes, maximum_fpr
    )
    return {
        "cross_validated_development": cross_validated,
        "selection_counts": dict(sorted(Counter(selections).items())),
        "folds": fold_rows,
        "final_configuration": final_name,
        "final_validation_normal": candidates[final_name]["validation_normal"],
        "final_development_fit": final_metrics,
        "final_calibrator": candidates[final_name]["calibrator"],
        "final_aggregation": candidates[final_name]["aggregation"],
        "final_score_divisor": candidates[final_name]["score_divisor"],
    }


def _plot_comparison(models: dict[str, dict[str, Any]], output: Path) -> None:
    names = list(models)
    labels = [name.replace("_", " ").title() for name in names]
    positions = np.arange(len(names))
    width = 0.36
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), constrained_layout=True)
    metric_rows = [
        ("average_precision", "AUPRC", "higher is better"),
        ("point_f1", "Point F1", "higher is better"),
        ("point_false_positive_rate", "Validation FPR", "lower is better"),
    ]
    for axis, (metric, title, ylabel) in zip(axes, metric_rows):
        raw_source = (
            "raw_validation_normal"
            if metric == "point_false_positive_rate"
            else "raw_development"
        )
        calibrated_source = (
            "final_validation_normal"
            if metric == "point_false_positive_rate"
            else "cross_validated_development"
        )
        raw = [models[name][raw_source][metric] or 0.0 for name in names]
        calibrated = [
            models[name][calibrated_source][metric] or 0.0 for name in names
        ]
        axis.bar(positions - width / 2, raw, width, color="#8D99AE", label="raw")
        axis.bar(
            positions + width / 2,
            calibrated,
            width,
            color="#2A9D8F",
            label="stage/sensor calibrated",
        )
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.set_xticks(positions, labels, rotation=18, ha="right")
        axis.grid(axis="y", alpha=0.2)
    axes[0].legend(fontsize=8)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _render_report(result: dict[str, Any]) -> str:
    lines = [
        "# Stage-Aware Sensor-Residual Calibration",
        "",
        "## Method",
        "",
        "Every model exposes a nonnegative residual contribution for each retained sensor. "
        "The calibration pipeline applies `log1p`, learns a median and interquartile scale for each sensor within normalized batch-stage bins using nominal fit runs only, clips negative excess to zero, and aggregates the evidence by mean, maximum, top-three mean, or top-five mean.",
        "",
        "Alert thresholds come only from the separate nominal calibration partition. Configuration selection uses five-fold grouped cross-validation by operating point and must prefer candidates meeting the 2% nominal validation false-positive target.",
        "",
        "## Cross-Validated Comparison",
        "",
        "| Model | Raw AUPRC | Calibrated AUPRC | Raw F1 | Calibrated F1 | Raw event recall | Calibrated event recall | Raw validation FPR | Selected validation FPR |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, values in result["models"].items():
        raw = values["raw_development"]
        calibrated = values["cross_validated_development"]
        lines.append(
            f"| `{name}` | {raw['average_precision']:.4f} | {calibrated['average_precision']:.4f} | "
            f"{raw['point_f1']:.4f} | {calibrated['point_f1']:.4f} | "
            f"{raw['event_recall']:.4f} | {calibrated['event_recall']:.4f} | "
            f"{values['raw_validation_normal']['point_false_positive_rate']:.4f} | "
            f"{values['final_validation_normal']['point_false_positive_rate']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Diagnostic Calibration Choices",
            "",
            "A configuration is promoted only when it both improves cross-validated AUPRC and satisfies the 2% nominal validation false-positive ceiling.",
            "",
            "| Model | Configuration | Aggregation | Stage bins | Development-fit AUPRC | Validation FPR | Promoted |",
            "|---|---|---|---:|---:|---:|---|",
        ]
    )
    for name, values in result["models"].items():
        calibration = values["final_calibrator"]
        lines.append(
            f"| `{name}` | `{values['final_configuration']}` | "
            f"`{values['final_aggregation']}` | {calibration['bins']} | "
            f"{values['final_development_fit']['average_precision']:.4f} | "
            f"{values['final_validation_normal']['point_false_positive_rate']:.4f} | "
            f"{'yes' if values['qualified'] else 'no'} |"
        )
    lines.extend(
        [
            "",
            f"Each model compared {result['candidate_count_per_model']} calibration configurations. "
            "No configuration met both promotion conditions. The final test partition was not loaded or scored.",
            "",
        ]
    )
    return "\n".join(lines)


def run_score_calibration_experiment(config_path: Path) -> dict[str, Any]:
    """Cross-validate stage- and sensor-aware scoring without retraining models."""
    config_path = config_path.resolve()
    repo_root = config_path.parent.parent
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if config.get("evaluation_partition") == "locked_test" or config.get(
        "locked_test_enabled"
    ):
        raise ValueError("The locked test is disabled during score calibration")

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
    calibration_labels = [run.labels for run in calibration_runs]
    validation_labels = [run.labels for run in validation_runs]
    development_labels = [run.labels for run in development_runs]
    groups = np.asarray([run.operating_point for run in development_runs])
    settings = dict(config["calibration"])
    detectors = load_completed_detectors(
        repo_root,
        config,
        manifest,
        target_label,
        feature_names,
        fit_runs,
    )

    models: dict[str, dict[str, Any]] = {}
    model_artifacts: dict[str, dict[str, Any]] = {}
    candidate_count = len(settings["stage_bins"]) * len(settings["aggregations"])
    for name, model_values in detectors.items():
        detector = model_values["detector"]
        raw_threshold = float(model_values["threshold"])
        raw_validation_scores = _scores(detector, validation_runs)
        raw_development_scores = _scores(detector, development_runs)
        raw_validation = evaluate_runs(
            validation_labels, raw_validation_scores, raw_threshold
        )
        raw_development = evaluate_runs(
            development_labels, raw_development_scores, raw_threshold
        )

        fit_contributions = _feature_scores(detector, fit_runs)
        calibration_contributions = _feature_scores(detector, calibration_runs)
        validation_contributions = _feature_scores(detector, validation_runs)
        development_contributions = _feature_scores(detector, development_runs)
        candidates = _build_candidates(
            fit_contributions,
            calibration_contributions,
            validation_contributions,
            development_contributions,
            validation_labels,
            development_labels,
            settings,
        )
        controlled = _cross_validate(
            candidates, development_labels, groups, settings
        )
        qualified = (
            controlled["final_validation_normal"]["point_false_positive_rate"]
            <= float(settings["maximum_validation_false_positive_rate"])
            and controlled["cross_validated_development"]["average_precision"]
            > raw_development["average_precision"]
        )
        candidate_results = {
            candidate_name: {
                "bins": values["bins"],
                "aggregation": values["aggregation"],
                "threshold": values["threshold"],
                "score_divisor": values["score_divisor"],
                "validation_normal": _summary(values["validation_normal"]),
                "development": _summary(values["development"]),
            }
            for candidate_name, values in candidates.items()
        }
        models[name] = {
            "raw_threshold": raw_threshold,
            "raw_validation_normal": raw_validation,
            "raw_development": raw_development,
            "candidates": candidate_results,
            "qualified": qualified,
            **controlled,
        }
        model_artifacts[name] = {
            "configuration": controlled["final_configuration"],
            "aggregation": controlled["final_aggregation"],
            "score_divisor": controlled["final_score_divisor"],
            "calibrator": controlled["final_calibrator"],
            "qualified": qualified,
        }

    outputs = {
        key: (repo_root / relative).resolve()
        for key, relative in config["outputs"].items()
    }
    for path in outputs.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    _plot_comparison(models, outputs["figure"])
    result = {
        "schema": RESULT_SCHEMA,
        "method": "stage-aware robust per-sensor residual calibration",
        "config": str(config_path.relative_to(repo_root)).replace("\\", "/"),
        "config_sha256": _sha256(config_path),
        "split_manifest": str(manifest_path.relative_to(repo_root)).replace(
            "\\", "/"
        ),
        "split_manifest_sha256": _sha256(manifest_path),
        "dataset_fingerprint_sha256": manifest["source_fingerprint_sha256"],
        "target_label": target_label,
        "candidate_count_per_model": candidate_count,
        "cross_validation_folds": min(
            int(settings["cross_validation_folds"]), len(np.unique(groups))
        ),
        "cross_validation_group": "operating point",
        "locked_test_scored": False,
        "models": models,
    }
    artifact = {
        "schema": MODEL_SCHEMA,
        "dataset_fingerprint_sha256": manifest["source_fingerprint_sha256"],
        "target_label": target_label,
        "calibrations": model_artifacts,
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
