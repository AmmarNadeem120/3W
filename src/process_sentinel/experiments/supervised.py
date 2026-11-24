"""Nested grouped evaluation of a causal supervised fault verifier.

AI assistance: OpenAI Codex generated the initial implementation on
November 23, 2026.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

from process_sentinel.data import load_run, load_split_manifest, partition_paths
from process_sentinel.evaluation import calibrate_threshold, evaluate_runs
from process_sentinel.features import CausalFeatureBuilder
from process_sentinel.experiments.score_calibration import load_completed_detectors


RESULT_SCHEMA = "process_sentinel_supervised_verifier/v1"
MODEL_SCHEMA = "process_sentinel_supervised_verifier_model/v1"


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


def _engineer_runs(
    builder: CausalFeatureBuilder,
    runs,
    detector_scores: dict[str, list[np.ndarray]],
) -> list[np.ndarray]:
    return [
        builder.transform(
            run.features,
            {name: values[index] for name, values in detector_scores.items()},
        )
        for index, run in enumerate(runs)
    ]


def _classifier(candidate: dict[str, Any], seed: int) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        learning_rate=float(candidate["learning_rate"]),
        max_iter=int(candidate["max_iter"]),
        max_leaf_nodes=int(candidate["max_leaf_nodes"]),
        min_samples_leaf=int(candidate["min_samples_leaf"]),
        l2_regularization=float(candidate["l2_regularization"]),
        max_bins=int(candidate["max_bins"]),
        max_features=float(candidate["max_features"]),
        class_weight="balanced",
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=10,
        random_state=seed,
    )


def _training_data(
    fit_features: list[np.ndarray],
    development_features: list[np.ndarray],
    development_labels: list[np.ndarray],
    development_indexes: np.ndarray,
    nominal_stride: int,
    phase_weights: list[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    feature_rows: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    weights: list[np.ndarray] = []
    for values in fit_features:
        keep = np.arange(len(values)) % nominal_stride == 0
        feature_rows.append(values[keep])
        labels.append(np.zeros(np.count_nonzero(keep), dtype=np.int8))
        weights.append(np.ones(np.count_nonzero(keep), dtype=np.float64))
    for index in development_indexes:
        values = development_features[int(index)]
        phases = development_labels[int(index)]
        keep = (phases > 0) | (np.arange(len(values)) % nominal_stride == 0)
        selected_phases = phases[keep]
        sample_weights = np.ones(len(selected_phases), dtype=np.float64)
        for phase, weight in enumerate(phase_weights, start=1):
            sample_weights[selected_phases == phase] = float(weight)
        feature_rows.append(values[keep])
        labels.append((selected_phases > 0).astype(np.int8))
        weights.append(sample_weights)
    return np.vstack(feature_rows), np.concatenate(labels), np.concatenate(weights)


def _predict(model, feature_runs: list[np.ndarray]) -> list[np.ndarray]:
    return [model.predict_proba(values)[:, 1] for values in feature_runs]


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


def _fit_and_score(
    candidate: dict[str, Any],
    seed: int,
    fit_features: list[np.ndarray],
    development_features: list[np.ndarray],
    development_labels: list[np.ndarray],
    train_indexes: np.ndarray,
    test_indexes: np.ndarray,
    calibration_features: list[np.ndarray],
    calibration_labels: list[np.ndarray],
    validation_features: list[np.ndarray],
    validation_labels: list[np.ndarray],
    settings: dict[str, Any],
) -> dict[str, Any]:
    values = dict(candidate)
    values.pop("name", None)
    phase_weights = list(values.pop("phase_weights"))
    matrix, labels, weights = _training_data(
        fit_features,
        development_features,
        development_labels,
        train_indexes,
        int(settings["nominal_stride"]),
        phase_weights,
    )
    model = _classifier(values, seed)
    started = time.perf_counter()
    model.fit(matrix, labels, sample_weight=weights)
    training_seconds = time.perf_counter() - started
    calibration_scores = _predict(model, calibration_features)
    threshold = calibrate_threshold(
        calibration_scores,
        float(settings["target_calibration_false_positive_rate"]),
    )
    validation_scores = _predict(model, validation_features)
    test_scores = _predict(model, _subset(development_features, test_indexes))
    return {
        "model": model,
        "threshold": threshold,
        "training_seconds": training_seconds,
        "training_rows": int(len(matrix)),
        "positive_training_rows": int(np.count_nonzero(labels)),
        "validation": evaluate_runs(validation_labels, validation_scores, threshold),
        "test_scores": test_scores,
        "test_metrics": evaluate_runs(
            _subset(development_labels, test_indexes), test_scores, threshold
        ),
        "test_alerts": [scores >= threshold for scores in test_scores],
    }


def _candidate_key(
    metrics: dict[str, Any], validation_fpr: float, maximum_fpr: float, name: str
) -> tuple[Any, ...]:
    return (
        validation_fpr <= maximum_fpr,
        metrics["average_precision"],
        metrics["event_recall"],
        metrics["early_detection_frequency"],
        metrics["point_f1"],
        metrics["alarm_score_per_event"],
        name,
    )


def _inner_evaluate_candidate(
    candidate: dict[str, Any],
    outer_train_indexes: np.ndarray,
    groups: np.ndarray,
    fit_features: list[np.ndarray],
    development_features: list[np.ndarray],
    development_labels: list[np.ndarray],
    calibration_features: list[np.ndarray],
    calibration_labels: list[np.ndarray],
    validation_features: list[np.ndarray],
    validation_labels: list[np.ndarray],
    settings: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    inner_groups = groups[outer_train_indexes]
    fold_count = min(int(settings["inner_folds"]), len(np.unique(inner_groups)))
    splitter = GroupKFold(n_splits=fold_count)
    local_indexes = np.arange(len(outer_train_indexes))
    score_by_index: dict[int, np.ndarray] = {}
    alert_by_index: dict[int, np.ndarray] = {}
    validation_fprs = []
    training_seconds = 0.0
    for fold, (inner_train, inner_test) in enumerate(
        splitter.split(local_indexes, groups=inner_groups), start=1
    ):
        train_indexes = outer_train_indexes[inner_train]
        test_indexes = outer_train_indexes[inner_test]
        scored = _fit_and_score(
            candidate,
            seed + fold,
            fit_features,
            development_features,
            development_labels,
            train_indexes,
            test_indexes,
            calibration_features,
            calibration_labels,
            validation_features,
            validation_labels,
            settings,
        )
        training_seconds += scored["training_seconds"]
        validation_fprs.append(scored["validation"]["point_false_positive_rate"])
        for index, scores, alerts in zip(
            test_indexes, scored["test_scores"], scored["test_alerts"]
        ):
            score_by_index[int(index)] = scores
            alert_by_index[int(index)] = alerts
    ordered_scores = [score_by_index[int(index)] for index in outer_train_indexes]
    ordered_alerts = [alert_by_index[int(index)] for index in outer_train_indexes]
    metrics = evaluate_runs(
        _subset(development_labels, outer_train_indexes),
        ordered_scores,
        threshold=0.5,
        alerts_by_run=ordered_alerts,
    )
    return {
        "metrics": metrics,
        "maximum_validation_fpr": float(max(validation_fprs)),
        "mean_validation_fpr": float(np.mean(validation_fprs)),
        "training_seconds": training_seconds,
    }


def _select_candidate(
    candidates: list[dict[str, Any]],
    train_indexes: np.ndarray,
    groups: np.ndarray,
    fit_features: list[np.ndarray],
    development_features: list[np.ndarray],
    development_labels: list[np.ndarray],
    calibration_features: list[np.ndarray],
    calibration_labels: list[np.ndarray],
    validation_features: list[np.ndarray],
    validation_labels: list[np.ndarray],
    settings: dict[str, Any],
    seed: int,
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    evaluations = {}
    by_name = {candidate["name"]: candidate for candidate in candidates}
    for offset, candidate in enumerate(candidates):
        print(
            f"  inner candidate {candidate['name']} ({len(train_indexes)} runs)",
            flush=True,
        )
        evaluations[candidate["name"]] = _inner_evaluate_candidate(
            candidate,
            train_indexes,
            groups,
            fit_features,
            development_features,
            development_labels,
            calibration_features,
            calibration_labels,
            validation_features,
            validation_labels,
            settings,
            seed + 100 * offset,
        )
    maximum_fpr = float(settings["maximum_validation_false_positive_rate"])
    selected = max(
        evaluations,
        key=lambda name: _candidate_key(
            evaluations[name]["metrics"],
            evaluations[name]["maximum_validation_fpr"],
            maximum_fpr,
            name,
        ),
    )
    return selected, by_name[selected], evaluations


def _nested_cross_validation(
    candidates: list[dict[str, Any]],
    groups: np.ndarray,
    fit_features: list[np.ndarray],
    development_features: list[np.ndarray],
    development_labels: list[np.ndarray],
    calibration_features: list[np.ndarray],
    calibration_labels: list[np.ndarray],
    validation_features: list[np.ndarray],
    validation_labels: list[np.ndarray],
    settings: dict[str, Any],
) -> dict[str, Any]:
    fold_count = min(int(settings["outer_folds"]), len(np.unique(groups)))
    splitter = GroupKFold(n_splits=fold_count)
    indexes = np.arange(len(development_features))
    out_of_fold_scores = [
        np.zeros(len(values), dtype=np.float64) for values in development_labels
    ]
    out_of_fold_alerts = [
        np.zeros(len(values), dtype=bool) for values in development_labels
    ]
    selection_names = []
    fold_rows = []
    for fold, (train_indexes, test_indexes) in enumerate(
        splitter.split(indexes, groups=groups), start=1
    ):
        print(f"outer fold {fold}/{fold_count}", flush=True)
        selected_name, selected_candidate, inner = _select_candidate(
            candidates,
            train_indexes,
            groups,
            fit_features,
            development_features,
            development_labels,
            calibration_features,
            calibration_labels,
            validation_features,
            validation_labels,
            settings,
            int(settings["seed"]) + 1000 * fold,
        )
        selection_names.append(selected_name)
        scored = _fit_and_score(
            selected_candidate,
            int(settings["seed"]) + 10_000 + fold,
            fit_features,
            development_features,
            development_labels,
            train_indexes,
            test_indexes,
            calibration_features,
            calibration_labels,
            validation_features,
            validation_labels,
            settings,
        )
        for index, scores, alerts in zip(
            test_indexes, scored["test_scores"], scored["test_alerts"]
        ):
            out_of_fold_scores[int(index)] = scores
            out_of_fold_alerts[int(index)] = alerts
        fold_rows.append(
            {
                "fold": fold,
                "selected_configuration": selected_name,
                "held_out_operating_points": [
                    str(value) for value in sorted(set(groups[test_indexes]))
                ],
                "inner_candidates": {
                    name: {
                        "metrics": _summary(values["metrics"]),
                        "maximum_validation_fpr": values[
                            "maximum_validation_fpr"
                        ],
                        "mean_validation_fpr": values["mean_validation_fpr"],
                    }
                    for name, values in inner.items()
                },
                "validation_normal": _summary(scored["validation"]),
                "held_out_development": _summary(scored["test_metrics"]),
                "threshold": scored["threshold"],
                "training_seconds": scored["training_seconds"],
                "training_rows": scored["training_rows"],
            }
        )
    metrics = evaluate_runs(
        development_labels,
        out_of_fold_scores,
        threshold=0.5,
        alerts_by_run=out_of_fold_alerts,
    )

    final_name, final_candidate, final_inner = _select_candidate(
        candidates,
        indexes,
        groups,
        fit_features,
        development_features,
        development_labels,
        calibration_features,
        calibration_labels,
        validation_features,
        validation_labels,
        settings,
        int(settings["seed"]) + 20_000,
    )
    final = _fit_and_score(
        final_candidate,
        int(settings["seed"]) + 30_000,
        fit_features,
        development_features,
        development_labels,
        indexes,
        indexes[:1],
        calibration_features,
        calibration_labels,
        validation_features,
        validation_labels,
        settings,
    )
    return {
        "cross_validated": metrics,
        "folds": fold_rows,
        "selection_counts": dict(sorted(Counter(selection_names).items())),
        "selected_configuration": final_name,
        "selected_candidate": final_candidate,
        "final_inner_candidates": {
            name: {
                "metrics": _summary(values["metrics"]),
                "maximum_validation_fpr": values["maximum_validation_fpr"],
                "mean_validation_fpr": values["mean_validation_fpr"],
            }
            for name, values in final_inner.items()
        },
        "final_model": final["model"],
        "final_threshold": final["threshold"],
        "final_validation": final["validation"],
        "final_training_seconds": final["training_seconds"],
        "final_training_rows": final["training_rows"],
        "final_positive_training_rows": final["positive_training_rows"],
    }


def _plot_comparison(
    base_models: dict[str, dict[str, Any]], verifier: dict[str, Any], output: Path
) -> None:
    names = [*base_models, "supervised_verifier"]
    labels = [name.replace("_", " ").title() for name in names]
    rows = [*(base_models[name] for name in base_models), verifier]
    positions = np.arange(len(names))
    colors = ["#8D99AE", "#457B9D", "#E9C46A", "#E76F51", "#2A9D8F"]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), constrained_layout=True)
    for axis, metric, title in zip(
        axes,
        ("average_precision", "point_f1", "event_recall"),
        ("AUPRC", "Point F1", "Event Recall"),
    ):
        axis.bar(positions, [row[metric] for row in rows], color=colors)
        axis.set_title(title)
        axis.set_ylim(0.0, 1.0)
        axis.set_xticks(positions, labels, rotation=20, ha="right")
        axis.grid(axis="y", alpha=0.2)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _render_report(result: dict[str, Any]) -> str:
    metrics = result["cross_validated"]
    validation = result["validation_normal"]
    lines = [
        "# Supervised Causal Fault Verifier",
        "",
        "## Method",
        "",
        "The verifier is a second-stage histogram gradient-boosted classifier. At each second it receives only currently available information: 17 train-standardized sensors, sensor changes over the previous 1/5/15/30 seconds, current and causal rolling means of all four base-detector scores, and elapsed run time. It never receives a future sample, operating-point identity, or fault phase as an input.",
        "",
        "Nominal observations are deterministically subsampled for training while every labeled fault observation is retained. Complete operating points remain grouped in nested cross-validation. The inner folds choose among three capacity, regularization, and early-phase-weighting configurations; the outer folds provide the reported predictions.",
        "",
        "## Nested Cross-Validated Result",
        "",
        "| Metric | Result |",
        "|---|---:|",
        f"| AUPRC | {metrics['average_precision']:.4f} |",
        f"| Point precision | {metrics['point_precision']:.4f} |",
        f"| Point recall | {metrics['point_recall']:.4f} |",
        f"| Point F1 | {metrics['point_f1']:.4f} |",
        f"| Event recall | {metrics['event_recall']:.4f} |",
        f"| Early-detection frequency | {metrics['early_detection_frequency']:.4f} |",
        f"| Median detection delay | {metrics['median_detection_delay_steps']:.1f} seconds |",
        f"| ALARM per event | {metrics['alarm_score_per_event']:.4f} |",
        "",
        "## Controlled Architecture Comparison",
        "",
        "| Model | AUPRC | Point F1 | Event recall | EDF |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, values in result["base_models"].items():
        lines.append(
            f"| `{name}` | {values['average_precision']:.4f} | "
            f"{values['point_f1']:.4f} | {values['event_recall']:.4f} | "
            f"{values['early_detection_frequency']:.4f} |"
        )
    lines.append(
        f"| `supervised_verifier` | {metrics['average_precision']:.4f} | "
        f"{metrics['point_f1']:.4f} | {metrics['event_recall']:.4f} | "
        f"{metrics['early_detection_frequency']:.4f} |"
    )
    lines.extend(
        [
            "",
            "## Final Diagnostic Fit",
            "",
            f"- Promotion status: {'qualified' if result['qualified'] else 'rejected'}",
            f"- Configuration: `{result['selected_configuration']}`",
            f"- Engineered features: {result['feature_count']}",
            f"- Training rows after nominal subsampling: {result['training_rows']:,}",
            f"- Positive training rows: {result['positive_training_rows']:,}",
            f"- Validation false-positive rate: {validation['point_false_positive_rate']:.4f}",
            f"- Alert threshold: {result['threshold']:.6f}",
            f"- Training time: {result['training_seconds']:.1f} seconds",
            "",
            "The artifact is retained for reproducibility but is not promoted unless nested cross-validated AUPRC beats the strongest base model and validation FPR is at most 2%.",
            "",
            "The locked test partition was not loaded or scored.",
            "",
        ]
    )
    return "\n".join(lines)


def run_supervised_experiment(config_path: Path) -> dict[str, Any]:
    """Train a nested-cross-validated causal second-stage verifier."""
    config_path = config_path.resolve()
    repo_root = config_path.parent.parent
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if config.get("evaluation_partition") == "locked_test" or config.get(
        "locked_test_enabled"
    ):
        raise ValueError("The locked test is disabled during verifier development")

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

    detectors = load_completed_detectors(
        repo_root,
        config,
        manifest,
        target_label,
        feature_names,
        fit_runs,
    )
    detector_names = tuple(sorted(detectors))
    fit_scores = _score_detectors(detectors, fit_runs)
    calibration_scores = _score_detectors(detectors, calibration_runs)
    validation_scores = _score_detectors(detectors, validation_runs)
    development_scores = _score_detectors(detectors, development_runs)
    feature_config = config["features"]
    builder = CausalFeatureBuilder(
        feature_names,
        lags=tuple(map(int, feature_config["lags"])),
        score_windows=tuple(map(int, feature_config["score_windows"])),
    ).fit([run.features for run in fit_runs])
    fit_features = _engineer_runs(builder, fit_runs, fit_scores)
    calibration_features = _engineer_runs(
        builder, calibration_runs, calibration_scores
    )
    validation_features = _engineer_runs(builder, validation_runs, validation_scores)
    development_features = _engineer_runs(
        builder, development_runs, development_scores
    )

    base_models = {
        name: evaluate_runs(
            development_labels,
            development_scores[name],
            float(values["threshold"]),
        )
        for name, values in detectors.items()
    }
    nested = _nested_cross_validation(
        [dict(candidate) for candidate in config["candidates"]],
        groups,
        fit_features,
        development_features,
        development_labels,
        calibration_features,
        calibration_labels,
        validation_features,
        validation_labels,
        dict(config["training"]),
    )
    final_model = nested.pop("final_model")
    inference_started = time.perf_counter()
    final_development_scores = _predict(final_model, development_features)
    inference_seconds = time.perf_counter() - inference_started
    final_development = evaluate_runs(
        development_labels,
        final_development_scores,
        float(nested["final_threshold"]),
    )
    maximum_validation_fpr = float(
        config["training"]["maximum_validation_false_positive_rate"]
    )
    best_base_auprc = max(
        values["average_precision"] for values in base_models.values()
    )
    qualified = (
        nested["final_validation"]["point_false_positive_rate"]
        <= maximum_validation_fpr
        and nested["cross_validated"]["average_precision"] > best_base_auprc
    )

    outputs = {
        name: (repo_root / relative).resolve()
        for name, relative in config["outputs"].items()
    }
    for path in outputs.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    _plot_comparison(base_models, nested["cross_validated"], outputs["figure"])
    feature_metadata = builder.metadata(detector_names)
    result = {
        "schema": RESULT_SCHEMA,
        "method": "causal histogram-gradient-boosted fault verifier",
        "config": str(config_path.relative_to(repo_root)).replace("\\", "/"),
        "config_sha256": _sha256(config_path),
        "split_manifest": str(manifest_path.relative_to(repo_root)).replace(
            "\\", "/"
        ),
        "split_manifest_sha256": _sha256(manifest_path),
        "dataset_fingerprint_sha256": manifest["source_fingerprint_sha256"],
        "target_label": target_label,
        "selected_configuration": nested["selected_configuration"],
        "selected_candidate": nested["selected_candidate"],
        "selection_counts": nested["selection_counts"],
        "folds": nested["folds"],
        "final_inner_candidates": nested["final_inner_candidates"],
        "cross_validated": nested["cross_validated"],
        "validation_normal": nested["final_validation"],
        "development_fit": final_development,
        "threshold": nested["final_threshold"],
        "feature_builder": feature_metadata,
        "feature_count": len(feature_metadata["output_features"]),
        "training_rows": nested["final_training_rows"],
        "positive_training_rows": nested["final_positive_training_rows"],
        "training_seconds": nested["final_training_seconds"],
        "inference_seconds": inference_seconds,
        "inference_microseconds_per_observation": (
            1_000_000.0
            * inference_seconds
            / max(sum(len(values) for values in development_features), 1)
        ),
        "qualified": qualified,
        "base_models": base_models,
        "locked_test_scored": False,
    }
    artifact = {
        "schema": MODEL_SCHEMA,
        "dataset_fingerprint_sha256": manifest["source_fingerprint_sha256"],
        "target_label": target_label,
        "configuration": nested["selected_configuration"],
        "threshold": nested["final_threshold"],
        "detector_names": detector_names,
        "classifier": final_model,
        "feature_builder": builder,
    }
    joblib.dump(artifact, outputs["weights"], compress=3)
    metadata = {key: value for key, value in artifact.items() if key not in {"classifier", "feature_builder"}}
    metadata.update(
        {
            "feature_builder": feature_metadata,
            "training_rows": nested["final_training_rows"],
            "training_seconds": nested["final_training_seconds"],
            "qualified": qualified,
        }
    )
    outputs["metadata"].write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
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
