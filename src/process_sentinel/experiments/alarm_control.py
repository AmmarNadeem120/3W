"""Cross-validated causal alarm control for completed anomaly models.

AI assistance: OpenAI Codex generated the initial implementation on
November 23, 2026.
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
    AlarmPolicy,
    apply_alarm_policy_runs,
    evaluate_runs,
)
from process_sentinel.models import (
    PCAReconstructionDetector,
    SensorZScoreDetector,
    load_autoencoder_artifact,
    load_sequence_checkpoint,
    load_temporal_checkpoint,
)


RESULT_SCHEMA = "process_sentinel_alarm_control/v1"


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


def _model_scores(
    repo_root: Path,
    config: dict[str, Any],
    manifest: dict[str, Any],
    target_label: str,
    feature_names: tuple[str, ...],
    fit_runs,
    calibration_runs,
    validation_runs,
    development_runs,
) -> dict[str, dict[str, Any]]:
    paths = {
        name: (repo_root / relative).resolve()
        for name, relative in config["models"].items()
    }
    fit_arrays = [run.features for run in fit_runs]
    result: dict[str, dict[str, Any]] = {}

    zscore_artifact = _read_json(paths["zscore"])
    _validate_artifact(zscore_artifact, manifest, target_label)
    zscore = SensorZScoreDetector(feature_names).fit(fit_arrays)
    result["zscore"] = {
        "threshold": float(zscore_artifact["threshold"]),
        "validation": [zscore.score(run.features) for run in validation_runs],
        "development": [zscore.score(run.features) for run in development_runs],
    }

    pca_artifact = _read_json(paths["pca"])
    _validate_artifact(pca_artifact, manifest, target_label)
    pca = PCAReconstructionDetector(
        feature_names, float(pca_artifact["explained_variance_target"])
    ).fit(fit_arrays)
    result["pca"] = {
        "threshold": float(pca_artifact["threshold"]),
        "validation": [pca.score(run.features) for run in validation_runs],
        "development": [pca.score(run.features) for run in development_runs],
    }

    autoencoder_artifact = _read_json(paths["autoencoder"])
    _validate_artifact(autoencoder_artifact, manifest, target_label)
    autoencoder = load_autoencoder_artifact(paths["autoencoder"])
    result["autoencoder"] = {
        "threshold": float(autoencoder_artifact["threshold"]),
        "validation": [
            autoencoder.score(run.features) for run in validation_runs
        ],
        "development": [
            autoencoder.score(run.features) for run in development_runs
        ],
    }

    temporal_artifact = _read_json(paths["transformer"].with_suffix(".json"))
    _validate_artifact(temporal_artifact, manifest, target_label)
    transformer = load_temporal_checkpoint(paths["transformer"], device="cpu")
    result["transformer"] = {
        "threshold": float(temporal_artifact["threshold"]),
        "validation": [
            transformer.score(run.features) for run in validation_runs
        ],
        "development": [
            transformer.score(run.features) for run in development_runs
        ],
    }
    if "sequence" in paths:
        sequence_artifact = _read_json(paths["sequence"].with_suffix(".json"))
        _validate_artifact(sequence_artifact, manifest, target_label)
        sequence = load_sequence_checkpoint(paths["sequence"], device="cpu")
        result["sequence"] = {
            "threshold": float(sequence_artifact["threshold"]),
            "validation": [sequence.score(run.features) for run in validation_runs],
            "development": [sequence.score(run.features) for run in development_runs],
        }
        diagonal_calibration = [
            np.mean(sequence.feature_scores(run.features), axis=1)
            for run in calibration_runs
        ]
        diagonal_threshold = float(
            np.quantile(
                np.concatenate(
                    [scores[sequence.warmup_steps :] for scores in diagonal_calibration]
                ),
                0.99,
                method="higher",
            )
        )
        result["sequence_diagonal"] = {
            "threshold": diagonal_threshold,
            "validation": [
                np.mean(sequence.feature_scores(run.features), axis=1)
                for run in validation_runs
            ],
            "development": [
                np.mean(sequence.feature_scores(run.features), axis=1)
                for run in development_runs
            ],
        }
    return result


def _policies(settings: dict[str, Any]) -> dict[str, AlarmPolicy]:
    policies: dict[str, AlarmPolicy] = {}
    for multiplier, persistence, release, duration, cooldown in itertools.product(
        settings["onset_threshold_multipliers"],
        settings["persistence"],
        settings["release_threshold_ratios"],
        settings["minimum_alarm_steps"],
        settings["cooldown_steps"],
    ):
        window, hits = map(int, persistence)
        policy = AlarmPolicy(
            onset_threshold_multiplier=float(multiplier),
            persistence_window=window,
            persistence_hits=hits,
            release_threshold_ratio=float(release),
            minimum_alarm_steps=int(duration),
            cooldown_steps=int(cooldown),
        )
        name = (
            f"t{float(multiplier):.2f}_w{window}_h{hits}_r{float(release):.2f}_"
            f"m{int(duration)}_c{int(cooldown)}"
        )
        policies[name] = policy
    return policies


def _subset(values: list[np.ndarray], indexes: np.ndarray) -> list[np.ndarray]:
    return [values[int(index)] for index in indexes]


def _summary(metrics: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "average_precision",
        "point_precision",
        "point_recall",
        "point_f1",
        "point_false_positive_rate",
        "false_alarm_segments",
        "false_alarm_segments_per_10000_nominal",
        "events",
        "detected_events",
        "event_recall",
        "early_detection_frequency",
        "late_detection_frequency",
        "mean_detection_delay_steps",
        "median_detection_delay_steps",
        "average_alarm_segments_per_detected_event",
        "alarm_score",
        "alarm_score_per_event",
    )
    return {key: metrics[key] for key in keys}


def _selection_key(
    metrics: dict[str, Any],
    validation: dict[str, Any],
    raw_event_recall: float,
    maximum_validation_fpr: float,
    maximum_recall_loss: float,
    name: str,
) -> tuple[Any, ...]:
    fpr_ok = validation["point_false_positive_rate"] <= maximum_validation_fpr
    recall_ok = metrics["event_recall"] >= max(
        0.0, raw_event_recall - maximum_recall_loss
    )
    return (
        fpr_ok and recall_ok,
        fpr_ok,
        recall_ok,
        metrics["alarm_score_per_event"],
        metrics["event_recall"],
        metrics["point_f1"],
        -metrics["average_alarm_segments_per_detected_event"],
        -validation["point_false_positive_rate"],
        name,
    )


def _select_policy(
    policy_alerts: dict[str, list[np.ndarray]],
    validation_metrics: dict[str, dict[str, Any]],
    labels: list[np.ndarray],
    scores: list[np.ndarray],
    threshold: float,
    indexes: np.ndarray,
    settings: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    subset_labels = _subset(labels, indexes)
    subset_scores = _subset(scores, indexes)
    raw = evaluate_runs(
        subset_labels,
        subset_scores,
        threshold,
        false_alarm_tolerance=int(settings["false_alarm_tolerance"]),
        include_average_precision=False,
    )
    evaluated: dict[str, dict[str, Any]] = {}
    for name, alerts in policy_alerts.items():
        evaluated[name] = evaluate_runs(
            subset_labels,
            subset_scores,
            threshold,
            alerts_by_run=_subset(alerts, indexes),
            false_alarm_tolerance=int(settings["false_alarm_tolerance"]),
            include_average_precision=False,
        )
    selected = max(
        evaluated,
        key=lambda name: _selection_key(
            evaluated[name],
            validation_metrics[name],
            raw["event_recall"],
            float(settings["maximum_validation_false_positive_rate"]),
            float(settings["maximum_event_recall_loss"]),
            name,
        ),
    )
    return selected, evaluated[selected]


def _cross_validated_policy(
    policies: dict[str, AlarmPolicy],
    labels: list[np.ndarray],
    validation_labels: list[np.ndarray],
    scores: list[np.ndarray],
    validation_scores: list[np.ndarray],
    groups: np.ndarray,
    threshold: float,
    settings: dict[str, Any],
) -> dict[str, Any]:
    policy_alerts = {
        name: apply_alarm_policy_runs(scores, threshold, policy)
        for name, policy in policies.items()
    }
    validation_alerts = {
        name: apply_alarm_policy_runs(validation_scores, threshold, policy)
        for name, policy in policies.items()
    }
    validation_metrics = {
        name: evaluate_runs(
            validation_labels,
            validation_scores,
            threshold,
            alerts_by_run=alerts,
            false_alarm_tolerance=int(settings["false_alarm_tolerance"]),
            include_average_precision=False,
        )
        for name, alerts in validation_alerts.items()
    }

    split_count = min(
        int(settings["cross_validation_folds"]), len(np.unique(groups))
    )
    splitter = GroupKFold(n_splits=split_count)
    out_of_fold = [np.zeros(len(values), dtype=bool) for values in scores]
    fold_rows = []
    selected_names: list[str] = []
    indexes = np.arange(len(labels))
    for fold, (train_indexes, test_indexes) in enumerate(
        splitter.split(indexes, groups=groups), start=1
    ):
        selected, training_metrics = _select_policy(
            policy_alerts,
            validation_metrics,
            labels,
            scores,
            threshold,
            train_indexes,
            settings,
        )
        selected_names.append(selected)
        for index in test_indexes:
            out_of_fold[int(index)] = policy_alerts[selected][int(index)]
        test_metrics = evaluate_runs(
            _subset(labels, test_indexes),
            _subset(scores, test_indexes),
            threshold,
            alerts_by_run=_subset(policy_alerts[selected], test_indexes),
            false_alarm_tolerance=int(settings["false_alarm_tolerance"]),
            include_average_precision=False,
        )
        fold_rows.append(
            {
                "fold": fold,
                "selected_policy": selected,
                "held_out_operating_points": [
                    str(value) for value in sorted(set(groups[test_indexes]))
                ],
                "training": _summary(training_metrics),
                "validation_normal": _summary(validation_metrics[selected]),
                "held_out_development": _summary(test_metrics),
            }
        )

    out_of_fold_metrics = evaluate_runs(
        labels,
        scores,
        threshold,
        alerts_by_run=out_of_fold,
        false_alarm_tolerance=int(settings["false_alarm_tolerance"]),
    )
    all_indexes = np.arange(len(labels))
    final_name, final_training_metrics = _select_policy(
        policy_alerts,
        validation_metrics,
        labels,
        scores,
        threshold,
        all_indexes,
        settings,
    )
    return {
        "cross_validated_development": out_of_fold_metrics,
        "folds": fold_rows,
        "selection_counts": dict(sorted(Counter(selected_names).items())),
        "final_policy_name": final_name,
        "final_policy": policies[final_name].metadata(),
        "final_validation_normal": validation_metrics[final_name],
        "final_development_fit": final_training_metrics,
        "candidate_count": len(policies),
    }


def _plot_comparison(models: dict[str, dict[str, Any]], output: Path) -> None:
    names = list(models)
    labels = [name.replace("_", " ").title() for name in names]
    raw_alarm = [models[name]["raw_development"]["alarm_score_per_event"] for name in names]
    controlled_alarm = [
        models[name]["cross_validated_development"]["alarm_score_per_event"]
        for name in names
    ]
    raw_aaf = [
        models[name]["raw_development"]["average_alarm_segments_per_detected_event"]
        for name in names
    ]
    controlled_aaf = [
        models[name]["cross_validated_development"][
            "average_alarm_segments_per_detected_event"
        ]
        for name in names
    ]
    positions = np.arange(len(names))
    width = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), constrained_layout=True)
    axes[0].bar(positions - width / 2, raw_alarm, width, color="#8D99AE", label="raw")
    axes[0].bar(
        positions + width / 2,
        controlled_alarm,
        width,
        color="#2A9D8F",
        label="cross-validated control",
    )
    axes[0].axhline(0.0, color="#222222", linewidth=0.8)
    axes[0].set_title("ALARM per Fault Event")
    axes[0].set_ylabel("Higher is better")
    axes[0].legend(fontsize=8)
    axes[1].bar(positions - width / 2, raw_aaf, width, color="#8D99AE", label="raw")
    axes[1].bar(
        positions + width / 2,
        controlled_aaf,
        width,
        color="#E76F51",
        label="cross-validated control",
    )
    axes[1].axhline(1.0, color="#222222", linestyle="--", linewidth=0.9)
    axes[1].set_title("Alarm Segments per Detected Event")
    axes[1].set_ylabel("Lower is better; ideal is 1")
    axes[1].legend(fontsize=8)
    for axis in axes:
        axis.set_xticks(positions, labels, rotation=18, ha="right")
        axis.grid(axis="y", alpha=0.2)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _render_report(result: dict[str, Any]) -> str:
    lines = [
        "# Causal Alarm Control",
        "",
        "## Purpose",
        "",
        "The model score and the operator-facing alarm are separate. This experiment applies only causal rules: "
        "persistence rejects isolated spikes, hysteresis uses a lower release threshold, minimum duration prevents immediate clearing, "
        "and cooldown suppresses rapid retriggering. No future observation changes an earlier alarm.",
        "",
        "The implementation reproduces the official ALARM metric. Policy selection uses grouped cross-validation by operating point. "
        "Each fold selects on the other development runs plus the separate nominal validation partition, then reports predictions only on held-out operating points.",
        "",
        "## Cross-Validated Results",
        "",
        "| Model | Raw F1 | Controlled F1 | Raw event recall | Controlled event recall | Raw EDF | Controlled EDF | Raw ALARM/event | Controlled ALARM/event | Raw AAF | Controlled AAF |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, values in result["models"].items():
        raw = values["raw_development"]
        controlled = values["cross_validated_development"]
        lines.append(
            f"| `{name}` | {raw['point_f1']:.4f} | {controlled['point_f1']:.4f} | "
            f"{raw['event_recall']:.4f} | {controlled['event_recall']:.4f} | "
            f"{raw['early_detection_frequency']:.4f} | {controlled['early_detection_frequency']:.4f} | "
            f"{raw['alarm_score_per_event']:.4f} | {controlled['alarm_score_per_event']:.4f} | "
            f"{raw['average_alarm_segments_per_detected_event']:.2f} | "
            f"{controlled['average_alarm_segments_per_detected_event']:.2f} |"
        )
    lines.extend(
        [
            "",
            "AUPRC does not change because alarm control transforms thresholded decisions, not the underlying continuous ranking scores.",
            "",
            "## Diagnostic Final Policies",
            "",
            "A policy is qualified only when its nominal validation FPR is at most 2% and grouped cross-validated event recall loses no more than the configured tolerance relative to raw thresholding.",
            "",
            "| Model | Policy | Validation FPR | Cross-validated event recall | Development-fit ALARM/event | Development-fit AAF | Qualified |",
            "|---|---|---:|---:|---:|---:|---|",
        ]
    )
    for name, values in result["models"].items():
        validation = values["final_validation_normal"]
        development = values["final_development_fit"]
        cross_validated = values["cross_validated_development"]
        lines.append(
            f"| `{name}` | `{values['final_policy_name']}` | "
            f"{validation['point_false_positive_rate']:.4f} | "
            f"{cross_validated['event_recall']:.4f} | "
            f"{development['alarm_score_per_event']:.4f} | "
            f"{development['average_alarm_segments_per_detected_event']:.2f} | "
            f"{'yes' if values['qualified'] else 'no'} |"
        )
    lines.extend(
        [
            "",
            "## Evidence",
            "",
            f"- Policies tested per model: {result['policy_candidate_count']}",
            f"- Grouped folds: {result['cross_validation_folds']}",
            "- Figure: `reports/figures/alarm_control_comparison.png`",
            "- Locked test loaded or scored: no",
            "",
        ]
    )
    return "\n".join(lines)


def run_alarm_control_experiment(config_path: Path) -> dict[str, Any]:
    """Score all completed models with grouped, cross-validated alarm control."""
    config_path = config_path.resolve()
    repo_root = config_path.parent.parent
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if config.get("evaluation_partition") == "locked_test" or config.get(
        "locked_test_enabled"
    ):
        raise ValueError("The locked test is disabled during alarm-policy development")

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
    validation_labels = [run.labels for run in validation_runs]
    development_labels = [run.labels for run in development_runs]
    groups = np.asarray([run.operating_point for run in development_runs])
    settings = dict(config["alarm"])
    policies = _policies(settings)
    scored_models = _model_scores(
        repo_root,
        config,
        manifest,
        target_label,
        feature_names,
        fit_runs,
        calibration_runs,
        validation_runs,
        development_runs,
    )

    models: dict[str, dict[str, Any]] = {}
    for name, values in scored_models.items():
        threshold = float(values["threshold"])
        raw_validation = evaluate_runs(
            validation_labels,
            values["validation"],
            threshold,
            false_alarm_tolerance=int(settings["false_alarm_tolerance"]),
        )
        raw_development = evaluate_runs(
            development_labels,
            values["development"],
            threshold,
            false_alarm_tolerance=int(settings["false_alarm_tolerance"]),
        )
        controlled = _cross_validated_policy(
            policies,
            development_labels,
            validation_labels,
            values["development"],
            values["validation"],
            groups,
            threshold,
            settings,
        )
        controlled["qualified"] = (
            controlled["final_validation_normal"]["point_false_positive_rate"]
            <= float(settings["maximum_validation_false_positive_rate"])
            and controlled["cross_validated_development"]["event_recall"]
            >= max(
                0.0,
                raw_development["event_recall"]
                - float(settings["maximum_event_recall_loss"]),
            )
        )
        models[name] = {
            "threshold": threshold,
            "raw_validation_normal": raw_validation,
            "raw_development": raw_development,
            **controlled,
        }

    outputs = {
        name: (repo_root / relative).resolve()
        for name, relative in config["outputs"].items()
    }
    for path in outputs.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    _plot_comparison(models, outputs["figure"])
    result = {
        "schema": RESULT_SCHEMA,
        "method": "causal persistence, hysteresis, duration, and cooldown",
        "config": str(config_path.relative_to(repo_root)).replace("\\", "/"),
        "config_sha256": _sha256(config_path),
        "split_manifest": str(manifest_path.relative_to(repo_root)).replace(
            "\\", "/"
        ),
        "split_manifest_sha256": _sha256(manifest_path),
        "dataset_fingerprint_sha256": manifest["source_fingerprint_sha256"],
        "target_label": target_label,
        "false_alarm_tolerance": int(settings["false_alarm_tolerance"]),
        "maximum_validation_false_positive_rate": float(
            settings["maximum_validation_false_positive_rate"]
        ),
        "maximum_event_recall_loss": float(settings["maximum_event_recall_loss"]),
        "policy_candidate_count": len(policies),
        "cross_validation_folds": min(
            int(settings["cross_validation_folds"]), len(np.unique(groups))
        ),
        "cross_validation_group": "operating point",
        "locked_test_scored": False,
        "models": models,
    }
    outputs["metrics"].write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    outputs["report"].write_text(
        _render_report(result), encoding="utf-8", newline="\n"
    )
    return result
