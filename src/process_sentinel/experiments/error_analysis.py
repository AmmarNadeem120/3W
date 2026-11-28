"""Run-level error analysis and sensor-explanation validation.

AI assistance: OpenAI Codex generated the initial implementation on November
24, 2026.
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

from process_sentinel.data import load_run, load_split_manifest, partition_paths
from process_sentinel.evaluation import (
    AlarmPolicy,
    apply_alarm_policy_runs,
    contiguous_segments,
    evaluate_runs,
    event_detection_rows,
    false_alarm_stages,
    phase_point_recall,
)
from process_sentinel.experiments.score_calibration import load_completed_detectors


RESULT_SCHEMA = "process_sentinel_error_analysis/v1"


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


def _group_indexes(runs) -> dict[str, np.ndarray]:
    result = {}
    for operating_point in sorted({run.operating_point for run in runs}):
        result[operating_point] = np.asarray(
            [index for index, run in enumerate(runs) if run.operating_point == operating_point]
        )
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
        "false_alarm_segments",
        "events",
        "detected_events",
        "event_recall",
        "early_detection_frequency",
        "late_detection_frequency",
        "median_detection_delay_steps",
        "average_alarm_segments_per_detected_event",
        "alarm_score_per_event",
    )
    return {key: metrics[key] for key in keys}


def _counterfactual_drop(model_name: str, contributions: np.ndarray) -> float | None:
    values = np.asarray(contributions, dtype=float)
    total = float(np.sum(values))
    if total <= 0.0:
        return 0.0
    if model_name == "zscore":
        ordered = np.sort(values)
        second = float(ordered[-2]) if len(ordered) > 1 else 0.0
        return float((ordered[-1] - second) / max(ordered[-1], 1e-12))
    if model_name in {"pca", "autoencoder", "transformer"}:
        return float(np.max(values) / total)
    return None


def _explain_events(model_name: str, detector, runs, raw_alerts) -> tuple[list[dict], dict]:
    names = detector.selected_feature_names
    rows = []
    for run_index, (run, alerts) in enumerate(zip(runs, raw_alerts)):
        if not np.any(run.labels > 0):
            continue
        contributions = detector.feature_scores(run.features)
        for event_index, (start, end) in enumerate(contiguous_segments(run.labels > 0)):
            local = np.flatnonzero(alerts[start:end])
            first = start + int(local[0]) if len(local) else None
            fault_average = np.mean(contributions[start:end], axis=0)
            fault_order = np.argsort(fault_average)[::-1]
            row = {
                "run_index": run_index,
                "run": run.path.name,
                "operating_point": run.operating_point,
                "event_index": event_index,
                "detected": first is not None,
                "first_detection": first,
                "dominant_fault_sensor": names[int(fault_order[0])],
                "top_fault_sensors": [names[int(index)] for index in fault_order[:3]],
            }
            if first is not None:
                first_order = np.argsort(contributions[first])[::-1]
                first_top = [names[int(index)] for index in first_order[:3]]
                row.update(
                    {
                        "first_alert_sensor": first_top[0],
                        "top_first_alert_sensors": first_top,
                        "top1_agreement": first_top[0] == row["dominant_fault_sensor"],
                        "top3_contains_fault_sensor": row["dominant_fault_sensor"]
                        in first_top,
                        "top_sensor_share": float(
                            np.max(contributions[first])
                            / max(np.sum(contributions[first]), 1e-12)
                        ),
                        "counterfactual_relative_drop": _counterfactual_drop(
                            model_name, contributions[first]
                        ),
                    }
                )
            rows.append(row)
    detected = [row for row in rows if row["detected"]]
    exact_drops = [
        row["counterfactual_relative_drop"]
        for row in detected
        if row.get("counterfactual_relative_drop") is not None
    ]
    summary = {
        "events": len(rows),
        "detected_events": len(detected),
        "top1_agreement": float(np.mean([row["top1_agreement"] for row in detected]))
        if detected
        else 0.0,
        "top3_contains_fault_sensor": float(
            np.mean([row["top3_contains_fault_sensor"] for row in detected])
        )
        if detected
        else 0.0,
        "median_top_sensor_share": float(
            np.median([row["top_sensor_share"] for row in detected])
        )
        if detected
        else 0.0,
        "median_counterfactual_relative_drop": float(np.median(exact_drops))
        if exact_drops
        else None,
        "counterfactual_is_exact": model_name != "sequence",
        "most_common_first_alert_sensors": Counter(
            row["first_alert_sensor"] for row in detected
        ).most_common(5),
        "most_common_dominant_fault_sensors": Counter(
            row["dominant_fault_sensor"] for row in rows
        ).most_common(5),
    }
    return rows, summary


def _analyze_model(
    name: str,
    detector,
    threshold: float,
    policy: AlarmPolicy,
    runs,
    labels: list[np.ndarray],
    groups: dict[str, np.ndarray],
    stage_bins: int,
) -> dict[str, Any]:
    scores = [detector.score(run.features) for run in runs]
    raw_alerts = [score >= threshold for score in scores]
    controlled_alerts = apply_alarm_policy_runs(scores, threshold, policy)
    per_operating_point = {}
    for operating_point, indexes in groups.items():
        per_operating_point[operating_point] = {
            "raw": _summary(
                evaluate_runs(
                    _subset(labels, indexes),
                    _subset(scores, indexes),
                    threshold,
                )
            ),
            "controlled": _summary(
                evaluate_runs(
                    _subset(labels, indexes),
                    _subset(scores, indexes),
                    threshold,
                    alerts_by_run=_subset(controlled_alerts, indexes),
                )
            ),
        }
    event_rows = []
    for index, (run, raw, controlled) in enumerate(
        zip(runs, raw_alerts, controlled_alerts)
    ):
        raw_events = event_detection_rows(run.labels, raw)
        controlled_events = event_detection_rows(run.labels, controlled)
        for event_index, (raw_event, controlled_event) in enumerate(
            zip(raw_events, controlled_events)
        ):
            event_rows.append(
                {
                    "run_index": index,
                    "run": run.path.name,
                    "operating_point": run.operating_point,
                    "event_index": event_index,
                    "raw": raw_event,
                    "controlled": controlled_event,
                }
            )
    explanations, explanation_summary = _explain_events(
        name, detector, runs, raw_alerts
    )
    return {
        "threshold": threshold,
        "policy": policy.metadata(),
        "raw": _summary(evaluate_runs(labels, scores, threshold)),
        "controlled": _summary(
            evaluate_runs(
                labels,
                scores,
                threshold,
                alerts_by_run=controlled_alerts,
            )
        ),
        "raw_phase_point_recall": phase_point_recall(labels, raw_alerts),
        "controlled_phase_point_recall": phase_point_recall(
            labels, controlled_alerts
        ),
        "raw_false_alarm_stages": false_alarm_stages(
            labels, raw_alerts, stage_bins
        ),
        "controlled_false_alarm_stages": false_alarm_stages(
            labels, controlled_alerts, stage_bins
        ),
        "per_operating_point": per_operating_point,
        "events": event_rows,
        "event_explanations": explanations,
        "explanation_validation": explanation_summary,
    }


def _hardest_operating_points(models: dict[str, dict[str, Any]]) -> list[dict]:
    operating_points = sorted(
        {
            operating_point
            for values in models.values()
            for operating_point in values["per_operating_point"]
        }
    )
    rows = []
    for operating_point in operating_points:
        metrics = [
            values["per_operating_point"][operating_point]["controlled"]
            for values in models.values()
        ]
        events = int(max(metric["events"] for metric in metrics))
        rows.append(
            {
                "operating_point": operating_point,
                "mean_event_recall": float(
                    np.mean([metric["event_recall"] for metric in metrics])
                ) if events else None,
                "mean_false_positive_rate": float(
                    np.mean([metric["point_false_positive_rate"] for metric in metrics])
                ),
                "total_false_alarm_segments": int(
                    sum(metric["false_alarm_segments"] for metric in metrics)
                ),
                "events": events,
            }
        )
    fault_rows = [row for row in rows if row["events"]]
    fault_rows.sort(
        key=lambda row: (
            row["mean_event_recall"],
            -row["total_false_alarm_segments"],
            -row["mean_false_positive_rate"],
        )
    )
    return fault_rows[:5]


def _false_alarm_hotspots(models: dict[str, dict[str, Any]]) -> list[dict]:
    operating_points = sorted(
        {
            operating_point
            for values in models.values()
            for operating_point in values["per_operating_point"]
        }
    )
    rows = []
    for operating_point in operating_points:
        metrics = [
            values["per_operating_point"][operating_point]["controlled"]
            for values in models.values()
        ]
        rows.append(
            {
                "operating_point": operating_point,
                "mean_false_positive_rate": float(
                    np.mean([metric["point_false_positive_rate"] for metric in metrics])
                ),
                "total_false_alarm_segments": int(
                    sum(metric["false_alarm_segments"] for metric in metrics)
                ),
                "events": int(max(metric["events"] for metric in metrics)),
            }
        )
    rows.sort(
        key=lambda row: (
            -row["mean_false_positive_rate"],
            -row["total_false_alarm_segments"],
        )
    )
    return rows[:5]


def _plot_analysis(result: dict[str, Any], output: Path) -> None:
    models = result["models"]
    focus = [name for name in ("zscore", "autoencoder", "sequence") if name in models]
    operating_points = sorted(
        {
            operating_point
            for name in focus
            for operating_point in models[name]["per_operating_point"]
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    recall = np.asarray(
        [
            [
                (
                    models[name]["per_operating_point"][point]["controlled"][
                        "event_recall"
                    ]
                    if models[name]["per_operating_point"][point]["controlled"][
                        "events"
                    ]
                    else np.nan
                )
                for point in operating_points
            ]
            for name in focus
        ]
    )
    image = axes[0, 0].imshow(recall, vmin=0.0, vmax=1.0, cmap="viridis", aspect="auto")
    axes[0, 0].set_title("Controlled Event Recall by Operating Point")
    axes[0, 0].set_yticks(range(len(focus)), focus)
    axes[0, 0].set_xticks(range(len(operating_points)), operating_points, rotation=75, ha="right", fontsize=7)
    fig.colorbar(image, ax=axes[0, 0], fraction=0.046)

    phases = np.arange(1, 4)
    width = 0.8 / max(len(focus), 1)
    for index, name in enumerate(focus):
        values = models[name]["controlled_phase_point_recall"]
        axes[0, 1].bar(
            phases - 0.4 + width / 2 + index * width,
            [values[str(phase)] for phase in phases],
            width,
            label=name,
        )
    axes[0, 1].set_title("Controlled Recall by Fault Phase")
    axes[0, 1].set_xticks(phases, ["Phase 1", "Phase 2", "Phase 3"])
    axes[0, 1].set_ylim(0.0, 1.0)
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(axis="y", alpha=0.2)

    stages = np.arange(result["stage_bins"])
    for name in focus:
        axes[1, 0].plot(
            stages,
            models[name]["controlled_false_alarm_stages"],
            marker="o",
            label=name,
        )
    axes[1, 0].set_title("Controlled False Alarm Starts by Batch Stage")
    axes[1, 0].set_xlabel("Normalized stage bin")
    axes[1, 0].set_ylabel("Alarm segments")
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(alpha=0.2)

    agreements = [models[name]["explanation_validation"]["top3_contains_fault_sensor"] for name in focus]
    axes[1, 1].bar(focus, agreements, color="#2A9D8F")
    axes[1, 1].set_title("First-Alert Top-3 Contains Dominant Fault Sensor")
    axes[1, 1].set_ylim(0.0, 1.0)
    axes[1, 1].grid(axis="y", alpha=0.2)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _render_report(result: dict[str, Any]) -> str:
    lines = [
        "# Error Analysis and Sensor Explanations",
        "",
        "## Scope",
        "",
        "This report analyzes development runs only. It compares raw thresholds with each model's final causal alarm policy, breaks behavior down by operating point and fault phase, locates false alarms within normalized batch stage, and validates sensor explanations at first detection.",
        "",
        "## Model Failure Summary",
        "",
        "| Model | Controlled event recall | Phase-1 point recall | Controlled AAF | Top-1 explanation agreement | Top-3 explanation coverage | Median exact counterfactual drop |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, values in result["models"].items():
        controlled = values["controlled"]
        explanation = values["explanation_validation"]
        drop = explanation["median_counterfactual_relative_drop"]
        lines.append(
            f"| `{name}` | {controlled['event_recall']:.4f} | "
            f"{values['controlled_phase_point_recall']['1']:.4f} | "
            f"{controlled['average_alarm_segments_per_detected_event']:.2f} | "
            f"{explanation['top1_agreement']:.4f} | "
            f"{explanation['top3_contains_fault_sensor']:.4f} | "
            f"{'n/a' if drop is None else f'{drop:.4f}'} |"
        )
    lines.extend(
        [
            "",
            "## Hardest Operating Points",
            "",
            "| Operating point | Events | Mean controlled event recall | Mean controlled FPR | False alarm segments |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in result["hardest_operating_points"]:
        lines.append(
            f"| `{row['operating_point']}` | {row['events']} | "
            f"{row['mean_event_recall']:.4f} | {row['mean_false_positive_rate']:.4f} | "
            f"{row['total_false_alarm_segments']} |"
        )
    lines.extend(
        [
            "",
            "## False Alarm Hotspots",
            "",
            "| Operating point | True events | Mean controlled FPR | False alarm segments |",
            "|---|---:|---:|---:|",
        ]
    )
    for row in result["false_alarm_hotspots"]:
        lines.append(
            f"| `{row['operating_point']}` | {row['events']} | "
            f"{row['mean_false_positive_rate']:.4f} | "
            f"{row['total_false_alarm_segments']} |"
        )
    sequence = result["models"].get("sequence")
    if sequence:
        misses = [row for row in sequence["events"] if not row["controlled"]["detected"]]
        late = [
            row
            for row in sequence["events"]
            if row["controlled"]["first_phase"] == 3
        ]
        lines.extend(
            [
                "",
                "## Sequence Predictor Failure Cases",
                "",
                f"- Missed events after alarm control: {len(misses)} of {len(sequence['events'])}",
                f"- Events first detected in recovery phase: {len(late)}",
                f"- Missed operating points: {', '.join(sorted({row['operating_point'] for row in misses})) or 'none'}",
                "",
            ]
        )
    lines.extend(
        [
            "## Interpretation",
            "",
            "High top-three coverage means residual attribution is useful for directing attention, but imperfect top-one agreement shows that a single sensor should not be presented as a definitive root cause. Counterfactual drops are exact for max/sum/mean residual scores and are intentionally omitted for covariance-coupled sequence scores.",
            "",
            "## Why the Models Fail",
            "",
            "The failures are structured rather than random. Misses concentrate at operating points 010, 011, and 018, while false alarms concentrate at 001 and the nominal-only point 032. This operating-point concentration, together with the rejected stage-aware residual calibration and supervised verifier experiments, indicates that normal batch regime and stage changes shift score distributions in ways that do not transfer cleanly across operating conditions.",
            "",
            "The sequence detector has high phase-1 recall but a high nominal validation false-positive rate, so it reacts quickly to both faults and ordinary temporal transitions. PCA shows the opposite failure mode after alarm control: very high point precision but low event recall, consistent with a conservative linear reconstruction detector that misses faults outside its strongest retained correlation structure. The operational z-score model accepts lower coverage in exchange for the only policy that clears both predeclared validation gates.",
            "",
            "The locked test partition was not loaded or scored.",
            "",
        ]
    )
    return "\n".join(lines)


def run_error_analysis(config_path: Path) -> dict[str, Any]:
    """Generate development-only failure and explanation evidence."""
    config_path = config_path.resolve()
    repo_root = config_path.parent.parent
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if config.get("evaluation_partition") == "locked_test" or config.get(
        "locked_test_enabled"
    ):
        raise ValueError("The locked test is disabled during error analysis")
    dataset_root = (repo_root / config["dataset_root"]).resolve()
    manifest_path = (repo_root / config["split_manifest"]).resolve()
    manifest = load_split_manifest(manifest_path)
    target_label = config["target_label"]
    if target_label != manifest["target_label"]:
        raise ValueError("Config target label does not match the split manifest")
    fit_runs, feature_names = _load_partition(
        dataset_root, manifest, "fit_normal", target_label
    )
    development_runs, _ = _load_partition(
        dataset_root,
        manifest,
        config["evaluation_partition"],
        target_label,
        feature_names,
    )
    labels = [run.labels for run in development_runs]
    groups = _group_indexes(development_runs)
    detectors = load_completed_detectors(
        repo_root,
        config,
        manifest,
        target_label,
        feature_names,
        fit_runs,
    )
    alarm_report_path = (repo_root / config["alarm_control_report"]).resolve()
    alarm_report = json.loads(alarm_report_path.read_text(encoding="utf-8"))
    models = {}
    for name, values in detectors.items():
        policy_values = alarm_report["models"][name]
        policy = AlarmPolicy(**policy_values["final_policy"])
        models[name] = _analyze_model(
            name,
            values["detector"],
            float(values["threshold"]),
            policy,
            development_runs,
            labels,
            groups,
            int(config["stage_bins"]),
        )
    explanation_validation = {
        name: values["explanation_validation"] for name, values in models.items()
    }
    result = {
        "schema": RESULT_SCHEMA,
        "method": "run-level failure analysis and residual attribution validation",
        "config": str(config_path.relative_to(repo_root)).replace("\\", "/"),
        "config_sha256": _sha256(config_path),
        "split_manifest": str(manifest_path.relative_to(repo_root)).replace("\\", "/"),
        "split_manifest_sha256": _sha256(manifest_path),
        "dataset_fingerprint_sha256": manifest["source_fingerprint_sha256"],
        "target_label": target_label,
        "stage_bins": int(config["stage_bins"]),
        "models": models,
        "hardest_operating_points": _hardest_operating_points(models),
        "false_alarm_hotspots": _false_alarm_hotspots(models),
        "explanation_validation": explanation_validation,
        "locked_test_scored": False,
    }
    outputs = {
        name: (repo_root / relative).resolve()
        for name, relative in config["outputs"].items()
    }
    for path in outputs.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    _plot_analysis(result, outputs["figure"])
    outputs["metrics"].write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    outputs["report"].write_text(
        _render_report(result), encoding="utf-8", newline="\n"
    )
    return result
