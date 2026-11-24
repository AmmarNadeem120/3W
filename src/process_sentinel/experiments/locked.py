"""One-time locked evaluation of the precommitted operational selection.

AI assistance: OpenAI Codex generated the initial implementation on November
24, 2026.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import yaml

from process_sentinel.data import load_run, load_split_manifest, partition_paths
from process_sentinel.evaluation import AlarmPolicy, apply_alarm_policy_runs, evaluate_runs
from process_sentinel.models import SensorZScoreDetector


RESULT_SCHEMA = "process_sentinel_locked_test/v1"
METRIC_KEYS = (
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


def _subset(values: list[np.ndarray], indexes: np.ndarray) -> list[np.ndarray]:
    return [values[int(index)] for index in indexes]


def _summary(metrics: dict[str, Any]) -> dict[str, Any]:
    return {key: metrics[key] for key in METRIC_KEYS}


def _bootstrap(
    labels: list[np.ndarray],
    scores: list[np.ndarray],
    alerts: list[np.ndarray],
    threshold: float,
    samples: int,
    seed: int,
) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(seed)
    values = {key: [] for key in METRIC_KEYS if key not in {"alarm_score"}}
    for _ in range(samples):
        indexes = rng.integers(0, len(labels), len(labels))
        metrics = evaluate_runs(
            _subset(labels, indexes),
            _subset(scores, indexes),
            threshold,
            alerts_by_run=_subset(alerts, indexes),
        )
        for key in values:
            value = metrics[key]
            values[key].append(0.0 if value is None else float(value))
    return {
        key: {
            "lower_95": float(np.quantile(metric_values, 0.025)),
            "upper_95": float(np.quantile(metric_values, 0.975)),
            "mean": float(np.mean(metric_values)),
            "samples": samples,
        }
        for key, metric_values in values.items()
    }


def _plot_locked(result: dict[str, Any], output: Path) -> None:
    development = result["development_reference"]
    locked = result["metrics"]
    ci = result["confidence_intervals"]
    metrics = ["average_precision", "point_f1", "event_recall", "early_detection_frequency"]
    labels = ["AUPRC", "Point F1", "Event recall", "EDF"]
    positions = np.arange(len(metrics))
    width = 0.36
    locked_values = [locked[key] for key in metrics]
    errors = [
        [locked[key] - ci[key]["lower_95"] for key in metrics],
        [ci[key]["upper_95"] - locked[key] for key in metrics],
    ]
    fig, axis = plt.subplots(figsize=(9.5, 5.2), constrained_layout=True)
    axis.bar(
        positions - width / 2,
        [development[key] for key in metrics],
        width,
        color="#8D99AE",
        label="development",
    )
    axis.bar(
        positions + width / 2,
        locked_values,
        width,
        color="#2A9D8F",
        label="locked test",
        yerr=errors,
        capsize=3,
    )
    axis.set_xticks(positions, labels)
    axis.set_ylim(0.0, 1.0)
    axis.set_title("Frozen Z-Score Policy: Development vs Locked Test")
    axis.grid(axis="y", alpha=0.2)
    axis.legend()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _render_report(result: dict[str, Any]) -> str:
    metrics = result["metrics"]
    ci = result["confidence_intervals"]
    lines = [
        "# Locked-Test Evaluation",
        "",
        "## Frozen Policy",
        "",
        f"- Model: `{result['selected_model']}`",
        f"- Selection artifact SHA-256: `{result['selection_artifact_sha256']}`",
        f"- Model artifact SHA-256: `{result['model_artifact_sha256']}`",
        f"- Runs: {result['runs']}",
        f"- Fault events: {result['events']}",
        "",
        "## Result",
        "",
        "| Metric | Locked result | 95% complete-run bootstrap interval | Development reference |",
        "|---|---:|---:|---:|",
    ]
    for key, label in (
        ("average_precision", "AUPRC"),
        ("point_precision", "Point precision"),
        ("point_recall", "Point recall"),
        ("point_f1", "Point F1"),
        ("event_recall", "Event recall"),
        ("early_detection_frequency", "Early-detection frequency"),
        ("late_detection_frequency", "Late-detection frequency"),
        ("point_false_positive_rate", "Point false-positive rate"),
        ("average_alarm_segments_per_detected_event", "Alarm segments / detected event"),
        ("alarm_score_per_event", "ALARM / event"),
    ):
        interval = ci[key]
        reference = result["development_reference"].get(key)
        lines.append(
            f"| {label} | {metrics[key]:.4f} | "
            f"[{interval['lower_95']:.4f}, {interval['upper_95']:.4f}] | "
            f"{'n/a' if reference is None else f'{reference:.4f}'} |"
        )
    lines.extend(
        [
            f"| Median detection delay | {metrics['median_detection_delay_steps']:.1f} s | "
            f"[{ci['median_detection_delay_steps']['lower_95']:.1f}, {ci['median_detection_delay_steps']['upper_95']:.1f}] | "
            f"{result['development_reference']['median_detection_delay_steps']:.1f} s |",
            "",
            "This is the only locked-partition evaluation. Model, threshold, and alarm policy were loaded from the selection artifact committed before this run. No post-test model selection or threshold tuning is performed.",
            "",
        ]
    )
    return "\n".join(lines)


def run_locked_evaluation(config_path: Path) -> dict[str, Any]:
    """Execute the sole locked audit using a frozen selection artifact."""
    config_path = config_path.resolve()
    repo_root = config_path.parent.parent
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if config.get("evaluation_partition") != "locked_test" or not config.get(
        "locked_test_enabled"
    ):
        raise ValueError("Locked evaluation requires explicit locked-test enablement")
    if config.get("acknowledgement") != "FINAL_SELECTION_FROZEN":
        raise ValueError("Locked-evaluation acknowledgement is missing")
    outputs = {
        name: (repo_root / relative).resolve()
        for name, relative in config["outputs"].items()
    }
    if outputs["metrics"].exists():
        raise FileExistsError("Locked-test metrics already exist; refusing a second run")

    manifest_path = (repo_root / config["split_manifest"]).resolve()
    selection_path = (repo_root / config["selection_artifact"]).resolve()
    manifest = load_split_manifest(manifest_path)
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if selection.get("schema") != "process_sentinel_final_selection/v1":
        raise ValueError("Unsupported final-selection schema")
    if selection.get("locked_test_scored"):
        raise ValueError("Selection artifact indicates the locked test was already scored")
    if selection["dataset_fingerprint_sha256"] != manifest["source_fingerprint_sha256"]:
        raise ValueError("Selection and split manifest describe different data")
    if selection["split_manifest_sha256"] != _sha256(manifest_path):
        raise ValueError("Split manifest changed after final selection")
    if selection["target_label"] != config["target_label"]:
        raise ValueError("Target label changed after final selection")
    if selection["selected_model"] != "zscore":
        raise ValueError("This locked runner supports the frozen z-score selection only")

    dataset_root = (repo_root / config["dataset_root"]).resolve()
    fit_runs, feature_names = _load_partition(
        dataset_root, manifest, "fit_normal", config["target_label"]
    )
    locked_runs, _ = _load_partition(
        dataset_root,
        manifest,
        "locked_test",
        config["target_label"],
        feature_names,
    )
    detector = SensorZScoreDetector(feature_names).fit(
        [run.features for run in fit_runs]
    )
    scores = [detector.score(run.features) for run in locked_runs]
    labels = [run.labels for run in locked_runs]
    threshold = float(selection["threshold"])
    policy = AlarmPolicy(**selection["alarm_policy"])
    alerts = apply_alarm_policy_runs(scores, threshold, policy)
    metrics = evaluate_runs(labels, scores, threshold, alerts_by_run=alerts)
    bootstrap = config["bootstrap"]
    confidence = _bootstrap(
        labels,
        scores,
        alerts,
        threshold,
        int(bootstrap["samples"]),
        int(bootstrap["seed"]),
    )
    model_path = (repo_root / selection["model_artifact"]).resolve()
    result = {
        "schema": RESULT_SCHEMA,
        "method": "one-time locked evaluation of frozen alarm-controlled z-score",
        "config": str(config_path.relative_to(repo_root)).replace("\\", "/"),
        "config_sha256": _sha256(config_path),
        "split_manifest": str(manifest_path.relative_to(repo_root)).replace("\\", "/"),
        "split_manifest_sha256": _sha256(manifest_path),
        "dataset_fingerprint_sha256": manifest["source_fingerprint_sha256"],
        "selection_artifact": str(selection_path.relative_to(repo_root)).replace("\\", "/"),
        "selection_artifact_sha256": _sha256(selection_path),
        "model_artifact_sha256": _sha256(model_path),
        "selected_model": selection["selected_model"],
        "threshold": threshold,
        "alarm_policy": policy.metadata(),
        "runs": len(locked_runs),
        "events": metrics["events"],
        "metrics": _summary(metrics),
        "confidence_intervals": confidence,
        "development_reference": selection["development_metrics"],
        "bootstrap_samples": int(bootstrap["samples"]),
        "locked_test_scored": True,
    }
    for path in outputs.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    _plot_locked(result, outputs["figure"])
    outputs["metrics"].write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    outputs["report"].write_text(
        _render_report(result), encoding="utf-8", newline="\n"
    )
    return result
