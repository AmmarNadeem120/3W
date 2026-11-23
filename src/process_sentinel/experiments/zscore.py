"""Fit and evaluate the standalone sensor z-score baseline.

AI assistance: OpenAI Codex generated the initial implementation on
November 23, 2026.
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
from process_sentinel.evaluation import calibrate_threshold, contiguous_segments, evaluate_runs
from process_sentinel.models import SensorZScoreDetector


RESULT_SCHEMA = "process_sentinel_zscore/v1"
MODEL_SCHEMA = "process_sentinel_zscore_model/v1"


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


def _score_runs(detector: SensorZScoreDetector, runs) -> list[np.ndarray]:
    return [detector.score(run.features) for run in runs]


def _choose_example(runs, scores, threshold: float) -> int:
    """Choose a deterministic detected run with a long labeled fault interval."""
    candidates = []
    for index, (run, run_scores) in enumerate(zip(runs, scores)):
        events = contiguous_segments(run.labels > 0)
        detected = any(np.any(run_scores[start:end] >= threshold) for start, end in events)
        duration = sum(end - start for start, end in events)
        if detected and duration:
            candidates.append((duration, str(run.path), index))
    if not candidates:
        raise ValueError("No detected anomalous development run is available for plotting")
    return max(candidates)[2]


def _plot_distribution(
    calibration_scores: list[np.ndarray],
    validation_scores: list[np.ndarray],
    development_runs,
    development_scores: list[np.ndarray],
    threshold: float,
    output: Path,
) -> None:
    labels = np.concatenate([run.labels > 0 for run in development_runs])
    development = np.concatenate(development_scores)
    sets = {
        "calibration nominal": np.concatenate(calibration_scores),
        "validation nominal": np.concatenate(validation_scores),
        "development nominal": development[~labels],
        "development fault": development[labels],
    }
    colors = {
        "calibration nominal": "#3A6EA5",
        "validation nominal": "#6A994E",
        "development nominal": "#8D99AE",
        "development fault": "#C1121F",
    }
    upper = max(
        2.0,
        max(float(np.quantile(values / threshold, 0.995)) for values in sets.values()),
    )
    fig, axis = plt.subplots(figsize=(8.2, 5.2))
    for name, values in sets.items():
        axis.hist(
            np.clip(values / threshold, 0.0, upper),
            bins=60,
            density=True,
            histtype="step",
            linewidth=1.6,
            color=colors[name],
            label=name,
        )
    axis.axvline(1.0, color="#111111", linestyle="--", label="alert threshold")
    axis.set_yscale("log")
    axis.set_xlabel("Maximum absolute sensor z-score / threshold")
    axis.set_ylabel("Density")
    axis.set_title("Sensor Z-Score Baseline Distributions")
    axis.grid(alpha=0.22)
    axis.legend(fontsize=8)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _plot_example(
    detector: SensorZScoreDetector,
    run,
    scores: np.ndarray,
    threshold: float,
    output: Path,
) -> list[str]:
    feature_scores = detector.feature_scores(run.features)
    top_indexes = np.argsort(np.max(feature_scores, axis=0))[-3:][::-1]
    top_names = [detector.selected_feature_names[index] for index in top_indexes]
    seconds = np.arange(len(scores))
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    phase_colors = {1: "#F4A261", 2: "#E76F51", 3: "#9D4EDD"}
    for phase, color in phase_colors.items():
        for start, end in contiguous_segments(run.labels == phase):
            for axis in axes:
                axis.axvspan(start, end, color=color, alpha=0.14)
    axes[0].plot(seconds, scores, color="#1D3557", linewidth=1.0)
    axes[0].axhline(threshold, color="#C1121F", linestyle="--", linewidth=1.2)
    axes[0].set_ylabel("Anomaly score")
    axes[0].set_title(f"Z-Score Replay: {run.operating_point}/{run.path.name}")
    axes[0].grid(alpha=0.2)
    for index, name in zip(top_indexes, top_names):
        axes[1].plot(seconds, feature_scores[:, index], linewidth=1.0, label=name)
    axes[1].axhline(threshold, color="#C1121F", linestyle="--", linewidth=1.0)
    axes[1].set_xlabel("Elapsed seconds")
    axes[1].set_ylabel("Absolute sensor z-score")
    axes[1].grid(alpha=0.2)
    axes[1].legend(ncol=3, fontsize=8)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return top_names


def _render_report(result: dict[str, Any]) -> str:
    validation = result["validation_normal"]
    development = result["development"]
    split = result["split_statistics"]
    status = "qualified" if result["qualified"] else "baseline only; not qualified"
    lines = [
        "# Sensor Z-Score Baseline",
        "",
        "## Method",
        "",
        "For each retained sensor, the baseline learns a mean and standard deviation from nominal training runs only. "
        "At each second it computes the absolute standardized deviation for every sensor. "
        "The anomaly score is the largest absolute sensor z-score.",
        "",
        "```text",
        "z[t, j] = abs((x[t, j] - training_mean[j]) / training_std[j])",
        "score[t] = max_j z[t, j]",
        "```",
        "",
        f"The alert threshold `{result['threshold']:.4f}` is the upper "
        f"{100 * (1 - result['target_calibration_false_positive_rate']):.1f}th percentile of separate nominal calibration scores.",
        "",
        "## Data Roles",
        "",
        "| Role | Runs | Rows | Purpose |",
        "|---|---:|---:|---|",
        f"| Training | {split['fit_normal']['runs']} | {split['fit_normal']['rows']:,} | Learn sensor means and standard deviations |",
        f"| Calibration | {split['calibration_normal']['runs']} | {split['calibration_normal']['rows']:,} | Set the alert threshold |",
        f"| Validation | {split['validation_normal']['runs']} | {split['validation_normal']['rows']:,} | Check nominal false alarms |",
        f"| Development evaluation | {split['development_test']['runs']} | {split['development_test']['rows']:,} | Measure fault detection |",
        f"| Final test | {split['locked_test']['runs']} | {split['locked_test']['rows']:,} | Untouched |",
        "",
        "## Results",
        "",
        f"**Status:** {status}",
        "",
        "| Metric | Result |",
        "|---|---:|",
        f"| Validation nominal false-positive rate | {validation['point_false_positive_rate']:.4f} |",
        f"| Development AUPRC | {development['average_precision']:.4f} |",
        f"| Development point F1 | {development['point_f1']:.4f} |",
        f"| Development event recall | {development['event_recall']:.4f} |",
        f"| Early detection frequency | {development['early_detection_frequency']:.4f} |",
        f"| Median detection delay | {development['median_detection_delay_steps']:.1f} seconds |",
        f"| False-alarm segments per 10,000 nominal seconds | {development['false_alarm_segments_per_10000_nominal']:.2f} |",
        "",
        "The baseline detects many fault events, but its validation false-positive rate exceeds the project's 2% operational target. "
        "This result establishes the minimum performance that later temporal models must improve.",
        "",
        "## Sensors",
        "",
        f"- Retained: {', '.join(result['model']['selected_features'])}",
        f"- Removed as constant in training: {', '.join(result['model']['excluded_constant_features']) or 'none'}",
        f"- Example run: `{result['example']['run']}`",
        f"- Largest deviations in that run: {', '.join(result['example']['top_sensor_deviations'])}",
        "",
        "## Figures",
        "",
        "- `reports/figures/zscore_score_distribution.png`",
        "- `reports/figures/zscore_example_run.png`",
        "",
        "The final test partition was not loaded or scored.",
        "",
    ]
    return "\n".join(lines)


def run_zscore_baseline(config_path: Path) -> dict[str, Any]:
    config_path = config_path.resolve()
    repo_root = config_path.parent.parent
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if config.get("evaluation_partition") == "locked_test" or config.get(
        "locked_test_enabled"
    ):
        raise ValueError("The locked test is disabled during baseline development")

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

    detector = SensorZScoreDetector(feature_names).fit(
        [run.features for run in fit_runs]
    )
    calibration_scores = _score_runs(detector, calibration_runs)
    target_calibration_fpr = float(
        config["threshold"]["target_calibration_false_positive_rate"]
    )
    threshold = calibrate_threshold(calibration_scores, target_calibration_fpr)
    validation_scores = _score_runs(detector, validation_runs)
    development_scores = _score_runs(detector, development_runs)
    validation_metrics = evaluate_runs(
        [run.labels for run in validation_runs], validation_scores, threshold
    )
    development_metrics = evaluate_runs(
        [run.labels for run in development_runs], development_scores, threshold
    )
    maximum_validation_fpr = float(
        config["threshold"]["maximum_validation_false_positive_rate"]
    )
    example_index = _choose_example(development_runs, development_scores, threshold)

    outputs = {
        name: (repo_root / relative).resolve()
        for name, relative in config["outputs"].items()
    }
    top_sensors = _plot_example(
        detector,
        development_runs[example_index],
        development_scores[example_index],
        threshold,
        outputs["example_figure"],
    )
    _plot_distribution(
        calibration_scores,
        validation_scores,
        development_runs,
        development_scores,
        threshold,
        outputs["distribution_figure"],
    )

    model_metadata = detector.metadata()
    result = {
        "schema": RESULT_SCHEMA,
        "method": "maximum absolute per-sensor z-score",
        "sampling_interval_seconds": 1,
        "config": str(config_path.relative_to(repo_root)).replace("\\", "/"),
        "config_sha256": _sha256(config_path),
        "split_manifest": str(manifest_path.relative_to(repo_root)).replace("\\", "/"),
        "split_manifest_sha256": _sha256(manifest_path),
        "dataset_fingerprint_sha256": manifest["source_fingerprint_sha256"],
        "target_label": target_label,
        "target_calibration_false_positive_rate": target_calibration_fpr,
        "maximum_validation_false_positive_rate": maximum_validation_fpr,
        "threshold": threshold,
        "qualified": validation_metrics["point_false_positive_rate"]
        <= maximum_validation_fpr,
        "locked_test_scored": False,
        "split_statistics": manifest["statistics"],
        "model": model_metadata,
        "validation_normal": validation_metrics,
        "development": development_metrics,
        "example": {
            "run": development_runs[example_index]
            .path.relative_to(dataset_root)
            .as_posix(),
            "top_sensor_deviations": top_sensors,
        },
    }

    model_artifact = {
        "schema": MODEL_SCHEMA,
        "method": result["method"],
        "dataset_fingerprint_sha256": result["dataset_fingerprint_sha256"],
        "target_label": target_label,
        "threshold": threshold,
        **model_metadata,
    }
    for path in outputs.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    outputs["model"].write_text(
        json.dumps(model_artifact, indent=2, sort_keys=True) + "\n",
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
