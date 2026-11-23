"""Run controlled z-score and PCA baselines on development partitions.

AI assistance: OpenAI Codex generated the initial experiment implementation on
November 23, 2026. Student review status: pending a guided code walkthrough
and sign-off before submission.
"""

from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.metrics import precision_recall_curve

from process_sentinel.data import (
    load_run,
    load_split_manifest,
    partition_paths,
)
from process_sentinel.evaluation import calibrate_threshold, evaluate_runs
from process_sentinel.models import PCAReconstructionDetector, SensorZScoreDetector


RESULT_SCHEMA = "process_sentinel_baselines/v1"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_runs(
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


def _score_runs(model, runs) -> list[np.ndarray]:
    return [model.score(run.features) for run in runs]


def _model_specs(feature_names: tuple[str, ...], config: dict[str, Any]):
    yield "sensor_zscore", SensorZScoreDetector(feature_names)
    for target in config["pca"]["explained_variance"]:
        label = f"pca_{int(round(float(target) * 100)):02d}"
        yield label, PCAReconstructionDetector(feature_names, float(target))


def _selection_key(item: tuple[str, dict[str, Any]]) -> tuple[Any, ...]:
    name, result = item
    development = result["development"]
    validation = result["validation_normal"]
    return (
        validation["point_false_positive_rate"] <= 0.02,
        development["event_recall"],
        development["early_detection_frequency"],
        development["average_precision"],
        -development["false_alarm_segments_per_10000_nominal"],
        name,
    )


def _select_results(
    model_results: dict[str, Any], maximum_validation_fpr: float = 0.02
) -> tuple[str, str | None]:
    """Return the development leader and an optional qualified candidate."""
    if not model_results:
        raise ValueError("At least one model result is required")
    development_leader = max(model_results.items(), key=_selection_key)[0]
    qualified = {
        name: values
        for name, values in model_results.items()
        if values["validation_normal"]["point_false_positive_rate"]
        <= maximum_validation_fpr
    }
    selected_model = (
        max(qualified.items(), key=_selection_key)[0] if qualified else None
    )
    return development_leader, selected_model


def _write_precision_recall_plot(
    labels: np.ndarray,
    scores: dict[str, np.ndarray],
    output: Path,
) -> None:
    fig, axis = plt.subplots(figsize=(7.5, 5.0))
    for name, values in scores.items():
        precision, recall, _ = precision_recall_curve(labels, values)
        axis.plot(recall, precision, linewidth=1.8, label=name)
    prevalence = float(np.mean(labels))
    axis.axhline(
        prevalence,
        color="#666666",
        linestyle="--",
        linewidth=1.0,
        label=f"prevalence ({prevalence:.3f})",
    )
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.set_title("Development Precision-Recall Curves")
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.02)
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _write_score_distribution_plot(
    score_sets: dict[str, dict[str, np.ndarray]], output: Path
) -> None:
    names = list(score_sets)
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.5), constrained_layout=True)
    for axis, name in zip(axes.flat, names):
        sets = score_sets[name]
        threshold = float(sets["threshold"][0])
        for label, color in (
            ("calibration_normal", "#376996"),
            ("development_normal", "#6A994E"),
            ("development_anomaly", "#BC4749"),
        ):
            normalized = sets[label] / max(threshold, np.finfo(float).eps)
            upper = max(2.0, float(np.quantile(normalized, 0.995)))
            axis.hist(
                np.clip(normalized, 0, upper),
                bins=45,
                density=True,
                histtype="step",
                linewidth=1.4,
                color=color,
                label=label.replace("_", " "),
            )
        axis.axvline(1.0, color="#111111", linestyle="--", linewidth=1.0)
        axis.set_title(name)
        axis.set_xlabel("Score / calibrated threshold")
        axis.set_ylabel("Density")
        axis.set_yscale("log")
        axis.grid(alpha=0.2)
    axes.flat[0].legend(fontsize=7)
    fig.suptitle("Baseline Score Distributions")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _render_markdown(result: dict[str, Any]) -> str:
    lines = [
        "# Baseline Experiment Results",
        "",
        f"**Qualification status:** `{result['selection_status']}`",
        f"**Qualified development candidate:** `{result['selected_model'] or 'none'}`",
        f"**Development leader:** `{result['development_leader']}`",
        "",
        "The locked audit partition was not loaded or scored.",
        "",
        "## Data Contract",
        "",
        "| Partition | Runs | Operating points | Rows | Anomalous runs |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, stats in result["split_statistics"].items():
        lines.append(
            f"| `{name}` | {stats['runs']} | {stats['operating_points']} | "
            f"{stats['rows']:,} | {stats['anomalous_runs']} |"
        )
    lines.extend(
        [
            "",
            "## Development Comparison",
            "",
            "| Model | Components | Validation FPR | AUPRC | Point F1 | Event recall | EDF | False alarms / 10k nominal |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, values in result["models"].items():
        metadata = values["metadata"]
        development = values["development"]
        validation = values["validation_normal"]
        components = metadata.get("components", "-")
        lines.append(
            f"| `{name}` | {components} | {validation['point_false_positive_rate']:.4f} | "
            f"{development['average_precision']:.4f} | {development['point_f1']:.4f} | "
            f"{development['event_recall']:.4f} | "
            f"{development['early_detection_frequency']:.4f} | "
            f"{development['false_alarm_segments_per_10000_nominal']:.2f} |"
        )
    lines.extend(
        [
            "",
            "## Selection Rule",
            "",
            "Candidates first must keep validation-normal point false-positive rate at or below 0.02. "
            "Feasible models are ordered by event recall, early-detection frequency, AUPRC, and then lower false-alarm burden. "
            "If none pass, the report names only an unqualified development leader. "
            "This is a development decision only; no replacement or final claim is based on the locked audit set.",
            "",
            "## Figures",
            "",
            "- `reports/figures/baseline_precision_recall.png`",
            "- `reports/figures/baseline_score_distributions.png`",
            "",
        ]
    )
    return "\n".join(lines)


def run_baseline_experiment(config_path: Path) -> dict[str, Any]:
    """Execute the baseline bakeoff and write tracked evidence artifacts."""
    config_path = config_path.resolve()
    repo_root = config_path.parent.parent
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if config.get("evaluation_partition") == "locked_test" or config.get(
        "locked_audit_enabled"
    ):
        raise ValueError("Locked audit scoring is disabled during model selection")

    dataset_root = (repo_root / config["dataset_root"]).resolve()
    manifest_path = (repo_root / config["split_manifest"]).resolve()
    manifest = load_split_manifest(manifest_path)
    target_label = config["target_label"]
    if target_label != manifest["target_label"]:
        raise ValueError("Config target label does not match the split manifest")

    fit_runs, feature_names = _load_runs(
        dataset_root, manifest, "fit_normal", target_label
    )
    validation_runs, _ = _load_runs(
        dataset_root, manifest, "validation_normal", target_label, feature_names
    )
    calibration_runs, _ = _load_runs(
        dataset_root, manifest, "calibration_normal", target_label, feature_names
    )
    development_runs, _ = _load_runs(
        dataset_root,
        manifest,
        config["evaluation_partition"],
        target_label,
        feature_names,
    )
    fit_arrays = [run.features for run in fit_runs]
    target_fpr = float(config["threshold"]["target_normal_false_positive_rate"])

    model_results: dict[str, Any] = {}
    development_scores: dict[str, np.ndarray] = {}
    plot_scores: dict[str, dict[str, np.ndarray]] = {}
    development_labels = np.concatenate([run.labels > 0 for run in development_runs])

    for name, model in _model_specs(feature_names, config):
        model.fit(fit_arrays)
        calibration_scores = _score_runs(model, calibration_runs)
        threshold = calibrate_threshold(calibration_scores, target_fpr)
        validation_scores = _score_runs(model, validation_runs)
        scored_development = _score_runs(model, development_runs)
        validation_metrics = evaluate_runs(
            [run.labels for run in validation_runs], validation_scores, threshold
        )
        development_metrics = evaluate_runs(
            [run.labels for run in development_runs], scored_development, threshold
        )
        model_results[name] = {
            "metadata": model.metadata(),
            "threshold": threshold,
            "calibration_target_false_positive_rate": target_fpr,
            "validation_normal": validation_metrics,
            "development": development_metrics,
        }
        concatenated = np.concatenate(scored_development)
        development_scores[name] = concatenated
        plot_scores[name] = {
            "threshold": np.asarray([threshold]),
            "calibration_normal": np.concatenate(calibration_scores),
            "development_normal": concatenated[~development_labels],
            "development_anomaly": concatenated[development_labels],
        }

    development_leader, selected_model = _select_results(model_results)
    result = {
        "schema": RESULT_SCHEMA,
        "config": str(config_path.relative_to(repo_root)).replace("\\", "/"),
        "config_sha256": _sha256(config_path),
        "split_manifest": str(manifest_path.relative_to(repo_root)).replace("\\", "/"),
        "split_manifest_sha256": _sha256(manifest_path),
        "dataset_fingerprint_sha256": manifest["source_fingerprint_sha256"],
        "target_label": target_label,
        "evaluation_partition": config["evaluation_partition"],
        "locked_audit_scored": False,
        "features": list(feature_names),
        "split_statistics": manifest["statistics"],
        "selected_model": selected_model,
        "development_leader": development_leader,
        "selection_status": "qualified" if selected_model else "no_candidate_qualified",
        "selection_policy": (
            "validation FPR <= 0.02, then event recall, EDF, AUPRC, "
            "and lower false-alarm burden"
        ),
        "models": model_results,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }

    reports = repo_root / "reports"
    figures = reports / "figures"
    reports.mkdir(parents=True, exist_ok=True)
    _write_precision_recall_plot(
        development_labels.astype(np.int8),
        development_scores,
        figures / "baseline_precision_recall.png",
    )
    _write_score_distribution_plot(
        plot_scores, figures / "baseline_score_distributions.png"
    )
    (reports / "baseline_metrics.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (reports / "baseline_results.md").write_text(
        _render_markdown(result), encoding="utf-8", newline="\n"
    )
    return result
