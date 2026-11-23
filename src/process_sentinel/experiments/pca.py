"""Fit and evaluate the PCA reconstruction baseline.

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
from sklearn.decomposition import PCA

from process_sentinel.data import load_run, load_split_manifest, partition_paths
from process_sentinel.evaluation import calibrate_threshold, contiguous_segments, evaluate_runs
from process_sentinel.models import PCAReconstructionDetector


RESULT_SCHEMA = "process_sentinel_pca/v1"
MODEL_SCHEMA = "process_sentinel_pca_model/v1"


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


def _score_runs(detector: PCAReconstructionDetector, runs) -> list[np.ndarray]:
    return [detector.score(run.features) for run in runs]


def _candidate_key(item: tuple[str, dict[str, Any]]) -> tuple[Any, ...]:
    name, values = item
    development = values["development"]
    return (
        development["average_precision"],
        development["event_recall"],
        development["early_detection_frequency"],
        -development["false_alarm_segments_per_10000_nominal"],
        name,
    )


def _select_candidate(
    candidates: dict[str, Any], maximum_validation_fpr: float
) -> tuple[str, str | None]:
    """Return the development leader and an optional qualified configuration."""
    if not candidates:
        raise ValueError("At least one PCA configuration is required")
    leader = max(candidates.items(), key=_candidate_key)[0]
    qualified = {
        name: values
        for name, values in candidates.items()
        if values["validation_normal"]["point_false_positive_rate"]
        <= maximum_validation_fpr
    }
    selected = max(qualified.items(), key=_candidate_key)[0] if qualified else None
    return leader, selected


def _choose_example(runs, scores, threshold: float) -> int:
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


def _plot_explained_variance(
    fit_arrays: list[np.ndarray],
    detector: PCAReconstructionDetector,
    candidates: dict[str, Any],
    output: Path,
) -> None:
    matrix = np.vstack(fit_arrays)[:, detector.feature_mask_]
    standardized = detector.scaler_.transform(matrix)
    full_pca = PCA(svd_solver="full").fit(standardized)
    cumulative = np.cumsum(full_pca.explained_variance_ratio_)
    components = np.arange(1, len(cumulative) + 1)
    fig, axis = plt.subplots(figsize=(8.0, 5.0))
    axis.step(components, cumulative, where="mid", color="#1D3557", linewidth=1.8)
    colors = ["#457B9D", "#2A9D8F", "#E9C46A", "#E76F51"]
    for color, (name, values) in zip(colors, candidates.items()):
        count = values["metadata"]["components"]
        observed = values["metadata"]["explained_variance_observed"]
        axis.scatter(count, observed, color=color, s=45, label=name, zorder=3)
    axis.set_xticks(components)
    axis.set_ylim(0.0, 1.02)
    axis.set_xlabel("Retained principal components")
    axis.set_ylabel("Cumulative explained variance")
    axis.set_title("PCA Dimensionality on Nominal Training Data")
    axis.grid(alpha=0.22)
    axis.legend(fontsize=8)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _plot_distributions(candidates: dict[str, Any], output: Path) -> None:
    names = list(candidates)
    rows = 2
    columns = 2
    fig, axes = plt.subplots(rows, columns, figsize=(10.5, 7.4), constrained_layout=True)
    colors = {
        "calibration_normal": "#3A6EA5",
        "validation_normal": "#6A994E",
        "development_normal": "#8D99AE",
        "development_fault": "#C1121F",
    }
    for axis, name in zip(axes.flat, names):
        values = candidates[name]["plot_values"]
        threshold = float(candidates[name]["threshold"])
        upper = max(
            2.0,
            max(
                float(np.quantile(array / threshold, 0.995))
                for array in values.values()
            ),
        )
        for label, array in values.items():
            axis.hist(
                np.clip(array / threshold, 0.0, upper),
                bins=55,
                density=True,
                histtype="step",
                linewidth=1.4,
                color=colors[label],
                label=label.replace("_", " "),
            )
        axis.axvline(1.0, color="#111111", linestyle="--", linewidth=1.0)
        metadata = candidates[name]["metadata"]
        axis.set_title(f"{name}: {metadata['components']} components")
        axis.set_xlabel("SPE / threshold")
        axis.set_ylabel("Density")
        axis.set_yscale("log")
        axis.grid(alpha=0.2)
    axes.flat[0].legend(fontsize=7)
    fig.suptitle("PCA Reconstruction-Error Distributions")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _plot_example(
    detector: PCAReconstructionDetector,
    run,
    scores: np.ndarray,
    threshold: float,
    output: Path,
) -> list[str]:
    contributions = detector.feature_scores(run.features)
    top_indexes = np.argsort(np.max(contributions, axis=0))[-3:][::-1]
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
    axes[0].set_ylabel("PCA SPE score")
    axes[0].set_title(f"PCA Replay: {run.operating_point}/{run.path.name}")
    axes[0].grid(alpha=0.2)
    for index, name in zip(top_indexes, top_names):
        axes[1].plot(seconds, contributions[:, index], linewidth=1.0, label=name)
    axes[1].set_xlabel("Elapsed seconds")
    axes[1].set_ylabel("Squared residual contribution")
    axes[1].grid(alpha=0.2)
    axes[1].legend(ncol=3, fontsize=8)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return top_names


def _render_report(result: dict[str, Any]) -> str:
    lines = [
        "# PCA Reconstruction Baseline",
        "",
        "## Method",
        "",
        "The PCA baseline learns the correlated structure of standardized nominal sensor readings. "
        "Each observation is projected into the retained principal-component subspace and reconstructed. "
        "Its anomaly score is squared prediction error (SPE), also called the Q statistic.",
        "",
        "```text",
        "x_standardized = (x - training_mean) / training_std",
        "x_reconstructed = inverse_PCA(PCA(x_standardized))",
        "SPE = sum_j (x_standardized[j] - x_reconstructed[j])^2",
        "```",
        "",
        "Four dimensionalities were evaluated on development data. Thresholds were independently set from nominal calibration data.",
        "",
        "## Configuration Comparison",
        "",
        "| Configuration | Components | Variance retained | Validation FPR | AUPRC | Point F1 | Event recall | EDF | False alarms / 10k nominal |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, values in result["candidates"].items():
        metadata = values["metadata"]
        validation = values["validation_normal"]
        development = values["development"]
        lines.append(
            f"| `{name}` | {metadata['components']} | "
            f"{metadata['explained_variance_observed']:.4f} | "
            f"{validation['point_false_positive_rate']:.4f} | "
            f"{development['average_precision']:.4f} | "
            f"{development['point_f1']:.4f} | "
            f"{development['event_recall']:.4f} | "
            f"{development['early_detection_frequency']:.4f} | "
            f"{development['false_alarm_segments_per_10000_nominal']:.2f} |"
        )
    leader = result["development_leader"]
    leader_values = result["candidates"][leader]
    status = "qualified" if result["selected_model"] else "baseline only; not qualified"
    lines.extend(
        [
            "",
            "## Selected PCA Configuration",
            "",
            f"**Status:** {status}",
            f"**Development leader:** `{leader}`",
            f"**Qualified configuration:** `{result['selected_model'] or 'none'}`",
            "",
            f"The development leader uses {leader_values['metadata']['components']} components and retains "
            f"{leader_values['metadata']['explained_variance_observed']:.2%} of standardized training variance. "
            f"Its AUPRC is {leader_values['development']['average_precision']:.4f}, event recall is "
            f"{leader_values['development']['event_recall']:.4f}, and validation false-positive rate is "
            f"{leader_values['validation_normal']['point_false_positive_rate']:.4f}.",
            "",
            "No configuration is called qualified unless its validation false-positive rate is at most the project's 2% operational target.",
            "",
            "## Example Explanation",
            "",
            f"- Run: `{result['example']['run']}`",
            f"- Largest squared residual contributions: {', '.join(result['example']['top_sensor_contributions'])}",
            "",
            "## Figures",
            "",
            "- `reports/figures/pca_explained_variance.png`",
            "- `reports/figures/pca_score_distributions.png`",
            "- `reports/figures/pca_example_run.png`",
            "",
            "The final test partition was not loaded or scored.",
            "",
        ]
    )
    return "\n".join(lines)


def run_pca_baseline(config_path: Path) -> dict[str, Any]:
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
    fit_arrays = [run.features for run in fit_runs]
    labels = np.concatenate([run.labels > 0 for run in development_runs])
    target_fpr = float(config["threshold"]["target_calibration_false_positive_rate"])
    maximum_validation_fpr = float(
        config["threshold"]["maximum_validation_false_positive_rate"]
    )
    candidates: dict[str, Any] = {}
    fitted: dict[str, PCAReconstructionDetector] = {}
    scored_development: dict[str, list[np.ndarray]] = {}

    for target in config["explained_variance_targets"]:
        name = f"pca_{int(round(float(target) * 100)):02d}"
        detector = PCAReconstructionDetector(feature_names, float(target)).fit(
            fit_arrays
        )
        calibration_scores = _score_runs(detector, calibration_runs)
        threshold = calibrate_threshold(calibration_scores, target_fpr)
        validation_scores = _score_runs(detector, validation_runs)
        development_scores = _score_runs(detector, development_runs)
        concatenated = np.concatenate(development_scores)
        candidates[name] = {
            "metadata": detector.metadata(),
            "threshold": threshold,
            "validation_normal": evaluate_runs(
                [run.labels for run in validation_runs], validation_scores, threshold
            ),
            "development": evaluate_runs(
                [run.labels for run in development_runs], development_scores, threshold
            ),
            "plot_values": {
                "calibration_normal": np.concatenate(calibration_scores),
                "validation_normal": np.concatenate(validation_scores),
                "development_normal": concatenated[~labels],
                "development_fault": concatenated[labels],
            },
        }
        fitted[name] = detector
        scored_development[name] = development_scores

    leader, selected = _select_candidate(candidates, maximum_validation_fpr)
    artifact_name = selected or leader
    artifact_model = fitted[artifact_name]
    artifact_scores = scored_development[artifact_name]
    artifact_threshold = float(candidates[artifact_name]["threshold"])
    example_index = _choose_example(
        development_runs, artifact_scores, artifact_threshold
    )

    outputs = {
        name: (repo_root / relative).resolve()
        for name, relative in config["outputs"].items()
    }
    for path in outputs.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    _plot_explained_variance(
        fit_arrays, artifact_model, candidates, outputs["scree_figure"]
    )
    _plot_distributions(candidates, outputs["distribution_figure"])
    top_sensors = _plot_example(
        artifact_model,
        development_runs[example_index],
        artifact_scores[example_index],
        artifact_threshold,
        outputs["example_figure"],
    )

    serializable_candidates = {
        name: {key: value for key, value in values.items() if key != "plot_values"}
        for name, values in candidates.items()
    }
    result = {
        "schema": RESULT_SCHEMA,
        "method": "PCA squared prediction error (Q statistic)",
        "sampling_interval_seconds": 1,
        "config": str(config_path.relative_to(repo_root)).replace("\\", "/"),
        "config_sha256": _sha256(config_path),
        "split_manifest": str(manifest_path.relative_to(repo_root)).replace("\\", "/"),
        "split_manifest_sha256": _sha256(manifest_path),
        "dataset_fingerprint_sha256": manifest["source_fingerprint_sha256"],
        "target_label": target_label,
        "target_calibration_false_positive_rate": target_fpr,
        "maximum_validation_false_positive_rate": maximum_validation_fpr,
        "development_leader": leader,
        "selected_model": selected,
        "qualified": selected is not None,
        "artifact_configuration": artifact_name,
        "locked_test_scored": False,
        "split_statistics": manifest["statistics"],
        "candidates": serializable_candidates,
        "example": {
            "run": development_runs[example_index]
            .path.relative_to(dataset_root)
            .as_posix(),
            "top_sensor_contributions": top_sensors,
        },
    }
    model_artifact = {
        "schema": MODEL_SCHEMA,
        "method": result["method"],
        "configuration": artifact_name,
        "dataset_fingerprint_sha256": result["dataset_fingerprint_sha256"],
        "target_label": target_label,
        "threshold": artifact_threshold,
        **artifact_model.metadata(),
    }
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
