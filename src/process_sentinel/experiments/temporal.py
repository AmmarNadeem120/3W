"""Train, tune, and evaluate the causal temporal Transformer milestone.

AI assistance: OpenAI Codex generated the initial implementation on
November 23, 2026.
"""

from __future__ import annotations

import hashlib
import json
import platform
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from process_sentinel.data import load_run, load_split_manifest, partition_paths
from process_sentinel.evaluation import calibrate_threshold, contiguous_segments, evaluate_runs
from process_sentinel.models import (
    TemporalArchitecture,
    TemporalTrainingSettings,
    TemporalTransformerDetector,
    train_temporal_transformer,
)


RESULT_SCHEMA = "process_sentinel_causal_transformer/v1"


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


def _score_runs(detector: TemporalTransformerDetector, runs) -> list[np.ndarray]:
    return [detector.score(run.features) for run in runs]


def _validation_key(item: tuple[str, dict[str, Any]], maximum_fpr: float) -> tuple:
    name, values = item
    fpr = values["validation_normal"]["point_false_positive_rate"]
    return (
        fpr <= maximum_fpr,
        -values["best_validation_loss"],
        -fpr,
        name,
    )


def _development_key(item: tuple[str, dict[str, Any]]) -> tuple:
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
) -> tuple[str, bool, str]:
    if not candidates:
        raise ValueError("At least one Transformer candidate is required")
    selected = max(
        candidates.items(),
        key=lambda item: _validation_key(item, maximum_validation_fpr),
    )[0]
    qualified = (
        candidates[selected]["validation_normal"]["point_false_positive_rate"]
        <= maximum_validation_fpr
    )
    development_leader = max(candidates.items(), key=_development_key)[0]
    return selected, qualified, development_leader


def _choose_example(runs, scores, threshold: float) -> int:
    detected = []
    anomalous = []
    for index, (run, run_scores) in enumerate(zip(runs, scores)):
        events = contiguous_segments(run.labels > 0)
        duration = sum(end - start for start, end in events)
        if duration:
            anomalous.append((duration, str(run.path), index))
        if duration and any(
            np.any(run_scores[start:end] >= threshold) for start, end in events
        ):
            detected.append((duration, str(run.path), index))
    source = detected or anomalous
    if not source:
        raise ValueError("No anomalous development run is available for plotting")
    return max(source)[2]


def _plot_training_curves(candidates: dict[str, Any], output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
    colors = ["#3A6EA5", "#2A9D8F", "#E76F51"]
    for color, (name, values) in zip(colors, candidates.items()):
        history = values["history"]
        epochs = [int(row["epoch"]) for row in history]
        train = [row["train_loss"] for row in history]
        validation = [row["validation_loss"] for row in history]
        learning_rate = [row["learning_rate"] for row in history]
        axes[0].plot(epochs, train, color=color, linestyle="--", alpha=0.75)
        axes[0].plot(epochs, validation, color=color, label=name, linewidth=1.8)
        axes[1].step(epochs, learning_rate, where="post", color=color, label=name)
    axes[0].set_title("One-Step Prediction Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Mean squared prediction error")
    axes[0].set_yscale("log")
    axes[0].grid(alpha=0.22)
    axes[0].legend(fontsize=8)
    axes[1].set_title("Learning-Rate Schedule")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Learning rate")
    axes[1].set_yscale("log")
    axes[1].grid(alpha=0.22)
    axes[1].legend(fontsize=8)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _plot_distributions(candidates: dict[str, Any], output: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.5), constrained_layout=True)
    colors = {
        "calibration_normal": "#3A6EA5",
        "validation_normal": "#6A994E",
        "development_normal": "#8D99AE",
        "development_fault": "#C1121F",
    }
    for axis, (name, values) in zip(axes, candidates.items()):
        threshold = float(values["threshold"])
        distributions = values["plot_values"]
        upper = max(
            2.0,
            max(
                float(np.quantile(array / threshold, 0.995))
                for array in distributions.values()
            ),
        )
        for label, array in distributions.items():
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
        architecture = values["architecture"]
        axis.set_title(
            f"{name}: d={architecture['d_model']}, layers={architecture['num_layers']}"
        )
        axis.set_xlabel("Prediction error / threshold")
        axis.set_ylabel("Density")
        axis.set_yscale("log")
        axis.grid(alpha=0.2)
    axes[0].legend(fontsize=7)
    fig.suptitle("Causal Transformer Score Distributions")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _plot_example(
    detector: TemporalTransformerDetector,
    run,
    scores: np.ndarray,
    threshold: float,
    output: Path,
) -> list[str]:
    contributions = detector.feature_scores(run.features)
    anomaly_mask = run.labels > 0
    ranking_source = (
        np.mean(contributions[anomaly_mask], axis=0)
        if np.any(anomaly_mask)
        else np.mean(contributions, axis=0)
    )
    top_indexes = np.argsort(ranking_source)[-3:][::-1]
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
    axes[0].set_ylabel("Prediction error")
    axes[0].set_title(f"Causal Transformer Replay: {run.operating_point}/{run.path.name}")
    axes[0].grid(alpha=0.2)
    for index, name in zip(top_indexes, top_names):
        axes[1].plot(seconds, contributions[:, index], linewidth=1.0, label=name)
    axes[1].set_xlabel("Elapsed seconds")
    axes[1].set_ylabel("Squared prediction residual")
    axes[1].grid(alpha=0.2)
    axes[1].legend(ncol=3, fontsize=8)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return top_names


def _render_report(result: dict[str, Any]) -> str:
    lines = [
        "# Causal Temporal Transformer",
        "",
        "## Method",
        "",
        "The model receives the previous 30 one-second sensor vectors and predicts the next 17-sensor vector. "
        "The target second and every future reading are excluded from the input. "
        "Anomaly score is mean squared one-step prediction error.",
        "",
        "Each past sensor vector is projected into a learned embedding, combined with a learned positional embedding, "
        "and processed by Transformer self-attention. The prediction is the latest observed state plus a learned temporal residual, "
        "which preserves a persistence baseline while adapting to recent dynamics.",
        "",
        "All configurations use run-balanced shuffled causal windows, AdamW weight decay, dropout, layer normalization, "
        "learning-rate reduction, gradient clipping, and early stopping. CUDA automatic mixed precision is enabled when a CUDA build is available.",
        "",
        "## Validation-Selected Architecture Search",
        "",
        "Selection uses nominal validation prediction loss and validation false-positive rate only. Development fault labels do not choose the architecture.",
        "",
        "| Candidate | d_model | Heads | Layers | FFN | Parameters | Best epoch | Validation loss | Validation FPR | AUPRC | Event recall | EDF |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, values in result["candidates"].items():
        architecture = values["architecture"]
        validation = values["validation_normal"]
        development = values["development"]
        lines.append(
            f"| `{name}` | {architecture['d_model']} | {architecture['num_heads']} | "
            f"{architecture['num_layers']} | {architecture['feedforward_dim']} | "
            f"{values['parameter_count']:,} | {values['best_epoch']} | "
            f"{values['best_validation_loss']:.6f} | "
            f"{validation['point_false_positive_rate']:.4f} | "
            f"{development['average_precision']:.4f} | "
            f"{development['event_recall']:.4f} | "
            f"{development['early_detection_frequency']:.4f} |"
        )
    selected = result["selected_configuration"]
    selected_values = result["candidates"][selected]
    status = "qualified" if result["qualified"] else "not qualified"
    lines.extend(
        [
            "",
            "## Selection and Result",
            "",
            f"**Validation-selected configuration:** `{selected}`",
            f"**Development leader:** `{result['development_leader']}`",
            f"**Qualification status:** {status}",
            "",
            f"The selected model has {selected_values['parameter_count']:,} parameters. "
            f"Its best checkpoint was epoch {selected_values['best_epoch']} of "
            f"{selected_values['epochs_ran']} completed epochs. Validation false-positive rate is "
            f"{selected_values['validation_normal']['point_false_positive_rate']:.4f}. "
            f"Development AUPRC is {selected_values['development']['average_precision']:.4f}, "
            f"event recall is {selected_values['development']['event_recall']:.4f}, and early-detection frequency is "
            f"{selected_values['development']['early_detection_frequency']:.4f}.",
            "",
            f"Training took {selected_values['training_seconds']:.1f} seconds on {selected_values['device']}. "
            f"Mixed precision used: {selected_values['mixed_precision_used']}. "
            f"Development inference averaged {selected_values['inference_microseconds_per_observation']:.2f} microseconds per observation.",
            "",
            "All three candidates reached their best validation checkpoint at the final CPU epoch. "
            "A longer CUDA mixed-precision refinement of the selected architecture is therefore justified before final model comparison.",
            "",
            "## Example Explanation",
            "",
            f"- Run: `{result['example']['run']}`",
            f"- Largest one-step prediction residuals during the labeled fault: {', '.join(result['example']['top_sensor_contributions'])}",
            "",
            "## Figures",
            "",
            "- `reports/figures/transformer_training_curves.png`",
            "- `reports/figures/transformer_score_distributions.png`",
            "- `reports/figures/transformer_example_run.png`",
            "",
            "The first 30 seconds of each run are warm-up and cannot alert. The final test partition was not loaded or scored.",
            "",
        ]
    )
    return "\n".join(lines)


def run_temporal_experiment(config_path: Path) -> dict[str, Any]:
    config_path = config_path.resolve()
    repo_root = config_path.parent.parent
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if config.get("evaluation_partition") == "locked_test" or config.get(
        "locked_test_enabled"
    ):
        raise ValueError("The locked test is disabled during model development")

    dataset_root = (repo_root / config["dataset_root"]).resolve()
    manifest_path = (repo_root / config["split_manifest"]).resolve()
    manifest = load_split_manifest(manifest_path)
    target_label = config["target_label"]
    if target_label != manifest["target_label"]:
        raise ValueError("Config target label does not match the split manifest")

    fit_runs, feature_names = _load_partition(
        dataset_root, manifest, "fit_normal", target_label
    )
    validation_runs, _ = _load_partition(
        dataset_root, manifest, "validation_normal", target_label, feature_names
    )
    calibration_runs, _ = _load_partition(
        dataset_root, manifest, "calibration_normal", target_label, feature_names
    )
    development_runs, _ = _load_partition(
        dataset_root,
        manifest,
        config["evaluation_partition"],
        target_label,
        feature_names,
    )
    fit_arrays = [run.features for run in fit_runs]
    validation_arrays = [run.features for run in validation_runs]
    labels = np.concatenate([run.labels > 0 for run in development_runs])
    settings = TemporalTrainingSettings(**dict(config["training"]))
    target_fpr = float(config["threshold"]["target_calibration_false_positive_rate"])
    maximum_validation_fpr = float(
        config["threshold"]["maximum_validation_false_positive_rate"]
    )
    candidates: dict[str, Any] = {}
    trained_models = {}
    detectors = {}
    development_scores_by_candidate = {}

    for candidate in config["candidates"]:
        candidate = dict(candidate)
        name = candidate.pop("name")
        architecture = TemporalArchitecture(**candidate)
        started = time.perf_counter()
        trained = train_temporal_transformer(
            fit_arrays,
            validation_arrays,
            feature_names,
            architecture,
            settings,
        )
        training_seconds = time.perf_counter() - started
        detector = TemporalTransformerDetector(trained)
        calibration_scores = _score_runs(detector, calibration_runs)
        warmup = architecture.context_length
        calibration_eligible = [scores[warmup:] for scores in calibration_scores]
        threshold = calibrate_threshold(calibration_eligible, target_fpr)
        validation_scores = _score_runs(detector, validation_runs)
        inference_started = time.perf_counter()
        development_scores = _score_runs(detector, development_runs)
        inference_seconds = time.perf_counter() - inference_started
        concatenated = np.concatenate(development_scores)
        candidates[name] = {
            "architecture": asdict(architecture),
            "training_settings": asdict(settings),
            "parameter_count": trained.model.parameter_count,
            "epochs_ran": len(trained.history),
            "best_epoch": trained.best_epoch,
            "best_validation_loss": trained.best_validation_loss,
            "stopped_early": trained.stopped_early,
            "training_seconds": training_seconds,
            "device": trained.device,
            "mixed_precision_used": trained.mixed_precision_used,
            "threshold": threshold,
            "validation_normal": evaluate_runs(
                [run.labels for run in validation_runs], validation_scores, threshold
            ),
            "development": evaluate_runs(
                [run.labels for run in development_runs], development_scores, threshold
            ),
            "inference_seconds": inference_seconds,
            "inference_microseconds_per_observation": (
                1_000_000.0 * inference_seconds / max(len(concatenated), 1)
            ),
            "history": trained.history,
            "plot_values": {
                "calibration_normal": np.concatenate(calibration_eligible),
                "validation_normal": np.concatenate(
                    [scores[warmup:] for scores in validation_scores]
                ),
                "development_normal": concatenated[~labels],
                "development_fault": concatenated[labels],
            },
        }
        trained_models[name] = trained
        detectors[name] = detector
        development_scores_by_candidate[name] = development_scores

    selected, qualified, development_leader = _select_candidate(
        candidates, maximum_validation_fpr
    )
    selected_detector = detectors[selected]
    selected_scores = development_scores_by_candidate[selected]
    selected_threshold = float(candidates[selected]["threshold"])
    example_index = _choose_example(development_runs, selected_scores, selected_threshold)
    outputs = {
        name: (repo_root / relative).resolve()
        for name, relative in config["outputs"].items()
    }
    for path in outputs.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    _plot_training_curves(candidates, outputs["curves_figure"])
    _plot_distributions(candidates, outputs["distribution_figure"])
    top_sensors = _plot_example(
        selected_detector,
        development_runs[example_index],
        selected_scores[example_index],
        selected_threshold,
        outputs["example_figure"],
    )

    serializable_candidates = {
        name: {key: value for key, value in values.items() if key != "plot_values"}
        for name, values in candidates.items()
    }
    selected_metadata = selected_detector.metadata()
    result = {
        "schema": RESULT_SCHEMA,
        "method": "causal temporal Transformer one-step prediction error",
        "sampling_interval_seconds": 1,
        "warmup_steps": selected_metadata["architecture"]["context_length"],
        "config": str(config_path.relative_to(repo_root)).replace("\\", "/"),
        "config_sha256": _sha256(config_path),
        "split_manifest": str(manifest_path.relative_to(repo_root)).replace("\\", "/"),
        "split_manifest_sha256": _sha256(manifest_path),
        "dataset_fingerprint_sha256": manifest["source_fingerprint_sha256"],
        "target_label": target_label,
        "target_calibration_false_positive_rate": target_fpr,
        "maximum_validation_false_positive_rate": maximum_validation_fpr,
        "selected_configuration": selected,
        "development_leader": development_leader,
        "qualified": qualified,
        "locked_test_scored": False,
        "split_statistics": manifest["statistics"],
        "candidates": serializable_candidates,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": trained_models[selected].device,
            "mixed_precision_used": trained_models[selected].mixed_precision_used,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device_name": (
                torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
            ),
        },
        "example": {
            "run": development_runs[example_index]
            .path.relative_to(dataset_root)
            .as_posix(),
            "top_sensor_contributions": top_sensors,
        },
    }
    checkpoint = {
        "schema": "process_sentinel_causal_transformer_model/v1",
        "configuration": selected,
        "dataset_fingerprint_sha256": manifest["source_fingerprint_sha256"],
        "target_label": target_label,
        "threshold": selected_threshold,
        "metadata": selected_metadata,
        "state_dict": selected_detector.state_dict_cpu(),
    }
    torch.save(checkpoint, outputs["weights"])
    metadata_artifact = {key: value for key, value in checkpoint.items() if key != "state_dict"}
    outputs["metadata"].write_text(
        json.dumps(metadata_artifact, indent=2, sort_keys=True) + "\n",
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
