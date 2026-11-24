"""Train and compare published-style nominal sequence predictors.

AI assistance: OpenAI Codex generated the initial implementation on November
24, 2026.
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
from process_sentinel.evaluation import calibrate_threshold, evaluate_runs
from process_sentinel.models import (
    MultiHorizonSequenceDetector,
    SequenceArchitecture,
    SequenceTrainingSettings,
    train_sequence_model,
)


RESULT_SCHEMA = "process_sentinel_sequence_predictors/v1"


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


def _score(detector: MultiHorizonSequenceDetector, runs) -> list[np.ndarray]:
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
    metrics = values["development"]
    return (
        metrics["average_precision"],
        metrics["event_recall"],
        metrics["point_f1"],
        metrics["early_detection_frequency"],
        name,
    )


def _plot_training(candidates: dict[str, Any], output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
    colors = ["#3A6EA5", "#2A9D8F", "#E9C46A", "#E76F51"]
    for color, (name, values) in zip(colors, candidates.items()):
        history = values["history"]
        epochs = [int(row["epoch"]) for row in history]
        axes[0].plot(
            epochs,
            [row["train_loss"] for row in history],
            color=color,
            linestyle="--",
            alpha=0.7,
        )
        axes[0].plot(
            epochs,
            [row["validation_loss"] for row in history],
            color=color,
            label=name,
        )
        axes[1].step(
            epochs,
            [row["learning_rate"] for row in history],
            where="post",
            color=color,
            label=name,
        )
    axes[0].set_title("Multi-Horizon Prediction Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Mean squared error")
    axes[0].set_yscale("log")
    axes[1].set_title("Learning-Rate Schedule")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Learning rate")
    axes[1].set_yscale("log")
    for axis in axes:
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _plot_comparison(candidates: dict[str, Any], output: Path) -> None:
    names = list(candidates)
    labels = [name.replace("_", " ").title() for name in names]
    positions = np.arange(len(names))
    colors = ["#3A6EA5", "#457B9D", "#E9C46A", "#E76F51"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.7), constrained_layout=True)
    for axis, metric, title in zip(
        axes,
        ("average_precision", "point_f1", "event_recall"),
        ("AUPRC", "Point F1", "Event Recall"),
    ):
        axis.bar(
            positions,
            [candidates[name]["development"][metric] for name in names],
            color=colors,
        )
        axis.set_title(title)
        axis.set_ylim(0.0, 1.0)
        axis.set_xticks(positions, labels, rotation=20, ha="right")
        axis.grid(axis="y", alpha=0.2)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _render_report(result: dict[str, Any]) -> str:
    lines = [
        "# Published-Style Sequence Predictor Challengers",
        "",
        "## Method",
        "",
        "The `lstm_published` candidate adapts TimeSeAD's Malhotra LSTM-P configuration: the previous 50 sensor vectors feed stacked LSTMs with hidden widths 30 and 20, which jointly predict the next three sensor vectors. The detector aligns all forecasts available at a timestamp and scores the joint residual using a shrinkage Mahalanobis distance learned from nominal calibration runs.",
        "",
        "The TCN candidates replace recurrence with left-padded dilated temporal convolutions adapted from TimeSeAD's TCN-S2S-P. Every input is strictly historical. All models train only on nominal runs with run-balanced sampling, AdamW, early stopping, scheduling, and gradient clipping.",
        "",
        "## Controlled Results",
        "",
        "| Candidate | Family | Context | Horizon | Parameters | Best epoch | Validation loss | Validation FPR | AUPRC | Point F1 | Event recall | EDF | ALARM/event |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, values in result["candidates"].items():
        architecture = values["architecture"]
        development = values["development"]
        validation = values["validation_normal"]
        lines.append(
            f"| `{name}` | {architecture['family']} | {architecture['context_length']} | "
            f"{architecture['prediction_horizon']} | {values['parameter_count']:,} | "
            f"{values['best_epoch']} | {values['best_validation_loss']:.6f} | "
            f"{validation['point_false_positive_rate']:.4f} | "
            f"{development['average_precision']:.4f} | {development['point_f1']:.4f} | "
            f"{development['event_recall']:.4f} | {development['early_detection_frequency']:.4f} | "
            f"{development['alarm_score_per_event']:.4f} |"
        )
    selected = result["selected_configuration"]
    selected_values = result["candidates"][selected]
    lines.extend(
        [
            "",
            "## Selection",
            "",
            f"- Validation-selected configuration: `{selected}`",
            f"- Development leader: `{result['development_leader']}`",
            f"- Qualification status: {'qualified' if result['qualified'] else 'not qualified'}",
            f"- Selected inference time: {selected_values['inference_microseconds_per_observation']:.2f} microseconds per observation",
            "",
            "The NoBOOM paper reports LSTM-P on the full `batch bpw` task, whereas this project targets phased hard faults under a different complete-run split. Its published values are therefore methodological context, not a directly comparable leaderboard score. The locked test partition was not loaded or scored.",
            "",
        ]
    )
    return "\n".join(lines)


def run_sequence_experiment(config_path: Path) -> dict[str, Any]:
    """Train and compare LSTM-P and TCN-P candidates."""
    config_path = config_path.resolve()
    repo_root = config_path.parent.parent
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if config.get("evaluation_partition") == "locked_test" or config.get(
        "locked_test_enabled"
    ):
        raise ValueError("The locked test is disabled during sequence development")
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
    calibration_arrays = [run.features for run in calibration_runs]
    settings = SequenceTrainingSettings(**dict(config["training"]))
    target_fpr = float(config["threshold"]["target_calibration_false_positive_rate"])
    maximum_validation_fpr = float(
        config["threshold"]["maximum_validation_false_positive_rate"]
    )
    candidates: dict[str, Any] = {}
    detectors = {}
    for offset, candidate_values in enumerate(config["candidates"]):
        candidate_values = dict(candidate_values)
        name = candidate_values.pop("name")
        for key in ("hidden_dims", "filters", "dilations"):
            candidate_values[key] = tuple(candidate_values.get(key, ()))
        architecture = SequenceArchitecture(**candidate_values)
        candidate_settings = SequenceTrainingSettings(
            **{**asdict(settings), "seed": settings.seed + offset}
        )
        print(f"training {name}", flush=True)
        started = time.perf_counter()
        trained = train_sequence_model(
            fit_arrays,
            validation_arrays,
            feature_names,
            architecture,
            candidate_settings,
        )
        training_seconds = time.perf_counter() - started
        detector = MultiHorizonSequenceDetector(trained).fit_residual_distribution(
            calibration_arrays
        )
        calibration_scores = _score(detector, calibration_runs)
        eligible_calibration = [scores[detector.warmup_steps :] for scores in calibration_scores]
        threshold = calibrate_threshold(eligible_calibration, target_fpr)
        validation_scores = _score(detector, validation_runs)
        inference_started = time.perf_counter()
        development_scores = _score(detector, development_runs)
        inference_seconds = time.perf_counter() - inference_started
        parameter_count = sum(p.numel() for p in trained.model.parameters())
        candidates[name] = {
            "architecture": asdict(architecture),
            "training_settings": asdict(candidate_settings),
            "parameter_count": parameter_count,
            "epochs_ran": len(trained.history),
            "best_epoch": trained.best_epoch,
            "best_validation_loss": trained.best_validation_loss,
            "stopped_early": trained.stopped_early,
            "training_seconds": training_seconds,
            "threshold": threshold,
            "warmup_steps": detector.warmup_steps,
            "validation_normal": evaluate_runs(
                [run.labels for run in validation_runs], validation_scores, threshold
            ),
            "development": evaluate_runs(
                [run.labels for run in development_runs], development_scores, threshold
            ),
            "inference_seconds": inference_seconds,
            "inference_microseconds_per_observation": 1_000_000.0
            * inference_seconds
            / max(sum(len(values) for values in development_scores), 1),
            "history": trained.history,
            "device": trained.device,
            "mixed_precision_used": trained.mixed_precision_used,
        }
        detectors[name] = detector

    selected = max(
        candidates.items(),
        key=lambda item: _validation_key(item, maximum_validation_fpr),
    )[0]
    development_leader = max(candidates.items(), key=_development_key)[0]
    qualified = (
        candidates[selected]["validation_normal"]["point_false_positive_rate"]
        <= maximum_validation_fpr
    )
    selected_detector = detectors[selected]
    outputs = {
        name: (repo_root / relative).resolve()
        for name, relative in config["outputs"].items()
    }
    for path in outputs.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    _plot_training(candidates, outputs["curves_figure"])
    _plot_comparison(candidates, outputs["comparison_figure"])
    result = {
        "schema": RESULT_SCHEMA,
        "method": "nominal multi-horizon LSTM and causal TCN prediction",
        "config": str(config_path.relative_to(repo_root)).replace("\\", "/"),
        "config_sha256": _sha256(config_path),
        "split_manifest": str(manifest_path.relative_to(repo_root)).replace(
            "\\", "/"
        ),
        "split_manifest_sha256": _sha256(manifest_path),
        "dataset_fingerprint_sha256": manifest["source_fingerprint_sha256"],
        "target_label": target_label,
        "target_calibration_false_positive_rate": target_fpr,
        "maximum_validation_false_positive_rate": maximum_validation_fpr,
        "selected_configuration": selected,
        "development_leader": development_leader,
        "qualified": qualified,
        "candidates": candidates,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "selected_device": selected_detector.trained.device,
        },
        "locked_test_scored": False,
    }
    checkpoint = {
        "schema": "process_sentinel_sequence_predictor_model/v1",
        "configuration": selected,
        "dataset_fingerprint_sha256": manifest["source_fingerprint_sha256"],
        "target_label": target_label,
        "threshold": candidates[selected]["threshold"],
        "metadata": selected_detector.metadata(),
        "state_dict": selected_detector.state_dict_cpu(),
    }
    torch.save(checkpoint, outputs["weights"])
    metadata = {key: value for key, value in checkpoint.items() if key != "state_dict"}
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
