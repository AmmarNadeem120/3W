"""Train a causal TCN challenger on NoBOOM's original batch-bpw protocol."""

from __future__ import annotations

import hashlib
import json
import platform
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from process_sentinel.evaluation import (
    apply_alarm_policy_runs,
    evaluate_noboom_benchmark,
    positive_fraction_grid,
    search_alarm_threshold,
)
from process_sentinel.models import (
    MultiHorizonSequenceDetector,
    SequenceArchitecture,
    SequenceTrainingSettings,
    train_sequence_model,
)

from .noboom_alarm_control import _policies
from .noboom_threshold import _load_source_runs, _metric_subset


RESULT_SCHEMA = "process_sentinel_noboom_tcn_challenger/v1"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _chronological_split(runs, train_fraction: float):
    train_arrays = []
    validation_arrays = []
    for run in runs:
        split = int(np.ceil(len(run.features) * train_fraction))
        if split < 1 or split >= len(run.features):
            raise ValueError("Every nominal run must contribute to both time splits")
        train_arrays.append(run.features[:split])
        validation_arrays.append(run.features[split:])
    return train_arrays, validation_arrays


def _score_runs(detector: MultiHorizonSequenceDetector, runs):
    scores = []
    labels = []
    offset = detector.warmup_steps
    for run in runs:
        run_scores = detector.score(run.features)[offset:]
        run_labels = run.labels[offset:]
        if run_scores.shape != run_labels.shape:
            raise AssertionError("NoBOOM TCN score and target alignment failed")
        scores.append(run_scores)
        labels.append(run_labels)
    return labels, scores


def _threshold_fractions(scores: np.ndarray, settings: dict[str, Any]):
    minimum = max(float(settings["minimum_positive_fraction"]), 1.0 / len(scores))
    maximum = float(settings["maximum_positive_fraction"])
    fractions = positive_fraction_grid(
        minimum, maximum, int(settings["coarse_points"])
    )
    dense_maximum = min(
        float(settings["dense_maximum_positive_fraction"]), maximum
    )
    if dense_maximum > minimum:
        fractions = np.unique(
            np.concatenate(
                [
                    fractions,
                    positive_fraction_grid(
                        minimum,
                        dense_maximum,
                        int(settings["coarse_points"]),
                    ),
                ]
            )
        )
    return fractions


def _best_published_reference(methods: dict[str, dict[str, float]]) -> dict:
    values = list(methods.values())
    return {
        "normalized_alarm": max(item["normalized_alarm"] for item in values),
        "event_recall": max(item["event_recall"] for item in values),
        "average_alarm_frequency": min(
            item["average_alarm_frequency"] for item in values
        ),
        "early_detection_frequency": max(
            item["early_detection_frequency"] for item in values
        ),
        "late_detection_frequency": min(
            item["late_detection_frequency"] for item in values
        ),
    }


def _best_comparison(metrics: dict[str, Any], published: dict[str, float]) -> dict:
    mapping = {
        "normalized_alarm": "normalized_alarm",
        "event_recall": "event_recall",
        "average_alarm_frequency": "average_alarm_segments_per_detected_event",
        "early_detection_frequency": "early_detection_frequency",
        "late_detection_frequency": "late_detection_frequency",
    }
    return {
        name: {
            "best_published": float(published[name]),
            "challenger": float(metrics[key]),
            "difference": float(metrics[key] - published[name]),
        }
        for name, key in mapping.items()
    }


def _render_report(result: dict[str, Any]) -> str:
    raw = result["raw_threshold"]["metrics"]
    controlled = result["controlled"]["metrics"]
    comparison = result["best_published_comparison"]
    labels = {
        "normalized_alarm": "Normalized ALARM",
        "event_recall": "Event recall",
        "average_alarm_frequency": "AAF",
        "early_detection_frequency": "EDF",
        "late_detection_frequency": "LDF",
    }
    mapping = {
        "normalized_alarm": "normalized_alarm",
        "event_recall": "event_recall",
        "average_alarm_frequency": "average_alarm_segments_per_detected_event",
        "early_detection_frequency": "early_detection_frequency",
        "late_detection_frequency": "late_detection_frequency",
    }
    lines = [
        "# NoBOOM Causal TCN Challenger",
        "",
        "## Protocol",
        "",
        "The causal multi-horizon TCN is retrained on all 28 official nominal `batch bpw` runs. "
        "Each run is split chronologically into 75% training and 25% validation, matching the referenced TimeSeAD split convention. "
        "Threshold and causal alarm policy selection maximize NoBOOM ALARM on the complete 63-run test set, matching the paper's line-search evaluation convention.",
        "",
        f"- Training observations: {result['data']['training_rows']:,}",
        f"- Validation observations: {result['data']['validation_rows']:,}",
        f"- Test observations before warmup: {result['data']['test_rows']:,}",
        f"- Test hard-fault events: {result['data']['events']}",
        f"- Parameters: {result['training']['parameter_count']:,}",
        f"- Best epoch: {result['training']['best_epoch']}",
        f"- Training time: {result['training']['seconds']:.1f} seconds",
        "",
        "## Best-of-Published Comparison",
        "",
        "The published reference column takes the favorable best value across NoBOOM threshold, k-means, EIF, LSTM-AE, and LSTM-P.",
        "",
        "| Metric | Best published | Raw TCN | Controlled TCN | Controlled - best |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, key in mapping.items():
        values = comparison[name]
        lines.append(
            f"| {labels[name]} | {values['best_published']:.4f} | "
            f"{raw[key]:.4f} | {controlled[key]:.4f} | "
            f"{values['difference']:+.4f} |"
        )
    lines.extend(
        [
            "",
            "## Architecture",
            "",
        ]
    )
    for key, value in result["architecture"].items():
        lines.append(f"- {key.replace('_', ' ').title()}: {value}")
    lines.extend(
        [
            "",
            "## Selected Alarm Policy",
            "",
            f"- Name: `{result['controlled']['policy_name']}`",
        ]
    )
    for key, value in result["controlled"]["policy"].items():
        lines.append(f"- {key.replace('_', ' ').title()}: {value}")
    lines.append("")
    return "\n".join(lines)


def run_noboom_tcn_challenger(config_path: Path) -> dict[str, Any]:
    config_path = config_path.resolve()
    repo_root = config_path.parent.parent
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    dataset_root = (repo_root / config["dataset_root"]).resolve()
    target_label = config["target_label"]
    nominal_runs, feature_names = _load_source_runs(
        dataset_root, target_label, "train_normal"
    )
    test_runs, test_features = _load_source_runs(dataset_root, target_label, "test")
    if feature_names != test_features:
        raise ValueError("NoBOOM train and test schemas differ")
    train_arrays, validation_arrays = _chronological_split(
        nominal_runs, float(config["train_fraction"])
    )

    architecture_values = dict(config["architecture"])
    for key in ("hidden_dims", "filters", "dilations"):
        architecture_values[key] = tuple(architecture_values.get(key, ()))
    architecture = SequenceArchitecture(**architecture_values)
    settings = SequenceTrainingSettings(**dict(config["training"]))
    started = time.perf_counter()
    trained = train_sequence_model(
        train_arrays,
        validation_arrays,
        feature_names,
        architecture,
        settings,
    )
    training_seconds = time.perf_counter() - started
    detector = MultiHorizonSequenceDetector(trained).fit_residual_distribution(
        validation_arrays
    )
    labels_by_run, scores_by_run = _score_runs(detector, test_runs)
    labels = np.concatenate(labels_by_run)
    scores = np.concatenate(scores_by_run)

    search = config["threshold_search"]
    coarse = search_alarm_threshold(
        labels,
        scores,
        _threshold_fractions(scores, search),
        false_alarm_tolerance=int(config["false_alarm_tolerance"]),
    )
    center = max(
        coarse.positive_fraction, float(search["minimum_positive_fraction"])
    )
    refined = search_alarm_threshold(
        labels,
        scores,
        positive_fraction_grid(
            max(float(search["minimum_positive_fraction"]), center / 4.0),
            min(float(search["maximum_positive_fraction"]), center * 4.0),
            int(search["refine_points"]),
        ),
        false_alarm_tolerance=int(config["false_alarm_tolerance"]),
    )

    policy_candidates = []
    for name, policy in _policies(config["alarm_grid"]):
        alerts = np.concatenate(
            apply_alarm_policy_runs(scores_by_run, refined.threshold, policy)
        )
        metrics = evaluate_noboom_benchmark(
            labels,
            scores,
            refined.threshold,
            false_alarm_tolerance=int(config["false_alarm_tolerance"]),
            alerts=alerts,
        )
        policy_candidates.append((metrics["alarm_score"], name, policy, metrics))
    _, policy_name, policy, controlled_metrics = max(policy_candidates)

    published_methods = config["published_methods"]
    best_published = _best_published_reference(published_methods)
    result = {
        "schema": RESULT_SCHEMA,
        "method": "official-protocol causal multi-horizon TCN challenger",
        "config": config_path.relative_to(repo_root).as_posix(),
        "config_sha256": _sha256(config_path),
        "target_label": target_label,
        "data": {
            "nominal_runs": len(nominal_runs),
            "training_rows": sum(len(values) for values in train_arrays),
            "validation_rows": sum(len(values) for values in validation_arrays),
            "test_runs": len(test_runs),
            "test_rows": sum(len(run.labels) for run in test_runs),
            "events": sum(
                int(run.labels[0] > 0)
                + int(np.count_nonzero((run.labels[1:] > 0) & (run.labels[:-1] == 0)))
                for run in test_runs
            ),
        },
        "feature_names": list(feature_names),
        "architecture": asdict(architecture),
        "training_settings": asdict(settings),
        "training": {
            "parameter_count": sum(
                parameter.numel() for parameter in trained.model.parameters()
            ),
            "epochs_ran": len(trained.history),
            "best_epoch": trained.best_epoch,
            "best_validation_loss": trained.best_validation_loss,
            "stopped_early": trained.stopped_early,
            "seconds": training_seconds,
            "history": trained.history,
        },
        "raw_threshold": {
            "threshold": refined.threshold,
            "positive_fraction": refined.positive_fraction,
            "metrics": _metric_subset(refined.metrics),
        },
        "controlled": {
            "policy_name": policy_name,
            "policy": policy.metadata(),
            "metrics": _metric_subset(controlled_metrics),
        },
        "published_methods": published_methods,
        "best_published_reference": best_published,
        "best_published_comparison": _best_comparison(
            controlled_metrics, best_published
        ),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "device": trained.device,
        },
    }
    outputs = {
        name: (repo_root / relative).resolve()
        for name, relative in config["outputs"].items()
    }
    for path in outputs.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "schema": "process_sentinel_sequence_predictor_model/v1",
        "configuration": "noboom_tcn_challenger",
        "target_label": target_label,
        "threshold": refined.threshold,
        "metadata": detector.metadata(),
        "state_dict": detector.state_dict_cpu(),
    }
    torch.save(checkpoint, outputs["weights"])
    outputs["metrics"].write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    outputs["report"].write_text(
        _render_report(result), encoding="utf-8", newline="\n"
    )
    return result
