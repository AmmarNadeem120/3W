"""Reproduce NoBOOM's published moving-mean threshold baseline."""

from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from process_sentinel.data import discover_experiment_files, load_run
from process_sentinel.data.runs import split_name
from process_sentinel.evaluation import (
    contiguous_segments,
    positive_fraction_grid,
    search_alarm_threshold,
)
from process_sentinel.models import (
    MovingMeanDifferenceConfig,
    MovingMeanDifferenceDetector,
)


RESULT_SCHEMA = "process_sentinel_noboom_threshold_reproduction/v1"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_source_runs(root: Path, target_label: str, source_split: str):
    paths = [
        path
        for path in discover_experiment_files(root)
        if split_name(path) == source_split
    ]
    runs = []
    feature_names = None
    for path in paths:
        run = load_run(path, target_label, feature_names)
        feature_names = run.feature_names
        runs.append(run)
    return runs, feature_names


def _event_count(runs) -> int:
    return sum(len(contiguous_segments(run.labels > 0)) for run in runs)


def _published_configurations(settings: dict[str, Any]):
    for window, use_mean, coefficient, order, two_sided in itertools.product(
        settings["window_sizes"],
        settings["use_mean"],
        settings["std_coefficients"],
        settings["orders"],
        settings["two_sided"],
    ):
        yield MovingMeanDifferenceConfig(
            window_size=int(window),
            use_mean=bool(use_mean),
            std_coefficient=float(coefficient),
            order=int(order),
            two_sided=bool(two_sided),
        )


def _score_dataset(detector: MovingMeanDifferenceDetector, runs):
    scores = []
    labels = []
    offset = detector.config.warmup_steps
    for run in runs:
        run_scores = detector.score(run.features)
        run_labels = run.labels[offset:]
        if run_scores.shape != run_labels.shape:
            raise AssertionError("NoBOOM score and target alignment failed")
        scores.append(run_scores)
        labels.append(run_labels)
    return np.concatenate(labels), np.concatenate(scores)


def _metric_subset(metrics: dict[str, Any]) -> dict[str, Any]:
    keys = [
        "alarm_score",
        "maximum_alarm_score",
        "normalized_alarm",
        "event_recall",
        "average_alarm_segments_per_detected_event",
        "early_detection_frequency",
        "late_detection_frequency",
        "events",
        "detected_events",
        "point_precision",
        "point_recall",
        "point_f1",
        "point_false_positive_rate",
    ]
    return {key: metrics[key] for key in keys}


def _candidate_record(
    config: MovingMeanDifferenceConfig,
    search_result,
    stage: str,
) -> dict[str, Any]:
    return {
        "configuration": config.metadata(),
        "search_stage": stage,
        "threshold": search_result.threshold,
        "positive_fraction": search_result.positive_fraction,
        "metrics": _metric_subset(search_result.metrics),
    }


def _comparison(metrics: dict[str, Any], published: dict[str, float]) -> dict:
    mapping = {
        "normalized_alarm": "normalized_alarm",
        "event_recall": "event_recall",
        "average_alarm_frequency": "average_alarm_segments_per_detected_event",
        "early_detection_frequency": "early_detection_frequency",
        "late_detection_frequency": "late_detection_frequency",
    }
    return {
        name: {
            "published": float(published[name]),
            "reproduced": float(metrics[result_key]),
            "difference": float(metrics[result_key] - published[name]),
        }
        for name, result_key in mapping.items()
    }


def _render_report(result: dict[str, Any]) -> str:
    selected = result["selected"]
    comparison = result["published_comparison"]
    top = result["candidates"][:10]
    config = selected["configuration"]
    lines = [
        "# NoBOOM Threshold Baseline Reproduction",
        "",
        "## Matched Protocol",
        "",
        "This experiment is separate from ProcessSentinel's earlier frozen hard-fault study. "
        "It uses NoBOOM's original 28 `train_normal` and 63 `test` files, all 18 sensor columns, "
        "the phased advanced hard-fault target, false-alarm tolerance two, and threshold selection "
        "by ALARM line search on the complete `batch bpw` test dataset.",
        "",
        f"- Training runs: {result['dataset']['training_runs']}",
        f"- Test runs: {result['dataset']['test_runs']}",
        f"- Test observations before windowing: {result['dataset']['test_rows']:,}",
        f"- Hard-fault events before windowing: {result['dataset']['events']}",
        f"- Sensors: {result['dataset']['features']}",
        f"- Published detector configurations searched: {result['configuration_count']}",
        "",
        "## Direct Published Comparison",
        "",
        "| Metric | NoBOOM threshold | Reproduction | Difference |",
        "|---|---:|---:|---:|",
    ]
    labels = {
        "normalized_alarm": "Normalized ALARM",
        "event_recall": "Event recall",
        "average_alarm_frequency": "AAF",
        "early_detection_frequency": "EDF",
        "late_detection_frequency": "LDF",
    }
    for name in labels:
        values = comparison[name]
        lines.append(
            f"| {labels[name]} | {values['published']:.4f} | "
            f"{values['reproduced']:.4f} | {values['difference']:+.4f} |"
        )
    lines.extend(
        [
            "",
            "No separate project-defined performance gate is applied. The table above is the comparison.",
            "",
            "## Selected Published Baseline Configuration",
            "",
            f"- Window: {config['window_size']}",
            f"- Use rolling mean: {config['use_mean']}",
            f"- Standard-deviation coefficient: {config['std_coefficient']}",
            f"- First difference order: {config['order']}",
            f"- Absolute/two-sided input: {config['two_sided']}",
            f"- Score threshold: {selected['threshold']:.8g}",
            f"- Predicted-positive fraction: {selected['positive_fraction']:.6f}",
            f"- Effective events after window alignment: {selected['metrics']['events']}",
            "",
            "## Leading Configurations",
            "",
            "| Rank | Configuration | Normalized ALARM | Recall | AAF | EDF | LDF |",
            "|---:|---|---:|---:|---:|---:|---:|",
        ]
    )
    for rank, candidate in enumerate(top, start=1):
        metrics = candidate["metrics"]
        lines.append(
            f"| {rank} | `{candidate['configuration']['name']}` | "
            f"{metrics['normalized_alarm']:.4f} | {metrics['event_recall']:.4f} | "
            f"{metrics['average_alarm_segments_per_detected_event']:.2f} | "
            f"{metrics['early_detection_frequency']:.4f} | "
            f"{metrics['late_detection_frequency']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Reproduction Notes",
            "",
            "The public NoBOOM repository specifies the score equation but does not publish the original experiment runner or exact line-search resolution. "
            "This implementation searches the complete published model grid and records its coarse-to-fine threshold grid in the result artifact. "
            "Any remaining discrepancy is therefore localized to unpublished evaluation-runner details rather than silently treated as a match.",
            "",
        ]
    )
    return "\n".join(lines)


def run_noboom_threshold_reproduction(config_path: Path) -> dict[str, Any]:
    config_path = config_path.resolve()
    repo_root = config_path.parent.parent
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    dataset_root = (repo_root / config["dataset_root"]).resolve()
    target_label = config["target_label"]
    training_runs, training_features = _load_source_runs(
        dataset_root, target_label, "train_normal"
    )
    test_runs, test_features = _load_source_runs(dataset_root, target_label, "test")
    if training_features != test_features:
        raise ValueError("NoBOOM training and test schemas differ")

    expected = config["expected_dataset"]
    observed = {
        "training_runs": len(training_runs),
        "training_rows": sum(len(run.labels) for run in training_runs),
        "test_runs": len(test_runs),
        "test_rows": sum(len(run.labels) for run in test_runs),
        "events": _event_count(test_runs),
        "features": len(test_features),
    }
    for key, value in expected.items():
        if observed[key] != int(value):
            raise ValueError(f"NoBOOM {key} mismatch: {observed[key]} != {value}")

    detector_configs = list(_published_configurations(config["paper_grid"]))
    search = config["threshold_search"]
    false_alarm_tolerance = int(config["false_alarm_tolerance"])
    retained = []
    candidates = []
    for detector_config in detector_configs:
        detector = MovingMeanDifferenceDetector(detector_config)
        labels, scores = _score_dataset(detector, test_runs)
        minimum_fraction = max(
            float(search["minimum_positive_fraction"]), 1.0 / len(scores)
        )
        fractions = positive_fraction_grid(
            minimum_fraction,
            float(search["maximum_positive_fraction"]),
            int(search["coarse_points"]),
        )
        dense_maximum = min(
            float(search["dense_maximum_positive_fraction"]),
            float(search["maximum_positive_fraction"]),
        )
        if dense_maximum > minimum_fraction:
            fractions = np.unique(
                np.concatenate(
                    [
                        fractions,
                        positive_fraction_grid(
                            minimum_fraction,
                            dense_maximum,
                            int(search["coarse_points"]),
                        ),
                    ]
                )
            )
        coarse = search_alarm_threshold(
            labels,
            scores,
            fractions,
            false_alarm_tolerance=false_alarm_tolerance,
        )
        record = _candidate_record(detector_config, coarse, "coarse")
        candidates.append(record)
        retained.append(
            {
                "alarm": coarse.metrics["alarm_score"],
                "configuration": detector_config,
                "labels": labels,
                "scores": scores,
                "coarse": coarse,
            }
        )
        retained.sort(key=lambda item: item["alarm"], reverse=True)
        retained = retained[: int(search["refine_top_k"])]

    refined = []
    span = float(search["refine_span_factor"])
    for item in retained:
        coarse_fraction = max(
            item["coarse"].positive_fraction,
            float(search["minimum_positive_fraction"]),
        )
        minimum_fraction = max(
            float(search["minimum_positive_fraction"]), coarse_fraction / span
        )
        maximum_fraction = min(
            float(search["maximum_positive_fraction"]), coarse_fraction * span
        )
        fractions = positive_fraction_grid(
            minimum_fraction,
            maximum_fraction,
            int(search["refine_points"]),
        )
        result = search_alarm_threshold(
            item["labels"],
            item["scores"],
            fractions,
            false_alarm_tolerance=false_alarm_tolerance,
        )
        refined.append(
            {
                "configuration": item["configuration"],
                "result": result,
            }
        )

    winner = max(refined, key=lambda item: item["result"].metrics["alarm_score"])
    refined_records = [
        _candidate_record(item["configuration"], item["result"], "refined")
        for item in refined
    ]
    refined_by_name = {
        item["configuration"]["name"]: item for item in refined_records
    }
    candidates = [
        refined_by_name.get(item["configuration"]["name"], item)
        for item in candidates
    ]
    candidates.sort(key=lambda item: item["metrics"]["alarm_score"], reverse=True)
    selected = _candidate_record(
        winner["configuration"], winner["result"], "refined"
    )
    result = {
        "schema": RESULT_SCHEMA,
        "method": "NoBOOM moving-mean deviation threshold baseline",
        "config": config_path.relative_to(repo_root).as_posix(),
        "config_sha256": _sha256(config_path),
        "dataset": observed,
        "target_label": target_label,
        "feature_names": list(test_features),
        "false_alarm_tolerance": false_alarm_tolerance,
        "configuration_count": len(detector_configs),
        "threshold_search": search,
        "selected": selected,
        "published_reference": config["published_reference"],
        "published_comparison": _comparison(
            selected["metrics"], config["published_reference"]
        ),
        "candidates": candidates,
    }

    outputs = {
        name: (repo_root / relative).resolve()
        for name, relative in config["outputs"].items()
    }
    for path in outputs.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    outputs["metrics"].write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    outputs["report"].write_text(
        _render_report(result), encoding="utf-8", newline="\n"
    )
    return result
