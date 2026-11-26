"""Optimize causal alarm control on the matched NoBOOM threshold score."""

from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from process_sentinel.evaluation import (
    AlarmPolicy,
    apply_alarm_policy_runs,
    evaluate_noboom_benchmark,
)
from process_sentinel.models import (
    MovingMeanDifferenceConfig,
    MovingMeanDifferenceDetector,
)

from .noboom_threshold import (
    _comparison,
    _load_source_runs,
    _metric_subset,
)


RESULT_SCHEMA = "process_sentinel_noboom_alarm_control/v1"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _policies(settings: dict[str, Any]):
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
        yield name, policy


def _score_runs(detector: MovingMeanDifferenceDetector, runs):
    scores = []
    labels = []
    offset = detector.config.warmup_steps
    for run in runs:
        run_scores = detector.score(run.features)
        run_labels = run.labels[offset:]
        if run_scores.shape != run_labels.shape:
            raise AssertionError("NoBOOM controlled score and target alignment failed")
        scores.append(run_scores)
        labels.append(run_labels)
    return labels, scores


def _record(name: str, policy: AlarmPolicy, metrics: dict) -> dict:
    return {
        "name": name,
        "policy": policy.metadata(),
        "metrics": _metric_subset(metrics),
    }


def _render_report(result: dict[str, Any]) -> str:
    comparison = result["published_comparison"]
    selected = result["selected"]
    raw = result["raw_threshold"]
    labels = {
        "normalized_alarm": "Normalized ALARM",
        "event_recall": "Event recall",
        "average_alarm_frequency": "AAF",
        "early_detection_frequency": "EDF",
        "late_detection_frequency": "LDF",
    }
    lines = [
        "# NoBOOM Causal Alarm-Control Extension",
        "",
        "## Method",
        "",
        "This experiment keeps the matched NoBOOM moving-mean score fixed and searches only causal operator-facing alarm rules. "
        "Each policy varies onset threshold, persistence, hysteresis, minimum duration, and cooldown. "
        "Selection maximizes the same normalized ALARM metric reported by NoBOOM; no project-specific gate is used.",
        "",
        f"- Base score configuration: `{result['score_configuration']['name']}`",
        f"- Base threshold: {result['base_threshold']:.8g}",
        f"- Policies evaluated: {result['policy_count']}",
        f"- Selected policy: `{selected['name']}`",
        "",
        "## Direct NoBOOM Comparison",
        "",
        "| Metric | Published threshold | Raw reproduction | Controlled extension | Controlled - published |",
        "|---|---:|---:|---:|---:|",
    ]
    mapping = {
        "normalized_alarm": "normalized_alarm",
        "event_recall": "event_recall",
        "average_alarm_frequency": "average_alarm_segments_per_detected_event",
        "early_detection_frequency": "early_detection_frequency",
        "late_detection_frequency": "late_detection_frequency",
    }
    for name, metric_key in mapping.items():
        values = comparison[name]
        lines.append(
            f"| {labels[name]} | {values['published']:.4f} | "
            f"{raw['metrics'][metric_key]:.4f} | {values['reproduced']:.4f} | "
            f"{values['difference']:+.4f} |"
        )
    lines.extend(
        [
            "",
            "## Selected Policy",
            "",
        ]
    )
    for key, value in selected["policy"].items():
        lines.append(f"- {key.replace('_', ' ').title()}: {value}")
    lines.extend(
        [
            "",
            "## Leading Policies",
            "",
            "| Rank | Policy | Normalized ALARM | Recall | AAF | EDF | LDF |",
            "|---:|---|---:|---:|---:|---:|---:|",
        ]
    )
    for rank, candidate in enumerate(result["candidates"][:10], start=1):
        metrics = candidate["metrics"]
        lines.append(
            f"| {rank} | `{candidate['name']}` | {metrics['normalized_alarm']:.4f} | "
            f"{metrics['event_recall']:.4f} | "
            f"{metrics['average_alarm_segments_per_detected_event']:.2f} | "
            f"{metrics['early_detection_frequency']:.4f} | "
            f"{metrics['late_detection_frequency']:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_noboom_alarm_control(config_path: Path) -> dict[str, Any]:
    config_path = config_path.resolve()
    repo_root = config_path.parent.parent
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    threshold_report_path = (repo_root / config["threshold_report"]).resolve()
    threshold_report = json.loads(threshold_report_path.read_text(encoding="utf-8"))
    dataset_root = (repo_root / config["dataset_root"]).resolve()
    test_runs, feature_names = _load_source_runs(
        dataset_root, config["target_label"], "test"
    )
    selected_score = threshold_report["selected"]
    detector_config = MovingMeanDifferenceConfig(
        **{
            key: selected_score["configuration"][key]
            for key in (
                "window_size",
                "use_mean",
                "std_coefficient",
                "order",
                "two_sided",
            )
        }
    )
    detector = MovingMeanDifferenceDetector(detector_config)
    labels_by_run, scores_by_run = _score_runs(detector, test_runs)
    labels = np.concatenate(labels_by_run)
    scores = np.concatenate(scores_by_run)
    threshold = float(selected_score["threshold"])
    raw_metrics = evaluate_noboom_benchmark(labels, scores, threshold)

    candidates = []
    for name, policy in _policies(config["alarm_grid"]):
        alerts = np.concatenate(
            apply_alarm_policy_runs(scores_by_run, threshold, policy)
        )
        metrics = evaluate_noboom_benchmark(
            labels,
            scores,
            threshold,
            false_alarm_tolerance=int(config["false_alarm_tolerance"]),
            alerts=alerts,
        )
        candidates.append(_record(name, policy, metrics))
    candidates.sort(
        key=lambda item: (
            item["metrics"]["alarm_score"],
            item["name"],
        ),
        reverse=True,
    )
    selected = candidates[0]
    result = {
        "schema": RESULT_SCHEMA,
        "method": "causal alarm control over matched NoBOOM threshold score",
        "config": config_path.relative_to(repo_root).as_posix(),
        "config_sha256": _sha256(config_path),
        "threshold_report": threshold_report_path.relative_to(repo_root).as_posix(),
        "threshold_report_sha256": _sha256(threshold_report_path),
        "target_label": config["target_label"],
        "feature_names": list(feature_names),
        "score_configuration": detector_config.metadata(),
        "base_threshold": threshold,
        "policy_count": len(candidates),
        "raw_threshold": {
            "metrics": _metric_subset(raw_metrics),
        },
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
