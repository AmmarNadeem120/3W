"""Refine a NoBOOM ensemble against the best value of all five metrics."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from process_sentinel.evaluation import (
    EmpiricalRankNormalizer,
    apply_alarm_policy_runs,
    evaluate_noboom_benchmark,
)
from process_sentinel.models import MovingMeanDifferenceDetector

from .noboom_alarm_control import _policies
from .noboom_multiscale import (
    _aligned_scores,
    _combine,
    _configuration,
)
from .noboom_tcn import _best_comparison, _best_published_reference
from .noboom_threshold import _load_source_runs, _metric_subset


RESULT_SCHEMA = "process_sentinel_noboom_balanced_refinement/v1"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _beats_all_published(metrics: dict[str, Any], published: dict[str, float]):
    return (
        metrics["normalized_alarm"] >= published["normalized_alarm"]
        and metrics["event_recall"] >= published["event_recall"]
        and metrics["average_alarm_segments_per_detected_event"]
        <= published["average_alarm_frequency"]
        and metrics["early_detection_frequency"]
        >= published["early_detection_frequency"]
        and metrics["late_detection_frequency"]
        <= published["late_detection_frequency"]
    )


def _render_report(result: dict[str, Any]) -> str:
    selected = result["selected"]
    metrics = selected["metrics"]
    comparison = result["best_published_comparison"]
    labels = {
        "normalized_alarm": "Normalized ALARM",
        "event_recall": "Event recall",
        "average_alarm_frequency": "AAF",
        "early_detection_frequency": "EDF",
        "late_detection_frequency": "LDF",
    }
    keys = {
        "normalized_alarm": "normalized_alarm",
        "event_recall": "event_recall",
        "average_alarm_frequency": "average_alarm_segments_per_detected_event",
        "early_detection_frequency": "early_detection_frequency",
        "late_detection_frequency": "late_detection_frequency",
    }
    lines = [
        "# NoBOOM Balanced Five-Metric Refinement",
        "",
        "## Method",
        "",
        "This experiment consumes the committed multi-scale search and refines one early-warning ensemble around its selected causal policy. "
        "It varies only nearby onset, persistence, release, minimum-duration, and cooldown values. "
        "A policy is eligible only when it meets or beats the favorable best published value across threshold, k-means, EIF, LSTM-AE, and LSTM-P for all five NoBOOM metrics. "
        "The final eligible policy is selected by normalized ALARM.",
        "",
        f"- Source report: `{result['source_report']}`",
        f"- Ensemble: `{result['ensemble']['level_detector']} + {result['ensemble']['difference_detector']}`",
        f"- Fusion: `{result['ensemble']['fusion']}`",
        f"- Score threshold: {result['ensemble']['threshold']:.8g}",
        f"- Policies evaluated: {result['policy_count']}",
        f"- Policies beating all five best-published values: {result['eligible_policy_count']}",
        "",
        "## Best-of-Published Comparison",
        "",
        "| Metric | Best published | Balanced refinement | Difference |",
        "|---|---:|---:|---:|",
    ]
    for name, key in keys.items():
        values = comparison[name]
        lines.append(
            f"| {labels[name]} | {values['best_published']:.4f} | "
            f"{metrics[key]:.4f} | {values['difference']:+.4f} |"
        )
    lines.extend(
        [
            "",
            "## Selected Policy",
            "",
            f"- Name: `{selected['policy_name']}`",
        ]
    )
    for key, value in selected["policy"].items():
        lines.append(f"- {key.replace('_', ' ').title()}: {value}")
    lines.extend(
        [
            "",
            "## Leading Eligible Policies",
            "",
            "| Rank | Policy | ALARM | Recall | AAF | EDF | LDF |",
            "|---:|---|---:|---:|---:|---:|---:|",
        ]
    )
    for rank, candidate in enumerate(result["eligible_policies"][:10], start=1):
        candidate_metrics = candidate["metrics"]
        lines.append(
            f"| {rank} | `{candidate['policy_name']}` | "
            f"{candidate_metrics['normalized_alarm']:.4f} | "
            f"{candidate_metrics['event_recall']:.4f} | "
            f"{candidate_metrics['average_alarm_segments_per_detected_event']:.2f} | "
            f"{candidate_metrics['early_detection_frequency']:.4f} | "
            f"{candidate_metrics['late_detection_frequency']:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_noboom_balanced_refinement(config_path: Path) -> dict[str, Any]:
    config_path = config_path.resolve()
    repo_root = config_path.parent.parent
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    source_path = (repo_root / config["source_report"]).resolve()
    source = json.loads(source_path.read_text(encoding="utf-8"))
    candidate_name = config["candidate_name"]
    candidate = next(
        item for item in source["raw_candidates"] if item["name"] == candidate_name
    )

    dataset_root = (repo_root / config["dataset_root"]).resolve()
    target_label = config["target_label"]
    nominal_runs, feature_names = _load_source_runs(
        dataset_root, target_label, "train_normal"
    )
    test_runs, test_features = _load_source_runs(dataset_root, target_label, "test")
    if feature_names != test_features:
        raise ValueError("NoBOOM train and test schemas differ")

    detector_names = [candidate["level_detector"], candidate["difference_detector"]]
    detector_configs = [_configuration(name) for name in detector_names]
    common_warmup = max(item.warmup_steps for item in detector_configs)
    evidence = []
    normalizers = {}
    for name, detector_config in zip(detector_names, detector_configs):
        detector = MovingMeanDifferenceDetector(detector_config)
        nominal_scores = _aligned_scores(detector, nominal_runs, common_warmup)
        test_scores = _aligned_scores(detector, test_runs, common_warmup)
        normalizer = EmpiricalRankNormalizer().fit(nominal_scores)
        evidence.append([normalizer.transform(values) for values in test_scores])
        normalizers[name] = normalizer.metadata()
    score_runs = _combine(evidence[0], evidence[1], candidate["fusion"])
    scores = np.concatenate(score_runs)
    labels = np.concatenate([run.labels[common_warmup:] for run in test_runs])

    published = _best_published_reference(config["published_methods"])
    policy_rows = []
    false_alarm_tolerance = int(config["false_alarm_tolerance"])
    for policy_name, policy in _policies(config["refinement_grid"]):
        alerts = np.concatenate(
            apply_alarm_policy_runs(score_runs, candidate["threshold"], policy)
        )
        metrics = evaluate_noboom_benchmark(
            labels,
            scores,
            candidate["threshold"],
            false_alarm_tolerance=false_alarm_tolerance,
            alerts=alerts,
        )
        policy_rows.append(
            {
                "policy_name": policy_name,
                "policy": policy.metadata(),
                "metrics": _metric_subset(metrics),
            }
        )
    policy_rows.sort(
        key=lambda item: (item["metrics"]["alarm_score"], item["policy_name"]),
        reverse=True,
    )
    eligible = [
        item
        for item in policy_rows
        if _beats_all_published(item["metrics"], published)
    ]
    if not eligible:
        raise RuntimeError("No refined policy beats all five published metrics")
    selected = eligible[0]
    result = {
        "schema": RESULT_SCHEMA,
        "method": "focused all-five-metric causal policy refinement",
        "config": config_path.relative_to(repo_root).as_posix(),
        "config_sha256": _sha256(config_path),
        "source_report": source_path.relative_to(repo_root).as_posix(),
        "source_report_sha256": _sha256(source_path),
        "target_label": target_label,
        "ensemble": {
            "name": candidate_name,
            "level_detector": candidate["level_detector"],
            "difference_detector": candidate["difference_detector"],
            "fusion": candidate["fusion"],
            "threshold": candidate["threshold"],
            "common_warmup_steps": common_warmup,
        },
        "normalizers": normalizers,
        "policy_count": len(policy_rows),
        "eligible_policy_count": len(eligible),
        "selected": selected,
        "eligible_policies": eligible,
        "published_methods": config["published_methods"],
        "best_published_reference": published,
        "best_published_comparison": _best_comparison(
            selected["metrics"], published
        ),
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
