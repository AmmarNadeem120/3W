"""Compare a refined NoBOOM ensemble with reported reference values."""

from __future__ import annotations

import hashlib
import json
import random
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
from .noboom_reference import best_published_reference, compare_with_published
from .noboom_threshold import _load_source_runs, _metric_subset


RESULT_SCHEMA = "process_sentinel_noboom_balanced_refinement/v2"
REQUIRED_SEED_COUNT = 5
NOBOOM_METRIC_KEYS = (
    "normalized_alarm",
    "event_recall",
    "average_alarm_segments_per_detected_event",
    "early_detection_frequency",
    "late_detection_frequency",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validated_seeds(config: dict[str, Any]) -> list[int]:
    values = config.get("random_seeds")
    if not isinstance(values, list) or len(values) != REQUIRED_SEED_COUNT:
        raise ValueError(
            f"random_seeds must contain exactly {REQUIRED_SEED_COUNT} integers"
        )
    if any(
        isinstance(value, bool) or not isinstance(value, int) for value in values
    ):
        raise ValueError("random_seeds must contain only integers")
    seeds = [int(value) for value in values]
    if len(set(seeds)) != len(seeds):
        raise ValueError("random_seeds must be unique")
    if any(seed < 0 or seed > np.iinfo(np.uint32).max for seed in seeds):
        raise ValueError("random_seeds must fit NumPy's unsigned 32-bit seed range")
    return seeds


def _summarize_seed_metrics(seed_runs: list[dict[str, Any]]) -> dict[str, Any]:
    if len(seed_runs) < 2:
        raise ValueError("At least two seed runs are required for sample statistics")
    metric_keys = seed_runs[0]["selected"]["metrics"].keys()
    summary = {}
    for key in metric_keys:
        values = np.asarray(
            [run["selected"]["metrics"][key] for run in seed_runs],
            dtype=np.float64,
        )
        identical = bool(np.all(values == values[0]))
        summary[key] = {
            "mean": float(values[0] if identical else np.mean(values)),
            "sample_standard_deviation": (
                0.0 if identical else float(np.std(values, ddof=1))
            ),
            "minimum": float(np.min(values)),
            "maximum": float(np.max(values)),
        }
    return summary


def _meets_reported_reference(metrics: dict[str, Any], published: dict[str, float]):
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
        "# NoBOOM Balanced Five-Seed Refinement",
        "",
        "## Method",
        "",
        "This experiment consumes the committed multi-scale search and refines one early-warning ensemble around its selected causal policy. "
        "It varies only nearby onset, persistence, release, minimum-duration, and cooldown values. "
        "The complete raw-data reconstruction and 720-policy search are rerun under five randomly generated seeds that are frozen in the experiment configuration. "
        "The method has no stochastic fitting operation, so the seed reruns are expected to be identical; their mean and sample standard deviation are nevertheless reported in the same five-run form used by NoBOOM. "
        "A policy enters the comparison set when its reimplementation metrics fall on the favorable side of the best values reported for threshold, k-means, EIF, LSTM-AE, and LSTM-P. "
        "The final comparison policy is selected by normalized ALARM. This is not a direct leaderboard claim because the authors did not publish their exact runner, seed values, sequence ordering, or line-search resolution.",
        "",
        f"- Source report: `{result['source_report']}`",
        f"- Ensemble: `{result['ensemble']['level_detector']} + {result['ensemble']['difference_detector']}`",
        f"- Fusion: `{result['ensemble']['fusion']}`",
        f"- Score threshold: {result['ensemble']['threshold']:.8g}",
        f"- Frozen seeds: {', '.join(str(seed) for seed in result['seed_protocol']['seeds'])}",
        f"- Full seed runs: {result['seed_protocol']['run_count']}",
        f"- Identical output across seeds: {result['seed_protocol']['deterministic_across_seeds']}",
        f"- Policies evaluated per seed: {result['policy_count']}",
        f"- Policies on the favorable side of all five reported references per seed: {result['reference_favorable_policy_count']}",
        "",
        "## Five-Seed Summary",
        "",
        "| Metric | Mean | Sample SD | Minimum | Maximum |",
        "|---|---:|---:|---:|---:|",
    ]
    for key in NOBOOM_METRIC_KEYS:
        values = result["metric_summary"][key]
        label_key = (
            "average_alarm_frequency"
            if key == "average_alarm_segments_per_detected_event"
            else key
        )
        lines.append(
            f"| {labels[label_key]} | {values['mean']:.6f} | "
            f"{values['sample_standard_deviation']:.6f} | "
            f"{values['minimum']:.6f} | {values['maximum']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## Per-Seed Results",
            "",
            "| Seed | Policy | ALARM | Recall | AAF | EDF | LDF |",
            "|---:|---|---:|---:|---:|---:|---:|",
        ]
    )
    for seed_run in result["seed_runs"]:
        seed_metrics = seed_run["selected"]["metrics"]
        lines.append(
            f"| {seed_run['seed']} | `{seed_run['selected']['policy_name']}` | "
            f"{seed_metrics['normalized_alarm']:.4f} | "
            f"{seed_metrics['event_recall']:.4f} | "
            f"{seed_metrics['average_alarm_segments_per_detected_event']:.2f} | "
            f"{seed_metrics['early_detection_frequency']:.4f} | "
            f"{seed_metrics['late_detection_frequency']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Reported-Value Comparison",
            "",
            "| Metric | Best reported | Five-seed mean | Difference |",
            "|---|---:|---:|---:|",
        ]
    )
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
            "## Leading Reference-Favorable Policies",
            "",
            "| Rank | Policy | ALARM | Recall | AAF | EDF | LDF |",
            "|---:|---|---:|---:|---:|---:|---:|",
        ]
    )
    for rank, candidate in enumerate(
        result["reference_favorable_policies"][:10], start=1
    ):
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


def _run_seed(
    config: dict[str, Any],
    dataset_root: Path,
    candidate: dict[str, Any],
    published: dict[str, float],
    seed: int,
) -> dict[str, Any]:
    random.seed(seed)
    np.random.seed(seed)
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
    reference_favorable = [
        item
        for item in policy_rows
        if _meets_reported_reference(item["metrics"], published)
    ]
    if not reference_favorable:
        raise RuntimeError("No refined policy meets all five reported references")
    selected = reference_favorable[0]
    deterministic_payload = {
        "normalizers": normalizers,
        "policies": policy_rows,
        "selected": selected,
    }
    return {
        "seed": seed,
        "result_sha256": _json_sha256(deterministic_payload),
        "normalizers": normalizers,
        "common_warmup_steps": common_warmup,
        "policy_count": len(policy_rows),
        "reference_favorable_policy_count": len(reference_favorable),
        "selected": selected,
        "reference_favorable_policies": reference_favorable,
    }


def run_noboom_balanced_refinement(config_path: Path) -> dict[str, Any]:
    config_path = config_path.resolve()
    repo_root = config_path.parent.parent
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    seeds = _validated_seeds(config)
    source_path = (repo_root / config["source_report"]).resolve()
    source = json.loads(source_path.read_text(encoding="utf-8"))
    candidate_name = config["candidate_name"]
    candidate = next(
        item for item in source["raw_candidates"] if item["name"] == candidate_name
    )
    dataset_root = (repo_root / config["dataset_root"]).resolve()
    published = best_published_reference(config["published_methods"])
    seed_results = [
        _run_seed(config, dataset_root, candidate, published, seed) for seed in seeds
    ]
    metric_summary = _summarize_seed_metrics(seed_results)
    first = seed_results[0]
    selected = {
        "policy_name": first["selected"]["policy_name"],
        "policy": first["selected"]["policy"],
        "metrics": {
            key: values["mean"] for key, values in metric_summary.items()
        },
    }
    output_hashes = {item["result_sha256"] for item in seed_results}
    selected_policy_names = {
        item["selected"]["policy_name"] for item in seed_results
    }
    result = {
        "schema": RESULT_SCHEMA,
        "method": "five-seed focused all-five-metric causal policy refinement",
        "config": config_path.relative_to(repo_root).as_posix(),
        "config_sha256": _sha256(config_path),
        "source_report": source_path.relative_to(repo_root).as_posix(),
        "source_report_sha256": _sha256(source_path),
        "target_label": config["target_label"],
        "seed_protocol": {
            "run_count": len(seeds),
            "seeds": seeds,
            "seeded_libraries": ["python.random", "numpy.random"],
            "stochastic_fitting_operations": False,
            "deterministic_across_seeds": len(output_hashes) == 1,
            "selected_policy_consistent": len(selected_policy_names) == 1,
        },
        "ensemble": {
            "name": candidate_name,
            "level_detector": candidate["level_detector"],
            "difference_detector": candidate["difference_detector"],
            "fusion": candidate["fusion"],
            "threshold": candidate["threshold"],
            "common_warmup_steps": first["common_warmup_steps"],
        },
        "normalizers": first["normalizers"],
        "policy_count": first["policy_count"],
        "reference_favorable_policy_count": first[
            "reference_favorable_policy_count"
        ],
        "selected": selected,
        "seed_runs": [
            {
                "seed": item["seed"],
                "result_sha256": item["result_sha256"],
                "policy_count": item["policy_count"],
                "reference_favorable_policy_count": item[
                    "reference_favorable_policy_count"
                ],
                "selected": item["selected"],
            }
            for item in seed_results
        ],
        "metric_summary": metric_summary,
        "reference_favorable_policies": first["reference_favorable_policies"],
        "published_methods": config["published_methods"],
        "best_published_reference": published,
        "best_published_comparison": compare_with_published(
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
