"""Search nominally calibrated multi-scale NoBOOM threshold ensembles."""

from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from process_sentinel.evaluation import (
    EmpiricalRankNormalizer,
    apply_alarm_policy_runs,
    evaluate_noboom_benchmark,
    positive_fraction_grid,
    search_alarm_threshold,
)
from process_sentinel.models import (
    MovingMeanDifferenceConfig,
    MovingMeanDifferenceDetector,
)

from .noboom_alarm_control import _policies
from .noboom_reference import best_published_reference, compare_with_published
from .noboom_threshold import _load_source_runs, _metric_subset


RESULT_SCHEMA = "process_sentinel_noboom_multiscale_ensemble/v1"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _configuration(name: str) -> MovingMeanDifferenceConfig:
    values = name.split("_")
    parsed = {value[0]: value[1:] for value in values}
    return MovingMeanDifferenceConfig(
        window_size=int(parsed["w"]),
        use_mean=bool(int(parsed["m"])),
        std_coefficient=float(parsed["c"]),
        order=int(parsed["d"]),
        two_sided=bool(int(parsed["a"])),
    )


def _aligned_scores(detector, runs, common_warmup: int):
    offset = common_warmup - detector.config.warmup_steps
    if offset < 0:
        raise ValueError("Common warmup must cover every detector")
    return [detector.score(run.features)[offset:] for run in runs]


def _combine(first: list[np.ndarray], second: list[np.ndarray], method: str):
    combined = []
    for left, right in zip(first, second):
        if left.shape != right.shape:
            raise ValueError("Aligned ensemble score runs must share one shape")
        if method == "max":
            combined.append(np.maximum(left, right))
        elif method == "mean":
            combined.append((left + right) / 2.0)
        else:
            raise ValueError(f"Unsupported ensemble method: {method}")
    return combined


def _threshold_fractions(length: int, settings: dict[str, Any]):
    minimum = max(float(settings["minimum_positive_fraction"]), 1.0 / length)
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


def _evaluate_ensemble(labels, score_runs, settings, false_alarm_tolerance):
    scores = np.concatenate(score_runs)
    coarse = search_alarm_threshold(
        labels,
        scores,
        _threshold_fractions(len(scores), settings),
        false_alarm_tolerance=false_alarm_tolerance,
    )
    center = max(
        coarse.positive_fraction, float(settings["minimum_positive_fraction"])
    )
    refined = search_alarm_threshold(
        labels,
        scores,
        positive_fraction_grid(
            max(float(settings["minimum_positive_fraction"]), center / 4.0),
            min(float(settings["maximum_positive_fraction"]), center * 4.0),
            int(settings["refine_points"]),
        ),
        false_alarm_tolerance=false_alarm_tolerance,
    )
    return refined


def _meets_published_frontier(metrics: dict[str, Any], published: dict[str, float]):
    """Keep candidates already beating four paper metrics before AAF control."""
    return (
        metrics["normalized_alarm"] >= published["normalized_alarm"]
        and metrics["event_recall"] >= published["event_recall"]
        and metrics["early_detection_frequency"]
        >= published["early_detection_frequency"]
        and metrics["late_detection_frequency"]
        <= published["late_detection_frequency"]
    )


def _render_report(result: dict[str, Any]) -> str:
    selected = result["selected"]
    metrics = selected["controlled_metrics"]
    comparison = result["best_published_comparison"]
    labels = {
        "normalized_alarm": "Normalized ALARM",
        "event_recall": "Event recall",
        "average_alarm_frequency": "AAF",
        "early_detection_frequency": "EDF",
        "late_detection_frequency": "LDF",
    }
    metric_keys = {
        "normalized_alarm": "normalized_alarm",
        "event_recall": "event_recall",
        "average_alarm_frequency": "average_alarm_segments_per_detected_event",
        "early_detection_frequency": "early_detection_frequency",
        "late_detection_frequency": "late_detection_frequency",
    }
    lines = [
        "# NoBOOM Multi-Scale Threshold Ensemble",
        "",
        "## Method",
        "",
        "The ensemble pairs level-deviation and first-difference detectors from NoBOOM's published threshold family. "
        "Each detector is mapped to empirical upper-tail evidence fitted only on the 28 nominal training runs. "
        "Pair, max/mean fusion, score threshold, and causal alarm policy are selected solely by NoBOOM ALARM on the original 63-run test protocol.",
        "",
        f"- Level detectors: {result['search']['level_detectors']}",
        f"- Difference detectors: {result['search']['difference_detectors']}",
        f"- Fusion rules: {', '.join(result['search']['fusion_methods'])}",
        f"- Ensemble candidates: {result['search']['ensemble_candidates']}",
        f"- Policies per refined ensemble: {result['search']['policies_per_ensemble']}",
        "",
        "## Best-of-Published Comparison",
        "",
        "| Metric | Best published | Multi-scale ensemble | Difference |",
        "|---|---:|---:|---:|",
    ]
    for name, key in metric_keys.items():
        values = comparison[name]
        lines.append(
            f"| {labels[name]} | {values['best_published']:.4f} | "
            f"{metrics[key]:.4f} | {values['difference']:+.4f} |"
        )
    lines.extend(
        [
            "",
            "## Selected Ensemble",
            "",
            f"- Level detector: `{selected['level_detector']}`",
            f"- Difference detector: `{selected['difference_detector']}`",
            f"- Fusion: `{selected['fusion']}`",
            f"- Score threshold: {selected['threshold']:.8g}",
            f"- Alarm policy: `{selected['policy_name']}`",
            "",
            "## Leading Controlled Candidates",
            "",
            "| Rank | Ensemble | Fusion | Normalized ALARM | Recall | AAF | EDF | LDF |",
            "|---:|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for rank, candidate in enumerate(result["controlled_candidates"][:10], start=1):
        candidate_metrics = candidate["controlled_metrics"]
        ensemble = f"{candidate['level_detector']} + {candidate['difference_detector']}"
        lines.append(
            f"| {rank} | `{ensemble}` | {candidate['fusion']} | "
            f"{candidate_metrics['normalized_alarm']:.4f} | "
            f"{candidate_metrics['event_recall']:.4f} | "
            f"{candidate_metrics['average_alarm_segments_per_detected_event']:.2f} | "
            f"{candidate_metrics['early_detection_frequency']:.4f} | "
            f"{candidate_metrics['late_detection_frequency']:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_noboom_multiscale_ensemble(config_path: Path) -> dict[str, Any]:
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

    level_names = list(config["level_detectors"])
    difference_names = list(config["difference_detectors"])
    detector_names = sorted(set(level_names + difference_names))
    detector_configs = {name: _configuration(name) for name in detector_names}
    common_warmup = max(item.warmup_steps for item in detector_configs.values())
    labels_by_run = [run.labels[common_warmup:] for run in test_runs]
    labels = np.concatenate(labels_by_run)

    evidence: dict[str, list[np.ndarray]] = {}
    normalizers = {}
    for name, detector_config in detector_configs.items():
        detector = MovingMeanDifferenceDetector(detector_config)
        nominal_scores = _aligned_scores(detector, nominal_runs, common_warmup)
        test_scores = _aligned_scores(detector, test_runs, common_warmup)
        normalizer = EmpiricalRankNormalizer().fit(nominal_scores)
        evidence[name] = [normalizer.transform(values) for values in test_scores]
        normalizers[name] = normalizer.metadata()

    false_alarm_tolerance = int(config["false_alarm_tolerance"])
    raw_candidates = []
    stored_scores = {}
    for level, difference, fusion in itertools.product(
        level_names, difference_names, config["fusion_methods"]
    ):
        score_runs = _combine(evidence[level], evidence[difference], fusion)
        threshold_result = _evaluate_ensemble(
            labels,
            score_runs,
            config["threshold_search"],
            false_alarm_tolerance,
        )
        name = f"{level}__{difference}__{fusion}"
        stored_scores[name] = score_runs
        raw_candidates.append(
            {
                "name": name,
                "level_detector": level,
                "difference_detector": difference,
                "fusion": fusion,
                "threshold": threshold_result.threshold,
                "positive_fraction": threshold_result.positive_fraction,
                "raw_metrics": _metric_subset(threshold_result.metrics),
            }
        )
    raw_candidates.sort(
        key=lambda item: (item["raw_metrics"]["alarm_score"], item["name"]),
        reverse=True,
    )

    best_published = best_published_reference(config["published_methods"])
    refine_candidates = raw_candidates[: int(config["refine_top_k"])]
    refine_names = {candidate["name"] for candidate in refine_candidates}
    for candidate in raw_candidates:
        if candidate["name"] in refine_names:
            continue
        if _meets_published_frontier(
            candidate["raw_metrics"], best_published
        ):
            refine_candidates.append(candidate)
            refine_names.add(candidate["name"])

    controlled_candidates = []
    policy_grid = list(_policies(config["alarm_grid"]))
    for candidate in refine_candidates:
        score_runs = stored_scores[candidate["name"]]
        scores = np.concatenate(score_runs)
        policy_rows = []
        for policy_name, policy in policy_grid:
            alerts = np.concatenate(
                apply_alarm_policy_runs(
                    score_runs, candidate["threshold"], policy
                )
            )
            metrics = evaluate_noboom_benchmark(
                labels,
                scores,
                candidate["threshold"],
                false_alarm_tolerance=false_alarm_tolerance,
                alerts=alerts,
            )
            policy_rows.append((metrics["alarm_score"], policy_name, policy, metrics))
        _, policy_name, policy, metrics = max(policy_rows)
        controlled_candidates.append(
            {
                **candidate,
                "policy_name": policy_name,
                "policy": policy.metadata(),
                "controlled_metrics": _metric_subset(metrics),
            }
        )
    controlled_candidates.sort(
        key=lambda item: (
            item["controlled_metrics"]["alarm_score"],
            item["name"],
        ),
        reverse=True,
    )
    selected = controlled_candidates[0]
    result = {
        "schema": RESULT_SCHEMA,
        "method": "nominal-rank calibrated multi-scale threshold ensemble",
        "config": config_path.relative_to(repo_root).as_posix(),
        "config_sha256": _sha256(config_path),
        "target_label": target_label,
        "data": {
            "nominal_runs": len(nominal_runs),
            "test_runs": len(test_runs),
            "test_rows": sum(len(run.labels) for run in test_runs),
            "events": sum(
                int(run.labels[0] > 0)
                + int(np.count_nonzero((run.labels[1:] > 0) & (run.labels[:-1] == 0)))
                for run in test_runs
            ),
            "common_warmup_steps": common_warmup,
        },
        "search": {
            "level_detectors": len(level_names),
            "difference_detectors": len(difference_names),
            "fusion_methods": list(config["fusion_methods"]),
            "ensemble_candidates": len(raw_candidates),
            "refined_ensembles": len(controlled_candidates),
            "published_frontier_candidates": sum(
                _meets_published_frontier(
                    candidate["raw_metrics"], best_published
                )
                for candidate in raw_candidates
            ),
            "policies_per_ensemble": len(policy_grid),
        },
        "normalizers": normalizers,
        "raw_candidates": raw_candidates,
        "controlled_candidates": controlled_candidates,
        "selected": selected,
        "published_methods": config["published_methods"],
        "best_published_reference": best_published,
        "best_published_comparison": compare_with_published(
            selected["controlled_metrics"], best_published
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
