"""Controlled component ablation for the BPW dual-scale detector."""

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

from process_sentinel.evaluation import (
    AlarmPolicy,
    apply_alarm_policy_runs,
    evaluate_noboom_benchmark,
)
from process_sentinel.models import MultiScaleNoBoomDetector, parse_moving_mean_config

from .noboom_threshold import _load_source_runs, _metric_subset


RESULT_SCHEMA = "process_sentinel_noboom_component_ablation/v1"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _variant_scores(
    level_runs: list[np.ndarray],
    rate_runs: list[np.ndarray],
    fusion: str,
) -> dict[str, list[np.ndarray]]:
    if len(level_runs) != len(rate_runs) or not level_runs:
        raise ValueError("Aligned nonempty branch scores are required")
    full = []
    level_only = []
    rate_only = []
    for level, rate in zip(level_runs, rate_runs):
        if level.shape != rate.shape:
            raise ValueError("Level and rate branches must align")
        if fusion == "max":
            full.append(np.maximum(level, rate))
            level_only.append(level)
            rate_only.append(rate)
        elif fusion == "mean":
            full.append((level + rate) / 2.0)
            # Preserve the trained fusion scale while setting one branch to zero.
            level_only.append(level / 2.0)
            rate_only.append(rate / 2.0)
        else:
            raise ValueError(f"Unsupported fusion: {fusion}")
    return {"full": full, "level_only": level_only, "rate_only": rate_only}


def _evaluate_variant(
    scores_by_run: list[np.ndarray],
    labels: np.ndarray,
    threshold: float,
    policy: AlarmPolicy,
    controlled: bool,
    false_alarm_tolerance: int,
) -> dict[str, Any]:
    scores = np.concatenate(scores_by_run)
    alerts = np.concatenate(
        apply_alarm_policy_runs(scores_by_run, threshold, policy)
        if controlled
        else [values > threshold for values in scores_by_run]
    )
    return _metric_subset(
        evaluate_noboom_benchmark(
            labels,
            scores,
            threshold,
            false_alarm_tolerance=false_alarm_tolerance,
            alerts=alerts,
        )
    )


def _utility(metrics: dict[str, Any]) -> dict[str, float]:
    aaf = float(metrics["average_alarm_segments_per_detected_event"])
    detected = int(metrics["detected_events"])
    return {
        "ALARM": float(metrics["normalized_alarm"]),
        "Recall": float(metrics["event_recall"]),
        "AAF closeness": 0.0 if not detected else 1.0 / (1.0 + abs(aaf - 1.0)),
        "EDF": float(metrics["early_detection_frequency"]),
        "Avoid late": (
            0.0 if not detected else 1.0 - float(metrics["late_detection_frequency"])
        ),
    }


def _plot(result: dict[str, Any], output: Path) -> None:
    rows = result["variants"]
    names = list(rows)
    metrics = list(_utility(rows[names[0]]["metrics"]))
    values = np.asarray(
        [[_utility(rows[name]["metrics"])[metric] for metric in metrics] for name in names]
    )
    figure, axis = plt.subplots(figsize=(11.5, 5.4), constrained_layout=True)
    positions = np.arange(len(metrics))
    width = 0.8 / len(names)
    colors = ["#5DADE2", "#58D68D", "#F5B041", "#AF7AC5", "#EC7063", "#85929E"]
    for index, name in enumerate(names):
        axis.bar(
            positions - 0.4 + width / 2 + index * width,
            values[index],
            width,
            label=rows[name]["label"],
            color=colors[index],
        )
    axis.set_xticks(positions, metrics)
    axis.set_ylim(min(-0.05, float(values.min()) - 0.05), 1.0)
    axis.set_ylabel("Utility (higher is better)")
    axis.set_title("Dual-Scale Component Ablation on NoBOOM BPW")
    axis.grid(axis="y", alpha=0.2)
    axis.legend(ncol=2, fontsize=8)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
    plt.close(figure)


def _render_report(result: dict[str, Any]) -> str:
    lines = [
        "# Dual-Scale Component Ablation",
        "",
        "## Controlled Protocol",
        "",
        "Every row uses the same 28 nominal BPW training files, 63 labeled BPW test files, 77 hard-fault events, sensor preprocessing, score threshold, and NoBOOM metrics. The ablation zeroes one branch on the original fusion scale or removes causal alarm control.",
        "",
        "| Variant | Level branch | Rate branch | Alarm control | ALARM | Recall | AAF | EDF | LDF |",
        "|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for values in result["variants"].values():
        metrics = values["metrics"]
        lines.append(
            f"| {values['label']} | {'yes' if values['level_branch'] else 'no'} | "
            f"{'yes' if values['rate_branch'] else 'no'} | "
            f"{'yes' if values['alarm_control'] else 'no'} | "
            f"{metrics['normalized_alarm']:.4f} | {metrics['event_recall']:.4f} | "
            f"{metrics['average_alarm_segments_per_detected_event']:.2f} | "
            f"{metrics['early_detection_frequency']:.4f} | "
            f"{metrics['late_detection_frequency']:.4f} |"
        )
    full = result["variants"]["full_controlled"]["metrics"]
    no_rate = result["variants"]["level_controlled"]["metrics"]
    no_level = result["variants"]["rate_controlled"]["metrics"]
    raw = result["variants"]["full_raw"]["metrics"]
    lines.extend(
        [
            "",
            "## Findings",
            "",
            f"- Removing the rate branch changes normalized ALARM by {no_rate['normalized_alarm'] - full['normalized_alarm']:+.4f} and event recall by {no_rate['event_recall'] - full['event_recall']:+.4f}.",
            f"- Removing the level branch changes normalized ALARM by {no_level['normalized_alarm'] - full['normalized_alarm']:+.4f} and event recall by {no_level['event_recall'] - full['event_recall']:+.4f}.",
            f"- Removing alarm control changes AAF by {raw['average_alarm_segments_per_detected_event'] - full['average_alarm_segments_per_detected_event']:+.2f} and normalized ALARM by {raw['normalized_alarm'] - full['normalized_alarm']:+.4f}.",
            "",
            "This is a component ablation: a model branch is set to zero on the original fusion scale, or the alarm-control stage is removed, while the evaluation protocol is held fixed. It is not a hyperparameter sweep.",
            "",
        ]
    )
    return "\n".join(lines)


def run_noboom_component_ablation(config_path: Path) -> dict[str, Any]:
    config_path = config_path.resolve()
    repo_root = config_path.parent.parent
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    dataset_root = (repo_root / config["dataset_root"]).resolve()
    source_path = (repo_root / config["flagship_source"]).resolve()
    source = json.loads(source_path.read_text(encoding="utf-8"))
    target_label = config["target_label"]
    nominal_runs, feature_names = _load_source_runs(
        dataset_root, target_label, "train_normal"
    )
    test_runs, test_features = _load_source_runs(dataset_root, target_label, "test")
    if feature_names != test_features:
        raise ValueError("NoBOOM training and test schemas differ")

    ensemble = source["ensemble"]
    detector = MultiScaleNoBoomDetector(
        feature_names,
        parse_moving_mean_config(ensemble["level_detector"]),
        parse_moving_mean_config(ensemble["difference_detector"]),
        fusion=ensemble["fusion"],
    ).fit([run.features for run in nominal_runs])
    level_runs = []
    rate_runs = []
    for run in test_runs:
        level, rate = detector.aligned_branch_scores(run.features)
        level_runs.append(level)
        rate_runs.append(rate)
    score_variants = _variant_scores(level_runs, rate_runs, ensemble["fusion"])
    labels_by_run = [run.labels[detector.common_warmup :] for run in test_runs]
    labels = np.concatenate(labels_by_run)
    threshold = float(ensemble["threshold"])
    policy = AlarmPolicy(**source["selected"]["policy"])
    tolerance = int(config["false_alarm_tolerance"])

    definitions = [
        ("full_controlled", "Full level + rate + control", "full", True, True, True),
        ("level_controlled", "Rate branch zeroed", "level_only", True, False, True),
        ("rate_controlled", "Level branch zeroed", "rate_only", False, True, True),
        ("full_raw", "No alarm control", "full", True, True, False),
        ("level_raw", "Rate zeroed, raw", "level_only", True, False, False),
        ("rate_raw", "Level zeroed, raw", "rate_only", False, True, False),
    ]
    variants = {}
    for key, label, score_key, level_branch, rate_branch, controlled in definitions:
        metrics = _evaluate_variant(
            score_variants[score_key],
            labels,
            threshold,
            policy,
            controlled,
            tolerance,
        )
        variants[key] = {
            "label": label,
            "level_branch": level_branch,
            "rate_branch": rate_branch,
            "alarm_control": controlled,
            "metrics": metrics,
        }

    expected = source["selected"]["metrics"]
    observed = variants["full_controlled"]["metrics"]
    for key in (
        "normalized_alarm",
        "event_recall",
        "average_alarm_segments_per_detected_event",
        "early_detection_frequency",
        "late_detection_frequency",
    ):
        if not np.isclose(float(observed[key]), float(expected[key])):
            raise ValueError(f"Full ablation model does not reproduce source metric {key}")

    result = {
        "schema": RESULT_SCHEMA,
        "method": "controlled zeroing of level/rate branches and removal of alarm control",
        "config": config_path.relative_to(repo_root).as_posix(),
        "config_sha256": _sha256(config_path),
        "source": source_path.relative_to(repo_root).as_posix(),
        "source_sha256": _sha256(source_path),
        "dataset": {
            "training_runs": len(nominal_runs),
            "test_runs": len(test_runs),
            "events": int(sum(len(np.flatnonzero(np.diff(np.pad(run.labels > 0, (1, 0)).astype(int)) == 1)) for run in test_runs)),
            "features": len(feature_names),
            "common_warmup_steps": detector.common_warmup,
        },
        "threshold": threshold,
        "policy": policy.metadata(),
        "variants": variants,
    }
    outputs = {
        key: (repo_root / relative).resolve()
        for key, relative in config["outputs"].items()
    }
    for output in outputs.values():
        output.parent.mkdir(parents=True, exist_ok=True)
    outputs["metrics"].write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    outputs["report"].write_text(
        _render_report(result), encoding="utf-8", newline="\n"
    )
    _plot(result, outputs["figure"])
    return result
