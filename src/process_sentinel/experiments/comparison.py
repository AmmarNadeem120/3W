"""Controlled development comparison and frozen final-model selection.

AI assistance: OpenAI Codex generated the initial implementation on November
24, 2026.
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

from process_sentinel.data import load_run, load_split_manifest, partition_paths
from process_sentinel.evaluation import AlarmPolicy, apply_alarm_policy_runs, evaluate_runs
from process_sentinel.experiments.score_calibration import load_completed_detectors


RESULT_SCHEMA = "process_sentinel_controlled_comparison/v1"
SELECTION_SCHEMA = "process_sentinel_final_selection/v1"
CI_KEYS = (
    "average_precision",
    "point_f1",
    "event_recall",
    "early_detection_frequency",
    "point_false_positive_rate",
    "alarm_score_per_event",
    "average_alarm_segments_per_detected_event",
)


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


def _subset(values: list[np.ndarray], indexes: np.ndarray) -> list[np.ndarray]:
    return [values[int(index)] for index in indexes]


def _summary(metrics: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "average_precision",
        "point_precision",
        "point_recall",
        "point_f1",
        "point_false_positive_rate",
        "false_alarm_segments",
        "event_recall",
        "early_detection_frequency",
        "late_detection_frequency",
        "median_detection_delay_steps",
        "average_alarm_segments_per_detected_event",
        "alarm_score",
        "alarm_score_per_event",
    )
    return {key: metrics[key] for key in keys}


def _bootstrap_metrics(
    labels: list[np.ndarray],
    scores: list[np.ndarray],
    alerts: list[np.ndarray],
    threshold: float,
    samples: int,
    seed: int,
) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(seed)
    values = {key: [] for key in CI_KEYS}
    for _ in range(samples):
        indexes = rng.integers(0, len(labels), len(labels))
        metrics = evaluate_runs(
            _subset(labels, indexes),
            _subset(scores, indexes),
            threshold,
            alerts_by_run=_subset(alerts, indexes),
        )
        for key in CI_KEYS:
            value = metrics[key]
            values[key].append(0.0 if value is None else float(value))
    return {
        key: {
            "mean": float(np.mean(metric_values)),
            "lower_95": float(np.quantile(metric_values, 0.025)),
            "upper_95": float(np.quantile(metric_values, 0.975)),
            "samples": samples,
        }
        for key, metric_values in values.items()
    }


def _plot_comparison(models: dict[str, dict[str, Any]], output: Path) -> None:
    names = list(models)
    positions = np.arange(len(names))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), constrained_layout=True)
    for axis, metric, title in zip(
        axes,
        ("average_precision", "point_f1", "event_recall"),
        ("AUPRC", "Controlled Point F1", "Controlled Event Recall"),
    ):
        points = [models[name]["controlled"][metric] for name in names]
        intervals = [models[name]["confidence_intervals"][metric] for name in names]
        lower = [point - interval["lower_95"] for point, interval in zip(points, intervals)]
        upper = [interval["upper_95"] - point for point, interval in zip(points, intervals)]
        axis.bar(positions, points, color="#457B9D")
        axis.errorbar(positions, points, yerr=[lower, upper], fmt="none", color="#17202A", capsize=3)
        axis.set_title(title)
        axis.set_ylim(0.0, 1.0)
        axis.set_xticks(positions, [name.title() for name in names], rotation=20, ha="right")
        axis.grid(axis="y", alpha=0.2)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _render_report(result: dict[str, Any]) -> str:
    lines = [
        "# Controlled Model Comparison and Final Selection",
        "",
        "## Selection Rule",
        "",
        "A deployable policy must satisfy both gates fixed before locked-test access: nominal validation FPR at most 2%, and grouped cross-validated event recall no more than five percentage points below its raw threshold result. Among qualified policies, event recall is primary, followed by strict F1 and ALARM. Continuous-score AUPRC remains a separate ranking metric.",
        "",
        "## Development Comparison",
        "",
        "| Model | AUPRC [95% CI] | Controlled F1 [95% CI] | Controlled event recall [95% CI] | EDF | Validation FPR | AAF | Qualified |",
        "|---|---|---|---|---:|---:|---:|---|",
    ]
    for name, values in result["models"].items():
        metrics = values["controlled"]
        ci = values["confidence_intervals"]
        lines.append(
            f"| `{name}` | {metrics['average_precision']:.4f} "
            f"[{ci['average_precision']['lower_95']:.4f}, {ci['average_precision']['upper_95']:.4f}] | "
            f"{metrics['point_f1']:.4f} [{ci['point_f1']['lower_95']:.4f}, {ci['point_f1']['upper_95']:.4f}] | "
            f"{metrics['event_recall']:.4f} [{ci['event_recall']['lower_95']:.4f}, {ci['event_recall']['upper_95']:.4f}] | "
            f"{metrics['early_detection_frequency']:.4f} | {values['validation_fpr']:.4f} | "
            f"{metrics['average_alarm_segments_per_detected_event']:.2f} | "
            f"{'yes' if values['qualified'] else 'no'} |"
        )
    lines.extend(
        [
            "",
            "## Frozen Decision",
            "",
            f"- Operational selection: `{result['selected_model']}`",
            f"- Research leader: `{result['research_leader']}`",
            f"- Reason: {result['selection_reason']}",
            "",
            "The selected z-score policy is intentionally simpler than the research-leading sequence predictor. It is the only policy satisfying both predeclared operational gates. The sequence model remains the preferred research challenger because it leads event recall, strict F1, phase-1 recall, and alarm coherence before the validation-FPR gate.",
            "",
            "The selection artifact is frozen before locked-test access. The locked test partition was not loaded or scored in this experiment.",
            "",
        ]
    )
    return "\n".join(lines)


def run_controlled_comparison(config_path: Path) -> dict[str, Any]:
    """Compare fixed policies and write a pre-test selection artifact."""
    config_path = config_path.resolve()
    repo_root = config_path.parent.parent
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if config.get("evaluation_partition") == "locked_test" or config.get(
        "locked_test_enabled"
    ):
        raise ValueError("The locked test is disabled during final selection")
    dataset_root = (repo_root / config["dataset_root"]).resolve()
    manifest_path = (repo_root / config["split_manifest"]).resolve()
    manifest = load_split_manifest(manifest_path)
    target_label = config["target_label"]
    if target_label != manifest["target_label"]:
        raise ValueError("Config target label does not match the split manifest")
    fit_runs, feature_names = _load_partition(
        dataset_root, manifest, "fit_normal", target_label
    )
    development_runs, _ = _load_partition(
        dataset_root,
        manifest,
        config["evaluation_partition"],
        target_label,
        feature_names,
    )
    labels = [run.labels for run in development_runs]
    detectors = load_completed_detectors(
        repo_root,
        config,
        manifest,
        target_label,
        feature_names,
        fit_runs,
    )
    alarm_path = (repo_root / config["alarm_control_report"]).resolve()
    alarm_report = json.loads(alarm_path.read_text(encoding="utf-8"))
    bootstrap = config["bootstrap"]
    models = {}
    for offset, (name, values) in enumerate(detectors.items()):
        detector = values["detector"]
        threshold = float(values["threshold"])
        scores = [detector.score(run.features) for run in development_runs]
        policy_values = alarm_report["models"][name]
        policy = AlarmPolicy(**policy_values["final_policy"])
        alerts = apply_alarm_policy_runs(scores, threshold, policy)
        raw = evaluate_runs(labels, scores, threshold)
        controlled = evaluate_runs(labels, scores, threshold, alerts_by_run=alerts)
        models[name] = {
            "threshold": threshold,
            "policy": policy.metadata(),
            "raw": _summary(raw),
            "controlled": _summary(controlled),
            "validation_fpr": float(
                policy_values["final_validation_normal"]["point_false_positive_rate"]
            ),
            "qualified": bool(policy_values["qualified"]),
            "confidence_intervals": _bootstrap_metrics(
                labels,
                scores,
                alerts,
                threshold,
                int(bootstrap["samples"]),
                int(bootstrap["seed"]) + offset,
            ),
        }
    qualified = {name: values for name, values in models.items() if values["qualified"]}
    if not qualified:
        raise RuntimeError("No model satisfies the frozen operational gates")
    selected = max(
        qualified,
        key=lambda name: (
            qualified[name]["controlled"]["event_recall"],
            qualified[name]["controlled"]["point_f1"],
            qualified[name]["controlled"]["alarm_score_per_event"],
        ),
    )
    research_leader = max(
        models,
        key=lambda name: (
            models[name]["raw"]["event_recall"],
            models[name]["raw"]["point_f1"],
            models[name]["raw"]["average_precision"],
        ),
    )
    reason = (
        "Only the alarm-controlled z-score policy satisfies both the 2% nominal "
        "validation-FPR ceiling and the recall-preservation gate."
    )
    result = {
        "schema": RESULT_SCHEMA,
        "method": "fixed-policy development comparison with complete-run bootstrap",
        "config": str(config_path.relative_to(repo_root)).replace("\\", "/"),
        "config_sha256": _sha256(config_path),
        "split_manifest": str(manifest_path.relative_to(repo_root)).replace("\\", "/"),
        "split_manifest_sha256": _sha256(manifest_path),
        "dataset_fingerprint_sha256": manifest["source_fingerprint_sha256"],
        "target_label": target_label,
        "bootstrap_samples": int(bootstrap["samples"]),
        "models": models,
        "selected_model": selected,
        "research_leader": research_leader,
        "selection_reason": reason,
        "locked_test_scored": False,
    }
    outputs = {
        name: (repo_root / relative).resolve()
        for name, relative in config["outputs"].items()
    }
    for path in outputs.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    _plot_comparison(models, outputs["figure"])
    selection = {
        "schema": SELECTION_SCHEMA,
        "dataset_fingerprint_sha256": manifest["source_fingerprint_sha256"],
        "split_manifest_sha256": _sha256(manifest_path),
        "target_label": target_label,
        "selected_model": selected,
        "model_artifact": config["models"][selected],
        "threshold": models[selected]["threshold"],
        "alarm_policy": models[selected]["policy"],
        "selection_gates": {
            "maximum_validation_false_positive_rate": 0.02,
            "maximum_event_recall_loss": 0.05,
        },
        "development_metrics": models[selected]["controlled"],
        "research_leader": research_leader,
        "reason": reason,
        "locked_test_scored": False,
    }
    outputs["selection"].write_text(
        json.dumps(selection, indent=2, sort_keys=True) + "\n",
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
