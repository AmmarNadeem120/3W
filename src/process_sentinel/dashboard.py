"""Presentation models and figures for the ProcessSentinel dashboard.

AI assistance: OpenAI Codex generated this dashboard support module on November
27-28, 2026.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

from process_sentinel.evaluation import contiguous_segments, event_detection_rows


COLORS = {
    "ink": "#17202A",
    "muted": "#6B7280",
    "line": "#D7DEE5",
    "blue": "#2F6690",
    "teal": "#23867B",
    "red": "#C44536",
    "amber": "#D99A2B",
    "purple": "#7A5195",
    "green": "#2F855A",
    "surface": "#F7F9FA",
}

PHASE_NAMES = {
    0: "Normal operation",
    1: "Early fault",
    2: "Active fault",
    3: "Recovery",
}

PHASE_COLORS = {
    0: "#D7DEE5",
    1: COLORS["amber"],
    2: COLORS["red"],
    3: COLORS["purple"],
}

PAPER_MODEL_KEYS = (
    "paper_threshold",
    "paper_kmeans",
    "paper_eif",
    "paper_lstm_ae",
    "paper_lstm_p",
)
COURSE_MODEL_KEYS = (
    "zscore",
    "pca",
    "autoencoder",
    "transformer",
    "lstm",
    "tcn",
)
DUAL_SCALE_MODEL_KEYS = ("balanced_ensemble",)
FOCAL_MODEL_KEYS = (*DUAL_SCALE_MODEL_KEYS, *COURSE_MODEL_KEYS, *PAPER_MODEL_KEYS)


@dataclass(frozen=True)
class ModelSummary:
    """One model result shown in the application catalog."""

    key: str
    name: str
    family: str
    cohort: str
    cohort_label: str
    status: str
    status_tone: str
    description: str
    metrics: dict[str, float | None]
    source: str
    origin: str = "ProcessSentinel"
    role: str = "Experiment"
    result_basis: str = "Measured result"
    replay_kind: str | None = None
    replay_note: str | None = None

    @property
    def replay_available(self) -> bool:
        return self.replay_kind is not None


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _number(value: Any) -> float | None:
    if value is None:
        return None
    return float(value)


def _metrics(values: Mapping[str, Any], validation_fpr: Any = None) -> dict:
    """Normalize report-specific names into one dashboard metric contract."""
    return {
        "normalized_alarm": _number(values.get("normalized_alarm")),
        "alarm_score_per_event": _number(values.get("alarm_score_per_event")),
        "auprc": _number(values.get("average_precision")),
        "precision": _number(values.get("point_precision")),
        "recall": _number(values.get("point_recall")),
        "f1": _number(values.get("point_f1")),
        "event_recall": _number(values.get("event_recall")),
        "early_detection": _number(values.get("early_detection_frequency")),
        "late_detection": _number(values.get("late_detection_frequency")),
        "alarm_burden": _number(
            values.get(
                "average_alarm_segments_per_detected_event",
                values.get("average_alarm_frequency"),
            )
        ),
        "false_positive_rate": _number(
            validation_fpr
            if validation_fpr is not None
            else values.get("point_false_positive_rate")
        ),
        "median_delay": _number(values.get("median_detection_delay_steps")),
        "normalized_alarm_sd": _number(values.get("normalized_alarm_sd")),
    }


def _seed_mean_metrics(model: Mapping[str, Any]) -> dict[str, Any]:
    """Flatten a unified metric summary for dashboard presentation."""
    summary = model["metric_summary"]
    values = {key: item["mean"] for key, item in summary.items()}
    values["normalized_alarm_sd"] = summary["normalized_alarm"][
        "sample_standard_deviation"
    ]
    return values


def load_model_catalog(repo_root: Path) -> dict[str, ModelSummary]:
    """Load every completed model result without loading model weights."""
    reports = repo_root / "reports"
    comparison = _read_json(reports / "controlled_comparison.json")
    sequence = _read_json(reports / "sequence_predictors.json")
    ensemble = _read_json(reports / "ensemble.json")
    supervised = _read_json(reports / "supervised_verifier.json")
    threshold = _read_json(reports / "noboom_threshold_reproduction.json")
    alarm_control = _read_json(reports / "noboom_alarm_control.json")
    benchmark_tcn = _read_json(reports / "noboom_tcn_challenger.json")

    catalog: dict[str, ModelSummary] = {}

    def add(summary: ModelSummary) -> None:
        catalog[summary.key] = summary

    add(
        ModelSummary(
            key="noboom_threshold",
            name="NoBOOM threshold baseline",
            family="Moving-mean deviation threshold",
            cohort="benchmark",
            cohort_label="NoBOOM official test cohort",
            status="Reproduced paper baseline",
            status_tone="info",
            description=(
                "Reimplementation of the public NoBOOM moving-mean detector and "
                "Appendix F configuration search."
            ),
            metrics=_metrics(threshold["selected"]["metrics"]),
            source="reports/noboom_threshold_reproduction.json",
            origin="ProcessSentinel reproduction",
            replay_kind="noboom_threshold",
        )
    )
    add(
        ModelSummary(
            key="noboom_alarm_control",
            name="NoBOOM threshold with alarm control",
            family="Moving-mean threshold + causal alarm policy",
            cohort="benchmark",
            cohort_label="NoBOOM official test cohort",
            status="ProcessSentinel extension",
            status_tone="info",
            description=(
                "Applies persistence, release, minimum-duration, and cooldown logic "
                "to the reproduced NoBOOM threshold score."
            ),
            metrics=_metrics(alarm_control["selected"]["metrics"]),
            source="reports/noboom_alarm_control.json",
            origin="ProcessSentinel extension",
            replay_kind="noboom_alarm_control",
        )
    )
    add(
        ModelSummary(
            key="noboom_tcn",
            name="NoBOOM-protocol TCN challenger",
            family="Causal temporal convolutional network",
            cohort="benchmark",
            cohort_label="NoBOOM official test cohort",
            status="Rejected benchmark challenger",
            status_tone="warning",
            description=(
                "A causal TCN retrained on the official nominal runs. Calibration "
                "iterations improved training behavior but not benchmark detection."
            ),
            metrics=_metrics(benchmark_tcn["controlled"]["metrics"]),
            source="reports/noboom_tcn_challenger.json",
            replay_note="The benchmark TCN result is retained as a negative experiment.",
        )
    )

    project_definitions = {
        "sequence": (
            "Causal TCN predictor",
            "Dilated temporal convolution",
            "Research recall leader",
            "info",
            "Uses a 50-second causal context and multi-horizon prediction to detect temporal faults.",
            "sequence",
        ),
    }
    for key, definition in project_definitions.items():
        entry = comparison["models"][key]
        name, family, status, tone, description, replay_kind = definition
        add(
            ModelSummary(
                key=key,
                name=name,
                family=family,
                cohort="development",
                cohort_label="Project development cohort",
                status=status,
                status_tone=tone,
                description=description,
                metrics=_metrics(entry["controlled"], entry.get("validation_fpr")),
                source="reports/controlled_comparison.json",
                replay_kind=replay_kind,
            )
        )

    lstm = sequence["candidates"]["lstm_published"]
    add(
        ModelSummary(
            key="lstm",
            name="LSTM predictor",
            family="Stacked recurrent sequence model",
            cohort="development",
            cohort_label="Project development cohort",
            status="Architecture candidate",
            status_tone="neutral",
            description=(
                "Published-style stacked LSTM that predicts three future sensor "
                "states from a causal 50-second context."
            ),
            metrics=_metrics(
                lstm["development"],
                lstm["validation_normal"].get("point_false_positive_rate"),
            ),
            source="reports/sequence_predictors.json",
            replay_note="Only the validation-selected TCN checkpoint was retained.",
        )
    )
    add(
        ModelSummary(
            key="project_ensemble",
            name="Autoencoder + z-score ensemble",
            family="Calibration-tail score fusion",
            cohort="development",
            cohort_label="Project development cohort",
            status="Rejected ensemble",
            status_tone="warning",
            description=(
                "Averages nominal-tail evidence from the denoising autoencoder and "
                "sensor z-score models. It did not clear the promotion gates."
            ),
            metrics=_metrics(ensemble["cross_validated"]),
            source="reports/ensemble.json",
            replay_kind="project_ensemble",
        )
    )
    add(
        ModelSummary(
            key="supervised_verifier",
            name="Supervised causal verifier",
            family="Gradient-boosted causal feature model",
            cohort="development",
            cohort_label="Project development cohort",
            status="Rejected verifier",
            status_tone="warning",
            description=(
                "Uses current sensors, past-only changes, elapsed time, and base-model "
                "scores. Cross-validation showed weak transfer across conditions."
            ),
            metrics=_metrics(supervised["cross_validated"]),
            source="reports/supervised_verifier.json",
            replay_note="The verifier is documented as a rejected cross-validation branch.",
        )
    )

    # The main application compares only this single official-protocol report.
    # Earlier development results remain available as supporting experiment
    # artifacts, but they must not overwrite or mix with the headline benchmark.
    unified_path = reports / "unified_noboom_evaluation.json"
    unified = _read_json(unified_path) if unified_path.exists() else None
    project_definitions = {
        "dual_scale_alarm_max": (
            "Dual-scale detector (ALARM-objective ablation)",
            "50-second level branch + 10-second rate branch, max fusion",
            "A controlled ablation that selects only for ALARM. It is retained to "
            "measure the effect of optimizing one metric rather than the full ideal vector.",
            "dual_scale_alarm_max",
        ),
        "balanced_ensemble": (
            "Ideal-directed dual-scale detector",
            "Level-shift branch + rate-of-change branch with equal-weight selection",
            "Our flagship setting, selected with equal priority for ALARM, event "
            "recall, one coherent alarm per event, early detection, and avoiding late detection.",
            "balanced",
        ),
        "zscore": (
            "Sensor z-score",
            "Statistical threshold baseline",
            "Flags the largest absolute deviation from nominal sensor statistics.",
            "zscore",
        ),
        "pca": (
            "PCA reconstruction",
            "Linear multivariate reconstruction",
            "Flags sensor readings that the nominal principal-component subspace "
            "cannot reconstruct.",
            "pca",
        ),
        "autoencoder": (
            "Denoising autoencoder",
            "Nonlinear reconstruction network",
            "Reconstructs clean nominal sensor states from corrupted inputs and "
            "scores the reconstruction residual.",
            "autoencoder",
        ),
        "transformer": (
            "Causal Transformer",
            "Past-window next-state prediction",
            "Predicts the next sensor state from the previous 30 seconds and "
            "scores the prediction residual.",
            "transformer",
        ),
        "lstm": (
            "Stacked LSTM predictor",
            "Two recurrent layers, 50-second context, three-step forecast",
            "Processes the sensor history sequentially through 30-unit and 20-unit "
            "LSTM layers, then predicts the next three sensor states.",
            "lstm",
        ),
        "tcn": (
            "Dilated causal TCN predictor",
            "Five causal convolution layers with increasing dilation",
            "Processes only past readings through dilations 1, 2, 4, 8, and 16, "
            "then predicts the next three sensor states.",
            "tcn",
        ),
    }
    for key, (name, family, description, replay_kind) in project_definitions.items():
        model = unified["models"].get(key) if unified is not None else None
        metric_values = (
            _metrics(_seed_mean_metrics(model))
            if model is not None
            else _metrics({})
        )
        add(
            ModelSummary(
                key=key,
                name=name,
                family=family,
                cohort="benchmark",
                cohort_label="Unified NoBOOM 28-train / 63-test protocol",
                status=(
                    (
                        "Single-metric ablation"
                        if key == "dual_scale_alarm_max"
                        else (
                            "Flagship architecture"
                            if key == "balanced_ensemble"
                            else "Comparison architecture"
                        )
                    )
                    if model is not None
                    else "Unified benchmark running"
                ),
                status_tone=(
                    "success"
                    if key == "balanced_ensemble"
                    else "info"
                ),
                description=description,
                metrics=metric_values,
                source="reports/unified_noboom_evaluation.json",
                origin="ProcessSentinel",
                role=(
                    "Single-metric ablation"
                    if key == "dual_scale_alarm_max"
                    else (
                        "Flagship architecture"
                        if key == "balanced_ensemble"
                        else "Comparison architecture"
                    )
                ),
                result_basis=(
                    "Measured deterministic result"
                    if model is not None and not model["stochastic_training"]
                    else "Measured five-seed mean"
                ),
                replay_kind=replay_kind if model is not None else None,
                replay_note=(
                    None
                    if model is not None
                    else "The unified benchmark and representative checkpoint are still running."
                ),
            )
        )

    paper_definitions = {
        "paper_threshold": "threshold",
        "paper_kmeans": "kmeans",
        "paper_eif": "eif",
        "paper_lstm_ae": "lstm_autoencoder",
        "paper_lstm_p": "lstm_predictor",
    }
    paper_descriptions = {
        "threshold": "Compares each sensor with a moving mean and variation boundary.",
        "kmeans": "Scores normal-process windows by distance from learned clusters.",
        "eif": "Scores windows that randomized isolation trees separate quickly.",
        "lstm_autoencoder": "Reconstructs normal sensor windows with a recurrent network.",
        "lstm_predictor": "Predicts future sensor states with a recurrent network.",
    }
    paper_names = {
        "threshold": "NoBOOM threshold",
        "kmeans": "NoBOOM k-means",
        "eif": "NoBOOM Extended Isolation Forest",
        "lstm_autoencoder": "NoBOOM LSTM autoencoder",
        "lstm_predictor": "NoBOOM LSTM predictor",
    }
    legacy_published = None
    if unified is None:
        legacy_published = _read_json(
            reports / "noboom_balanced_refinement.json"
        )["published_methods"]
    for dashboard_key, report_key in paper_definitions.items():
        if unified is not None:
            method = unified["published_methods"][report_key]
        else:
            method = {
                "name": paper_names[report_key],
                "architecture": paper_names[report_key].replace("NoBOOM ", ""),
                "metrics": legacy_published[report_key],
            }
        add(
            ModelSummary(
                key=dashboard_key,
                name=method["name"],
                family=method["architecture"],
                cohort="benchmark",
                cohort_label="Unified NoBOOM 28-train / 63-test protocol",
                status="Published reference",
                status_tone="neutral",
                description=paper_descriptions[report_key],
                metrics=_metrics(method["metrics"]),
                source="NoBOOM paper, Appendix F, Table 7",
                origin="NoBOOM paper",
                role="Published reference",
                result_basis="Paper-reported five-seed mean",
                replay_note=(
                    "The paper reports the five-seed aggregate but does not publish "
                    "this fitted checkpoint or its per-seed rows."
                ),
            )
        )
    return catalog


def format_duration(seconds: int | float | None) -> str:
    if seconds is None:
        return "Not detected"
    total = max(0, int(round(float(seconds))))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def threshold_status(ratio: float) -> str:
    """Describe an anomaly score relative to its alert threshold."""
    percentage = 100.0 * float(ratio)
    difference = abs(percentage - 100.0)
    if difference < 0.05:
        return "At alert threshold"
    if percentage > 100.0:
        return f"{difference:.0f}% above threshold"
    return f"{difference:.0f}% below threshold"


def condition_label(operating_point: str) -> str:
    match = re.search(r"(\d+)$", operating_point)
    value = int(match.group(1)) if match else operating_point
    return f"Test condition {value}"


def scenario_options(run_map: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return friendly, deterministic names for complete experimental runs."""
    rows = []
    fault_index = normal_index = 0
    for path, run in sorted(run_map.items()):
        events = len(contiguous_segments(np.asarray(run.labels) > 0))
        if events:
            fault_index += 1
            kind = f"Fault scenario {fault_index:02d}"
        else:
            normal_index += 1
            kind = f"Normal scenario {normal_index:02d}"
        rows.append(
            {
                "path": path,
                "label": (
                    f"{kind} | {condition_label(run.operating_point)} | "
                    f"{format_duration(len(run.labels) - 1)} | "
                    f"{events} fault event{'s' if events != 1 else ''}"
                ),
                "event_count": events,
                "condition": condition_label(run.operating_point),
                "source_name": run.path.name,
            }
        )
    return rows


def friendly_sensor_name(name: str) -> str:
    prefix_names = (
        ("PDI", "Differential pressure"),
        ("FYI", "Flow signal"),
        ("FT", "Flow"),
        ("LS", "Level"),
        ("PY", "Pressure signal"),
        ("T", "Temperature"),
    )
    for prefix, label in prefix_names:
        if name.startswith(prefix):
            return f"{label} ({name})"
    return name


def event_outcomes(labels: np.ndarray, alerts: np.ndarray) -> list[dict[str, Any]]:
    """Describe event detection with language suitable for the dashboard."""
    rows = []
    for index, event in enumerate(event_detection_rows(labels, alerts), start=1):
        phase = event["first_phase"]
        if phase is None:
            result = "Missed"
        elif phase == 1:
            result = "Caught early"
        elif phase == 2:
            result = "Caught during active fault"
        else:
            result = "Caught during recovery"
        rows.append(
            {
                "Fault event": index,
                "Starts at": format_duration(event["start"]),
                "Duration": format_duration(event["duration"]),
                "Model result": result,
                "First alert delay": format_duration(event["delay"]),
            }
        )
    return rows


def summarize_run(labels: np.ndarray, alerts: np.ndarray) -> dict[str, int]:
    truth = np.asarray(labels) > 0
    predicted = np.asarray(alerts, dtype=bool)
    outcomes = event_detection_rows(labels, predicted)
    detected = sum(row["delay"] is not None for row in outcomes)
    return {
        "events": len(outcomes),
        "detected": detected,
        "missed": len(outcomes) - detected,
        "false_alarm_segments": len(contiguous_segments(predicted & ~truth)),
        "alarm_segments": len(contiguous_segments(predicted)),
    }


def current_verdict(
    labels: np.ndarray,
    alerts: np.ndarray,
    cursor: int,
    warmup_steps: int = 0,
) -> dict[str, str]:
    if cursor < warmup_steps:
        return {
            "title": "MODEL WARMUP",
            "detail": f"The detector needs {warmup_steps - cursor} more seconds of context.",
            "tone": "neutral",
        }
    phase = int(labels[cursor])
    alert = bool(alerts[cursor])
    if phase and alert:
        return {
            "title": "FAULT DETECTED",
            "detail": f"{PHASE_NAMES[phase]} is present and the model alarm is active.",
            "tone": "danger",
        }
    if phase and not alert:
        return {
            "title": "FAULT PRESENT - NO ALARM",
            "detail": f"{PHASE_NAMES[phase]} is present, but the model has not flagged it.",
            "tone": "danger",
        }
    if alert:
        return {
            "title": "FALSE ALARM",
            "detail": "The model alarm is active during labeled normal operation.",
            "tone": "warning",
        }
    return {
        "title": "PROCESS NORMAL",
        "detail": "The process is labeled normal and the model alarm is clear.",
        "tone": "success",
    }


def _time_axis(value: float, _position: int) -> str:
    return format_duration(value)


def _style_axis(axis) -> None:
    axis.set_facecolor("white")
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(COLORS["line"])
    axis.tick_params(colors=COLORS["muted"], labelsize=8)
    axis.grid(axis="x", color=COLORS["line"], linewidth=0.6, alpha=0.7)
    axis.xaxis.set_major_formatter(FuncFormatter(_time_axis))


def status_timeline_figure(
    labels: np.ndarray,
    alerts: np.ndarray,
    cursor: int,
    x_limits: tuple[int, int] | None = None,
):
    """Show ground truth and model alarms as two unambiguous lanes."""
    labels = np.asarray(labels, dtype=np.int8)
    alerts = np.asarray(alerts, dtype=bool)
    fig, axis = plt.subplots(figsize=(11.5, 2.65))
    _style_axis(axis)
    for phase, color in PHASE_COLORS.items():
        for start, end in contiguous_segments(labels == phase):
            axis.broken_barh([(start, end - start)], (1.05, 0.62), color=color)
    for start, end in contiguous_segments(alerts):
        axis.broken_barh(
            [(start, end - start)], (0.05, 0.62), color=COLORS["teal"]
        )
    axis.axvline(cursor, color=COLORS["ink"], linewidth=1.4, zorder=5)
    axis.set_yticks([1.36, 0.36], ["Ground truth", "Model alarm"])
    axis.set_ylim(-0.15, 1.85)
    axis.set_xlabel("Elapsed time", color=COLORS["muted"], fontsize=9)
    axis.set_title(
        "Was a fault present, and did the model flag it?", loc="left", pad=42
    )
    axis.legend(
        handles=[
            Patch(color=PHASE_COLORS[0], label="Normal"),
            Patch(color=PHASE_COLORS[1], label="Early fault"),
            Patch(color=PHASE_COLORS[2], label="Active fault"),
            Patch(color=PHASE_COLORS[3], label="Recovery"),
            Patch(color=COLORS["teal"], label="Model alarm"),
        ],
        ncol=5,
        frameon=False,
        fontsize=8,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        borderaxespad=0.0,
    )
    if x_limits is not None:
        axis.set_xlim(*x_limits)
    else:
        axis.set_xlim(0, max(len(labels) - 1, 1))
    fig.tight_layout()
    return fig


def score_figure(
    scores: np.ndarray,
    threshold: float,
    cursor: int,
    x_limits: tuple[int, int] | None = None,
):
    """Plot a dimensionless score where one means the alert threshold."""
    ratio = np.asarray(scores, dtype=float) / max(float(threshold), 1e-12)
    percentage = 100.0 * ratio
    seconds = np.arange(len(percentage))
    display_cap = max(
        200.0, min(600.0, float(np.quantile(percentage, 0.995)) * 1.05)
    )
    shown = np.minimum(percentage, display_cap)
    fig, axis = plt.subplots(figsize=(11.5, 3.15))
    _style_axis(axis)
    axis.plot(seconds, shown, color=COLORS["blue"], linewidth=1.1)
    axis.fill_between(
        seconds,
        100.0,
        shown,
        where=shown >= 100.0,
        color=COLORS["red"],
        alpha=0.22,
    )
    axis.axhline(100.0, color=COLORS["red"], linestyle="--", linewidth=1.2)
    axis.axvline(cursor, color=COLORS["ink"], linewidth=1.3)
    axis.scatter(
        [cursor],
        [shown[cursor]],
        color=COLORS["ink"],
        edgecolor="white",
        linewidth=0.8,
        zorder=5,
    )
    axis.set_ylabel("Percent of alert threshold", color=COLORS["muted"], fontsize=9)
    axis.set_xlabel("Elapsed time", color=COLORS["muted"], fontsize=9)
    axis.set_title("Did the anomaly score cross the alert threshold?", loc="left")
    axis.text(
        0.995,
        0.95,
        "Above 100% = threshold crossed",
        transform=axis.transAxes,
        ha="right",
        va="top",
        color=COLORS["red"],
        fontsize=8,
    )
    axis.set_ylim(0, display_cap * 1.08)
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _position: f"{value:.0f}%"))
    if x_limits is not None:
        axis.set_xlim(*x_limits)
    else:
        axis.set_xlim(0, max(len(ratio) - 1, 1))
    fig.tight_layout()
    return fig


def sensor_figure(
    features: np.ndarray,
    contributions: np.ndarray,
    feature_names: tuple[str, ...],
    cursor: int,
    x_limits: tuple[int, int] | None = None,
    limit: int = 3,
):
    """Plot the sensor traces with the strongest evidence at the cursor."""
    values = np.asarray(features, dtype=float)
    evidence = np.asarray(contributions, dtype=float)
    if evidence.shape[1] != len(feature_names):
        raise ValueError("Contribution columns must align with feature names")
    row = np.maximum(evidence[cursor], 0.0)
    if np.any(row):
        indexes = np.argsort(row)[::-1][:limit]
    else:
        left, right = x_limits or (0, len(evidence) - 1)
        indexes = np.argsort(np.max(np.maximum(evidence[left : right + 1], 0), axis=0))[
            ::-1
        ][:limit]
    median = np.median(values, axis=0)
    lower, upper = np.quantile(values, [0.25, 0.75], axis=0)
    scale = np.where(upper - lower > 1e-12, upper - lower, 1.0)
    normalized = (values - median) / scale
    seconds = np.arange(len(values))

    fig, axis = plt.subplots(figsize=(11.5, 3.15))
    _style_axis(axis)
    for index in indexes:
        axis.plot(
            seconds,
            normalized[:, int(index)],
            linewidth=1.15,
            label=friendly_sensor_name(feature_names[int(index)]),
        )
    axis.axvline(cursor, color=COLORS["ink"], linewidth=1.3)
    axis.set_ylabel("Within-run deviation", color=COLORS["muted"], fontsize=9)
    axis.set_xlabel("Elapsed time", color=COLORS["muted"], fontsize=9)
    axis.set_title("Which sensor signals are driving the current score?", loc="left")
    axis.legend(frameon=False, fontsize=8, ncol=3, loc="upper right")
    if x_limits is not None:
        axis.set_xlim(*x_limits)
    else:
        axis.set_xlim(0, max(len(values) - 1, 1))
    fig.tight_layout()
    return fig


def comparison_figure(
    catalog: Mapping[str, ModelSummary],
    cohort: str,
    selected_key: str,
    model_keys: tuple[str, ...] | None = None,
):
    keys = model_keys or tuple(catalog)
    models = [catalog[key] for key in keys if catalog[key].cohort == cohort]
    if cohort == "benchmark":
        models = [
            model
            for model in models
            if model.metrics.get("normalized_alarm") is not None
        ]
        models.sort(key=lambda model: model.metrics["normalized_alarm"])
        fig, axis = plt.subplots(figsize=(9.2, 6.2))
        _style_axis(axis)
        colors = [
            COLORS["red"]
            if model.key == selected_key
            else (
                COLORS["green"]
                if model.origin == "ProcessSentinel"
                else COLORS["blue"]
            )
            for model in models
        ]
        values = [model.metrics["normalized_alarm"] for model in models]
        positions = np.arange(len(models))
        axis.barh(positions, values, color=colors, height=0.66)
        axis.set_yticks(positions, [model.name for model in models])
        for position, value in zip(positions, values):
            axis.text(
                value + 0.004,
                position,
                f"{value:.3f}",
                va="center",
                fontsize=8,
                color=COLORS["ink"],
            )
        paper_best = max(
            model.metrics["normalized_alarm"]
            for model in models
            if model.origin == "NoBOOM paper"
        )
        axis.axvline(
            paper_best,
            color=COLORS["amber"],
            linestyle="--",
            linewidth=1.3,
            label=f"NoBOOM paper best ({paper_best:.3f})",
        )
        axis.set_xlabel("Normalized ALARM (higher is better)")
        axis.xaxis.set_major_formatter(
            FuncFormatter(lambda value, _position: f"{value:.2f}")
        )
        axis.set_title("Which model performs best on the shared benchmark?", loc="left")
        axis.legend(frameon=False, fontsize=8, loc="lower right")
        axis.set_xlim(0.0, max(values) * 1.18)
        fig.tight_layout()
        return fig

    fig, axis = plt.subplots(figsize=(8.8, 4.8))
    _style_axis(axis)
    x_key, y_key = "alarm_burden", "event_recall"
    x_label = "Average alarm segments per detected event (lower is better)"
    y_label = "Fault-event recall (higher is better)"

    for model in models:
        x_value = model.metrics.get(x_key)
        y_value = model.metrics.get(y_key)
        if x_value is None or y_value is None:
            continue
        selected = model.key == selected_key
        axis.scatter(
            [x_value],
            [y_value],
            s=95 if selected else 48,
            color=COLORS["red"] if selected else COLORS["blue"],
            marker="*" if selected else "o",
            zorder=3,
        )
        axis.annotate(
            model.name,
            (x_value, y_value),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=7.5,
            color=COLORS["ink"],
        )
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _position: f"{value:g}"))
    axis.margins(x=0.12, y=0.15)
    axis.set_xlabel(x_label, color=COLORS["muted"], fontsize=9)
    axis.set_ylabel(y_label, color=COLORS["muted"], fontsize=9)
    axis.set_title("Detection coverage versus alarm burden", loc="left")
    fig.tight_layout()
    return fig
