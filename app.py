"""ProcessSentinel model comparison and industrial fault replay dashboard.

AI assistance: OpenAI Codex substantially generated and revised this Streamlit
application on November 24-28, 2026.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from process_sentinel.dashboard import (
    COURSE_MODEL_KEYS,
    DUAL_SCALE_MODEL_KEYS,
    FOCAL_MODEL_KEYS,
    PAPER_MODEL_KEYS,
    ModelSummary,
    comparison_figure,
    current_verdict,
    event_outcomes,
    format_duration,
    friendly_sensor_name,
    load_model_catalog,
    scenario_options,
    score_figure,
    sensor_figure,
    status_timeline_figure,
    summarize_run,
    threshold_status,
)
from process_sentinel.data import (
    discover_experiment_files,
    load_run,
    load_split_manifest,
    partition_paths,
)
from process_sentinel.data.runs import split_name
from process_sentinel.evaluation import (
    AlarmPolicy,
    EmpiricalTailNormalizer,
    apply_alarm_policy,
    contiguous_segments,
)
from process_sentinel.experiments.score_calibration import load_completed_detectors
from process_sentinel.models import (
    MovingMeanDifferenceConfig,
    MovingMeanDifferenceDetector,
    MultiScaleNoBoomDetector,
    PCAReconstructionDetector,
    SensorZScoreDetector,
    load_autoencoder_artifact,
    load_sequence_checkpoint,
    load_temporal_checkpoint,
    parse_moving_mean_config,
)
from process_sentinel.replay import top_contributions


REPO_ROOT = Path(__file__).resolve().parent
DATASET_ROOT = (
    REPO_ROOT
    / "data/raw/noboom-v1.0.0/batch_dist_ternary_1_butanol_2_propanol_water"
)
MANIFEST_PATH = REPO_ROOT / "configs/splits/bpw_v1.json"
MODEL_PATHS = {
    "zscore": "models/zscore_baseline.json",
    "pca": "models/pca_baseline.json",
    "autoencoder": "models/denoising_autoencoder.json",
    "transformer": "models/causal_transformer.pt",
    "sequence": "models/sequence_predictor.pt",
}
UNIFIED_MODEL_PATHS = {
    "autoencoder": "models/unified_noboom_autoencoder.json",
    "transformer": "models/unified_noboom_transformer.pt",
    "lstm": "models/unified_noboom_lstm.pt",
    "tcn": "models/unified_noboom_tcn.pt",
}


def _read_json(relative: str) -> dict:
    return json.loads((REPO_ROOT / relative).read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def _catalog(unified_report_revision: int | None) -> dict[str, ModelSummary]:
    del unified_report_revision
    return load_model_catalog(REPO_ROOT)


@st.cache_resource(show_spinner="Loading official NoBOOM runs...")
def _benchmark_runs():
    balanced = _read_json("reports/noboom_balanced_refinement.json")
    target_label = balanced["target_label"]
    paths = discover_experiment_files(DATASET_ROOT)
    nominal_paths = [path for path in paths if split_name(path) == "train_normal"]
    test_paths = [path for path in paths if split_name(path) == "test"]
    nominal_runs = []
    schema = None
    for path in nominal_paths:
        run = load_run(path, target_label, schema)
        schema = run.feature_names
        nominal_runs.append(run)
    test_runs = [load_run(path, target_label, schema) for path in test_paths]
    run_map = {
        run.path.relative_to(DATASET_ROOT).as_posix(): run for run in test_runs
    }
    return nominal_runs, run_map, schema


@st.cache_resource(show_spinner="Loading project development runs...")
def _project_runs():
    manifest = load_split_manifest(MANIFEST_PATH)
    target_label = manifest["target_label"]
    paths = partition_paths(DATASET_ROOT, manifest, "development_test")
    development_runs = [load_run(path, target_label) for path in paths]
    schema = development_runs[0].feature_names
    fit_runs = [
        load_run(path, target_label, schema)
        for path in partition_paths(DATASET_ROOT, manifest, "fit_normal")
    ]
    calibration_runs = [
        load_run(path, target_label, schema)
        for path in partition_paths(DATASET_ROOT, manifest, "calibration_normal")
    ]
    run_map = {
        run.path.relative_to(DATASET_ROOT).as_posix(): run
        for run in development_runs
    }
    return manifest, run_map, fit_runs, calibration_runs


@st.cache_resource(show_spinner="Reconstructing the selected dual-scale profile...")
def _dual_scale_resources(model_key: str):
    nominal_runs, _, schema = _benchmark_runs()
    if model_key == "dual_scale_alarm_max":
        report = _read_json("reports/noboom_multiscale_ensemble.json")
        selected = report["selected"]
        ensemble = {
            "level_detector": selected["level_detector"],
            "difference_detector": selected["difference_detector"],
            "fusion": selected["fusion"],
            "threshold": selected["threshold"],
        }
        policy_values = selected["policy"]
    else:
        report = _read_json("reports/noboom_balanced_refinement.json")
        ensemble = report["ensemble"]
        policy_values = report["selected"]["policy"]
    detector = MultiScaleNoBoomDetector(
        schema,
        parse_moving_mean_config(ensemble["level_detector"]),
        parse_moving_mean_config(ensemble["difference_detector"]),
        fusion=ensemble["fusion"],
    ).fit([run.features for run in nominal_runs])
    policy = AlarmPolicy(**policy_values)
    return detector, float(ensemble["threshold"]), policy


@st.cache_resource(show_spinner="Loading the reproduced NoBOOM baseline...")
def _noboom_resources():
    report = _read_json("reports/noboom_threshold_reproduction.json")
    config = MovingMeanDifferenceConfig(
        **{
            key: value
            for key, value in report["selected"]["configuration"].items()
            if key != "name"
        }
    )
    detector = MovingMeanDifferenceDetector(config)
    alarm_report = _read_json("reports/noboom_alarm_control.json")
    policy = AlarmPolicy(**alarm_report["selected"]["policy"])
    return detector, float(report["selected"]["threshold"]), policy


@st.cache_resource(show_spinner="Loading the selected official-protocol model...")
def _unified_model_resource(model_key: str):
    nominal_runs, _, schema = _benchmark_runs()
    report = _read_json("reports/unified_noboom_evaluation.json")
    nominal_arrays = [run.features for run in nominal_runs]
    if model_key == "zscore":
        detector = SensorZScoreDetector(schema).fit(nominal_arrays)
    elif model_key == "pca":
        detector = PCAReconstructionDetector(
            schema,
            float(
                report["models"]["pca"]["architecture"][
                    "explained_variance_target"
                ]
            ),
        ).fit(nominal_arrays)
    elif model_key == "autoencoder":
        detector = load_autoencoder_artifact(
            REPO_ROOT / UNIFIED_MODEL_PATHS["autoencoder"]
        )
    elif model_key == "transformer":
        detector = load_temporal_checkpoint(
            REPO_ROOT / UNIFIED_MODEL_PATHS["transformer"]
        )
    elif model_key == "lstm":
        detector = load_sequence_checkpoint(
            REPO_ROOT / UNIFIED_MODEL_PATHS["lstm"]
        )
    elif model_key == "tcn":
        detector = load_sequence_checkpoint(
            REPO_ROOT / UNIFIED_MODEL_PATHS["tcn"]
        )
    else:
        raise KeyError(f"No unified model resource for {model_key}")
    threshold = float(report["models"][model_key]["seed_runs"][0]["threshold"])
    return detector, threshold


@st.cache_resource(show_spinner="Loading trained project models...")
def _project_resources():
    manifest, _, fit_runs, calibration_runs = _project_runs()
    detectors = load_completed_detectors(
        REPO_ROOT,
        {"models": MODEL_PATHS},
        manifest,
        manifest["target_label"],
        fit_runs[0].feature_names,
        fit_runs,
    )
    alarm_report = _read_json("reports/alarm_control.json")
    policies = {
        name: AlarmPolicy(**alarm_report["models"][name]["final_policy"])
        for name in ("zscore", "pca", "autoencoder", "transformer", "sequence")
    }
    ensemble = _read_json("reports/ensemble.json")
    ensemble_members = tuple(ensemble["selected_members"])
    normalizers = {
        name: EmpiricalTailNormalizer().fit(
            [detectors[name]["detector"].score(run.features) for run in calibration_runs]
        )
        for name in ensemble_members
    }
    return detectors, policies, ensemble, normalizers


@st.cache_resource(show_spinner="Scoring the selected benchmark scenario...")
def _score_benchmark(model_key: str, relative_path: str) -> dict:
    _, run_map, _ = _benchmark_runs()
    run = run_map[relative_path]
    if model_key in DUAL_SCALE_MODEL_KEYS:
        detector, threshold, policy = _dual_scale_resources(model_key)
        scores = detector.score(run.features)
        contributions = detector.feature_scores(run.features)
        raw_alerts = scores >= threshold
        alerts = apply_alarm_policy(scores, threshold, policy)
        warmup = detector.common_warmup
        feature_names = detector.selected_feature_names
    elif model_key in COURSE_MODEL_KEYS:
        detector, threshold = _unified_model_resource(model_key)
        scores = detector.score(run.features)
        contributions = np.maximum(detector.feature_scores(run.features), 0.0)
        raw_alerts = scores > threshold
        alerts = raw_alerts
        warmup = int(getattr(detector, "warmup_steps", 0))
        if model_key == "transformer":
            warmup = int(detector.trained.architecture.context_length)
        feature_names = detector.selected_feature_names
    elif model_key in {"noboom_threshold", "noboom_alarm_control"}:
        detector, threshold, policy = _noboom_resources()
        aligned_scores = detector.score(run.features)
        aligned_contributions = np.maximum(detector.feature_scores(run.features), 0.0)
        warmup = detector.config.warmup_steps
        scores = np.pad(aligned_scores, (warmup, 0), constant_values=0.0)
        contributions = np.pad(
            aligned_contributions,
            ((warmup, 0), (0, 0)),
            constant_values=0.0,
        )
        raw_alerts = scores >= threshold
        if model_key == "noboom_alarm_control":
            aligned_alerts = apply_alarm_policy(aligned_scores, threshold, policy)
            alerts = np.pad(aligned_alerts, (warmup, 0), constant_values=False)
        else:
            alerts = raw_alerts
        feature_names = run.feature_names
    else:
        raise KeyError(f"No benchmark replay for {model_key}")
    return {
        "run": run,
        "scores": scores,
        "contributions": contributions,
        "raw_alerts": raw_alerts,
        "alerts": alerts,
        "threshold": threshold,
        "warmup": warmup,
        "feature_names": feature_names,
    }


@st.cache_resource(show_spinner="Scoring the selected development scenario...")
def _score_project(model_key: str, relative_path: str) -> dict:
    _, run_map, _, _ = _project_runs()
    run = run_map[relative_path]
    detectors, policies, ensemble, normalizers = _project_resources()
    if model_key == "project_ensemble":
        members = tuple(ensemble["selected_members"])
        score_rows = []
        contribution_rows = []
        feature_names = None
        for member in members:
            detector = detectors[member]["detector"]
            member_names = detector.selected_feature_names
            if feature_names is None:
                feature_names = member_names
            elif feature_names != member_names:
                raise ValueError("Ensemble members use different sensor schemas")
            score_rows.append(normalizers[member].transform(detector.score(run.features)))
            evidence = np.maximum(detector.feature_scores(run.features), 0.0)
            totals = np.sum(evidence, axis=1, keepdims=True)
            contribution_rows.append(
                np.divide(evidence, totals, out=np.zeros_like(evidence), where=totals > 0)
            )
        scores = np.mean(np.column_stack(score_rows), axis=1)
        contributions = np.mean(np.stack(contribution_rows), axis=0)
        threshold = float(ensemble["threshold"])
        raw_alerts = scores >= threshold
        alerts = raw_alerts
        warmup = 0
    else:
        detector_key = "sequence" if model_key == "sequence" else model_key
        values = detectors[detector_key]
        detector = values["detector"]
        scores = detector.score(run.features)
        contributions = np.maximum(detector.feature_scores(run.features), 0.0)
        threshold = float(values["threshold"])
        raw_alerts = scores >= threshold
        alerts = apply_alarm_policy(scores, threshold, policies[detector_key])
        warmup = int(getattr(detector, "warmup_steps", 0))
        feature_names = detector.selected_feature_names
    return {
        "run": run,
        "scores": scores,
        "contributions": contributions,
        "raw_alerts": raw_alerts,
        "alerts": alerts,
        "threshold": threshold,
        "warmup": warmup,
        "feature_names": feature_names,
    }


def _format_percent(value: float | None) -> str:
    return "N/A" if value is None else f"{100 * value:.1f}%"


def _format_decimal(value: float | None, digits: int = 3) -> str:
    return "N/A" if value is None else f"{value:.{digits}f}"


def _render_model_metrics(model: ModelSummary) -> None:
    metrics = model.metrics
    if model.cohort == "benchmark":
        values = [
            ("Normalized ALARM", _format_decimal(metrics["normalized_alarm"]), "NoBOOM's combined event-detection and alarm-quality score. Higher is better."),
            ("ALARM SD", _format_decimal(metrics["normalized_alarm_sd"]), "Sample standard deviation across independent stochastic training runs. Deterministic models and paper aggregates show N/A."),
            ("Fault events caught", _format_percent(metrics["event_recall"]), "Share of labeled fault events detected at least once. Higher is better."),
            ("AAF (ideal 1)", _format_decimal(metrics["alarm_burden"], 2), "Average Alarm Frequency: separate alarm bursts per detected event. Exactly one is ideal."),
            ("EDF (higher)", _format_percent(metrics["early_detection"]), "Early Detection Frequency: share first flagged during phase 1."),
            ("LDF (lower)", _format_percent(metrics["late_detection"]), "Late Detection Frequency: share first flagged only during phase 3."),
        ]
    else:
        values = [
            ("AUPRC", _format_decimal(metrics["auprc"]), "Precision-recall quality across all score thresholds. Higher is better."),
            ("Fault events caught", _format_percent(metrics["event_recall"]), "Share of labeled fault events detected at least once. Higher is better."),
            ("Alert precision", _format_percent(metrics["precision"]), "Share of alerted seconds truly within a fault. Higher is better."),
            ("Point F1", _format_decimal(metrics["f1"]), "Balance of per-second precision and recall. Higher is better."),
            ("Alarm segments / event", _format_decimal(metrics["alarm_burden"], 2), "Separate alarm bursts per detected event. Lower is better."),
            ("False-positive rate", _format_percent(metrics["false_positive_rate"]), "Share of normal seconds incorrectly flagged. Lower is better."),
        ]
    columns = [*st.columns(3), *st.columns(3)]
    for column, (label, value, help_text) in zip(columns, values):
        column.metric(label, value, help=help_text)


def _status_badge(model: ModelSummary) -> str:
    replay = "Replay available" if model.replay_available else "Result only"
    return (
        f'<span class="ps-badge">{model.origin}</span>'
        f'<span class="ps-badge ps-{model.status_tone}">{model.role}</span>'
        f'<span class="ps-badge">{model.result_basis}</span>'
        f'<span class="ps-badge">{replay}</span>'
    )


def _render_model_identity(model: ModelSummary) -> None:
    st.markdown(
        f"""
        <section class="ps-model-header">
          <div><span class="ps-eyebrow">{model.family}</span><h2>{model.name}</h2><p>{model.description}</p></div>
          <div class="ps-badges">{_status_badge(model)}</div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def _comparison_rows(catalog: dict[str, ModelSummary], cohort: str) -> pd.DataFrame:
    rows = []
    for key in FOCAL_MODEL_KEYS:
        model = catalog[key]
        if model.cohort != cohort:
            continue
        metrics = model.metrics
        if cohort == "benchmark":
            rows.append({
                "Detector": model.name,
                "Origin": model.origin,
                "Role": model.role,
                "Result basis": model.result_basis,
                "ALARM (higher)": _format_decimal(metrics["normalized_alarm"]),
                "ALARM SD": _format_decimal(metrics["normalized_alarm_sd"]),
                "Events caught": _format_percent(metrics["event_recall"]),
                "AAF (ideal 1)": _format_decimal(metrics["alarm_burden"], 2),
                "EDF (higher)": _format_percent(metrics["early_detection"]),
                "LDF (lower)": _format_percent(metrics["late_detection"]),
            })
        else:
            rows.append({
                "Detector": model.name,
                "Status": model.status,
                "AUPRC": _format_decimal(metrics["auprc"]),
                "Events caught": _format_percent(metrics["event_recall"]),
                "Precision": _format_percent(metrics["precision"]),
                "Point F1": _format_decimal(metrics["f1"]),
                "Alarm segments/event (lower)": _format_decimal(metrics["alarm_burden"], 2),
                "False-positive rate": _format_percent(metrics["false_positive_rate"]),
                "Median delay": format_duration(metrics["median_delay"]),
            })
    return pd.DataFrame(rows)


def _render_seed_details(catalog: dict[str, ModelSummary], selected_key: str) -> None:
    selected = catalog[selected_key]
    with st.expander("Evaluation details for the selected model"):
        if selected.origin == "NoBOOM paper":
            st.markdown(
                "The NoBOOM paper reports this five-seed mean but does not publish "
                "the five seed values, individual runs, or sample standard deviation."
            )
            return
        if not (REPO_ROOT / "reports/unified_noboom_evaluation.json").exists():
            st.info("The unified benchmark is still running.")
            return
        report = _read_json("reports/unified_noboom_evaluation.json")
        model_result = report["models"][selected_key]
        if not model_result["stochastic_training"]:
            metrics = model_result["metric_summary"]
            st.markdown(
                "This model has no random initialization, sampling, or stochastic "
                "training step. Repeating seed values cannot create independent "
                "runs, so one deterministic result is reported."
            )
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "ALARM": _format_decimal(
                                metrics["normalized_alarm"]["mean"], 4
                            ),
                            "Events caught": _format_percent(
                                metrics["event_recall"]["mean"]
                            ),
                            "AAF": _format_decimal(
                                metrics[
                                    "average_alarm_segments_per_detected_event"
                                ]["mean"],
                                2,
                            ),
                            "EDF": _format_percent(
                                metrics["early_detection_frequency"]["mean"]
                            ),
                            "LDF": _format_percent(
                                metrics["late_detection_frequency"]["mean"]
                            ),
                        }
                    ]
                ),
                hide_index=True,
                width="stretch",
            )
            return
        rows = []
        for run in model_result["seed_runs"]:
            metrics = run["metrics"]
            rows.append(
                {
                    "Seed": run["seed"],
                    "ALARM": _format_decimal(metrics["normalized_alarm"], 4),
                    "Threshold": _format_decimal(run["threshold"], 4),
                    "Best epoch": run.get("training", {}).get("best_epoch", "N/A"),
                    "Events caught": _format_percent(metrics["event_recall"]),
                    "AAF": _format_decimal(
                        metrics["average_alarm_segments_per_detected_event"], 2
                    ),
                    "EDF": _format_percent(
                        metrics["early_detection_frequency"]
                    ),
                    "LDF": _format_percent(
                        metrics["late_detection_frequency"]
                    ),
                }
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def _render_comparison(catalog: dict[str, ModelSummary], selected_key: str) -> None:
    st.subheader("Compare results")
    st.info(
        "Every row uses the same NoBOOM batch-bpw task: 28 nominal training "
        "runs, 63 labeled test runs, the hard-fault target, and the same five "
        "reported metrics. Neural ProcessSentinel rows are measured five-seed "
        "means; deterministic rows are one evaluation; NoBOOM rows are the "
        "paper's five-seed means."
    )
    figure = comparison_figure(catalog, "benchmark", selected_key, FOCAL_MODEL_KEYS)
    st.pyplot(figure, width="stretch")
    plt.close(figure)
    st.dataframe(
        _comparison_rows(catalog, "benchmark"),
        hide_index=True,
        width="stretch",
        height=585,
    )
    _render_seed_details(catalog, selected_key)
    with st.expander("Metric definitions and interpretation"):
        st.markdown(
            """
            **Normalized ALARM:** NoBOOM's combined reward for detecting events early and coherently, with penalties for false, fragmented, early-overflow, and late-overflow alarms. Higher is better.

            **Fault events caught:** Percentage of complete fault episodes detected at least once. Higher is better.

            **AAF (Average Alarm Frequency):** Mean number of separate alarm segments per detected fault event. The ideal is exactly one coherent alarm per event.

            **EDF (Early Detection Frequency):** Among detected events, the share first flagged in phase 1, before the effect is visible to the operator. The ideal is 100%.

            **LDF (Late Detection Frequency):** Among detected events, the share first flagged only in phase 3, after the fault cause has been removed. The ideal is 0%.

            **ALARM SD:** Run-to-run variation from stochastic training. It is N/A for deterministic models and for NoBOOM rows because the paper did not publish per-seed values.
            """
        )


def _render_metric_definitions() -> None:
    st.markdown("### 4. Evaluation metrics")
    st.markdown(
        "All event metrics use NoBOOM's three fault phases. Phase 1 is the early "
        "cause/injection period, phase 2 is the observable effect, and phase 3 is "
        "recovery after intervention."
    )
    st.latex(
        r"\mathrm{Event\ Recall}=\frac{N_{\mathrm{detected\ events}}}{N_{\mathrm{fault\ events}}}"
        r"\qquad"
        r"\mathrm{AAF}=\frac{N_{\mathrm{alarm\ segments\ in\ detected\ events}}}{N_{\mathrm{detected\ events}}}"
    )
    st.latex(
        r"\mathrm{EDF}=\frac{N_{\mathrm{first\ detections\ in\ phase\ 1}}}{N_{\mathrm{detected\ events}}}"
        r"\qquad"
        r"\mathrm{LDF}=\frac{N_{\mathrm{first\ detections\ in\ phase\ 3}}}{N_{\mathrm{detected\ events}}}"
    )
    st.latex(
        r"\mathrm{Normalized\ ALARM}=\frac{A(\hat{y},y)}{A(y,y)}"
        r"\qquad"
        r"\mathrm{AUPRC}=\int_0^1 \mathrm{Precision}(r)\,dr"
    )
    rows = [
        ("Normalized ALARM", "1", "Composite event score rewarding early coherent detections and penalizing false, fragmented, and overflowing alarms."),
        ("Event recall", "1", "Fraction of complete fault events detected at least once."),
        ("AAF", "1", "Average Alarm Frequency. One coherent alarm segment per detected event is ideal."),
        ("EDF", "1", "Fraction of detected events first flagged in phase 1."),
        ("LDF", "0", "Fraction of detected events first flagged only in phase 3."),
        ("AUPRC", "1", "Threshold-free precision-recall ranking quality for imbalanced anomaly labels."),
        ("Point F1", "1", "Harmonic mean of per-second precision and recall at the selected threshold."),
        ("False-positive rate", "0", "Fraction of nominal seconds incorrectly flagged."),
        ("Detection delay", "0 s", "Seconds from the start of a fault event to its first alarm."),
    ]
    st.dataframe(
        pd.DataFrame(rows, columns=["Metric", "Ideal", "Interpretation"]),
        hide_index=True,
        width="stretch",
    )


def _render_alarm_signal_explanation() -> None:
    report = _read_json("reports/noboom_balanced_refinement.json")
    threshold = float(report["ensemble"]["threshold"])
    policy = report["selected"]["policy"]
    onset = threshold * float(policy["onset_threshold_multiplier"])
    release = onset * float(policy["release_threshold_ratio"])
    st.markdown("### 8. Raw score versus controlled alarm")
    st.markdown(
        f"""
        **Raw threshold** marks each second whose anomaly score is at least the
        selected score cutoff (`{threshold:.3f}`). It exposes every direct score
        crossing and can fragment one fault into many short warnings.

        **Controlled alarm** applies a causal state machine. For the retained
        flagship, onset uses `{onset:.3f}`, requires `{policy['persistence_hits']}`
        hits within `{policy['persistence_window']}` seconds, releases below
        `{release:.3f}`, remains active for at least `{policy['minimum_alarm_steps']}`
        second, and then suppresses retriggering for `{policy['cooldown_steps']}`
        seconds. Because its onset is lower but persistent, it can detect sustained
        moderate evidence that never crosses the raw cutoff while rejecting isolated
        spikes.

        A fault label can therefore remain present while the controlled alarm is
        clear: the model may have missed the event, its evidence may have fallen
        below release, or the controller may be in cooldown. The selected profile
        detects 19 of 77 test events, so some replayed faults are genuine misses.
        """
    )


def _render_component_ablation() -> None:
    path = REPO_ROOT / "reports/noboom_component_ablation.json"
    if not path.exists():
        return
    report = _read_json("reports/noboom_component_ablation.json")
    st.markdown("### 7. Component ablation")
    st.markdown(
        "This study holds the 28 nominal training files, the same 63 NoBOOM BPW "
        "test files, labels, score threshold, and controller settings fixed. It "
        "sets the level or rate branch to zero on the original fusion scale, or "
        "removes the alarm-control stage, rather than "
        "merely changing hyperparameters."
    )
    rows = []
    for values in report["variants"].values():
        metrics = values["metrics"]
        rows.append(
            {
                "Variant": values["label"],
                "Level": "Yes" if values["level_branch"] else "No",
                "Rate": "Yes" if values["rate_branch"] else "No",
                "Control": "Yes" if values["alarm_control"] else "No",
                "ALARM": _format_decimal(metrics["normalized_alarm"], 4),
                "Events caught": _format_percent(metrics["event_recall"]),
                "AAF": _format_decimal(
                    metrics["average_alarm_segments_per_detected_event"], 2
                ),
                "EDF": _format_percent(metrics["early_detection_frequency"]),
                "LDF": _format_percent(metrics["late_detection_frequency"]),
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(
        "The full controlled model has the strongest ALARM. Zeroing either branch "
        "prevents the fixed deployed threshold from being crossed; removing alarm "
        "control lowers ALARM and increases fragmentation."
    )


def _render_overview(catalog: dict[str, ModelSummary]) -> None:
    st.markdown(
        """
        <article class="ps-report-header">
          <span class="ps-eyebrow">ECE 387 applied machine learning project report</span>
          <h2>Early anomaly detection in multivariate batch-distillation data</h2>
          <p><strong>Abstract.</strong> ProcessSentinel analyzes 18 temperature,
          pressure, flow, and level signals recorded once per second from a real
          laboratory process. Statistical, reconstruction, recurrent, convolutional,
          and attention-based detectors are evaluated under one published benchmark
          protocol, then converted into causal operator alarms.</p>
        </article>
        """,
        unsafe_allow_html=True,
    )
    summary = st.columns(4)
    summary[0].metric("Recorded batches", "91")
    summary[1].metric("Sensor channels", "18")
    summary[2].metric("Observations", "585,156")
    summary[3].metric("Test fault events", "77")

    st.markdown("### 1. Research benchmark")
    st.markdown(
        """
        **NoBOOM is a dataset collection and evaluation benchmark, not a model.**
        Wagner et al. introduced six real chemical-process datasets in the NeurIPS
        2025 Datasets and Benchmarks track. This project uses their `batch bpw`
        process: batch distillation of 1-butanol, 2-propanol, and water.

        **Shared evaluation cohort.** Every ProcessSentinel benchmark result uses
        the same public BPW roles evaluated in the NoBOOM paper: all 28 nominal
        training runs and all 63 labeled test runs, containing 77 hard-fault events.
        Neural models split only the nominal training runs for early stopping; the
        63-run test cohort and phased fault labels remain unchanged. The paper's
        unpublished runner details and seeds are not claimed as reproduced.

        [NoBOOM paper (NeurIPS 2025)](https://neurips.cc/virtual/2025/loc/san-diego/poster/121442)
        · [Official code](https://github.com/wagner-d/noboom)
        """
    )

    st.markdown("### 2. Benchmark context")
    noboom_architecture, our_architecture = st.columns(2)
    with noboom_architecture:
        st.markdown("#### NoBOOM winner: threshold detector")
        st.markdown(
            "For each sensor, it uses a rolling window to estimate the recent "
            "mean and standard deviation. A reading earns anomaly evidence when "
            "it exceeds that moving boundary. The largest sensor exceedance is "
            "the score, and a selected score cutoff turns it into an alarm."
        )
    with our_architecture:
        st.markdown("#### Our flagship: dual-scale detector")
        st.markdown(
            "It runs two threshold-style branches in parallel. A slow branch "
            "detects sustained level shifts; a fast branch detects abrupt rates "
            "of change. Their nominal rarity scores are fused, then persistence, "
            "release, and cooldown rules produce a stable alarm."
        )
    st.caption(
        "NoBOOM's winner asks one question at one time scale. Our flagship asks "
        "two complementary questions at slow and fast time scales."
    )

    st.markdown("#### Models evaluated by NoBOOM")
    paper_rows = []
    for key in PAPER_MODEL_KEYS:
        model = catalog[key]
        paper_rows.append(
            {
                "Paper model": model.name.replace("NoBOOM paper: ", ""),
                "Approach": model.family,
                "What it detects": model.description,
                "Reported ALARM": _format_decimal(model.metrics["normalized_alarm"]),
                "Reported events caught": _format_percent(model.metrics["event_recall"]),
            }
        )
    st.dataframe(pd.DataFrame(paper_rows), hide_index=True, width="stretch")

    if not all(
        catalog[key].cohort == "benchmark" and catalog[key].metrics["normalized_alarm"] is not None
        for key in FOCAL_MODEL_KEYS
    ):
        st.info(
            "The unified benchmark is currently running. This page will "
            "show the single 28-train / 63-test comparison when it completes."
        )
        return

    st.markdown("### 3. ProcessSentinel models")
    built_rows = []
    for key in (*COURSE_MODEL_KEYS, "balanced_ensemble"):
        model = catalog[key]
        built_rows.append(
            {
                "Model": (
                    "Dual-scale statistical detector"
                    if key == "balanced_ensemble"
                    else model.name
                ),
                "Architecture": model.family,
            }
        )
    st.dataframe(pd.DataFrame(built_rows), hide_index=True, width="stretch")
    st.caption(
        "Shared protocol: 28 official nominal BPW training runs and the same 63 "
        "official labeled BPW test runs used by NoBOOM. DAE, Transformer, LSTM, "
        "and TCN reserve the final 25% of each nominal training run for early "
        "stopping; deterministic models fit all nominal training observations."
    )

    architecture_rows = [
        ("Sensor z-score", "Train-only per-sensor mean and scale", "Maximum absolute standardized sensor deviation"),
        ("PCA reconstruction", "Linear principal-component subspace", "Squared reconstruction residual (SPE / Q statistic)"),
        ("Denoising autoencoder", "Symmetric MLP with latent bottleneck, masking, and Gaussian corruption", "Mean squared reconstruction error"),
        ("Causal Transformer", "30-second context, positional embeddings, self-attention, residual prediction", "One-step multivariate prediction error"),
        ("Stacked LSTM", "30- and 20-unit recurrent layers over a 50-second context", "Three-step joint forecast residual"),
        ("Dilated causal TCN", "Five causal 1D convolution layers with dilations 1, 2, 4, 8, 16", "Three-step joint forecast residual"),
        ("Dual-scale detector", "Nominal-rank level and first-difference branches with causal control", "Fused rarity evidence and controlled alarm state"),
    ]
    st.dataframe(
        pd.DataFrame(
            architecture_rows,
            columns=["Model", "Architecture", "Anomaly evidence"],
        ),
        hide_index=True,
        width="stretch",
    )

    _render_metric_definitions()

    st.markdown("### 5. Unified results")
    benchmark_rows = []
    for key in FOCAL_MODEL_KEYS:
        model = catalog[key]
        benchmark_rows.append(
            {
                "Origin": model.origin,
                "Method": model.name,
                "Role": model.role,
                "Result basis": model.result_basis,
                "ALARM (higher)": _format_decimal(model.metrics["normalized_alarm"]),
                "ALARM SD": _format_decimal(model.metrics["normalized_alarm_sd"]),
                "Events caught": _format_percent(model.metrics["event_recall"]),
                "AAF (ideal 1)": _format_decimal(
                    model.metrics["alarm_burden"], 2
                ),
                "EDF (higher)": _format_percent(model.metrics["early_detection"]),
                "LDF (lower)": _format_percent(model.metrics["late_detection"]),
            }
        )
    st.dataframe(
        pd.DataFrame(benchmark_rows), hide_index=True, width="stretch", height=470
    )
    measured_models = [
        catalog[key] for key in (*DUAL_SCALE_MODEL_KEYS, *COURSE_MODEL_KEYS)
    ]
    best_measured = max(
        measured_models, key=lambda model: model.metrics["normalized_alarm"]
    )
    best_paper = max(
        (catalog[key] for key in PAPER_MODEL_KEYS),
        key=lambda model: model.metrics["normalized_alarm"],
    )
    st.markdown("#### Published comparison")
    st.markdown(
        f"**{best_measured.name}** has the highest measured ProcessSentinel "
        f"ALARM (`{best_measured.metrics['normalized_alarm']:.3f}`). "
        f"The strongest NoBOOM paper result is **{best_paper.name}** at "
        f"`{best_paper.metrics['normalized_alarm']:.3f}`. The paper publishes only "
        "its aggregate means, so its seed-level SD is unavailable."
    )
    flagship = catalog["balanced_ensemble"].metrics
    st.markdown(
        "The retained dual-scale profile is favorable to the strongest "
        "paper-reported BPW value for every reported metric: "
        f"ALARM `{flagship['normalized_alarm']:.4f}` vs `0.1500`, event recall "
        f"`{flagship['event_recall']:.4f}` vs `0.1800`, AAF "
        f"`{flagship['alarm_burden']:.2f}` vs `1.20`, EDF "
        f"`{flagship['early_detection']:.4f}` vs `0.2200`, and LDF "
        f"`{flagship['late_detection']:.4f}` vs `0.2600`. This is a "
        "reported-value comparison on the same released BPW files and metric "
        "definitions; unpublished paper seeds and runner details remain a limitation."
    )

    st.markdown("### 6. Dual-scale flagship architecture")
    architecture_steps = st.columns(4)
    architecture_steps[0].markdown(
        "**1. Slow evidence**\n\nA level branch asks whether a sensor has moved unusually far from its recent baseline."
    )
    architecture_steps[1].markdown(
        "**2. Fast evidence**\n\nA first-difference branch asks whether a sensor is changing unusually quickly."
    )
    architecture_steps[2].markdown(
        "**3. Fuse the branches**\n\nEach score becomes nominal rarity evidence so the two time scales can be combined fairly."
    )
    architecture_steps[3].markdown(
        "**4. Stabilize the alarm**\n\nPersistence, release, minimum-duration, and cooldown logic suppress fragmented warnings."
    )
    _render_component_ablation()
    _render_alarm_signal_explanation()

    st.markdown("### 9. References")
    st.markdown(
        """
        1. Wagner, D., Hartung, F., Arweiler, J., et al. (2025).
           *NoBOOM: Chemical Process Datasets for Industrial Anomaly Detection*.
           39th Conference on Neural Information Processing Systems, Datasets and
           Benchmarks Track. [Conference page](https://neurips.cc/virtual/2025/loc/san-diego/poster/121442).
        2. Wagner et al. Official NoBOOM implementation and metric definitions.
           [GitHub repository](https://github.com/wagner-d/noboom).
        """
    )


def _next_event_position(labels: np.ndarray, cursor: int, direction: int) -> int:
    starts = [start for start, _ in contiguous_segments(np.asarray(labels) > 0)]
    if not starts:
        return cursor
    if direction > 0:
        return next((value for value in starts if value > cursor), starts[-1])
    return next((value for value in reversed(starts) if value < cursor), starts[0])


def _render_replay(model: ModelSummary) -> None:
    st.subheader("Replay a process run")
    if not model.replay_available:
        st.warning(f"Interactive replay is not available for this result. {model.replay_note or 'No retained checkpoint is available.'}")
        st.caption(f"Evidence source: {model.source}")
        return
    if model.cohort == "benchmark":
        _, run_map, _ = _benchmark_runs()
    else:
        _, run_map, _, _ = _project_runs()
    scenarios = scenario_options(run_map)
    labels_by_path = {item["path"]: item["label"] for item in scenarios}
    controls = st.columns([1.4, 1.0])
    with controls[0]:
        relative_path = st.selectbox(
            "Scenario",
            [item["path"] for item in scenarios],
            format_func=labels_by_path.get,
            help="One scenario is one complete experimental batch. Test condition identifies the process recipe and starting setup.",
        )
    with controls[1]:
        if model.key in DUAL_SCALE_MODEL_KEYS:
            alarm_view = st.segmented_control(
                "Alarm signal",
                ["Controlled alarm", "Raw threshold"],
                default="Controlled alarm",
                help="Controlled alarm includes persistence and cooldown. Raw threshold shows every score crossing.",
            )
        else:
            alarm_view = "Raw threshold"
            st.caption("This model uses its selected score threshold directly.")
    result = _score_benchmark(model.key, relative_path) if model.cohort == "benchmark" else _score_project(model.key, relative_path)
    run = result["run"]
    alerts = result["alerts"] if alarm_view == "Controlled alarm" else result["raw_alerts"]
    if model.key in DUAL_SCALE_MODEL_KEYS:
        policy = _read_json("reports/noboom_balanced_refinement.json")["selected"]["policy"]
        if alarm_view == "Controlled alarm":
            st.caption(
                "Controlled alarm: persistent score evidence starts a stateful warning; "
                f"release hysteresis and a {policy['cooldown_steps']}-second cooldown "
                "can leave the alarm clear while a fault label is still present."
            )
        else:
            st.caption(
                "Raw threshold: every second at or above the selected score cutoff is "
                "shown directly, without persistence, hysteresis, or cooldown."
            )
    active_key = f"{model.key}|{relative_path}|{alarm_view}"
    if st.session_state.get("active_replay") != active_key:
        events = contiguous_segments(run.labels > 0)
        st.session_state.replay_cursor = max(0, events[0][0] - 60) if events else 0
        st.session_state.active_replay = active_key

    navigation = st.columns(4)
    with navigation[0]:
        if st.button("-30 s", icon=":material/replay_30:", width="stretch"):
            st.session_state.replay_cursor = max(0, st.session_state.replay_cursor - 30)
    with navigation[1]:
        if st.button("+30 s", icon=":material/forward_30:", width="stretch"):
            st.session_state.replay_cursor = min(len(run.labels) - 1, st.session_state.replay_cursor + 30)
    with navigation[2]:
        if st.button("Prev. fault", icon=":material/skip_previous:", width="stretch"):
            st.session_state.replay_cursor = _next_event_position(run.labels, st.session_state.replay_cursor, -1)
    with navigation[3]:
        if st.button("Next fault", icon=":material/skip_next:", width="stretch"):
            st.session_state.replay_cursor = _next_event_position(run.labels, st.session_state.replay_cursor, 1)
    window_mode = st.segmented_control(
        "Timeline range",
        ["Around current time", "Full scenario"],
        default="Around current time",
        label_visibility="collapsed",
    )
    cursor = int(st.slider("Replay position (seconds)", 0, len(run.labels) - 1, key="replay_cursor", help="One observation is recorded each second."))
    x_limits = (max(0, cursor - 300), min(len(run.labels) - 1, cursor + 300)) if window_mode == "Around current time" else None

    verdict = current_verdict(run.labels, alerts, cursor, result["warmup"])
    st.markdown(
        f"""
        <section class="ps-verdict ps-verdict-{verdict['tone']}">
          <div><span>Current verdict at {format_duration(cursor)}</span><strong>{verdict['title']}</strong></div>
          <p>{verdict['detail']}</p>
        </section>
        """,
        unsafe_allow_html=True,
    )
    evidence = top_contributions(result["contributions"], result["feature_names"], cursor, limit=5)
    phase = int(run.labels[cursor])
    ratio = result["scores"][cursor] / max(result["threshold"], 1e-12)
    summary_columns = st.columns(4)
    summary_columns[0].metric("Ground truth", {0: "Normal", 1: "Early fault", 2: "Active fault", 3: "Recovery"}[phase])
    summary_columns[1].metric("Alarm", "ACTIVE" if alerts[cursor] else "Clear")
    if cursor < result["warmup"]:
        summary_columns[2].metric(
            "Score vs cutoff",
            "Warmup",
            f"{result['warmup'] - cursor} seconds until scoring",
            delta_color="off",
        )
    else:
        summary_columns[2].metric(
            "Score vs cutoff",
            threshold_status(ratio),
            "Raw threshold crossed" if ratio >= 1 else "No raw threshold crossing",
            delta_color="inverse" if ratio >= 1 else "normal",
            help=(
                "Each model produces an anomaly score. The alert threshold is the "
                "model-specific boundary above which that raw score is considered anomalous."
            ),
        )
    summary_columns[3].metric("Top sensor", "Warmup" if cursor < result["warmup"] else friendly_sensor_name(evidence[0]["sensor"]))

    run_summary = summarize_run(run.labels, alerts)
    run_columns = st.columns(4)
    run_columns[0].metric("Fault events", run_summary["events"])
    run_columns[1].metric("Detected", run_summary["detected"])
    run_columns[2].metric("Missed", run_summary["missed"])
    run_columns[3].metric("False alarms", run_summary["false_alarm_segments"])

    timeline = status_timeline_figure(run.labels, alerts, cursor, x_limits)
    st.pyplot(timeline, width="stretch")
    plt.close(timeline)
    score_plot = score_figure(result["scores"], result["threshold"], cursor, x_limits)
    st.pyplot(score_plot, width="stretch")
    plt.close(score_plot)

    detail_columns = st.columns([1.35, 1.0])
    with detail_columns[0]:
        selected_features = run.features[
            :,
            [run.feature_names.index(name) for name in result["feature_names"]],
        ]
        sensor_plot = sensor_figure(
            selected_features,
            result["contributions"],
            result["feature_names"],
            cursor,
            x_limits,
        )
        st.pyplot(sensor_plot, width="stretch")
        plt.close(sensor_plot)
    with detail_columns[1]:
        st.markdown("#### Sensor evidence at the cursor")
        evidence_table = pd.DataFrame([{"Sensor": friendly_sensor_name(row["sensor"]), "Evidence": f"{row['contribution']:.3f}", "Share": f"{100 * row['share']:.1f}%"} for row in evidence])
        st.dataframe(evidence_table, hide_index=True, width="stretch")
        st.caption("Sensor evidence identifies signals contributing to the score; it does not prove physical root cause.")

    st.markdown("#### Fault-event outcomes")
    outcomes = event_outcomes(run.labels, alerts)
    if outcomes:
        st.dataframe(pd.DataFrame(outcomes), hide_index=True, width="stretch")
    else:
        st.success("This is a normal scenario with no labeled hard-fault event.")
    with st.expander("Technical scenario details"):
        st.markdown(
            f"""
            - **Test condition:** `{run.operating_point}` identifies the recipe and starting process setup used for this batch.
            - **Source file:** `{run.path.name}`
            - **Observations:** `{len(run.labels):,}` at one-second intervals
            - **Model threshold:** `{result['threshold']:.6g}`
            - **Threshold interpretation:** a raw model score at or above this
              value counts as a threshold crossing. The operational alarm may also
              require persistence and apply cooldown.
            - **Warmup:** `{result['warmup']}` seconds
            - **Evidence source:** `{model.source}`
            """
        )


st.set_page_config(page_title="ProcessSentinel", page_icon=":material/monitor_heart:", layout="wide", initial_sidebar_state="collapsed")
st.markdown(
    """
    <style>
      :root {color-scheme:dark;}
      .block-container {max-width:1380px; padding-top:1rem; padding-bottom:3rem;}
      h1,h2,h3,h4 {letter-spacing:0 !important; color:#F0F4F8;} h1{font-size:1.65rem !important;} h2{font-size:1.3rem !important;} h3{font-size:1.08rem !important;}
      p,li {line-height:1.6;}
      a {color:#7DCBC4 !important;}
      [data-testid="stHeader"] {background:rgba(14,17,22,.94);}
      [data-testid="stToolbar"] {visibility:hidden;}
      [data-testid="stMetric"] {border-left:3px solid #5FB3B3; padding:.3rem .7rem; min-height:84px;}
      [data-testid="stMetricLabel"] {font-size:.75rem; color:#9DA9B5;} [data-testid="stMetricValue"] {font-size:1.3rem; line-height:1.2;} [data-testid="stMetricValue"]>div {white-space:normal; overflow-wrap:anywhere;}
      [data-testid="stDataFrame"] {border:1px solid #303A46; border-radius:6px; overflow:hidden;} button{border-radius:6px !important;}
      .ps-brand{display:flex;align-items:flex-end;justify-content:space-between;gap:1rem;padding:.1rem 0 .8rem;border-bottom:1px solid #303A46;margin-bottom:.8rem}.ps-brand h1{margin:0;font-size:1.7rem}.ps-brand p{margin:.2rem 0 0;color:#9DA9B5;font-size:.88rem}.ps-brand-status{font-size:.75rem;color:#7DCBC4;font-weight:700;text-transform:uppercase}
      .ps-report-header{padding:1.1rem 0 1rem;border-bottom:1px solid #303A46;margin-bottom:1.1rem}.ps-report-header h2{max-width:940px;margin:.3rem 0 .55rem;font-family:Georgia,"Times New Roman",serif;font-size:1.65rem !important}.ps-report-header p{max-width:980px;margin:0;color:#B8C2CC;line-height:1.7}
      .ps-model-header{display:flex;align-items:flex-start;justify-content:space-between;gap:1.2rem;padding:.9rem 0;border-top:1px solid #303A46;border-bottom:1px solid #303A46;margin:.2rem 0 1rem}.ps-model-header h2{margin:.12rem 0 .22rem}.ps-model-header p{margin:0;color:#B8C2CC;max-width:800px;font-size:.88rem}.ps-eyebrow{font-size:.7rem;color:#9DA9B5;text-transform:uppercase;font-weight:700}.ps-badges{display:flex;flex-wrap:wrap;justify-content:flex-end;gap:.35rem}.ps-badge{display:inline-flex;align-items:center;min-height:26px;padding:0 .55rem;border:1px solid #3A4654;border-radius:5px;color:#D6DEE6;background:#171C23;font-size:.7rem;font-weight:600}.ps-success{color:#A7E3C1;background:#153426;border-color:#2C6B4A}.ps-info{color:#A7D4EE;background:#152B3A;border-color:#315F79}.ps-warning{color:#F1CF8B;background:#382B13;border-color:#745A24}
      .ps-verdict{display:flex;align-items:center;justify-content:space-between;gap:1rem;padding:.8rem 1rem;border:1px solid #3A4654;border-left-width:5px;border-radius:6px;margin:.8rem 0;background:#171C23}.ps-verdict span{display:block;color:#9DA9B5;font-size:.7rem;text-transform:uppercase;font-weight:700}.ps-verdict strong{display:block;margin-top:.1rem;font-size:1rem}.ps-verdict p{margin:0;color:#C8D1DA;font-size:.85rem;text-align:right}.ps-verdict-success{border-left-color:#58B881;background:#112A20}.ps-verdict-warning{border-left-color:#D9A441;background:#302512}.ps-verdict-danger{border-left-color:#D76A5B;background:#321917}.ps-verdict-neutral{border-left-color:#758292}
      div[data-testid="stTabs"] button{font-size:.82rem}
      @media(max-width:800px){.block-container{padding-left:.75rem;padding-right:.75rem}.ps-brand,.ps-model-header,.ps-verdict{align-items:flex-start;flex-direction:column}.ps-badges{justify-content:flex-start}.ps-verdict p{text-align:left}}
    </style>
    """,
    unsafe_allow_html=True,
)
st.markdown("""<header class="ps-brand"><div><h1>ProcessSentinel</h1><p>Early warning for industrial process faults</p></div><span class="ps-brand-status">Model evidence dashboard</span></header>""", unsafe_allow_html=True)

unified_report_path = REPO_ROOT / "reports/unified_noboom_evaluation.json"
unified_report_revision = (
    unified_report_path.stat().st_mtime_ns if unified_report_path.exists() else None
)
catalog = _catalog(unified_report_revision)
workspace = st.segmented_control(
    "Workspace",
    ["Project overview", "Compare results", "Replay a process run"],
    default="Project overview",
    help="Start with the overview, compare whole-dataset results, or replay one recorded batch.",
)
if workspace == "Project overview":
    _render_overview(catalog)
else:
    model_keys = list(FOCAL_MODEL_KEYS)
    selected_key = st.selectbox(
        "Detector",
        model_keys,
        format_func=lambda key: catalog[key].name,
        help="The catalog labels original NoBOOM paper results separately from models and extensions built in ProcessSentinel.",
    )
    selected_model = catalog[selected_key]
    _render_model_identity(selected_model)
    _render_model_metrics(selected_model)
    st.caption(
        f"Metric basis: {selected_model.cohort_label}. Evidence: {selected_model.source}."
    )
    if workspace == "Replay a process run":
        _render_replay(selected_model)
    else:
        _render_comparison(catalog, selected_key)
