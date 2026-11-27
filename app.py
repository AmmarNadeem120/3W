"""Interactive replay for the balanced NoBOOM winner and legacy model study."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from process_sentinel.data import (
    discover_experiment_files,
    load_run,
    load_split_manifest,
    partition_paths,
)
from process_sentinel.data.runs import split_name
from process_sentinel.evaluation import AlarmPolicy, apply_alarm_policy
from process_sentinel.experiments.score_calibration import load_completed_detectors
from process_sentinel.models import (
    MultiScaleNoBoomDetector,
    parse_moving_mean_config,
)
from process_sentinel.replay import (
    PHASE_NAMES,
    active_segments,
    normalized_sensor_traces,
    replay_event_rows,
    top_contributions,
)


REPO_ROOT = Path(__file__).resolve().parent
DATASET_ROOT = (
    REPO_ROOT
    / "data/raw/noboom-v1.0.0/batch_dist_ternary_1_butanol_2_propanol_water"
)
MANIFEST_PATH = REPO_ROOT / "configs/splits/bpw_v1.json"
BALANCED_REPORT_PATH = REPO_ROOT / "reports/noboom_balanced_refinement.json"
LEGACY_MODEL_PATHS = {
    "zscore": "models/zscore_baseline.json",
    "pca": "models/pca_baseline.json",
    "autoencoder": "models/denoising_autoencoder.json",
    "transformer": "models/causal_transformer.pt",
    "sequence": "models/sequence_predictor.pt",
}
COLORS = {
    "ink": "#17202A",
    "blue": "#2F6690",
    "teal": "#2A9D8F",
    "red": "#C44536",
    "amber": "#E9C46A",
    "purple": "#7A5195",
}


@st.cache_resource(show_spinner="Loading the balanced NoBOOM detector...")
def _balanced_resources():
    report = json.loads(BALANCED_REPORT_PATH.read_text(encoding="utf-8"))
    target_label = report["target_label"]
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

    ensemble = report["ensemble"]
    detector = MultiScaleNoBoomDetector(
        schema,
        parse_moving_mean_config(ensemble["level_detector"]),
        parse_moving_mean_config(ensemble["difference_detector"]),
        fusion=ensemble["fusion"],
    ).fit([run.features for run in nominal_runs])
    policy = AlarmPolicy(**report["selected"]["policy"])
    run_map = {
        run.path.relative_to(DATASET_ROOT).as_posix(): run for run in test_runs
    }
    return detector, policy, run_map, report


@st.cache_resource(show_spinner="Loading comparison model artifacts...")
def _legacy_resources():
    manifest = load_split_manifest(MANIFEST_PATH)
    paths = partition_paths(DATASET_ROOT, manifest, "development_test")
    runs = [load_run(path, manifest["target_label"]) for path in paths]
    fit_runs = [
        load_run(path, manifest["target_label"], runs[0].feature_names)
        for path in partition_paths(DATASET_ROOT, manifest, "fit_normal")
    ]
    detectors = load_completed_detectors(
        REPO_ROOT,
        {"models": LEGACY_MODEL_PATHS},
        manifest,
        manifest["target_label"],
        runs[0].feature_names,
        fit_runs,
    )
    alarm = json.loads((REPO_ROOT / "reports/alarm_control.json").read_text())
    policies = {
        name: AlarmPolicy(**alarm["models"][name]["final_policy"])
        for name in detectors
    }
    run_map = {run.path.relative_to(DATASET_ROOT).as_posix(): run for run in runs}
    return manifest, detectors, policies, run_map


@st.cache_data(show_spinner="Scoring the benchmark run...")
def _score_balanced_run(relative_path: str):
    detector, policy, run_map, report = _balanced_resources()
    run = run_map[relative_path]
    threshold = float(report["ensemble"]["threshold"])
    aligned_scores = detector.aligned_score(run.features)
    contributions = detector.feature_scores(run.features)
    raw_aligned = aligned_scores > threshold
    controlled_aligned = apply_alarm_policy(aligned_scores, threshold, policy)
    scores = np.pad(
        aligned_scores, (detector.common_warmup, 0), constant_values=0.0
    )
    raw_alerts = np.pad(
        raw_aligned, (detector.common_warmup, 0), constant_values=False
    )
    controlled_alerts = np.pad(
        controlled_aligned,
        (detector.common_warmup, 0),
        constant_values=False,
    )
    return scores, contributions, raw_alerts, controlled_alerts


@st.cache_data(show_spinner="Scoring the comparison run...")
def _score_legacy_run(model_name: str, relative_path: str):
    _, detectors, policies, run_map = _legacy_resources()
    run = run_map[relative_path]
    detector = detectors[model_name]["detector"]
    threshold = float(detectors[model_name]["threshold"])
    scores = detector.score(run.features)
    contributions = detector.feature_scores(run.features)
    raw_alerts = scores >= threshold
    controlled_alerts = apply_alarm_policy(
        scores, threshold, policies[model_name]
    )
    return scores, contributions, raw_alerts, controlled_alerts


def _timeline_figure(
    run,
    model_name: str,
    scores: np.ndarray,
    contributions: np.ndarray,
    alerts: np.ndarray,
    cursor: int,
    threshold: float,
    sensor_names: tuple[str, ...],
    viewport: str,
):
    seconds = np.arange(len(scores))
    traces = normalized_sensor_traces(run.features)
    name_to_index = {name: index for index, name in enumerate(run.feature_names)}
    cursor_evidence = contributions[cursor]
    if np.any(cursor_evidence > 0):
        ranked = np.argsort(cursor_evidence)[::-1][:5]
    else:
        ranked = np.argsort(np.max(contributions, axis=0))[::-1][:5]
    selected_names = [sensor_names[int(index)] for index in ranked]

    fig, axes = plt.subplots(
        2, 1, figsize=(13, 7), sharex=True, height_ratios=[1.35, 1.0]
    )
    phase_colors = {1: COLORS["amber"], 2: COLORS["red"], 3: COLORS["purple"]}
    for phase, color in phase_colors.items():
        for start, end in active_segments(run.labels == phase):
            for axis in axes:
                axis.axvspan(start, end, color=color, alpha=0.12, linewidth=0)
    for start, end in active_segments(alerts):
        for axis in axes:
            axis.axvspan(start, end, color=COLORS["teal"], alpha=0.09, linewidth=0)
    for name in selected_names:
        axes[0].plot(
            seconds, traces[:, name_to_index[name]], linewidth=1.0, label=name
        )
    axes[0].set_title(
        f"{run.operating_point} / {run.path.name}", loc="left", fontsize=12
    )
    axes[0].set_ylabel("Robust sensor scale")
    axes[0].legend(ncol=5, fontsize=8, loc="upper right")
    axes[0].grid(alpha=0.18)
    axes[1].plot(seconds, scores / threshold, color=COLORS["blue"], linewidth=1.0)
    axes[1].axhline(1.0, color=COLORS["red"], linestyle="--", linewidth=1.0)
    axes[1].set_ylabel(f"{model_name} score / threshold")
    axes[1].set_xlabel("Elapsed seconds")
    axes[1].grid(alpha=0.18)
    for axis in axes:
        axis.axvline(cursor, color=COLORS["ink"], linewidth=1.1)
    if viewport == "Local window":
        axes[1].set_xlim(max(0, cursor - 300), min(len(scores) - 1, cursor + 300))
    fig.patch.set_facecolor("white")
    return fig


st.set_page_config(
    page_title="ProcessSentinel Replay",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.markdown(
    """
    <style>
    .block-container {padding-top: 1.2rem; padding-bottom: 2rem;}
    h1 {font-size: 1.65rem !important; letter-spacing: 0 !important;}
    h2, h3 {letter-spacing: 0 !important;}
    [data-testid="stMetric"] {border-left: 3px solid #2F6690; padding-left: 0.75rem;}
    [data-testid="stMetricValue"] {font-size: 1.35rem; line-height: 1.25;}
    [data-testid="stMetricValue"] > div {white-space: normal; overflow-wrap: anywhere;}
    [data-testid="stSidebar"] {border-right: 1px solid #D9DEE3;}
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.subheader("Replay Controls")
    study = st.radio(
        "Study", ["NoBOOM winner", "Model comparison"], horizontal=True
    )
    if study == "NoBOOM winner":
        detector, policy, run_map, balanced_report = _balanced_resources()
        manifest = None
        detectors = None
        model_name = "Balanced ensemble"
        threshold = float(balanced_report["ensemble"]["threshold"])
        warmup_steps = detector.common_warmup
    else:
        manifest, detectors, policies, run_map = _legacy_resources()
        detector = None
        balanced_report = None
        warmup_steps = 0

    run_paths = sorted(run_map)
    operating_points = sorted({run_map[path].operating_point for path in run_paths})
    operating_point = st.selectbox("Operating point", operating_points)
    matching = [
        path for path in run_paths if run_map[path].operating_point == operating_point
    ]
    relative_path = st.selectbox(
        "Process run", matching, format_func=lambda value: Path(value).name
    )
    if study == "Model comparison":
        model_name = st.selectbox(
            "Detector",
            list(detectors),
            format_func=lambda value: value.replace("_", " ").title(),
        )
    alarm_view = st.radio("Alarm view", ["Controlled", "Raw"], horizontal=True)
    viewport = st.radio("Timeline", ["Full run", "Local window"], horizontal=True)

run = run_map[relative_path]
if study == "NoBOOM winner":
    scores, contributions, raw_alerts, controlled_alerts = _score_balanced_run(
        relative_path
    )
else:
    scores, contributions, raw_alerts, controlled_alerts = _score_legacy_run(
        model_name, relative_path
    )
    threshold = float(detectors[model_name]["threshold"])
    detector = detectors[model_name]["detector"]
alerts = controlled_alerts if alarm_view == "Controlled" else raw_alerts

active_key = f"{study}|{relative_path}|{model_name}"
if "cursor" not in st.session_state or st.session_state.get("active_run") != active_key:
    st.session_state.cursor = 0
    st.session_state.active_run = active_key

with st.sidebar:
    st.subheader("Replay Position")
    navigation = st.columns(2)
    with navigation[0]:
        if st.button("Back 30s", width="stretch"):
            st.session_state.cursor = max(0, st.session_state.cursor - 30)
    with navigation[1]:
        if st.button("Forward 30s", width="stretch"):
            st.session_state.cursor = min(
                len(scores) - 1, st.session_state.cursor + 30
            )
    cursor = st.slider(
        "Elapsed second",
        min_value=0,
        max_value=len(scores) - 1,
        key="cursor",
    )

if study == "NoBOOM winner":
    st.title("ProcessSentinel NoBOOM Replay")
    benchmark = balanced_report["selected"]["metrics"]
    references = balanced_report["best_published_reference"]
    benchmark_columns = st.columns(5)
    benchmark_columns[0].metric(
        "ALARM",
        f"{benchmark['normalized_alarm']:.3f}",
        f"{benchmark['normalized_alarm'] - references['normalized_alarm']:+.3f} vs reported",
    )
    benchmark_columns[1].metric(
        "Event recall",
        f"{benchmark['event_recall']:.3f}",
        f"{benchmark['event_recall'] - references['event_recall']:+.3f} vs reported",
    )
    benchmark_columns[2].metric(
        "AAF",
        f"{benchmark['average_alarm_segments_per_detected_event']:.3f}",
        f"{benchmark['average_alarm_segments_per_detected_event'] - references['average_alarm_frequency']:+.3f} vs reported",
        delta_color="inverse",
    )
    benchmark_columns[3].metric(
        "EDF",
        f"{benchmark['early_detection_frequency']:.3f}",
        f"{benchmark['early_detection_frequency'] - references['early_detection_frequency']:+.3f} vs reported",
    )
    benchmark_columns[4].metric(
        "LDF",
        f"{benchmark['late_detection_frequency']:.3f}",
        f"{benchmark['late_detection_frequency'] - references['late_detection_frequency']:+.3f} vs reported",
        delta_color="inverse",
    )
else:
    st.title("ProcessSentinel Model Study")

cursor = int(st.session_state.cursor)
top = top_contributions(
    contributions, detector.selected_feature_names, cursor, limit=5
)
phase = int(run.labels[cursor])
in_warmup = cursor < warmup_steps
metric_columns = st.columns(4)
metric_columns[0].metric("Process state", PHASE_NAMES[phase])
metric_columns[1].metric(
    "Alarm",
    "Warmup" if in_warmup else ("ACTIVE" if alerts[cursor] else "Clear"),
)
metric_columns[2].metric("Score / threshold", f"{scores[cursor] / threshold:.2f}")
metric_columns[3].metric(
    "Leading sensor", "Warmup" if in_warmup else top[0]["sensor"]
)

figure = _timeline_figure(
    run,
    model_name,
    scores,
    contributions,
    alerts,
    cursor,
    threshold,
    detector.selected_feature_names,
    viewport,
)
st.pyplot(figure, width="stretch")
plt.close(figure)

detail_columns = st.columns([1.05, 1.4])
with detail_columns[0]:
    st.subheader("Sensor Evidence")
    table = pd.DataFrame(top)
    table["share"] = table["share"].map(lambda value: f"{100 * value:.1f}%")
    st.dataframe(table, hide_index=True, width="stretch")
with detail_columns[1]:
    st.subheader("Fault Events")
    events = replay_event_rows(run.labels, raw_alerts, controlled_alerts)
    if events:
        st.dataframe(pd.DataFrame(events), hide_index=True, width="stretch")
    else:
        st.caption("No labeled hard-fault event in this run.")

if study == "NoBOOM winner":
    st.caption(
        "Five frozen-seed mean (zero sample SD) | Official NoBOOM data roles | "
        "63 test runs | 77 hard-fault events | reported-value comparison"
    )
else:
    st.caption(
        f"Development partition only | {manifest['source_fingerprint_sha256'][:12]} | "
        "locked test unavailable"
    )
