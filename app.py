"""Chronological ProcessSentinel run replay.

AI assistance: OpenAI Codex generated the initial Streamlit application on
November 24, 2026.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from process_sentinel.data import load_run, load_split_manifest, partition_paths
from process_sentinel.evaluation import AlarmPolicy, apply_alarm_policy
from process_sentinel.experiments.score_calibration import load_completed_detectors
from process_sentinel.replay import (
    PHASE_NAMES,
    active_segments,
    normalized_sensor_traces,
    replay_event_rows,
    top_contributions,
)


REPO_ROOT = Path(__file__).resolve().parent
DATASET_ROOT = REPO_ROOT / "data/raw/noboom-v1.0.0/batch_dist_ternary_1_butanol_2_propanol_water"
MANIFEST_PATH = REPO_ROOT / "configs/splits/bpw_v1.json"
MODEL_PATHS = {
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


@st.cache_resource(show_spinner="Loading model artifacts...")
def _resources():
    manifest = load_split_manifest(MANIFEST_PATH)
    paths = partition_paths(DATASET_ROOT, manifest, "development_test")
    runs = [load_run(path, manifest["target_label"]) for path in paths]
    fit_runs = [
        load_run(path, manifest["target_label"], runs[0].feature_names)
        for path in partition_paths(DATASET_ROOT, manifest, "fit_normal")
    ]
    detectors = load_completed_detectors(
        REPO_ROOT,
        {"models": MODEL_PATHS},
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


@st.cache_data(show_spinner="Scoring process run...")
def _score_run(model_name: str, relative_path: str):
    _, detectors, policies, run_map = _resources()
    run = run_map[relative_path]
    detector = detectors[model_name]["detector"]
    threshold = float(detectors[model_name]["threshold"])
    scores = detector.score(run.features)
    contributions = detector.feature_scores(run.features)
    raw_alerts = scores >= threshold
    controlled_alerts = apply_alarm_policy(scores, threshold, policies[model_name])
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
    ranked = np.argsort(contributions[cursor])[::-1][:5]
    selected_names = [sensor_names[int(index)] for index in ranked]
    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True, height_ratios=[1.35, 1.0])
    phase_colors = {1: COLORS["amber"], 2: COLORS["red"], 3: COLORS["purple"]}
    for phase, color in phase_colors.items():
        for start, end in active_segments(run.labels == phase):
            for axis in axes:
                axis.axvspan(start, end, color=color, alpha=0.12, linewidth=0)
    for start, end in active_segments(alerts):
        for axis in axes:
            axis.axvspan(start, end, color=COLORS["teal"], alpha=0.09, linewidth=0)
    for name in selected_names:
        axes[0].plot(seconds, traces[:, name_to_index[name]], linewidth=1.0, label=name)
    axes[0].set_title(f"{run.operating_point} / {run.path.name}", loc="left", fontsize=12)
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


st.set_page_config(page_title="ProcessSentinel Replay", layout="wide")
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

manifest, detectors, policies, run_map = _resources()
run_paths = sorted(run_map)
operating_points = sorted({run_map[path].operating_point for path in run_paths})

with st.sidebar:
    st.subheader("Replay Controls")
    operating_point = st.selectbox("Operating point", operating_points)
    matching = [path for path in run_paths if run_map[path].operating_point == operating_point]
    relative_path = st.selectbox(
        "Process run", matching, format_func=lambda value: Path(value).name
    )
    model_name = st.selectbox(
        "Detector",
        list(detectors),
        format_func=lambda value: value.replace("_", " ").title(),
    )
    alarm_view = st.radio("Alarm view", ["Controlled", "Raw"], horizontal=True)
    viewport = st.radio("Timeline", ["Full run", "Local window"], horizontal=True)

run = run_map[relative_path]
scores, contributions, raw_alerts, controlled_alerts = _score_run(
    model_name, relative_path
)
alerts = controlled_alerts if alarm_view == "Controlled" else raw_alerts
threshold = float(detectors[model_name]["threshold"])
detector = detectors[model_name]["detector"]

st.title("ProcessSentinel Run Replay")
control_columns = st.columns([1, 1, 5, 1, 1])
if "cursor" not in st.session_state or st.session_state.get("active_run") != relative_path:
    st.session_state.cursor = 0
    st.session_state.active_run = relative_path
with control_columns[0]:
    if st.button("-30s", width="stretch"):
        st.session_state.cursor = max(0, st.session_state.cursor - 30)
with control_columns[1]:
    if st.button("-1s", width="stretch"):
        st.session_state.cursor = max(0, st.session_state.cursor - 1)
with control_columns[3]:
    if st.button("+1s", width="stretch"):
        st.session_state.cursor = min(len(scores) - 1, st.session_state.cursor + 1)
with control_columns[4]:
    if st.button("+30s", width="stretch"):
        st.session_state.cursor = min(len(scores) - 1, st.session_state.cursor + 30)
with control_columns[2]:
    cursor = st.slider(
        "Elapsed second",
        min_value=0,
        max_value=len(scores) - 1,
        key="cursor",
        label_visibility="collapsed",
    )

top = top_contributions(
    contributions, detector.selected_feature_names, cursor, limit=5
)
phase = int(run.labels[cursor])
metric_columns = st.columns(4)
metric_columns[0].metric("Process state", PHASE_NAMES[phase])
metric_columns[1].metric("Alarm", "ACTIVE" if alerts[cursor] else "Clear")
metric_columns[2].metric("Score / threshold", f"{scores[cursor] / threshold:.2f}")
metric_columns[3].metric("Leading sensor", top[0]["sensor"])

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

st.caption(
    f"Development partition only | {manifest['source_fingerprint_sha256'][:12]} | "
    f"locked test unavailable"
)
