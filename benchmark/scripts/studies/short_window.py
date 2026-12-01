"""Freeze a refined cutoff and a recent-forecast variant using only simulations."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from process_sentinel.three_w.benchmark2_comparison import CONTROL, scaled_windows
from process_sentinel.three_w.detection_evaluation import (
    benchmark_control_cases,
    instance_metrics,
    paired_well_intervals,
    simulation_components,
    summarize_models,
)
from process_sentinel.three_w.sensor_dynamics import DynamicsAlarm, component_scores, cross_sensor_scores

from benchmark.scripts.studies.ridge_weight_selection import load_alarm


PARENT = "Frozen short-window detector"
REFINED = "Short-window detector with refined cutoff"
RECENT = "Short-window detector with recent forecast errors"
POOLED = "Short-window detector with stronger recent level evidence"
ROBUST = "Short-window detector with compressed sensor levels"
FORECAST_CAP = "Short-window detector with calibrated forecast cap"
EVENT_BALANCED = "Short-window detector calibrated equally across fault types"
CONTEXTS = (15, 30, 60, 90)
FORECAST_VIEWS = ("forecast15", "forecast30", "forecast60", "forecast90")
CUTOFFS = np.arange(2.0, 4.501, 0.025)
LEVEL_SCALES = (0.5, 1.0, 2.0, 4.0)


def score_components(train: np.ndarray, test: np.ndarray, alarm: DynamicsAlarm, *, compressed: bool = False):
    settings = ((alarm.neighbors, alarm.metric),)
    components, fit_time, test_time = component_scores(
        train, test, settings,
        suffix_lengths=(30, 60) if compressed else CONTEXTS,
        forecast_lengths=() if compressed else CONTEXTS,
        level_scales=LEVEL_SCALES if compressed else (),
    )
    components[f"cross_sensor_{alarm.neighbors}_{alarm.metric}"] = cross_sensor_scores(
        train, test, alarm.neighbors, alarm.metric,
    )
    return components, fit_time, test_time


def choose_candidates(components: pd.DataFrame, alarm: DynamicsAlarm, budget: float) -> dict:
    has_fault = components["actual"].to_numpy() == -1
    reference = alarm.scores(components) > alarm.log_threshold
    ceiling = min(budget, float(reference[~has_fault].mean()))
    cutoffs = np.log(CUTOFFS)
    grid = []

    def record(name, candidate, forecast_view, relationship_view):
        scores = candidate.scores(
            components, relationship_view=relationship_view, forecast_view=forecast_view,
        )
        fired = scores[None, :] > cutoffs[:, None]
        correct = (fired == has_fault).mean(axis=1)
        rates = fired[:, ~has_fault].mean(axis=1)
        for cutoff, f1, fpr in zip(cutoffs, correct, rates):
            grid.append({
                "model": name,
                "alarm": asdict(replace(candidate, log_threshold=float(cutoff))),
                "forecast_view": forecast_view,
                "relationship_view": relationship_view,
                "mean_micro_f1": float(f1),
                "false_positive_rate": float(fpr),
            })

    record(REFINED, alarm, "forecast", "pca")
    for seconds, suffix_weight, forecast_view, relationship_view in product(
        CONTEXTS, (alarm.suffix_weight, 0.30, 0.45), FORECAST_VIEWS, ("pca", "cross_sensor")
    ):
        record(
            RECENT, replace(alarm, suffix_seconds=seconds, suffix_weight=suffix_weight),
            forecast_view, relationship_view,
        )

    def selection(name):
        feasible = [row for row in grid if row["model"] == name and row["false_positive_rate"] <= ceiling]
        return min(feasible, key=lambda row: (
            -row["mean_micro_f1"], row["false_positive_rate"],
            abs(row["alarm"]["log_threshold"] - alarm.log_threshold),
            abs(row["alarm"]["suffix_seconds"] - alarm.suffix_seconds),
            abs(row["alarm"]["suffix_weight"] - alarm.suffix_weight),
            row["relationship_view"] != "pca",
        ))

    return {
        "false_positive_ceiling": ceiling,
        "reference": {
            "mean_micro_f1": float((reference == has_fault).mean()),
            "false_positive_rate": float(reference[~has_fault].mean()),
        },
        "selected": {name: selection(name) for name in (REFINED, RECENT)},
        "grid": grid,
    }


def choose_recent_level_scoring(
    components: pd.DataFrame, alarm: DynamicsAlarm, budget: float, *, compressed: bool = False,
) -> dict:
    """Select an emphasis on the stronger level score using simulated alarms."""
    groups = components["instance_path"]
    if groups.nunique() != 426 or not groups.str.contains("/SIMULATED", regex=False).all():
        raise ValueError("Expected the 426 pinned simulations")
    fault = components["actual"].eq(-1)
    first_fault = components.index.isin(components.loc[fault].drop_duplicates("instance_path").index)
    has_fault = fault.to_numpy()
    normal = ~has_fault
    reference = alarm.scores(components) > alarm.log_threshold
    cutoffs = np.log(np.arange(1.20, 4.501, 0.025) if compressed else CUTOFFS)
    name = ROBUST if compressed else POOLED
    settings = (
        [(0.0, f"compressed{scale:g}_level") for scale in LEVEL_SCALES]
        if compressed else [(power, "level") for power in (0.5, 1.0, 2.0)]
    )
    grid = []
    for seconds, weight, (level_power, level_view) in product((30, 60), (0.075, 0.15, 0.30), settings):
        candidate = replace(alarm, suffix_seconds=seconds, suffix_weight=weight)
        score = candidate.scores(components, level_power=level_power, level_view=level_view)
        fired = score[None, :] > cutoffs[:, None]
        for cutoff, accuracy, fpr, first_recall in zip(
            cutoffs, (fired == has_fault).mean(axis=1), fired[:, normal].mean(axis=1),
            fired[:, first_fault].mean(axis=1),
        ):
            grid.append({
                "model": name,
                "alarm": asdict(replace(candidate, log_threshold=float(cutoff))),
                "forecast_view": "forecast",
                "relationship_view": "pca",
                "level_power": level_power,
                "level_view": level_view,
                "mean_micro_f1": float(accuracy),
                "false_positive_rate": float(fpr),
                "first_simulated_fault_recall": float(first_recall),
            })
    selected = min(
        (row for row in grid if row["false_positive_rate"] <= budget),
        key=lambda row: (
            -row["mean_micro_f1"], -row["first_simulated_fault_recall"], row["false_positive_rate"],
            abs(row["alarm"]["log_threshold"] - alarm.log_threshold), row["level_power"],
        ),
    )
    return {
        "eligible_instances": groups.nunique(),
        "false_positive_ceiling": budget,
        "reference": {
            "mean_micro_f1": float((reference == has_fault).mean()),
            "false_positive_rate": float(reference[normal].mean()),
            "first_simulated_fault_recall": float(reference[first_fault].mean()),
        },
        "selected": {name: selected},
        "grid": grid,
    }


def choose_forecast_cap(components: pd.DataFrame, alarm: DynamicsAlarm, budget: float) -> dict:
    """Check whether strong forecasting errors deserve more influence."""
    fault = components["actual"].eq(-1).to_numpy()
    reference = alarm.scores(components) > alarm.log_threshold
    grid = []
    for cap in (1.5, 2.0, 2.5, 4.0, 6.0, 8.0):
        scores = alarm.scores(components, forecast_cap=cap)
        fired = scores > alarm.log_threshold
        grid.append({
            "model": FORECAST_CAP, "alarm": asdict(alarm), "forecast_cap": cap,
            "forecast_view": "forecast", "relationship_view": "pca",
            "mean_micro_f1": float((fired == fault).mean()),
            "false_positive_rate": float(fired[~fault].mean()),
        })
    best = min(
        (row for row in grid if row["false_positive_rate"] <= budget),
        key=lambda row: (-row["mean_micro_f1"], row["false_positive_rate"], abs(row["forecast_cap"] - 3.0)),
    )
    return {
        "false_positive_ceiling": budget,
        "reference": {
            "mean_micro_f1": float((reference == fault).mean()),
            "false_positive_rate": float(reference[~fault].mean()),
        },
        "selected": {FORECAST_CAP: best},
        "grid": grid,
    }


def choose_event_balanced(components: pd.DataFrame, alarm: DynamicsAlarm, budget: float) -> dict:
    """Prevent the most common simulator scenario from dominating model selection."""
    paths = components["instance_path"]
    if paths.nunique() != 426 or not paths.str.contains("/SIMULATED", regex=False).all():
        raise ValueError("Expected the 426 pinned simulations")
    events = paths.str.split("/", n=1).str[0]
    fault = components["actual"].eq(-1).to_numpy()
    inverse_counts = 1 / events.map(events.value_counts()).to_numpy()
    weights = inverse_counts / inverse_counts.sum()
    cutoffs = np.log(CUTOFFS)
    grid = []
    for forecast_weight, recent_weight, recent_length in product(
        (0.10, 0.15, 0.20, 0.25, 0.30), (0.075, 0.15, 0.30), (30, 60),
    ):
        candidate = replace(
            alarm, forecast_weight=forecast_weight, suffix_weight=recent_weight,
            suffix_seconds=recent_length,
        )
        fired = candidate.scores(components)[None, :] > cutoffs[:, None]
        correct = fired == fault
        for cutoff, balanced, micro, fpr in zip(
            cutoffs, correct @ weights, correct.mean(axis=1), fired[:, ~fault].mean(axis=1),
        ):
            grid.append({
                "model": EVENT_BALANCED, "alarm": asdict(replace(candidate, log_threshold=float(cutoff))),
                "forecast_view": "forecast", "relationship_view": "pca",
                "event_balanced_micro_f1": float(balanced), "mean_micro_f1": float(micro),
                "false_positive_rate": float(fpr),
            })
    selected = min(
        (row for row in grid if row["false_positive_rate"] <= budget),
        key=lambda row: (
            -round(row["event_balanced_micro_f1"], 12), -row["mean_micro_f1"],
            row["false_positive_rate"], abs(row["alarm"]["log_threshold"] - alarm.log_threshold),
            abs(row["alarm"]["forecast_weight"] - alarm.forecast_weight),
            abs(row["alarm"]["suffix_weight"] - alarm.suffix_weight),
        ),
    )
    return {
        "eligible_instances": paths.nunique(), "false_positive_ceiling": budget,
        "selected": {EVENT_BALANCED: selected}, "grid": grid,
    }


def evaluate(data_root: Path, control: Path, parent: DynamicsAlarm, frozen: dict):
    variants = {PARENT: (parent, "forecast", "pca", 0.0, "level", 3.0)}
    variants.update({
        name: (
            DynamicsAlarm(**row["alarm"]), row["forecast_view"], row["relationship_view"],
            row.get("level_power", 0.0),
            row.get("level_view", "level"),
            row.get("forecast_cap", 3.0),
        )
        for name, row in frozen["selected"].items()
    })
    predictions = []
    for _, samples, reference in benchmark_control_cases(data_root, control):
        predictions.append(reference)
        train, test, _ = scaled_windows(samples)
        components, _, _ = score_components(train, test, parent, compressed=ROBUST in variants)
        for name, (alarm, forecast_view, relationship_view, level_power, level_view, forecast_cap) in variants.items():
            scores = alarm.scores(
                components, forecast_view=forecast_view, relationship_view=relationship_view,
                level_power=level_power,
                level_view=level_view,
                forecast_cap=forecast_cap,
            )
            predictions.append(reference.assign(
                model=name, predicted=np.where(scores > alarm.log_threshold, -1, 1),
                score=np.exp(scores), threshold=np.exp(alarm.log_threshold),
            ))
    windows = pd.concat(predictions, ignore_index=True)
    if len(windows) != 432 * (len(variants) + 1):
        raise ValueError("Expected 432 fixed test windows for each detector")
    cases = instance_metrics(windows)
    return {
        "models": summarize_models(cases, windows),
        "paired_against_frozen_short_window": paired_well_intervals(cases, baseline_model=PARENT),
        "paired_against_isolation_forest": paired_well_intervals(cases, baseline_model=CONTROL),
    }, windows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=(
        "calibrate", "calibrate-pooling", "calibrate-compressed", "calibrate-cap", "calibrate-event-balanced", "evaluate",
    ))
    parser.add_argument("data_root", type=Path)
    parser.add_argument("--original", type=Path, default=Path("runs/3w-sensor-dynamics-multiscale/calibration.json"))
    parser.add_argument("--control", type=Path, default=Path("runs/3w-benchmark2-legacy/predictions_by_window.csv"))
    parser.add_argument("--output", type=Path, default=Path("runs/3w-short-window"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    original = args.original.read_bytes()
    original_settings = json.loads(original)
    parent = load_alarm(original_settings)
    fingerprint = sha256(original).hexdigest()
    calibration = args.output / "calibration.json"

    with threadpool_limits(limits=1):
        calibration_from_scores = {
            "calibrate-pooling": choose_recent_level_scoring,
            "calibrate-cap": choose_forecast_cap,
            "calibrate-event-balanced": choose_event_balanced,
        }
        if args.phase in calibration_from_scores:
            simulation_bytes = args.data_root.read_bytes()
            components = pd.read_csv(BytesIO(simulation_bytes))
            select = calibration_from_scores[args.phase]
            selection = select(components, parent, original_settings["false_positive_rate_budget"])
            document = {
                **selection, "original_sha256": fingerprint,
                "simulation_components_sha256": sha256(simulation_bytes).hexdigest(),
            }
            calibration.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            print(json.dumps(selection["selected"], indent=2))
            return
        if args.phase in ("calibrate", "calibrate-compressed"):
            compressed = args.phase == "calibrate-compressed"
            components, provenance = simulation_components(
                args.data_root, lambda train, test: score_components(train, test, parent, compressed=compressed),
            )
            budget = original_settings["false_positive_rate_budget"]
            selection = (
                choose_recent_level_scoring(components, parent, budget, compressed=True)
                if compressed else choose_candidates(components, parent, budget)
            )
            document = {**provenance, **selection, "original_sha256": fingerprint}
            calibration.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            print(json.dumps(selection["selected"], indent=2))
            return
        frozen = calibration.read_bytes()
        document = json.loads(frozen)
        if document["original_sha256"] != fingerprint:
            raise ValueError("Candidate configuration does not match the original short-window settings")
        report, windows = evaluate(args.data_root, args.control, parent, document)

    report["calibration_sha256"] = sha256(frozen).hexdigest()
    report["simulation_selection"] = {key: value for key, value in document.items() if key != "grid"}
    windows.to_csv(args.output / "predictions_by_window.csv", index=False)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for name, row in report["models"].items():
        print(name, row["paper_mean"]["paper_f1"], row["pooled_fault_metrics"]["confusion"])


if __name__ == "__main__":
    main()

# AI assistance: OpenAI Codex contributed to this file. See ATTRIBUTION.md.
