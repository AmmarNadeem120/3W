"""Compare PCA, no relationship branch, and cross-sensor ridge on fixed 3W windows."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from hashlib import sha256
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
from process_sentinel.three_w.sensor_dynamics import (
    WEIGHTS,
    DynamicsAlarm,
    component_scores,
    cross_sensor_scores,
)


PCA_BRANCH = "Short-window detector with PCA"
NO_BRANCH = "Short-window detector with no relationship branch"
MATCHED_RIDGE = "Short-window detector with cross-sensor ridge, matched weight"
SELECTED_RIDGE = "Short-window detector with cross-sensor ridge, simulation-selected weight"


def score_components(train: np.ndarray, test: np.ndarray, alarm: DynamicsAlarm):
    settings = ((alarm.neighbors, alarm.metric),)
    components, fit_seconds, test_seconds = component_scores(
        train, test, settings, suffix_lengths=(alarm.suffix_seconds,),
    )
    components[f"cross_sensor_{alarm.neighbors}_{alarm.metric}"] = cross_sensor_scores(
        train, test, alarm.neighbors, alarm.metric,
    )
    return components, fit_seconds, test_seconds


def calibrate(simulation_root: Path, source: bytes, *, audit: bool = False):
    settings = json.loads(source)
    alarm = load_alarm(settings)
    components, provenance = simulation_components(
        simulation_root, lambda train, test: score_components(train, test, alarm),
    )
    if audit and provenance["eligible_data_sha256"] != settings["eligible_data_sha256"]:
        raise ValueError("Simulations differ from the original short-window calibration")
    fault = components["actual"].to_numpy() == -1
    weights = sorted({*WEIGHTS, alarm.pca_weight})

    def predict(view, **overrides):
        score = replace(alarm, **overrides).scores(components, relationship_view=view)
        return score > alarm.log_threshold

    def metrics(weight, fired):
        return {
            "weight": weight,
            "mean_micro_f1": float((fired == fault).mean()),
            "false_positive_rate": float(fired[~fault].mean()),
        }

    ridge = {weight: predict("cross_sensor", pca_weight=weight) for weight in weights}
    grid = [metrics(weight, fired) for weight, fired in ridge.items()]
    budget = settings["false_positive_rate_budget"]
    feasible = [row for row in grid if row["false_positive_rate"] <= budget]
    if not feasible:
        raise ValueError("No tested ridge weight meets the fixed simulation false-positive budget")
    selected = min(feasible, key=lambda row: (
        -row["mean_micro_f1"], row["false_positive_rate"], row["weight"],
    ))
    calibration = {
        **provenance,
        "original_calibration_sha256": sha256(source).hexdigest(),
        "false_positive_rate_budget": budget,
        "selected": selected,
        "grid": grid,
    }
    if not audit:
        return calibration

    def audit_row(weight, fired):
        return {
            **metrics(weight, fired),
            "correct": int((fired == fault).sum()),
            "faults_caught": int(fired[fault].sum()),
            "false_alarms": int(fired[~fault].sum()),
            "decisions_changed_vs_selected_ridge": int((fired != ridge[selected["weight"]]).sum()),
        }

    return {
        **calibration,
        "fixed_settings": {
            **asdict(alarm),
            "base_cutoff": float(np.exp(alarm.log_threshold)),
            "screen_enabled": False,
        },
        "fault_windows": int(fault.sum()),
        "normal_windows": int((~fault).sum()),
        "relationship_audit": {
            "off": audit_row(0.0, predict("pca", pca_weight=0.0)),
            "pca": [audit_row(weight, predict("pca", pca_weight=weight)) for weight in weights],
            "cross_sensor_ridge": [audit_row(weight, fired) for weight, fired in ridge.items()],
        },
        "forecast_audit": [audit_row(weight, predict("pca", forecast_weight=weight)) for weight in weights],
    }


def load_alarm(source: dict) -> DynamicsAlarm:
    settings = source["selected"]
    alarm = DynamicsAlarm(**{key: settings[key] for key in DynamicsAlarm.__dataclass_fields__})
    if not alarm.suffix_seconds:
        raise ValueError("Expected the frozen short-window model")
    return alarm


def evaluate(data_root: Path, control: Path, source: bytes, frozen: bytes):
    alarm = load_alarm(json.loads(source))
    calibration = json.loads(frozen)
    if calibration["original_calibration_sha256"] != sha256(source).hexdigest():
        raise ValueError("PCA replacement was calibrated using different shared settings")
    weight = calibration["selected"]["weight"]
    variants = {
        PCA_BRANCH: (alarm, "pca"),
        NO_BRANCH: (replace(alarm, pca_weight=0), "pca"),
        MATCHED_RIDGE: (alarm, "cross_sensor"),
        SELECTED_RIDGE: (replace(alarm, pca_weight=weight), "cross_sensor"),
    }
    predictions = []
    for _, samples, reference in benchmark_control_cases(data_root, control):
        predictions.append(reference)
        train, test, _ = scaled_windows(samples)
        components, _, _ = score_components(train, test, alarm)
        for name, (variant, view) in variants.items():
            margins = variant.scores(components, relationship_view=view)
            predictions.append(reference.assign(
                model=name, predicted=np.where(margins > alarm.log_threshold, -1, 1),
                score=np.exp(margins), threshold=np.exp(alarm.log_threshold),
            ))
    windows = pd.concat(predictions, ignore_index=True)
    if len(windows) != 432 * (len(variants) + 1):
        raise ValueError("Expected a complete set of fixed benchmark windows")
    cases = instance_metrics(windows)
    return {
        "calibration_sha256": sha256(frozen).hexdigest(),
        "frozen_ridge_weight": weight,
        "models": summarize_models(cases, windows),
        "paired_against_pca": paired_well_intervals(cases, baseline_model=PCA_BRANCH),
        "paired_against_isolation_forest": paired_well_intervals(cases, baseline_model=CONTROL),
    }, windows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate", "evaluate", "audit"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--original", type=Path, default=Path("runs/3w-sensor-dynamics-multiscale/calibration.json"))
    parser.add_argument("--control", type=Path, default=Path("runs/3w-benchmark2-legacy/predictions_by_window.csv"))
    parser.add_argument("--output", type=Path, default=Path("runs/3w-pca-replacement"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    source = args.original.read_bytes()
    calibration = args.output / "calibration.json"
    with threadpool_limits(limits=1):
        if args.phase in ("calibrate", "audit"):
            audit = args.phase == "audit"
            result = calibrate(args.root, source, audit=audit)
            output = args.output / "weight_audit.json" if audit else calibration
            output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            if audit:
                print(f"Wrote {output}")
            else:
                print(result["grid"])
            return
        report, windows = evaluate(args.root, args.control, source, calibration.read_bytes())
    windows.to_csv(args.output / "predictions_by_window.csv", index=False)
    (args.output / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    for name, row in report["models"].items():
        print(name, row["paper_mean"]["paper_f1"], row["pooled_fault_metrics"]["confusion"])


if __name__ == "__main__":
    main()

# AI assistance: OpenAI Codex contributed to this file. See ATTRIBUTION.md.
