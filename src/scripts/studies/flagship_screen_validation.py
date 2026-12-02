"""Recheck the flagship's alarm-screen settings on simulated recordings.

AI assistance: OpenAI Codex drafted this validation runner.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from oil_well_fault_detection.three_w.benchmark2_comparison import CONTROL, scaled_windows
from oil_well_fault_detection.three_w.detection_evaluation import (
    benchmark_control_cases, instance_metrics, paired_well_intervals, simulation_components, summarize_models,
)
from oil_well_fault_detection.three_w.sensor_change import ChangeRule, score_change_components
from oil_well_fault_detection.three_w.sensor_dynamics import DynamicsAlarm


MAIN = "Frozen main model"
SCREEN_WIDTHS = (0.025, 0.15, 0.30)
SCREEN_RATIOS = (1.25, 1.5, 2.0)


def outcome(alarms, fault):
    tp = int((alarms & fault).sum())
    fp = int((alarms & ~fault).sum())
    return {
        "correct": int((alarms == fault).sum()), "faults": tp, "false_alarms": fp,
        "windows": len(fault), "mean_micro_f1": float((alarms == fault).mean()),
        "fault_precision": tp / max(1, tp + fp), "fault_recall": tp / int(fault.sum()),
        "false_positive_rate": fp / int((~fault).sum()),
    }


def select(components, rule):
    cases = components["instance_path"].drop_duplicates().sort_values()
    _, validate = train_test_split(
        cases, test_size=0.25, random_state=1, stratify=cases.str.split("/").str[0],
    )
    validation = components.loc[components["instance_path"].isin(validate)]
    fault = validation["actual"].eq(-1).to_numpy()
    # Use the original 1.25 confirmation rule as the false-alarm reference.
    baseline = outcome(replace(rule, evidence=float(np.log(SCREEN_RATIOS[0]))).predict(validation), fault)
    sweep = []
    for band in SCREEN_WIDTHS:
        for ratio in SCREEN_RATIOS:
            candidate = replace(rule, band_or_weight=band, evidence=float(np.log(ratio)))
            sweep.append({"band_log": band, "shift_ratio": ratio, **outcome(candidate.predict(validation), fault)})
    selected = min(
        (row for row in sweep if row["false_alarms"] <= baseline["false_alarms"]),
        key=lambda row: (-row["correct"], row["false_alarms"], row["band_log"], row["shift_ratio"]),
    )
    return {
        "validation_simulation_recordings": validate.tolist(),
        "validation_main": baseline, "screen_sweep": sweep, "selected_screen": selected,
    }


def evaluate(root, control, parent, rule, selected):
    screen = replace(rule, band_or_weight=selected["band_log"], evidence=float(np.log(selected["shift_ratio"])))
    rows = []
    for _, samples, reference in benchmark_control_cases(root, control):
        rows.append(reference)
        train, test, _ = scaled_windows(samples)
        components = score_change_components(train, test, parent, relationship_view="cross_sensor")
        for name, candidate in ((MAIN, rule), ("Validation-selected screen", screen)):
            rows.append(reference.assign(model=name, predicted=np.where(candidate.predict(components), -1, 1)))
    windows = pd.concat(rows, ignore_index=True)
    if not windows.groupby("model").size().eq(432).all():
        raise ValueError("Expected the fixed 432-window test cohort")
    cases = instance_metrics(windows)
    return {
        "models": summarize_models(cases, windows),
        "paired_against_main": paired_well_intervals(cases, baseline_model=MAIN),
        "paired_against_isolation_forest": paired_well_intervals(cases, baseline_model=CONTROL),
    }, windows


def write(path, result):
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("calibrate", "evaluate"))
    cli.add_argument("data_root", type=Path)
    cli.add_argument("--output", type=Path, default=Path("runs/3w-main-validation"))
    cli.add_argument("--config", type=Path, default=Path("models/3w_main_model.json"))
    cli.add_argument("--control", type=Path, default=Path("runs/3w-benchmark2-legacy/predictions_by_window.csv"))
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = args.config.read_bytes()
    settings = json.loads(config)
    parent = DynamicsAlarm(**settings["parent"], pca_weight=settings["relationship"]["weight"])
    rule = ChangeRule(**settings["screen"])
    digest = sha256(config).hexdigest()
    frozen = args.output / "frozen.json"
    with threadpool_limits(limits=1):
        if args.phase == "calibrate":
            components, provenance = simulation_components(
                args.data_root, lambda train, test: score_change_components(
                    train, test, parent, relationship_view=settings["relationship"]["view"],
                ),
            )
            if provenance["eligible_data_sha256"] != settings["provenance"]["simulation_data_sha256"]:
                raise ValueError("Simulation recordings differ from the frozen calibration pool")
            selection = select(components, rule)
            write(frozen, {**provenance, **selection, "main_config_sha256": digest})
            print(selection["selected_screen"])
            return
        calibration = json.loads(frozen.read_text(encoding="utf-8"))
        if calibration["main_config_sha256"] != digest:
            raise ValueError("Main settings changed after validation")
        report, windows = evaluate(args.data_root, args.control, parent, rule, calibration["selected_screen"])
    report["calibration_sha256"] = sha256(frozen.read_bytes()).hexdigest()
    report["validation"] = {
        **{key: calibration[key] for key in ("validation_main", "screen_sweep", "selected_screen")},
        "validation_recordings": len(calibration["validation_simulation_recordings"]),
        "validation_recording_ids": calibration["validation_simulation_recordings"],
    }
    write(args.output / "summary.json", report)
    windows.to_csv(args.output / "predictions_by_window.csv", index=False)
    for name, metrics in report["models"].items():
        print(name, metrics["paper_mean"]["paper_f1"], metrics["pooled_fault_metrics"]["confusion"])


if __name__ == "__main__":
    main()
