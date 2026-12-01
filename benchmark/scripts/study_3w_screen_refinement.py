"""Ablate the relationship branch and test cautious changes to the main screen."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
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
from process_sentinel.three_w.sensor_change import ChangeRule, score_change_components
from process_sentinel.three_w.sensor_dynamics import DynamicsAlarm


RIDGE = "Screen with cross-sensor ridge"
PCA = "Screen with PCA"
NONE = "Screen with no relationship branch"
VETO = "Additional corroboration for borderline alarms"
RESCUE = "Recover missed alarms with two change signals"


@dataclass(frozen=True)
class Refinement:
    name: str
    view: str
    band: float
    ratio: float

    def predict(self, components: pd.DataFrame, original: ChangeRule) -> np.ndarray:
        alarms = original.predict(components)
        level = components["base"].to_numpy()
        evidence = components[self.view].to_numpy() > np.log(self.ratio)
        if self.name == VETO:
            return alarms & ((level > original.threshold + self.band) | evidence)
        return alarms | (
            (level > original.threshold - self.band)
            & (level <= original.threshold)
            & evidence
            & (components["block_shift"].to_numpy() > np.log(1.25))
        )


def calibrate(root: Path, alarm: DynamicsAlarm, screen: ChangeRule) -> dict:
    components, provenance = simulation_components(
        root, lambda train, test: score_change_components(train, test, alarm, relationship_view="cross_sensor"),
    )
    fault = components["actual"].eq(-1).to_numpy()
    baseline = screen.predict(components)
    max_false_alarms = int((baseline & ~fault).sum())
    base = components["base"].to_numpy()
    rules = [
        Refinement(VETO, view, width, ratio)
        for view, width, ratio in product(
            ("block_shift", "increment", "persistent_level"),
            (0.05, 0.10, 0.15, 0.20, 0.30), (0.8, 1.0, 1.25, 1.5, 2, 3, 4, 6),
        )
    ]
    rules.extend(
        Refinement(RESCUE, "increment", width, ratio)
        for width, ratio in product((0.025, 0.05, 0.10, 0.15, 0.20), (1.25, 1.5, 2, 3, 4, 6, 8))
    )
    grid = []
    for rule in rules:
        predictions = rule.predict(components, screen)
        affected = (baseline & (base <= screen.threshold + rule.band)) if rule.name == VETO else (
            ~baseline & (base > screen.threshold - rule.band) & (base <= screen.threshold)
        )
        grid.append({
            "rule": asdict(rule),
            "correct": int((predictions == fault).sum()),
            "faults_detected": int((predictions & fault).sum()),
            "false_alarms": int((predictions & ~fault).sum()),
            "windows_in_band": int(affected.sum()),
        })
    selected = {}
    for name in (VETO, RESCUE):
        rows = [row for row in grid if row["rule"]["name"] == name and row["false_alarms"] <= max_false_alarms]
        selected[name] = min(rows, key=lambda row: (
            -row["correct"], -row["faults_detected"], row["false_alarms"],
            -row["windows_in_band"], row["rule"]["band"], row["rule"]["ratio"],
        ))
    return {
        **provenance, "selected": selected, "grid": grid,
        "simulated_windows": len(fault),
        "baseline_correct": int((baseline == fault).sum()),
        "baseline_faults_detected": int((baseline & fault).sum()),
        "baseline_false_alarms": max_false_alarms,
    }


def evaluate(root: Path, control: Path, parent: DynamicsAlarm, screen: ChangeRule, selected: dict):
    refinements = {name: Refinement(**row["rule"]) for name, row in selected.items()}
    rows = []
    changes = []
    for _, samples, reference in benchmark_control_cases(root, control):
        rows.append(reference)
        train, test, _ = scaled_windows(samples)
        decisions = {}
        for name, relationship, alarm in (
            (RIDGE, "cross_sensor", parent), (PCA, "pca", parent),
            (NONE, "none", replace(parent, pca_weight=0)),
        ):
            components, _, _ = score_change_components(train, test, alarm, relationship_view=relationship)
            decisions[name] = screen.predict(components)
            if name == RIDGE:
                decisions.update({label: variant.predict(components, screen) for label, variant in refinements.items()})
        for name, detected in decisions.items():
            rows.append(reference.assign(model=name, predicted=np.where(detected, -1, 1)))
            for row in reference.loc[detected != decisions[RIDGE]].to_dict("records"):
                changes.append({
                    "model": name, "instance_path": row["instance_path"], "sample": row["sample"],
                    "actual": row["actual"],
                    "seconds_after_fault_onset": row["seconds_after_fault_onset"],
                })
    windows = pd.concat(rows, ignore_index=True)
    if not windows.groupby("model").size().eq(432).all():
        raise ValueError("Expected matching 432-window cohorts")
    cases = instance_metrics(windows)
    return {
        "models": summarize_models(cases, windows),
        "paired_against_cross_sensor_ridge": paired_well_intervals(cases, baseline_model=RIDGE),
        "paired_against_isolation_forest": paired_well_intervals(cases, baseline_model=CONTROL),
        "decision_differences_from_main": changes,
    }, windows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate", "evaluate"))
    parser.add_argument("data", type=Path)
    parser.add_argument("--config", type=Path, default=Path("benchmark/configs/3w_short_window_reference.json"))
    parser.add_argument("--control", type=Path, default=Path("runs/3w-benchmark2-legacy/predictions_by_window.csv"))
    parser.add_argument("--output", type=Path, default=Path("runs/3w-screen-refinement"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config_bytes = args.config.read_bytes()
    config = json.loads(config_bytes)
    parent = DynamicsAlarm(**config["parent"], pca_weight=config["relationship"]["weight"])
    screen = ChangeRule(**config["screen"])
    config_hash = sha256(config_bytes).hexdigest()
    calibration = args.output / "calibration.json"
    with threadpool_limits(limits=1):
        if args.phase == "calibrate":
            report = {**calibrate(args.data, parent, screen), "main_config_sha256": config_hash}
            calibration.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            print(json.dumps(report["selected"], indent=2))
            return
        saved = json.loads(calibration.read_text(encoding="utf-8"))
        if saved["main_config_sha256"] != config_hash:
            raise ValueError("Refinement must use the same main settings as calibration")
        report, windows = evaluate(args.data, args.control, parent, screen, saved["selected"])
    report["simulation"] = {key: value for key, value in saved.items() if key != "grid"}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    windows.to_csv(args.output / "predictions_by_window.csv", index=False)
    for name, result in report["models"].items():
        print(name, result["paper_mean"]["paper_f1"], result["pooled_fault_metrics"]["confusion"])


if __name__ == "__main__":
    main()

# AI assistance: OpenAI Codex contributed to this file. See ATTRIBUTION.md.
