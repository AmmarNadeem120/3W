"""Audit the relationship-branch weight on the simulated 3W recordings (no real windows are used)."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from process_sentinel.three_w.detection_evaluation import simulation_components
from process_sentinel.three_w.sensor_dynamics import (
    WEIGHTS,
    DynamicsAlarm,
    component_scores,
    cross_sensor_scores,
)


def score_components(train: np.ndarray, test: np.ndarray, alarm: DynamicsAlarm):
    settings = ((alarm.neighbors, alarm.metric),)
    components, fit_seconds, test_seconds = component_scores(
        train, test, settings, suffix_lengths=(alarm.suffix_seconds,),
    )
    components[f"cross_sensor_{alarm.neighbors}_{alarm.metric}"] = cross_sensor_scores(
        train, test, alarm.neighbors, alarm.metric,
    )
    return components, fit_seconds, test_seconds


def audit(simulation_root: Path, source: bytes):
    settings = json.loads(source)
    alarm = load_alarm(settings)
    components, provenance = simulation_components(
        simulation_root, lambda train, test: score_components(train, test, alarm),
    )
    if provenance["eligible_data_sha256"] != settings["eligible_data_sha256"]:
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="3W simulated-data root")
    parser.add_argument("--original", type=Path, default=Path("runs/3w-sensor-dynamics-multiscale/calibration.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/3w-weight-audit"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        result = audit(args.root, args.original.read_bytes())
    output = args.output / "weight_audit.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()

# AI assistance: OpenAI Codex contributed to this file. See ATTRIBUTION.md.
