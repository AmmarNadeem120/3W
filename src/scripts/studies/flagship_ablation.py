"""Cross the four architectural choices in the frozen 3W flagship."""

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

from oil_well_fault_detection.three_w.benchmark2_comparison import scaled_windows
from oil_well_fault_detection.three_w.detection_evaluation import (
    benchmark_control_cases, instance_metrics, paired_well_intervals, simulation_components, summarize_models,
)
from oil_well_fault_detection.three_w.metrics import fault_classification_metrics
from oil_well_fault_detection.three_w.sensor_change import SCREEN, ChangeRule, fit_change_scorer
from oil_well_fault_detection.three_w.sensor_dynamics import DynamicsAlarm


@dataclass(frozen=True)
class Variant:
    recent: bool
    forecast: bool
    relationship: str
    screened: bool

    @property
    def name(self) -> str:
        if self == FLAGSHIP:
            return SCREEN
        relation = {"none": "no relationship", "pca": "PCA", "cross_sensor": "ridge"}[self.relationship]
        return f"Recent {'on' if self.recent else 'off'}, forecast {'on' if self.forecast else 'off'}, {relation}, screen {'on' if self.screened else 'off'}"


FLAGSHIP = Variant(True, True, "cross_sensor", True)
VARIANTS = tuple(Variant(*settings) for settings in product(
    (False, True), (False, True), ("none", "pca", "cross_sensor"), (False, True),
))


def decisions(train, test, parent, screen) -> pd.DataFrame:
    """Fit each relationship representation once and keep shared settings frozen."""
    views = {
        relationship: fit_change_scorer(train, parent, relationship_view=relationship)(test)
        for relationship in ("pca", "cross_sensor")
    }
    views["none"] = views["cross_sensor"]
    alarms = {}
    for variant in VARIANTS:
        alarm = replace(
            parent,
            suffix_seconds=parent.suffix_seconds if variant.recent else 0,
            forecast_weight=parent.forecast_weight if variant.forecast else 0.0,
            pca_weight=parent.pca_weight if variant.relationship != "none" else 0.0,
        )
        scores = views[variant.relationship]
        base = alarm.scores(scores, relationship_view=variant.relationship)
        alarms[variant.name] = (
            screen.predict(scores.assign(base=base)) if variant.screened else base > alarm.log_threshold
        )
    return pd.DataFrame(alarms)


def evaluate_real(data, control, reference_path, parent, screen):
    rows = []
    for _, samples, reference in benchmark_control_cases(data, control):
        train, test, _ = scaled_windows(samples)
        alarms = decisions(train, test, parent, screen)
        rows.extend(reference.assign(model=name, predicted=np.where(alarms[name], -1, 1)) for name in alarms)
    windows = pd.concat(rows, ignore_index=True)
    keys = ["instance_path", "sample"]
    fields = ["actual", "predicted"]
    frozen = pd.read_csv(reference_path)
    expected = frozen.loc[frozen["model"].eq(SCREEN)].set_index(keys)[fields].sort_index()
    actual = windows.loc[windows["model"].eq(SCREEN)].set_index(keys)[fields].sort_index()
    if len(expected) != 432 or not actual.equals(expected):
        raise ValueError("The all-on ablation must reproduce every decision from the frozen flagship")
    cases = instance_metrics(windows)
    report = summarize_models(cases, windows)
    intervals = paired_well_intervals(cases, baseline_model=SCREEN)
    # Count changed decisions independently of counts that happen to cancel.
    differences = {}
    for name, frame in windows.groupby("model"):
        group = frame.set_index(keys).sort_index()
        if not group["actual"].equals(expected["actual"]):
            raise ValueError(f"Window alignment changed for {name}")
        differences[name] = int(group["predicted"].ne(expected["predicted"]).sum())
    return windows, report, intervals, differences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("simulations", type=Path)
    parser.add_argument("--config", type=Path, default=Path("models/3w_short_window_reference.json"))
    parser.add_argument("--control", type=Path, default=Path("runs/3w-benchmark2-legacy/predictions_by_window.csv"))
    parser.add_argument("--flagship", type=Path, default=Path("runs/3w-short-window-reference/predictions_by_window.csv"))
    parser.add_argument("--output", type=Path, default=Path("runs/3w-flagship-ablation"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    parent = DynamicsAlarm(**config["parent"], pca_weight=config["relationship"]["weight"])
    screen = ChangeRule(**config["screen"])
    if screen.kind != SCREEN or screen.threshold != parent.log_threshold or config["relationship"]["view"] != "cross_sensor":
        raise ValueError("Expected the frozen screened cross-sensor detector")
    with threadpool_limits(limits=1):
        windows, real, intervals, differences = evaluate_real(args.data, args.control, args.flagship, parent, screen)
        simulation, provenance = simulation_components(
            args.simulations, lambda train, test: decisions(train, test, parent, screen),
        )
    if provenance["eligible_data_sha256"] != config["provenance"]["simulation_data_sha256"]:
        raise ValueError("Simulation data differ from the original calibration pool")
    truth = simulation["actual"].to_numpy()
    sim_metrics = {}
    for variant in VARIANTS:
        alarms = np.where(simulation[variant.name], -1, 1)
        metrics = fault_classification_metrics(truth, alarms)
        metrics.pop("event_detected")
        sim_metrics[variant.name] = {"micro_f1": float((truth == alarms).mean()), **metrics}
    report = {
        "config_sha256": sha256(args.config.read_bytes()).hexdigest(),
        "flagship": FLAGSHIP.name,
        "verified_flagship_windows": 432,
        "simulation": {**provenance, "windows": len(simulation), "metrics": sim_metrics},
        "settings": {variant.name: asdict(variant) for variant in VARIANTS},
        "models": real,
        "changed_decisions_from_flagship": differences,
        "paired_against_flagship": intervals,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    windows.to_csv(args.output / "predictions_by_window.csv", index=False)
    print(f"Verified {report['verified_flagship_windows']} flagship predictions and ran {len(VARIANTS)} configurations.")


if __name__ == "__main__":
    main()

# AI assistance: OpenAI Codex contributed to this file. See ATTRIBUTION.md.
