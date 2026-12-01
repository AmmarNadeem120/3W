#!/usr/bin/env python
"""Select on simulations and score the frozen sensor-dynamics detector."""

from __future__ import annotations

import argparse
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from process_sentinel.three_w.benchmark2_comparison import CONTROL, PUBLISHED_DATA_SHA256, scaled_windows
from process_sentinel.three_w.detection_evaluation import (
    benchmark_control_cases,
    instance_metrics,
    paired_well_intervals,
    simulation_components,
    summarize_models,
)
from process_sentinel.three_w.sensor_dynamics import (
    DISTANCE_SETTINGS,
    FULL,
    STACKED,
    SUFFIX_LENGTHS,
    DynamicsAlarm,
    StackedAlarm,
    component_scores,
    select_alarm,
    select_stacked_alarm,
)
# Preserve the fixed 8.80% calibration ceiling for the completed runs.
SIMULATED_BUDGET = 225 / 2556


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def evaluate(
    data_root: Path, baseline_path: Path, alarm: DynamicsAlarm | StackedAlarm,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    predictions = []
    timings = []
    if isinstance(alarm, DynamicsAlarm):
        variants = alarm.ablations()
        distance_settings = ((alarm.neighbors, alarm.metric),)
        suffix_lengths = (alarm.suffix_seconds,) if alarm.suffix_seconds else ()
    else:
        variants = {STACKED: alarm}
        distance_settings = DISTANCE_SETTINGS
        suffix_lengths = ()
    for _, samples, expected in benchmark_control_cases(data_root, baseline_path):
        predictions.append(expected)
        path = expected["instance_path"].iloc[0]
        train, test, _ = scaled_windows(samples)
        scores, fit, score = component_scores(train, test, distance_settings, suffix_lengths=suffix_lengths)
        k, distance = distance_settings[0]
        column_suffix = f"{k}_{distance}"
        component_columns = {
            f"{view}_log_distance": scores[f"{view}_{column_suffix}"].to_numpy()
            for view in ("level", "pca", "forecast")
        }
        if suffix_lengths:
            component_columns["suffix_log_distance"] = scores[
                f"level{suffix_lengths[0]}_{column_suffix}"
            ].to_numpy()
        timings.append({
            "instance_path": path, "training_seconds": fit, "testing_seconds": score,
        })
        for name, variant in variants.items():
            margins = variant.scores(scores)
            predictions.append(expected.assign(
                model=name, predicted=np.where(margins > variant.log_threshold, -1, 1),
                score=np.exp(margins), threshold=np.exp(variant.log_threshold),
                **component_columns,
            ))
    return pd.concat(predictions, ignore_index=True), pd.DataFrame(timings)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate", "evaluate", "calibrate-stacked", "evaluate-stacked"))
    parser.add_argument("data_root", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/3w-sensor-dynamics"))
    parser.add_argument("--multiscale", action="store_true")
    parser.add_argument("--baseline", type=Path, default=Path(
        "runs/3w-benchmark2-legacy/predictions_by_window.csv"
    ))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    freeze = args.output / "calibration.json"

    if args.phase == "calibrate":
        with threadpool_limits(limits=1):
            scorer = partial(component_scores, suffix_lengths=SUFFIX_LENGTHS if args.multiscale else ())
            components, provenance = simulation_components(args.data_root, scorer)
            result = {**provenance, **select_alarm(components, SIMULATED_BUDGET, multiscale=args.multiscale)}
        components.to_csv(args.output / "simulation_components.csv", index=False)
        write_json(freeze, result)
        print(json.dumps(result["selected"], indent=2))
        return
    if args.phase == "calibrate-stacked":
        with threadpool_limits(limits=1):
            components = pd.read_csv(args.data_root)
            result = select_stacked_alarm(components, SIMULATED_BUDGET)
        write_json(args.output / "calibration-stacked.json", result)
        print(json.dumps(result["selected"], indent=2))
        return

    stacked = args.phase == "evaluate-stacked"
    if stacked:
        freeze = args.output / "calibration-stacked.json"
    frozen = freeze.read_bytes()
    artifact = json.loads(frozen)
    selection = artifact["selected"]
    if stacked:
        alarm = StackedAlarm(**artifact["alarm"])
    else:
        alarm = DynamicsAlarm(**{
            key: selection[key] for key in DynamicsAlarm.__dataclass_fields__ if key in selection
        })
    with threadpool_limits(limits=1):
        windows, timings = evaluate(args.data_root, args.baseline, alarm)
    cases = instance_metrics(windows)
    model_count = 2 if stacked else 5
    if not windows.groupby("model").size().eq(432).all() or len(cases) != 36 * model_count:
        raise ValueError("Expected 432 fixed windows for each reference and ablation")
    primary = STACKED if stacked else FULL
    report = {
        "calibration_sha256": sha256(frozen).hexdigest(),
        "real_data_sha256": PUBLISHED_DATA_SHA256,
        "selected_on_simulation": selection,
        "models": summarize_models(cases, windows),
        "paired_against_reference": {
            CONTROL: paired_well_intervals(cases)[primary],
        },
        "timing_seconds_including_features": timings[["training_seconds", "testing_seconds"]]
        .agg(["mean", "std"]).to_dict(),
    }
    windows.to_csv(args.output / "predictions_by_window.csv", index=False)
    cases.to_csv(args.output / "metrics_by_instance.csv", index=False)
    timings.to_csv(args.output / "timing_by_instance.csv", index=False)
    write_json(args.output / "summary.json", report)
    for model, result in report["models"].items():
        fault = result["pooled_fault_metrics"]
        print(f"{model}: micro-F1={result['paper_mean']['paper_f1']:.6f}, "
              f"fault F1={fault['fault_f1']:.6f}, FPR={fault['false_positive_rate']:.6f}, "
              f"events={result['events_detected']}/{result['instances']}")


if __name__ == "__main__":
    main()

# AI assistance: OpenAI Codex contributed to this file. See ATTRIBUTION.md.
