"""Reproduce the three ridge detector revisions that led to the flagship."""

from __future__ import annotations

import argparse
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from oil_well_fault_detection.three_w.benchmark2_comparison import CONTROL, PUBLISHED_DATA_SHA256, scaled_windows
from oil_well_fault_detection.three_w.detection_evaluation import (
    benchmark_control_cases,
    instance_metrics,
    paired_well_intervals,
    simulation_components,
    summarize_models,
)
from oil_well_fault_detection.three_w.sensor_change import (
    VIEWS, ChangeRule, evaluate_change_rules, score_change_components, select_change_rules,
)
from oil_well_fault_detection.three_w.sensor_dynamics import (
    FULL,
    SUFFIX_LENGTHS,
    DynamicsAlarm,
    component_scores,
    select_alarm,
)
from src.scripts.studies.ridge_weight_selection import load_alarm


# Preserve the fixed 8.80% calibration ceiling for the completed runs.
SIMULATED_BUDGET = 225 / 2556


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def evaluate(
    data_root: Path, baseline_path: Path, alarm: DynamicsAlarm,
) -> pd.DataFrame:
    predictions = []
    variants = alarm.ablations()
    distance_settings = ((alarm.neighbors, alarm.metric),)
    suffix_lengths = (alarm.suffix_seconds,) if alarm.suffix_seconds else ()
    for _, samples, expected in benchmark_control_cases(data_root, baseline_path):
        predictions.append(expected)
        train, test, _ = scaled_windows(samples)
        scores = component_scores(train, test, distance_settings, suffix_lengths=suffix_lengths)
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
        for name, variant in variants.items():
            margins = variant.scores(scores)
            predictions.append(expected.assign(
                model=name, predicted=np.where(margins > variant.log_threshold, -1, 1),
                score=np.exp(margins), threshold=np.exp(variant.log_threshold),
                **component_columns,
            ))
    return pd.concat(predictions, ignore_index=True)


def run_levels_revision(args):
    freeze = args.output / "calibration.json"

    if args.phase == "calibrate":
        with threadpool_limits(limits=1):
            scorer = partial(component_scores, suffix_lengths=SUFFIX_LENGTHS if args.multiscale else ())
            components, provenance = simulation_components(args.data_root, scorer)
            result = {**provenance, **select_alarm(components, SIMULATED_BUDGET, multiscale=args.multiscale)}
        write_json(freeze, result)
        print(json.dumps(result["selected"], indent=2))
        return
    frozen = freeze.read_bytes()
    selection = json.loads(frozen)["selected"]
    alarm = DynamicsAlarm(**{
        key: selection[key] for key in DynamicsAlarm.__dataclass_fields__ if key in selection
    })
    with threadpool_limits(limits=1):
        windows = evaluate(args.data_root, args.control, alarm)
    cases = instance_metrics(windows)
    if not windows.groupby("model").size().eq(432).all() or len(cases) != 36 * 5:
        raise ValueError("Expected 432 fixed windows for each reference and ablation")
    primary = FULL
    report = {
        "calibration_sha256": sha256(frozen).hexdigest(),
        "real_data_sha256": PUBLISHED_DATA_SHA256,
        "selected_on_simulation": selection,
        "models": summarize_models(cases, windows),
        "paired_against_reference": {
            CONTROL: paired_well_intervals(cases)[primary],
        },
    }
    windows.to_csv(args.output / "predictions_by_window.csv", index=False)
    cases.to_csv(args.output / "metrics_by_instance.csv", index=False)
    write_json(args.output / "summary.json", report)
    for model, result in report["models"].items():
        fault = result["pooled_fault_metrics"]
        print(f"{model}: micro-F1={result['paper_mean']['paper_f1']:.6f}, "
              f"fault F1={fault['fault_f1']:.6f}, FPR={fault['false_positive_rate']:.6f}, "
              f"events={result['events_detected']}/{result['instances']}")



def run_screen_revision(args):
    original = args.original.read_bytes()
    source = json.loads(original)
    parent = load_alarm(source)
    digest = sha256(original).hexdigest()
    calibration = args.output / "calibration.json"
    with threadpool_limits(limits=1):
        if args.phase == "calibrate":
            components, provenance = simulation_components(
                args.data_root, lambda train, test: score_change_components(
                    train, test, parent,
                ),
            )
            selected = select_change_rules(
                components, parent, source["false_positive_rate_budget"],
                views=VIEWS,
            )
            write_json(calibration, {
                **provenance, **selected, "original_sha256": digest,
            })
            print(json.dumps(selected["selected"], indent=2))
            return
        frozen = calibration.read_bytes()
        selected = json.loads(frozen)
        if selected["original_sha256"] != digest:
            raise ValueError("Calibration requires a different frozen parent")
        variants = {name: ChangeRule(**row["rule"]) for name, row in selected["selected"].items()}
        report, windows = evaluate_change_rules(
            args.data_root, args.control, parent, variants,
        )
    report["calibration_sha256"] = sha256(frozen).hexdigest()
    report["simulation"] = {key: value for key, value in selected.items() if key != "grid"}
    write_json(args.output / "summary.json", report)
    windows.to_csv(args.output / "predictions_by_window.csv", index=False)
    for name, model in report["models"].items():
        print(name, model["paper_mean"]["paper_f1"], model["pooled_fault_metrics"]["confusion"])



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    revisions = parser.add_subparsers(required=True)
    levels = revisions.add_parser("levels", help="Initial and short-window revisions")
    levels.add_argument("--multiscale", action="store_true")
    levels.set_defaults(run=run_levels_revision)
    screen = revisions.add_parser("screen", help="Borderline screen revision")
    screen.add_argument("--original", type=Path, default=Path("runs/3w-sensor-dynamics-multiscale/calibration.json"))
    screen.set_defaults(run=run_screen_revision)
    for command, output in ((levels, "3w-sensor-dynamics"), (screen, "3w-sensor-change")):
        command.add_argument("phase", choices=("calibrate", "evaluate"))
        command.add_argument("data_root", type=Path)
        command.add_argument("--output", type=Path, default=Path("runs") / output)
        command.add_argument("--control", type=Path, default=Path("runs/3w-benchmark2-legacy/predictions_by_window.csv"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    args.run(args)


if __name__ == "__main__":
    main()

# AI assistance: OpenAI Codex contributed to this file. See ATTRIBUTION.md.
