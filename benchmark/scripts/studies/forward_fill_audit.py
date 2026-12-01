"""Trace real missing readings and the alarm changes caused by causal fill."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from process_sentinel.three_w.benchmark2_comparison import scaled_windows
from process_sentinel.three_w.detection_evaluation import benchmark_control_cases
from process_sentinel.three_w.schema import SENSOR_COLUMNS
from process_sentinel.three_w.sensor_dynamics import DynamicsAlarm, component_scores

from benchmark.scripts.studies.sensor_input_ablation import prepare_windows


def pressure_history(frame, metadata):
    """Count missing pressure cells by where their most recent reading exists."""
    sensors = [sensor for sensor in SENSOR_COLUMNS if sensor.startswith("P-")]
    counts = Counter()
    for sensor in sensors:
        values = frame[sensor].to_numpy(dtype=float)
        missing = np.isnan(values)
        last_seen = np.maximum.accumulate(np.where(missing, -1, np.arange(len(values))))
        for window in metadata:
            previous = last_seen[window.start:window.end][missing[window.start:window.end]]
            counts["earlier_in_window"] += int((previous >= window.start).sum())
            counts["before_window_only"] += int(((previous >= 0) & (previous < window.start)).sum())
            counts["no_prior_reading_in_recording"] += int((previous < 0).sum())
    return counts


def trace_gaps(frame, metadata, filled, path, split, changes, gaps):
    timestamps = pd.to_datetime(frame["timestamp"], format="mixed")
    for sensor in SENSOR_COLUMNS:
        values = frame[sensor].to_numpy(dtype=float)
        modified = filled[sensor].to_numpy().reshape(len(metadata), 180)
        for sample_index, window in enumerate(metadata):
            segment = values[window.start:window.end]
            previous = np.maximum.accumulate(np.where(np.isnan(segment), -1, np.arange(len(segment))))
            for offset in np.flatnonzero(np.isnan(segment) & (modified[sample_index] != 0)):
                row = window.start + offset
                prior = previous[offset]
                age = None if prior < 0 else (
                    timestamps.iloc[row] - timestamps.iloc[window.start + prior]
                ).total_seconds()
                changes.append({
                    "instance_path": path, "split": split, "sample": int(window.sample_id),
                    "sensor": sensor, "raw_row": int(row), "age_seconds": age,
                    "fill": "carry" if age is not None else "training median",
                })
        flagged_rows = {
            item["raw_row"] for item in changes
            if item["instance_path"] == path and item["sensor"] == sensor and item["split"] == split
        }
        if not flagged_rows:
            continue
        missing = np.isnan(values)
        edges = np.flatnonzero(np.diff(np.r_[False, missing, False]))
        for start, stop in zip(edges[::2], edges[1::2]):
            if not any(start <= row < stop for row in flagged_rows):
                continue
            before = None if start == 0 else float(values[start - 1])
            after = None if stop == len(values) else float(values[stop])
            gaps.append({
                "instance_path": path, "split": split, "sensor": sensor,
                "first_missing_row": int(start), "last_missing_row": int(stop - 1),
                "missing_observations": int(stop - start),
                "first_missing_time": str(timestamps.iloc[start]),
                "last_missing_time": str(timestamps.iloc[stop - 1]),
                "last_observed_before_gap": before, "first_observed_after_gap": after,
                "observed_change_across_gap": None if before is None or after is None else after - before,
            })


def audit(data_root: Path, predictions: Path, calibration: Path):
    selected = json.loads(calibration.read_text(encoding="utf-8"))["selected"]
    alarm = DynamicsAlarm(**{
        key: selected[key] for key in DynamicsAlarm.__dataclass_fields__ if key in selected
    })
    changes, gaps, flips = [], [], []
    affected = []
    pressure_histories = defaultdict(Counter)
    for frame, samples, reference in benchmark_control_cases(data_root, predictions):
        path = reference["instance_path"].iloc[0]
        filled, counts_train, counts_test = prepare_windows(frame, samples, True, False)
        for split, count, metadata, long in (
            ("train", counts_train, samples.train_metadata, filled.train_long),
            ("test", counts_test, samples.test_metadata, filled.test_long),
        ):
            pressure_histories[split].update(pressure_history(frame, metadata))
            if count["changed_by_fill"]:
                trace_gaps(frame, metadata, long, path, split, changes, gaps)
        if not counts_train["changed_by_fill"] and not counts_test["changed_by_fill"]:
            continue
        decisions = []
        diagnostics = {}
        changed_sensors = sorted({item["sensor"] for item in changes if item["instance_path"] == path})
        fault = reference["actual"].to_numpy() == -1
        for name, inputs in (("zero_fill", samples), ("causal_fill", filled)):
            train, test, _ = scaled_windows(inputs)
            components, _, _ = component_scores(train, test, ((alarm.neighbors, alarm.metric),))
            scores = alarm.scores(components)
            decisions.append(scores > alarm.log_threshold)
            diagnostics[name] = {
                "normal_test_score_range": [float(np.exp(scores[~fault]).min()), float(np.exp(scores[~fault]).max())],
                "fault_test_score_range": [float(np.exp(scores[fault]).min()), float(np.exp(scores[fault]).max())],
                "train_sensor_mean": inputs.train_long[changed_sensors].mean().to_dict(),
                "train_sensor_sd": inputs.train_long[changed_sensors].std(ddof=0).to_dict(),
            }
        affected.append({"instance_path": path, "treatments": diagnostics})
        for row, zero, carry in zip(reference.to_dict("records"), *decisions):
            if zero != carry:
                flips.append({
                    "instance_path": path, "sample": int(row["sample"]), "period": row["period"],
                    "fault_window": row["actual"] == -1, "new_alarm": bool(carry),
                })
    detail = pd.DataFrame(changes)
    counts = detail.groupby(["instance_path", "sensor", "split", "fill"]).size().reset_index(name="cells")
    ages = detail["age_seconds"].dropna()
    labels = Counter(
        ("fault" if item["fault_window"] else "normal", "gained" if item["new_alarm"] else "lost")
        for item in flips
    )
    return {
        "changed_sampled_cells": len(detail),
        "changed_unique_raw_cells": len(detail.drop_duplicates(["instance_path", "sensor", "raw_row"])),
        "missing_pressure_cells_by_available_history": {
            split: dict(counts) for split, counts in pressure_histories.items()
        },
        "by_case_sensor_split_and_method": counts.to_dict("records"),
        "stale_carried_cells": {str(limit): int((ages > limit).sum()) for limit in (10, 30, 60, 120)},
        "oldest_carried_value_seconds": None if ages.empty else float(ages.max()),
        "raw_gaps": gaps,
        "alarm_flip_counts": {f"{label}_{direction}": count for (label, direction), count in labels.items()},
        "alarm_flips": flips,
        "affected_recording_diagnostics": affected,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("--control", type=Path, default=Path("runs/3w-benchmark2-legacy/predictions_by_window.csv"))
    parser.add_argument("--run", type=Path, default=Path("runs/3w-sensor-dynamics"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        result = audit(args.data_root, args.control, args.run / "calibration.json")
    output = json.dumps(result, indent=2, allow_nan=False) + "\n"
    (args.run / "forward_fill_audit.json").write_text(output, encoding="utf-8")
    print(json.dumps({
        key: value for key, value in result.items()
        if key not in ("raw_gaps", "alarm_flips", "affected_recording_diagnostics")
    }, indent=2))


if __name__ == "__main__":
    main()

# AI assistance: OpenAI Codex contributed to this file. See ATTRIBUTION.md.
