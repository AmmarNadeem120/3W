"""Refit cross-sensor ridge and summarize overlap for all three detectors.

AI assistance: OpenAI Codex implemented the paired overlap check.
Claude (Anthropic) wrote the combined summary.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.validation.audit_sampler_overlap import separated_fit
from oil_well_fault_detection.three_w.benchmark2_comparison import fit_training_window_transform
from oil_well_fault_detection.three_w.detection_evaluation import aligned_benchmark_cases
from oil_well_fault_detection.three_w.sensor_change import FULL_WINDOW_SCREEN, ChangeRule, fit_change_scorer
from oil_well_fault_detection.three_w.sensor_dynamics import DynamicsAlarm


def replay(data_root, saved_predictions, config, device):
    reference = pd.read_csv(saved_predictions).query("model == @FULL_WINDOW_SCREEN")
    alarm = DynamicsAlarm(**config["parent"], pca_weight=config["relationship"]["weight"])
    rule = ChangeRule(**config["screen"])
    results = []

    def predict(train, test, train_count, test_count):
        transform, _ = fit_training_window_transform(train)
        score = fit_change_scorer(
            transform(train, train_count), alarm, relationship_view=config["relationship"]["view"], device=device,
        )
        return np.where(rule.predict(score(transform(test, test_count))), -1, 1)

    with threadpool_limits(limits=1):
        for data, samples, expected in aligned_benchmark_cases(data_root, reference):
            count = len(samples.train_metadata)
            test = samples.test_long
            nominal = samples.train_long
            original = predict(nominal, test, count, len(expected))
            if not np.array_equal(original, expected["predicted"]):
                raise ValueError(f"Original replay differs for {expected['instance_path'].iloc[0]}")
            fit_rows = {
                index for window in samples.train_metadata for index in range(window.start, window.end)
            }
            shared = [
                len(fit_rows.intersection(range(window.start, window.end)))
                for window in samples.test_metadata
            ]
            if any(shared):
                start = min(window.start for window in samples.train_metadata)
                test_start = min(window.start for window in samples.test_metadata)
                clean = separated_fit(data, start, test_start, count, 180)
                separated = predict(clean, test, count, len(expected))
            else:
                separated = original
            for mode, decisions in (("original", original), ("separated", separated)):
                results.append(expected[["instance_path", "sample", "actual"]].assign(
                    fit=mode, predicted=decisions, original_shared_readings=shared,
                ))
    return pd.concat(results, ignore_index=True)


DETECTORS = (("vargas.csv", "Vargas Isolation Forest"), ("fernandes.csv", "Fernandes LOF"),
             ("flagship.csv", "Cross-sensor ridge"))
KEY = ["instance_path", "sample", "fit"]


def protocol_metrics(rows):
    truth, predicted = rows.actual.to_numpy(), rows.predicted.to_numpy()
    tp = int(np.sum((truth == -1) & (predicted == -1)))
    fp = int(np.sum((truth == 1) & (predicted == -1)))
    fn = int(np.sum((truth == -1) & (predicted == 1)))
    tn = int(np.sum((truth == 1) & (predicted == 1)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    if not rows.groupby("instance_path").size().eq(12).all():
        raise ValueError("Expected 12 windows per recording")
    shared = rows.original_shared_readings.to_numpy() > 0
    return {
        "windows": len(rows), "correct": tp + tn,
        # Every recording contributes 12 windows, so the mean per-recording micro-F1 equals accuracy.
        "mean_micro_f1": (tp + tn) / len(rows),
        "faults_caught": tp, "false_alarms": fp,
        "fault_precision": precision, "fault_recall": recall,
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
        "fault_f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0,
        "overlapping_subset_correct": int(np.sum((truth == predicted) & shared)),
    }


def write_overlap_summary(output):
    frames, summary = [], {}
    for filename, name in DETECTORS:
        rows = pd.read_csv(output / filename).sort_values(KEY).reset_index(drop=True)
        if len(rows) != 864 or set(rows.fit) != {"original", "separated"}:
            raise ValueError(f"Expected both fits on all 432 windows in {filename}")
        original = rows[rows.fit == "original"].set_index(["instance_path", "sample"])
        separated = rows[rows.fit == "separated"].set_index(["instance_path", "sample"])
        if not original.index.equals(separated.index) or not original.actual.equals(separated.actual):
            raise ValueError(f"The two fits in {filename} must score identical windows")
        summary[name] = {
            "changed_decisions": int((original.predicted != separated.predicted).sum()),
            "original": protocol_metrics(original.reset_index()),
            "separated": protocol_metrics(separated.reset_index()),
        }
        frames.append(rows.assign(model=name))
    combined = pd.concat(frames, ignore_index=True)
    output.mkdir(parents=True, exist_ok=True)
    combined[["model", "fit", "instance_path", "sample", "actual", "predicted", "original_shared_readings"]].to_csv(
        output / "predictions.csv", index=False, lineterminator="\n")
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    for name, result in summary.items():
        print(name, result["original"]["correct"], "->", result["separated"]["correct"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--config", type=Path, default=Path("models/3w_main_model.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/3w-sampler-overlap"))
    args = parser.parse_args()
    result = replay(args.data_root, args.predictions, json.loads(args.config.read_bytes()), "cuda")
    args.output.mkdir(parents=True, exist_ok=True)
    result[["fit", "instance_path", "sample", "actual", "predicted", "original_shared_readings"]].to_csv(
        args.output / "flagship.csv", index=False, lineterminator="\n",
    )
    write_overlap_summary(args.output)


if __name__ == "__main__":
    main()
