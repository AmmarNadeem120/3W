"""Combine the overlap refits of Vargas, Fernandes, and the flagship into one comparison.

Reads the three per-detector decision files written by audit_sampler_overlap.py and
flagship_overlap.py (published fit and overlap-removed fit on the same 432 windows) and
writes predictions.csv and summary.json.

AI assistance: Claude (Anthropic) wrote this summary step.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("runs/3w-sampler-overlap"))
    parser.add_argument("--output", type=Path, default=Path("runs/3w-sampler-overlap"))
    args = parser.parse_args()
    frames, summary = [], {}
    for filename, name in DETECTORS:
        rows = pd.read_csv(args.input / filename).sort_values(KEY).reset_index(drop=True)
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
    args.output.mkdir(parents=True, exist_ok=True)
    combined[["model", "fit", "instance_path", "sample", "actual", "predicted", "original_shared_readings"]].to_csv(
        args.output / "predictions.csv", index=False, lineterminator="\n")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    for name, result in summary.items():
        print(name, result["original"]["correct"], "->", result["separated"]["correct"])


if __name__ == "__main__":
    main()
