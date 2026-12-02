"""Apply the same overlap removal to the frozen cross-sensor ridge detector.

AI assistance: OpenAI Codex implemented the paired overlap check.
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--config", type=Path, default=Path("models/3w_main_model.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/3w-sampler-overlap/flagship.csv"))
    args = parser.parse_args()
    result = replay(args.data_root, args.predictions, json.loads(args.config.read_bytes()), "cuda")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result[["fit", "instance_path", "sample", "actual", "predicted", "original_shared_readings"]].to_csv(
        args.output, index=False, lineterminator="\n",
    )


if __name__ == "__main__":
    main()
