"""Measure benchmark accuracy as detectors gain more normal training windows."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from benchmark.replays.notebook_learning_curve import TRAINING_SIZES, WINDOW_ORDER
from process_sentinel.three_w.benchmark2_comparison import (
    FULL_ENSEMBLE, PCA_MODEL, ComparisonSettings, scaled_windows, score_candidates,
)
from process_sentinel.three_w.detection_evaluation import benchmark_control_cases
from process_sentinel.three_w.sensor_change import FULL_WINDOW_SCREEN, ChangeRule, fit_change_scorer
from process_sentinel.three_w.sensor_dynamics import DynamicsAlarm


def project_curves(data, runs):
    recipe = ComparisonSettings(**json.loads(Path("benchmark/configs/3w_benchmark2_comparison.json").read_text()))
    settings = json.loads(Path("benchmark/configs/3w_main_model.json").read_text())
    alarm = DynamicsAlarm(**settings["parent"], pca_weight=settings["relationship"]["weight"])
    rule = ChangeRule(**settings["screen"])
    legacy = runs / "3w-benchmark2-legacy/predictions_by_window.csv"

    torch.set_num_threads(1)
    rows = []
    with threadpool_limits(limits=1):
        for _, samples, control in benchmark_control_cases(data, legacy):
            for size in TRAINING_SIZES[:-1]:
                chosen = sorted(WINDOW_ORDER[:size])
                remap = {original: position for position, original in enumerate(chosen)}
                training = samples.train_long.loc[samples.train_long.id.isin(chosen)]
                subset = replace(
                    samples, train_long=training.assign(id=training.id.map(remap)),
                    train_labels=samples.train_labels[chosen],
                    train_metadata=tuple(replace(samples.train_metadata[original], sample_id=position)
                                         for position, original in enumerate(chosen)),
                )
                train, test, _ = scaled_windows(subset)
                scores, _ = score_candidates(train, test, recipe, device="cuda")
                ridge = fit_change_scorer(train, alarm, relationship_view="cross_sensor", device="cuda")
                decisions = {FULL_WINDOW_SCREEN: rule.predict(ridge(test))}
                for name in (PCA_MODEL, FULL_ENSEMBLE):
                    nominal, observed = scores[name]
                    decisions[name] = observed > max(float(nominal.max()), 1e-12)
                rows.extend(control.assign(model=name, training_windows=size, predicted=np.where(predicted, -1, 1))
                            for name, predicted in decisions.items())
            print(f"Refitted {control.instance_path.iloc[0]} at {TRAINING_SIZES[:-1]}", flush=True)

    full = pd.read_csv(runs / "3w-benchmark2-comparison-cuda/predictions_by_window.csv")
    full = full.loc[full.model.isin((PCA_MODEL, FULL_ENSEMBLE))]
    flagship = pd.read_csv(runs / "3w-main-model-cuda/predictions_by_window.csv")
    rows.extend(frame.assign(training_windows=TRAINING_SIZES[-1]) for frame in (
        full, flagship.loc[flagship.model.eq(FULL_WINDOW_SCREEN)],
    ))
    return pd.concat(rows, ignore_index=True)


def summarize(evidence, references):
    models = {}
    for name, rows in evidence.groupby("model"):
        reference = references[name].sort_index()
        histories, means = [], []
        for size in TRAINING_SIZES:
            fitted = rows.loc[rows.training_windows.eq(size)].set_index(["instance_path", "sample"]).sort_index()
            if len(reference) != 432 or not reference.index.is_unique or not fitted.actual.equals(reference.actual):
                raise ValueError(f"Test windows changed for {name} at size {size}")
            if not fitted.predicted.isin((-1, 1)).all():
                raise ValueError(f"Invalid decisions for {name}")
            if size == TRAINING_SIZES[-1] and not fitted.predicted.eq(reference.predicted).all():
                raise ValueError(f"Full training set disagrees with the benchmark for {name}")
            correct = fitted.actual.eq(fitted.predicted)
            means.append(float(correct.mean()))
            histories.append(correct.groupby(level="instance_path").mean().to_numpy())
        models[name] = {"quartiles": np.quantile(histories, [0.25, 0.50, 0.75], axis=1).tolist(), "mean": means}
    if models.keys() != references.keys():
        raise ValueError("Missing learning curves")
    return models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("research/results/3w_training_size_curves.json"))
    parser.add_argument("--reuse-project", action="store_true", help="Use existing project refit decisions")
    args = parser.parse_args()
    directory = args.runs / "3w-training-size-curves"
    directory.mkdir(parents=True, exist_ok=True)
    columns = ["model", "instance_path", "training_windows", "sample", "actual", "predicted"]
    project_file = directory / "project.csv"
    if args.reuse_project:
        project_rows = pd.read_csv(project_file)
    else:
        project_rows = project_curves(args.data, args.runs)[columns]
        project_rows.to_csv(project_file, index=False)
    reference_frames = [
        pd.read_csv(args.runs / "3w-benchmark2-comparison-cuda/predictions_by_window.csv"),
        pd.read_csv(args.runs / "3w-main-model-cuda/predictions_by_window.csv"),
        pd.read_csv("research/results/3w_fernandes_lof_predictions.csv"),
        pd.read_csv(args.runs / "3w-benchmark2-legacy/predictions_by_window.csv").rename(columns={"classifier": "model"})
        .replace({"model": {"Isolation Forest": "Vargas Isolation Forest"}}),
    ]
    reference_names = (PCA_MODEL, FULL_WINDOW_SCREEN, FULL_ENSEMBLE, "Vargas Isolation Forest", "Fernandes Local Outlier Factor")
    reference_rows = pd.concat(reference_frames, ignore_index=True)
    references = {
        name: rows.set_index(["instance_path", "sample"])
        for name, rows in reference_rows.loc[reference_rows.model.isin(reference_names)].groupby("model")
    }
    notebook_rows = [pd.read_csv(directory / file) for file in ("vargas.csv", "fernandes.csv")]
    combined = pd.concat([*notebook_rows, project_rows[columns]], ignore_index=True)
    models = summarize(combined, references)
    combined.to_csv(directory / "predictions_by_window.csv", index=False)
    results = {"training_windows": TRAINING_SIZES, "window_order_zero_based": WINDOW_ORDER,
               "recordings": 36, "test_windows": 432, "models": models}
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for name, values in models.items():
        print(name, ", ".join(f"{accuracy:.2%}" for accuracy in values["mean"]))


if __name__ == "__main__":
    main()
