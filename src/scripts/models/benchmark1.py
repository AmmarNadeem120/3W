"""Evaluate project detectors and the adapted LOF on the pinned Benchmark 1 folds."""

from __future__ import annotations

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import LocalOutlierFactor
from threadpoolctl import threadpool_limits

from oil_well_fault_detection.three_w.benchmark2_comparison import (
    DAE_MODEL, FULL_ENSEMBLE, LSTM, PCA_MODEL, TRANSFORMER, score_candidates,
)
from oil_well_fault_detection.three_w.benchmark2_models import ComparisonSettings
from oil_well_fault_detection.three_w.detection_evaluation import window_features
from oil_well_fault_detection.three_w.metrics import fault_classification_metrics
from oil_well_fault_detection.three_w.sensor_change import ChangeRule, block_shift_features
from oil_well_fault_detection.three_w.sensor_dynamics import DynamicsAlarm, _fit_prototypes, fit_component_scorer
from src.validation.ensemble_overlap import write_report


SCENARIOS = ("Real only", "Simulated only", "Hand-drawn only", "Real + simulated",
             "Real + hand-drawn", "Simulated + hand-drawn", "All three sources")
MODEL_IDS = {PCA_MODEL: "pca", DAE_MODEL: "autoencoder", LSTM: "lstm",
             TRANSFORMER: "transformer", FULL_ENSEMBLE: "ensemble"}


def score_fold(train, test, settings, parent, screen, relationship, multiplier):
    # The original notebook supplies five-reading healthy training windows and
    # 60-reading test windows. Score 12 comparable five-reading blocks, pooling
    # their scores before each detector makes one decision for the original window.
    count, width, channels = test.shape
    block_width = train.shape[1]
    if len(train) < 2 or width % block_width or not np.isfinite(train).all() or not np.isfinite(test).all():
        raise ValueError("Expected finite, equal-length blocks and at least two healthy reference windows")
    blocks = test.reshape(-1, block_width, channels)

    def pool(values):
        return values.reshape(count, -1).mean(axis=1)

    # Keep the original number of optimizer updates per epoch approximately
    # constant when a training mix contains hundreds of simulated windows.
    forecast_updates = ceil(9 / settings.forecast_batch_size)
    reconstruction_updates = ceil((9 * 180) / settings.denoising_batch_size)
    fold_settings = replace(
        settings,
        forecast_batch_size=ceil(len(train) / forecast_updates),
        denoising_batch_size=ceil(len(train) * block_width / reconstruction_updates),
    )
    scores, _ = score_candidates(train, blocks, fold_settings)
    decisions = {}
    for name, (healthy, observed) in scores.items():
        base = max(float(healthy.max()), 1e-12)
        cutoff = base * multiplier if name == FULL_ENSEMBLE else base
        decisions[MODEL_IDS[name]] = pool(observed) > cutoff

    base = fit_component_scorer(
        train, ((parent.neighbors, parent.metric),),
        lags=(1, 2, 3), relationship_view=relationship,
    )(blocks)
    shift = _fit_prototypes(block_shift_features(train, 1), parent.neighbors, parent.metric)
    decisions["flagship"] = screen.predict(pd.DataFrame({
        "base": pool(parent.scores(base, relationship_view=relationship)),
        screen.view: pool(shift(block_shift_features(blocks, 1))),
    }))

    # Fernandes's six summaries, Euclidean novelty LOF and its published offset.
    lof = LocalOutlierFactor(n_neighbors=min(20, len(train) - 1), novelty=True,
                            metric="euclidean", contamination="auto")
    lof.fit(window_features(train))
    decisions["fernandes_b1"] = pool(lof.score_samples(window_features(blocks))) < lof.offset_
    return {model: "".join(str(int(prediction)) for prediction in alarm) for model, alarm in decisions.items()}


def evaluate(replay_dir, policy_path):
    replay = json.loads((replay_dir / "replay.json").read_bytes())
    settings = ComparisonSettings(**json.loads(Path("models/3w_benchmark2_comparison.json").read_bytes()))
    ridge = json.loads(Path("models/3w_main_model.json").read_bytes())
    relationship = ridge["relationship"]
    parent = DynamicsAlarm(**ridge["parent"], pca_weight=relationship["weight"])
    screen = ChangeRule(**ridge["screen"])
    policy_bytes = policy_path.read_bytes()
    policy = json.loads(policy_bytes)
    if policy["ensemble_model"] != FULL_ENSEMBLE:
        raise ValueError("Run the log-average calibration first")
    multiplier = policy["relative_cutoff"]
    scenarios = {str(i): {"label": label, "predictions": {}} for i, label in enumerate(SCENARIOS, 1)}
    windows, expected = [], {}
    with np.load(replay_dir / "folds.npz") as arrays:
        for fold in replay["folds"]:
            prefix = fold["prefix"]
            train, test = arrays[prefix + "_train"], arrays[prefix + "_test"]
            path = "1/" + fold["recording"]
            rows = [
                {"path": path, "sample": index, "actual": label, "offset": offset,
                 "well": fold["recording"].split("_")[0], "event": 1}
                for index, (label, offset) in enumerate(zip(fold["test_labels"], fold["offsets"], strict=True))
            ]
            if fold["scenario"] == 1:
                expected[path] = rows
                windows.extend(rows)
            if rows != expected[path]:
                raise ValueError(f"Test windows changed between training-source mixes for {path}")
            decisions = score_fold(train, test, settings, parent, screen, relationship["view"], multiplier)
            decisions.update(fold["vargas"])
            scenario = scenarios[str(fold["scenario"])]["predictions"]
            for model, labels in decisions.items():
                scenario[model] = scenario.get(model, "") + labels
            print(f"Fitted {SCENARIOS[fold['scenario'] - 1]} and scored {path} ({len(train)} healthy fitting windows)", flush=True)
    if len(windows) != 225:
        raise ValueError("Expected 225 held-out windows")
    truth = np.where([row["actual"] for row in windows], -1, 1)
    for scenario in scenarios.values():
        scenario["results"] = {}
        for model, labels in scenario["predictions"].items():
            prediction = np.fromiter((-1 if label == "1" else 1 for label in labels), dtype=int)
            metric = fault_classification_metrics(truth, prediction)
            scenario["results"][model] = {
                "mean_micro_f1": float(np.mean(truth == prediction)),
                **{name: metric[name] for name in ("fault_precision", "fault_recall", "false_positive_rate", "confusion")},
            }
    return {
        "windows": windows, "scenarios": scenarios, "published_check": replay["published_check"],
        "cuda": torch.cuda.get_device_name(0), "ensemble_cutoff_multiplier": multiplier,
        "ensemble_validation_policy_sha256": sha256(policy_bytes).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", type=Path, default=Path("runs/benchmark1"))
    parser.add_argument("--policy", type=Path, default=Path("runs/3w-claim-7/validation_policy.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/benchmark1/results.json"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        write_report(args.output, evaluate(args.folds, args.policy))


if __name__ == "__main__":
    main()
