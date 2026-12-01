"""Verify CUDA training and package its real benchmark decisions."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from process_sentinel.three_w.benchmark2_comparison import DAE_MODEL, FULL_ENSEMBLE, LSTM, PCA_MODEL, TRANSFORMER
from process_sentinel.three_w.sensor_change import FULL_WINDOW_SCREEN


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("research/results/3w_cuda_training.json"))
    args = parser.parse_args()
    comparison = args.runs / "3w-benchmark2-comparison-cuda"
    summary = read_json(comparison / "summary.json")
    ridge = read_json(args.runs / "3w-main-model-cuda/summary.json")
    fits = read_json(comparison / "training.json")
    epochs = summary["settings"]["training_epochs"]
    paths = sorted(fit["instance_path"] for fit in fits)
    if len(paths) != 36 or len(set(paths)) != 36 or ridge["ridge_fit_device"] != summary["fit_device"]:
        raise ValueError("Inconsistent CUDA fit cohort or device")
    for fit in fits:
        for model in (DAE_MODEL, LSTM, TRANSFORMER):
            if fit["verified_cuda_updates"][model] != "cuda:0" or len(fit["training_loss_by_epoch"][model]) != epochs:
                raise ValueError(f"Missing GPU training evidence for {model}")

    losses = {}
    for model in (DAE_MODEL, LSTM, TRANSFORMER):
        histories = np.asarray([fit["training_loss_by_epoch"][model] for fit in fits])
        if not np.isfinite(histories).all() or (histories <= 0).any():
            raise ValueError(f"Invalid training losses for {model}")
        losses[model] = np.quantile(histories, [0.25, 0.50, 0.75], axis=0).tolist()

    report = {"gpu": summary["fit_device"], "torch": summary["packages"]["torch"],
              "epochs": epochs, "updated_neural_fits": 3 * len(fits), "recordings": paths,
              "training_loss_quartiles": losses, "models": {}}
    for directory, names in [
        ("3w-benchmark2-comparison", {"pca": PCA_MODEL, "autoencoder": DAE_MODEL, "lstm": LSTM,
                                      "transformer": TRANSFORMER, "ensemble": FULL_ENSEMBLE}),
        ("3w-main-model", {"flagship": FULL_WINDOW_SCREEN}),
    ]:
        gpu = pd.read_csv(args.runs / (directory + "-cuda") / "predictions_by_window.csv").set_index(
            ["model", "instance_path", "sample"],
        ).sort_index()
        if not gpu.index.is_unique:
            raise ValueError("Duplicate benchmark decision")
        for model_id, name in names.items():
            rerun = gpu.loc[name]
            expected = pd.MultiIndex.from_product([paths, range(12)], names=rerun.index.names)
            if not rerun.index.equals(expected):
                raise ValueError(f"Test window alignment changed for {name}")
            if not rerun.predicted.isin([1, -1]).all():
                raise ValueError(f"Invalid decisions for {name}")
            alarm, fault = rerun.predicted.eq(-1), rerun.actual.eq(-1)
            report["models"][model_id] = {
                "micro_f1": float(alarm.eq(fault).mean()), "faults_caught": int((fault & alarm).sum()),
                "false_alarms": int((~fault & alarm).sum()),
                "decisions": "".join(alarm.map({True: "1", False: "0"})),
            }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
