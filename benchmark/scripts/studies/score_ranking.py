"""Measure ranking quality on the same 432 real windows used by the explorer."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import auc, average_precision_score, roc_auc_score, roc_curve

from process_sentinel.three_w.benchmark2_comparison import DAE_MODEL, FULL_ENSEMBLE, LSTM, PCA_MODEL, TRANSFORMER
from process_sentinel.three_w.sensor_change import FULL_WINDOW_SCREEN


KEYS = ["instance_path", "sample"]
PROJECT_MODELS = (PCA_MODEL, DAE_MODEL, LSTM, TRANSFORMER, FULL_ENSEMBLE)


def load_scores(runs, vargas_scores, fernandes_scores):
    project = pd.read_csv(runs / "3w-benchmark2-comparison-cuda/predictions_by_window.csv")
    project = project.loc[project.model.isin(PROJECT_MODELS)]
    project = project.assign(margin=project.score - project.threshold)

    ridge_dir = runs / "3w-main-model-cuda"
    screen = json.loads((ridge_dir / "summary.json").read_text(encoding="utf-8"))["frozen_config"]["screen"]
    ridge = pd.read_csv(ridge_dir / "predictions_by_window.csv")
    ridge = ridge.loc[ridge.model.eq(FULL_WINDOW_SCREEN)]
    base_margin = np.log(ridge.base_ratio) - screen["threshold"]
    shift_margin = np.log(ridge.auxiliary_ratio) - screen["evidence"]
    # The minimum represents AND, and the maximum represents OR.
    ridge = ridge.assign(margin=np.minimum(base_margin, np.maximum(base_margin - screen["band_or_weight"], shift_margin)))

    vargas = pd.read_csv(vargas_scores)
    replay = pd.read_csv(runs / "3w-benchmark2-legacy/predictions_by_window.csv")
    reference = replay.loc[replay.classifier.eq("Isolation Forest")]
    fields = ["actual", "predicted"]
    if not vargas.set_index(KEYS)[fields].sort_index().equals(reference.set_index(KEYS)[fields].sort_index()):
        raise ValueError("Vargas score trace differs from the verified predictions")
    vargas = vargas.assign(model="Vargas Isolation Forest", margin=vargas.score)
    fernandes = pd.read_csv(fernandes_scores)
    if not fernandes.set_index(KEYS)[fields].sort_index().equals(
        pd.read_csv("research/results/3w_fernandes_lof_predictions.csv").set_index(KEYS)[fields].sort_index()
    ):
        raise ValueError("Fernandes score trace differs from the verified predictions")
    fernandes = fernandes.assign(model="Fernandes Local Outlier Factor", margin=fernandes.outlier_score)

    columns = ["model", *KEYS, "actual", "predicted", "margin"]
    return pd.concat([frame[columns] for frame in (project, ridge, vargas, fernandes)], ignore_index=True)


def average_roc_curve(curves):
    """Average recall at each false-positive rate, retaining vertical ROC segments."""
    grid = np.unique(np.concatenate([fpr for fpr, _ in curves]))
    bounds = []
    for fpr, recall in curves:
        rates, first, counts = np.unique(fpr, return_index=True, return_counts=True)
        lower, upper = recall[first], recall[first + counts - 1]
        at_grid = []
        for rate in grid:
            right = np.searchsorted(rates, rate)
            if rates[right] == rate:
                at_grid.append((lower[right], upper[right]))
            else:
                # Connect the end of the previous vertical step to the start of the next.
                fraction = (rate - rates[right - 1]) / (rates[right] - rates[right - 1])
                interpolated = upper[right - 1] + fraction * (lower[right] - upper[right - 1])
                at_grid.append((interpolated, interpolated))
        bounds.append(at_grid)
    return np.repeat(grid, 2), np.mean(bounds, axis=0).ravel()


def summarize(scores):
    expected = scores.loc[scores.model.eq("Vargas Isolation Forest")].set_index(KEYS).actual.sort_index()
    if len(expected) != 432 or not expected.index.is_unique or scores.model.nunique() != 8:
        raise ValueError("Expected eight detectors on the original 432 test windows")
    models = {}
    for name, frame in scores.groupby("model"):
        trace = frame.set_index(KEYS).sort_index()
        if not trace.actual.equals(expected) or not np.isfinite(trace.margin).all():
            raise ValueError(f"Invalid score or test-window alignment for {name}")
        if not trace.margin.gt(0).eq(trace.predicted.eq(-1)).all():
            raise ValueError(f"Score threshold disagrees with the saved alarms for {name}")
        aucs, precisions, curves = [], [], []
        for _, recording in trace.groupby(level="instance_path"):
            fault = recording.actual.eq(-1)
            if len(recording) != 12 or fault.sum() != 6:
                raise ValueError("Expected six fault and six normal windows per recording")
            aucs.append(roc_auc_score(fault, recording.margin))
            precisions.append(average_precision_score(fault, recording.margin))
            fpr, recall, _ = roc_curve(fault, recording.margin, drop_intermediate=False)
            curves.append((fpr, recall))
        fpr, recall = average_roc_curve(curves)
        mean_auc = float(np.mean(aucs))
        if not np.isclose(auc(fpr, recall), mean_auc, atol=1e-12, rtol=0):
            raise ValueError(f"Displayed ROC area differs from the mean recording AUC for {name}")
        models[name] = {
            "roc_auc": mean_auc, "average_precision": float(np.mean(precisions)),
            "roc_curve": list(zip(fpr.tolist(), recall.tolist())),
        }
    return {"test_windows": len(expected), "recordings": 36, "aggregation": "mean of recording metrics", "models": models}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--vargas-scores", type=Path)
    parser.add_argument("--fernandes-scores", type=Path)
    parser.add_argument("--output", type=Path, default=Path("research/results/3w_score_ranking.json"))
    args = parser.parse_args()
    vargas = args.vargas_scores or args.runs / "3w-benchmark2-legacy/isolation_forest_scores.csv"
    fernandes = args.fernandes_scores or args.runs / "3w-score-ranking/fernandes-scores.csv"
    scores = load_scores(args.runs, vargas, fernandes)
    report = summarize(scores)
    output_dir = args.runs / "3w-score-ranking"
    output_dir.mkdir(parents=True, exist_ok=True)
    scores.to_csv(output_dir / "scores_by_window.csv", index=False)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for name, value in report["models"].items():
        print(f"{name}: ROC AUC {value['roc_auc']:.4f}  AP {value['average_precision']:.4f}")


if __name__ == "__main__":
    main()
