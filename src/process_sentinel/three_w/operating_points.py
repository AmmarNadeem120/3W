"""Select Benchmark 2 alarm operating points using designated validation wells.

AI assistance: OpenAI Codex drafted the validation-only threshold study.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .metrics import fault_classification_metrics, paper_micro_metrics
from .sensor_change import SCREEN


CONTROL = "Published Isolation Forest"
LSTM = "Stacked LSTM"
TRANSFORMER = "Causal Transformer"
FOUR_MODEL_ENSEMBLE = "Four-model ensemble"
ISOLATION_SCORE = "isolation_score"
INDEX = ["instance_path", "sample"]


def cutoff_sweep(scores: np.ndarray, truth: np.ndarray):
    """Yield the metrics at every cutoff that changes a validation decision."""
    if not len(scores) or not np.isfinite(scores).all():
        raise ValueError("The threshold sweep requires finite validation scores")
    thresholds = np.r_[np.nextafter(scores.min(), -np.inf), np.unique(scores)]
    for threshold in thresholds:
        labels = np.where(scores > threshold, -1, 1)
        yield float(threshold), {"micro_f1": float(np.mean(truth == labels)), **fault_classification_metrics(truth, labels)}


def threshold_for_budget(
    scores: np.ndarray, truth: np.ndarray, max_false_positives: int
) -> tuple[float, dict[str, Any]]:
    """Maximize paper micro-F1 within a validation false-positive budget."""
    if not (0 <= max_false_positives <= np.count_nonzero(truth == 1)):
        raise ValueError("False-positive budget exceeds the number of normal windows")
    best_key = (-1.0, -np.inf, -1.0)
    for threshold, metrics in cutoff_sweep(scores, truth):
        false_positives = metrics["confusion"]["false_positive"]
        if false_positives > max_false_positives:
            continue
        key = (metrics["micro_f1"], -false_positives, metrics["fault_f1"])
        if key > best_key:
            best_key = key
            best_threshold = threshold
            best_metrics = metrics
    return best_threshold, best_metrics


def summarize_decisions(
    data: pd.DataFrame, predictions: np.ndarray, scores: np.ndarray,
) -> dict[str, Any]:
    """Report paper metrics by instance and fault metrics on pooled windows."""
    data = data.assign(predicted=predictions)
    by_instance = []
    for _, case in data.groupby(level="instance_path"):
        truth = case["actual"].to_numpy()
        labels = case["predicted"].to_numpy()
        by_instance.append({
            "micro_f1": paper_micro_metrics(truth, labels)["paper_f1"],
            "event_detected": fault_classification_metrics(truth, labels)["event_detected"],
        })
    f1 = np.asarray([row["micro_f1"] for row in by_instance])
    truth = data["actual"].to_numpy()
    return {
        "instances": len(by_instance),
        "detected_instances": sum(row["event_detected"] for row in by_instance),
        "micro_f1": float(f1.mean()),
        "micro_f1_sample_sd": float(f1.std(ddof=1)),
        "roc_auc": float(roc_auc_score(truth == -1, scores)),
        "average_precision": float(average_precision_score(truth == -1, scores)),
        **fault_classification_metrics(truth, predictions),
    }


def read_benchmark_scores(predictions: Path, isolation_scores: Path) -> pd.DataFrame:
    """Align the original decisions and continuous scores by instance and window."""
    windows = pd.read_csv(predictions)
    control = windows.loc[windows["model"] == CONTROL].set_index(INDEX).sort_index()
    isolation = pd.read_csv(isolation_scores).set_index(INDEX).sort_index()
    if not control[["actual", "predicted"]].equals(isolation[["actual", "predicted"]]):
        raise ValueError("Isolation Forest scores differ from the frozen comparison trace")

    data = control[["actual", "predicted"]].rename(columns={"predicted": CONTROL})
    data[ISOLATION_SCORE] = isolation["score"]
    if not np.array_equal(data[ISOLATION_SCORE] > 0, data[CONTROL] == -1):
        raise ValueError("Isolation Forest score sign disagrees with the published decision")
    for model in (LSTM, TRANSFORMER):
        rows = windows.loc[windows["model"] == model].set_index(INDEX).sort_index()
        if not rows["actual"].equals(data["actual"]):
            raise ValueError(f"Window labels differ for {model}")
        data[model] = np.log1p(rows["score"] / rows["threshold"])
    ensemble = windows.loc[windows["model"] == FOUR_MODEL_ENSEMBLE].set_index(INDEX).sort_index()
    if not ensemble.empty:
        if not ensemble["actual"].equals(data["actual"]) or (ensemble["threshold"] <= 0).any():
            raise ValueError("Four-model ensemble scores disagree with the benchmark windows")
        relative_score = ensemble["score"] / ensemble["threshold"]
        if not np.array_equal(relative_score > 1, ensemble["predicted"] == -1):
            raise ValueError("Four-model ensemble score disagrees with the original decision")
        data[FOUR_MODEL_ENSEMBLE] = relative_score
    if not data.index.is_unique or not np.isfinite(data.to_numpy()).all():
        raise ValueError("Expected unique window IDs and finite scores")
    return data


def run_operating_point_study(
    predictions: Path, isolation_scores: Path, split_config: Path,
    *, flagship_predictions: Path | None = None,
) -> dict[str, Any]:
    data = read_benchmark_scores(predictions, isolation_scores)
    config = json.loads(split_config.read_text(encoding="utf-8"))
    well_names = data.index.get_level_values("instance_path").map(
        lambda path: Path(path).stem.split("_", 1)[0]
    )
    partition_by_well = {}
    for partition, wells in config["wells_by_partition"].items():
        for well in wells:
            if well in partition_by_well:
                raise ValueError(f"Duplicate well in the split: {well}")
            partition_by_well[well] = partition
    if set(partition_by_well) != set(well_names):
        raise ValueError("Well split differs from benchmark predictions")
    partitions = well_names.map(partition_by_well)
    validation = data.loc[partitions == "validation"].copy()
    test = data.loc[partitions == "test"].copy()
    for weight in (0.25, 0.50, 0.75):
        for partition in (validation, test):
            partition[f"Temporal ensemble, LSTM weight {weight:.2f}"] = (
                weight * partition[LSTM] + (1 - weight) * partition[TRANSFORMER]
            )
    candidates = [LSTM, TRANSFORMER, *(col for col in validation if col.startswith("Temporal ensemble"))]
    truth = validation["actual"].to_numpy()
    normal_count = int(np.count_nonzero(truth == 1))
    control_false_positives = int(np.count_nonzero((truth == 1) & (validation[CONTROL] == -1)))
    budgets = {
        "5_percent_target": normal_count // 20,
        "published_control_validation_rate": control_false_positives,
    }
    results = {}
    for name, allowed in budgets.items():
        choices = {}
        for model in (*candidates, ISOLATION_SCORE):
            threshold, metrics = threshold_for_budget(validation[model].to_numpy(), truth, allowed)
            choices[model] = {"threshold": threshold, "validation": metrics}
        best = max(candidates, key=lambda model: (
            choices[model]["validation"]["micro_f1"],
            -choices[model]["validation"]["false_positive_rate"],
            choices[model]["validation"]["fault_f1"],
        ))
        evaluated = {}
        for model in (best, ISOLATION_SCORE):
            scores = test[model].to_numpy()
            labels = np.where(scores > choices[model]["threshold"], -1, 1)
            evaluated[model] = summarize_decisions(test, labels, scores)
        results[name] = {
            "validation_false_positive_budget": allowed,
            "validation_nominal_windows": normal_count,
            "selected_model": best,
            "validation_candidates": choices,
            "test": evaluated,
        }

    report = {
        "score_artifacts_sha256": {
            "comparison": hashlib.sha256(predictions.read_bytes()).hexdigest(),
            "replayed_isolation_forest": hashlib.sha256(isolation_scores.read_bytes()).hexdigest(),
        },
        "split_sha256": hashlib.sha256(split_config.read_bytes()).hexdigest(),
        "published_test_operating_point": summarize_decisions(
            test, test[CONTROL].to_numpy(), test[ISOLATION_SCORE].to_numpy()
        ),
        "test_ranking_metrics": {
            model: {
                "roc_auc": float(roc_auc_score(test["actual"] == -1, test[model])),
                "average_precision": float(average_precision_score(test["actual"] == -1, test[model])),
            }
            for model in (ISOLATION_SCORE, LSTM, TRANSFORMER)
        },
        "budgets": results,
    }
    if FOUR_MODEL_ENSEMBLE in validation:
        # Keep the fitted ensemble fixed and change only its cutoff.
        val_scores = validation[FOUR_MODEL_ENSEMBLE].to_numpy()
        cutoff, _ = threshold_for_budget(val_scores, truth, budgets["5_percent_target"])
        test_scores = test[FOUR_MODEL_ENSEMBLE].to_numpy()
        report["four_model_cutoff_check"] = {
            "default": {
                "relative_cutoff": 1.0,
                "validation": summarize_decisions(validation, np.where(val_scores > 1, -1, 1), val_scores),
                "test": summarize_decisions(test, np.where(test_scores > 1, -1, 1), test_scores),
            },
            "calibrated": {
                "relative_cutoff": cutoff,
                "validation": summarize_decisions(validation, np.where(val_scores > cutoff, -1, 1), val_scores),
                "test": summarize_decisions(test, np.where(test_scores > cutoff, -1, 1), test_scores),
            },
        }
    if flagship_predictions is not None:
        windows = pd.read_csv(flagship_predictions)
        flagship = windows.loc[windows["model"].eq(SCREEN)].set_index(INDEX).sort_index()
        if not flagship["actual"].equals(data["actual"]):
            raise ValueError("Flagship predictions differ from the frozen benchmark windows")
        selected = flagship.loc[test.index, "predicted"]
        expected = test["actual"]
        fault_metrics = fault_classification_metrics(expected.to_numpy(), selected.to_numpy())
        fault_metrics.pop("event_detected")
        hits = expected.eq(-1) & selected.eq(-1)
        report["flagship_on_same_test_windows"] = {
            "predictions_sha256": hashlib.sha256(flagship_predictions.read_bytes()).hexdigest(),
            "instances": int(test.index.get_level_values("instance_path").nunique()),
            "detected_instances": int(hits.groupby(level="instance_path").any().sum()),
            "micro_f1": float((expected == selected).mean()),
            **fault_metrics,
        }
    return report
