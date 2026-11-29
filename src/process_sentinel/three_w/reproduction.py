"""End-to-end runner for the published 3W Benchmark 2 experiment."""

from __future__ import annotations

import json
import platform
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import tsfresh

from .data import (
    audit_instance,
    dataset_fingerprint,
    discover_real_fault_instances,
    load_instance,
)
from .features import extract_benchmark2_features
from .metrics import fault_classification_metrics, paper_micro_metrics
from .paper_models import PAPER_SEED, paper_classifiers
from .sampling import extract_benchmark2_samples


REFERENCE = {
    "used_instances": 36,
    "ignored_instances": 16,
    "isolation_forest_mean_f1_rounded": 0.726852,
    "isolation_forest_sd_f1_rounded": 0.182151,
}


def _binary_test_labels(labels: np.ndarray) -> np.ndarray:
    return np.where(np.asarray(labels) == 0, 1, -1).astype(np.int8)


def _aggregate(rows: pd.DataFrame) -> list[dict[str, Any]]:
    metric_columns = [
        "paper_precision",
        "paper_recall",
        "paper_f1",
        "accuracy",
        "fault_precision",
        "fault_recall",
        "fault_f1",
        "false_positive_rate",
        "event_detected",
        "training_seconds",
        "testing_seconds",
    ]
    summaries: list[dict[str, Any]] = []
    for classifier, group in rows.groupby("classifier", sort=False):
        item: dict[str, Any] = {
            "classifier": classifier,
            "instances": int(len(group)),
        }
        for metric in metric_columns:
            values = group[metric].astype(float)
            item[metric] = {
                "mean": float(values.mean()),
                "sample_standard_deviation": float(values.std(ddof=1)),
            }
        summaries.append(item)
    return sorted(summaries, key=lambda item: item["paper_f1"]["mean"], reverse=True)


def run_benchmark2(
    data_root: Path,
    *,
    tsfresh_jobs: int = 0,
    classifier_jobs: int | None = None,
    include_fingerprint: bool = True,
) -> dict[str, Any]:
    """Run every fixed classifier independently on every eligible instance."""
    root = data_root.resolve()
    candidates = discover_real_fault_instances(root)
    manifest: list[dict[str, Any]] = []
    result_rows: list[dict[str, Any]] = []

    for record in candidates:
        frame = load_instance(record)
        audit = audit_instance(frame, record.event_code)
        manifest_row = record.serializable(root)
        manifest_row.update(audit)
        manifest.append(manifest_row)
        if not audit["eligible"]:
            continue

        samples = extract_benchmark2_samples(frame, record.event_code)
        features = extract_benchmark2_features(samples, n_jobs=tsfresh_jobs)
        y_train = np.ones(len(samples.train_labels), dtype=np.int8)
        y_test = _binary_test_labels(samples.test_labels)

        for name, classifier in paper_classifiers(n_jobs=classifier_jobs).items():
            base_row = {
                "classifier": name,
                "event_code": record.event_code,
                "well": record.well,
                "instance_id": record.instance_id,
                "path": manifest_row["path"],
                "train_samples": int(len(y_train)),
                "test_samples": int(len(y_test)),
                "selected_sensors": list(features.selected_sensors),
                "excluded_sensors": list(features.excluded_sensors),
            }
            start = perf_counter()
            try:
                if name == "Dummy":
                    classifier.fit(features.train, y_train)
                else:
                    classifier.fit(features.train)
                training_seconds = perf_counter() - start

                start = perf_counter()
                prediction = np.asarray(
                    classifier.predict(features.test), dtype=np.int8
                )
                testing_seconds = perf_counter() - start
                metrics = paper_micro_metrics(y_test, prediction)
                fault = fault_classification_metrics(y_test, prediction)
                result_rows.append(
                    {
                        **base_row,
                        **metrics,
                        **{
                            key: value
                            for key, value in fault.items()
                            if key != "confusion"
                        },
                        **fault["confusion"],
                        "training_seconds": training_seconds,
                        "testing_seconds": testing_seconds,
                        "status": "ok",
                        "error": None,
                    }
                )
            except Exception as error:
                # The source notebook catches classifier-level failures and
                # appends a NaN row. Preserve that scoring behavior, but retain
                # the diagnostic that the publication discarded.
                missing = None
                result_rows.append(
                    {
                        **base_row,
                        "paper_precision": missing,
                        "paper_recall": missing,
                        "paper_f1": missing,
                        "accuracy": missing,
                        "fault_precision": missing,
                        "fault_recall": missing,
                        "fault_f1": missing,
                        "false_positive_rate": missing,
                        "event_detected": missing,
                        "true_positive": missing,
                        "false_positive": missing,
                        "false_negative": missing,
                        "true_negative": missing,
                        "training_seconds": missing,
                        "testing_seconds": missing,
                        "status": "classifier_error",
                        "error": f"{type(error).__name__}: {error}",
                    }
                )

    rows = pd.DataFrame(result_rows)
    if rows.empty:
        raise ValueError("No eligible Benchmark 2 instances were evaluated")
    used = sum(bool(row["eligible"]) for row in manifest)
    return {
        "experiment": "3W Benchmark 2 exact reproduction",
        "source": {
            "paper_doi": "10.1016/j.petrol.2019.106223",
            "repository": "https://github.com/ricardovvargas/3w_dataset",
            "data_root": str(root),
            "dataset_sha256": (
                dataset_fingerprint(candidates, root) if include_fingerprint else None
            ),
        },
        "protocol": {
            "seed": PAPER_SEED,
            "window_observations": 180,
            "normal_train_fraction": 0.6,
            "maximum_samples_per_period": 15,
            "parameter_tuning": False,
            "paper_metric": "micro F1 (accuracy-equivalent)",
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "tsfresh": tsfresh.__version__,
        },
        "candidate_instances": len(candidates),
        "used_instances": used,
        "ignored_instances": len(candidates) - used,
        "manifest": manifest,
        "rows": result_rows,
        "summary": _aggregate(rows),
        "reference": REFERENCE,
    }


def validate_reference(result: dict[str, Any]) -> None:
    """Require the notebook counts and six-decimal Isolation Forest result."""
    errors = []
    if result["used_instances"] != REFERENCE["used_instances"]:
        errors.append(
            f"used instances {result['used_instances']} != {REFERENCE['used_instances']}"
        )
    if result["ignored_instances"] != REFERENCE["ignored_instances"]:
        errors.append(
            "ignored instances "
            f"{result['ignored_instances']} != {REFERENCE['ignored_instances']}"
        )
    isolation = next(
        item for item in result["summary"] if item["classifier"] == "Isolation Forest"
    )
    mean = round(isolation["paper_f1"]["mean"], 6)
    standard_deviation = round(
        isolation["paper_f1"]["sample_standard_deviation"], 6
    )
    if mean != REFERENCE["isolation_forest_mean_f1_rounded"]:
        errors.append(
            f"Isolation Forest mean {mean} != "
            f"{REFERENCE['isolation_forest_mean_f1_rounded']}"
        )
    if standard_deviation != REFERENCE["isolation_forest_sd_f1_rounded"]:
        errors.append(
            f"Isolation Forest SD {standard_deviation} != "
            f"{REFERENCE['isolation_forest_sd_f1_rounded']}"
        )
    if errors:
        raise AssertionError("Reference reproduction failed: " + "; ".join(errors))


def write_result(result: dict[str, Any], json_path: Path, csv_path: Path) -> None:
    """Write auditable machine-readable output without mutating the result."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    pd.DataFrame(result["rows"]).to_csv(csv_path, index=False)
