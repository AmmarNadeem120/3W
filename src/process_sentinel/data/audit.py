"""Audit an extracted NoBOOM dataset before model development.

The audit is intentionally read-only. It verifies the run-level data contract,
summarizes phased labels, and identifies quality problems that the eventual
preprocessing pipeline must address.

AI assistance: OpenAI Codex generated the initial implementation on
November 22, 2026. The student must review the calculations and compare the
reported schema with the NoBOOM paper before using the report as evidence.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


TIME_COLUMN = "Time"
LABEL_PREFIX = "Label ("
ADVANCED_LABEL_COLUMNS = (
    "Label (advanced/hard fault)",
    "Label (advanced/soft fault)",
    "Label (advanced/controller fault)",
)


def _split_name(path: Path) -> str:
    if path.name.startswith("train_normal_"):
        return "train_normal"
    if path.name.startswith("test_"):
        return "test"
    if path.name.startswith("train_"):
        return "train_anomalous"
    return "other"


def _phase_counts(values: pd.Series) -> dict[str, int]:
    numeric = pd.to_numeric(values, errors="coerce")
    counts = numeric.value_counts(dropna=False).sort_index()
    result: dict[str, int] = {}
    for value, count in counts.items():
        key = "missing" if pd.isna(value) else str(int(value))
        result[key] = int(count)
    return result


def _quantiles(values: list[int]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {
        "minimum": int(np.min(array)),
        "median": float(np.median(array)),
        "p90": float(np.percentile(array, 90)),
        "maximum": int(np.max(array)),
    }


def audit_dataset(
    root: Path,
    target_label_columns: tuple[str, ...] = (ADVANCED_LABEL_COLUMNS[0],),
) -> dict[str, Any]:
    """Return a serializable quality report for one extracted dataset root.

    NoBOOM's ``train_normal`` naming is relative to the benchmark's default
    hard-fault target. Some such runs intentionally contain soft-fault labels,
    so contamination is evaluated against an explicit target label set while
    all phased labels remain visible in the report.
    """
    root = root.resolve()
    files = sorted(
        path
        for path in root.rglob("*.csv")
        if _split_name(path) != "other"
    )
    if not files:
        raise ValueError(f"No experiment CSV files found beneath {root}")

    expected_columns: tuple[str, ...] | None = None
    schema_variants: Counter[tuple[str, ...]] = Counter()
    split_runs: Counter[str] = Counter()
    split_rows: Counter[str] = Counter()
    label_counts: dict[str, Counter[str]] = {}
    missing_by_feature: Counter[str] = Counter()
    nonnumeric_by_feature: Counter[str] = Counter()
    constant_feature_runs: Counter[str] = Counter()
    duplicate_timestamps = 0
    nonfinite_values = 0
    contaminated_train_runs: list[str] = []
    advanced_contaminated_train_runs: dict[str, list[str]] = {
        name: [] for name in ADVANCED_LABEL_COLUMNS
    }
    anomalous_test_runs = 0
    run_rows: list[int] = []
    run_summaries: list[dict[str, Any]] = []

    for path in files:
        frame = pd.read_csv(path, low_memory=False)
        columns = tuple(map(str, frame.columns))
        schema_variants[columns] += 1
        if expected_columns is None:
            expected_columns = columns

        label_columns = [name for name in columns if name.startswith(LABEL_PREFIX)]
        feature_columns = [
            name for name in columns if name != TIME_COLUMN and name not in label_columns
        ]
        missing_labels = [name for name in ADVANCED_LABEL_COLUMNS if name not in frame]
        if missing_labels:
            raise ValueError(f"{path} is missing required labels: {missing_labels}")
        unknown_targets = [name for name in target_label_columns if name not in frame]
        if unknown_targets:
            raise ValueError(f"{path} is missing target labels: {unknown_targets}")
        if not feature_columns:
            raise ValueError(f"{path} has no process features")

        split = _split_name(path)
        row_count = int(len(frame))
        split_runs[split] += 1
        split_rows[split] += row_count
        run_rows.append(row_count)

        labels = frame.loc[:, label_columns].apply(pd.to_numeric, errors="coerce")
        advanced = frame.loc[:, ADVANCED_LABEL_COLUMNS].apply(
            pd.to_numeric, errors="coerce"
        )
        target_labels = frame.loc[:, target_label_columns].apply(
            pd.to_numeric, errors="coerce"
        )
        advanced_anomalous_rows = (advanced.fillna(0) > 0).any(axis=1)
        target_anomalous_rows = (target_labels.fillna(0) > 0).any(axis=1)
        advanced_anomalous_count = int(advanced_anomalous_rows.sum())
        target_anomalous_count = int(target_anomalous_rows.sum())
        relative_path = str(path.relative_to(root)).replace("\\", "/")
        if split == "train_normal" and target_anomalous_count:
            contaminated_train_runs.append(str(path.relative_to(root)))
        if split == "train_normal":
            for name in ADVANCED_LABEL_COLUMNS:
                if bool((advanced[name].fillna(0) > 0).any()):
                    advanced_contaminated_train_runs[name].append(relative_path)
        if split == "test" and target_anomalous_count:
            anomalous_test_runs += 1

        for name in label_columns:
            label_counts.setdefault(name, Counter()).update(_phase_counts(labels[name]))

        original_features = frame.loc[:, feature_columns]
        numeric_features = original_features.apply(pd.to_numeric, errors="coerce")
        original_missing = original_features.isna()
        converted_missing = numeric_features.isna()
        for name in feature_columns:
            missing_by_feature[name] += int(original_missing[name].sum())
            nonnumeric_by_feature[name] += int(
                (converted_missing[name] & ~original_missing[name]).sum()
            )
            if numeric_features[name].nunique(dropna=True) <= 1:
                constant_feature_runs[name] += 1

        numeric_array = numeric_features.to_numpy(dtype=float, na_value=np.nan)
        nonfinite_values += int(np.isinf(numeric_array).sum())
        duplicates = (
            int(frame[TIME_COLUMN].duplicated().sum()) if TIME_COLUMN in frame else 0
        )
        duplicate_timestamps += duplicates

        run_summaries.append(
            {
                "path": relative_path,
                "operating_point": path.parent.name,
                "split": split,
                "rows": row_count,
                "target_anomalous_rows": target_anomalous_count,
                "any_advanced_anomalous_rows": advanced_anomalous_count,
                "missing_feature_values": int(converted_missing.sum().sum()),
                "duplicate_timestamps": duplicates,
            }
        )

    assert expected_columns is not None
    label_columns = [name for name in expected_columns if name.startswith(LABEL_PREFIX)]
    feature_columns = [
        name
        for name in expected_columns
        if name != TIME_COLUMN and name not in label_columns
    ]
    total_rows = int(sum(split_rows.values()))
    total_missing = int(sum(missing_by_feature.values()))
    total_nonnumeric = int(sum(nonnumeric_by_feature.values()))
    operating_points = sorted({item["operating_point"] for item in run_summaries})

    integrity = {
        "single_schema": len(schema_variants) == 1,
        "normal_training_is_target_clean": not contaminated_train_runs,
        "normal_training_is_all_advanced_clean": not any(
            advanced_contaminated_train_runs.values()
        ),
        "test_contains_target_anomalies": anomalous_test_runs > 0,
        "all_values_finite_after_numeric_conversion": nonfinite_values == 0,
    }
    feasibility_pass = (
        integrity["single_schema"]
        and integrity["normal_training_is_target_clean"]
        and integrity["test_contains_target_anomalies"]
        and split_runs["train_normal"] >= 5
        and split_runs["test"] >= 5
        and len(feature_columns) >= 5
    )

    return {
        "dataset": root.name,
        "target_label_columns": list(target_label_columns),
        "experiment_files": len(files),
        "operating_points": len(operating_points),
        "operating_point_names": operating_points,
        "features": feature_columns,
        "feature_count": len(feature_columns),
        "label_columns": label_columns,
        "split_runs": dict(sorted(split_runs.items())),
        "split_rows": dict(sorted(split_rows.items())),
        "total_rows": total_rows,
        "run_length_rows": _quantiles(run_rows),
        "label_phase_counts": {
            name: dict(sorted(counts.items()))
            for name, counts in sorted(label_counts.items())
        },
        "quality": {
            "schema_variants": len(schema_variants),
            "missing_feature_values": total_missing,
            "missing_feature_fraction": total_missing
            / max(total_rows * len(feature_columns), 1),
            "nonnumeric_feature_values": total_nonnumeric,
            "positive_or_negative_infinity_values": nonfinite_values,
            "duplicate_timestamps_within_runs": duplicate_timestamps,
            "runs_with_constant_feature": dict(
                sorted(
                    (
                        (name, count)
                        for name, count in constant_feature_runs.items()
                        if count
                    ),
                    key=lambda item: (-item[1], item[0]),
                )
            ),
            "missing_by_feature": dict(
                sorted(missing_by_feature.items(), key=lambda item: (-item[1], item[0]))
            ),
            "nonnumeric_by_feature": dict(
                sorted(
                    nonnumeric_by_feature.items(),
                    key=lambda item: (-item[1], item[0]),
                )
            ),
            "contaminated_train_runs": contaminated_train_runs,
            "advanced_contaminated_train_runs": {
                name: paths
                for name, paths in advanced_contaminated_train_runs.items()
                if paths
            },
            "anomalous_test_runs": anomalous_test_runs,
        },
        "integrity": integrity,
        "feasibility_gate": "pass" if feasibility_pass else "fail",
        "runs": run_summaries,
    }


def render_markdown(report: dict[str, Any]) -> str:
    """Render a compact, human-readable summary of an audit report."""
    quality = report["quality"]
    run_length = report["run_length_rows"]
    lines = [
        "# NoBOOM Dataset Audit",
        "",
        f"**Dataset:** `{report['dataset']}`",
        f"**Target labels:** `{', '.join(report['target_label_columns'])}`",
        f"**Feasibility gate:** **{report['feasibility_gate'].upper()}**",
        "",
        "## Inventory",
        "",
        "| Measure | Value |",
        "|---|---:|",
        f"| Experiment runs | {report['experiment_files']:,} |",
        f"| Operating points | {report['operating_points']:,} |",
        f"| Sensor features | {report['feature_count']:,} |",
        f"| Total time steps | {report['total_rows']:,} |",
        f"| Minimum run length | {run_length['minimum']:,} |",
        f"| Median run length | {run_length['median']:,.1f} |",
        f"| 90th percentile run length | {run_length['p90']:,.1f} |",
        f"| Maximum run length | {run_length['maximum']:,} |",
        "",
        "## Splits",
        "",
        "| Split | Runs | Rows |",
        "|---|---:|---:|",
    ]
    for split in sorted(report["split_runs"]):
        lines.append(
            f"| `{split}` | {report['split_runs'][split]:,} | "
            f"{report['split_rows'][split]:,} |"
        )

    lines.extend(
        [
            "",
            "## Data Quality",
            "",
            "| Check | Result |",
            "|---|---:|",
            f"| Schema variants | {quality['schema_variants']:,} |",
            f"| Missing feature values | {quality['missing_feature_values']:,} |",
            f"| Missing feature fraction | {quality['missing_feature_fraction']:.6%} |",
            f"| Nonnumeric feature values | {quality['nonnumeric_feature_values']:,} |",
            f"| Infinite feature values | {quality['positive_or_negative_infinity_values']:,} |",
            f"| Duplicate timestamps within runs | {quality['duplicate_timestamps_within_runs']:,} |",
            f"| Target-contaminated normal-training runs | {len(quality['contaminated_train_runs']):,} |",
            f"| Test runs containing target anomalies | {quality['anomalous_test_runs']:,} |",
            "",
            "## Integrity Contract",
            "",
        ]
    )
    for name, passed in report["integrity"].items():
        lines.append(f"- [{'x' if passed else ' '}] `{name}`")

    secondary = quality["advanced_contaminated_train_runs"]
    if secondary:
        lines.extend(["", "Nominal files containing non-target phased labels:"])
        for name, paths in secondary.items():
            lines.append(f"- `{name}`: {len(paths)} run(s)")

    lines.extend(["", "## Phased Labels", ""])
    for name in ADVANCED_LABEL_COLUMNS:
        counts = report["label_phase_counts"].get(name, {})
        rendered = ", ".join(f"phase {phase}: {count:,}" for phase, count in counts.items())
        lines.append(f"- `{name}`: {rendered}")

    lines.extend(
        [
            "",
            "## Decision",
            "",
            "This dataset is suitable for the first project milestone when the gate passes. "
            "The next step is to freeze a run-level development and locked-audit manifest, "
            "then reproduce a simple statistical baseline before training neural models.",
            "",
        ]
    )
    return "\n".join(lines)
