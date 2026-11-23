"""Build deterministic, complete-run development and audit partitions.

AI assistance: OpenAI Codex generated the initial implementation on
November 23, 2026. Student review status: pending a guided code walkthrough
and sign-off before submission.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .runs import DEFAULT_TARGET_LABEL, discover_experiment_files, split_name


SPLIT_SCHEMA = "process_sentinel_split/v1"


@dataclass(frozen=True)
class RunSummary:
    """Minimal information used to freeze run-level partitions."""

    relative_path: str
    operating_point: str
    source_split: str
    rows: int
    anomaly_rows: int

    @property
    def has_anomaly(self) -> bool:
        return self.anomaly_rows > 0


def _stable_order(seed: int, value: str) -> str:
    return hashlib.sha256(f"{seed}|{value}".encode("utf-8")).hexdigest()


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _source_fingerprint(root: Path, paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        relative = path.relative_to(root).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(_file_digest(path).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _summarize(root: Path, path: Path, target_label: str) -> RunSummary:
    frame = pd.read_csv(path, usecols=[target_label], low_memory=False)
    labels = pd.to_numeric(frame[target_label], errors="coerce")
    if labels.isna().any():
        raise ValueError(f"{path} contains invalid target labels")
    relative = path.relative_to(root).as_posix()
    return RunSummary(
        relative_path=relative,
        operating_point=path.parent.name,
        source_split=split_name(path),
        rows=int(len(frame)),
        anomaly_rows=int((labels > 0).sum()),
    )


def _grouped(items: list[RunSummary]) -> dict[str, list[RunSummary]]:
    result: dict[str, list[RunSummary]] = {}
    for item in items:
        result.setdefault(item.operating_point, []).append(item)
    return result


def _select_group_subset(
    groups: dict[str, list[RunSummary]],
    *,
    target_runs: int,
    target_anomalous_runs: int | None,
    target_groups: int,
    seed: int,
) -> set[str]:
    """Choose whole operating-point groups nearest requested run totals."""
    ordered = sorted(groups, key=lambda name: _stable_order(seed, name))
    states: dict[tuple[int, int], tuple[str, ...]] = {(0, 0): ()}
    for name in ordered:
        run_count = len(groups[name])
        anomaly_count = sum(item.has_anomaly for item in groups[name])
        additions: dict[tuple[int, int], tuple[str, ...]] = {}
        for (runs, anomalies), selected in list(states.items()):
            key = (runs + run_count, anomalies + anomaly_count)
            candidate = (*selected, name)
            prior = states.get(key) or additions.get(key)
            if prior is None or candidate < prior:
                additions[key] = candidate
        states.update(additions)

    anomaly_target = 0 if target_anomalous_runs is None else target_anomalous_runs

    def objective(item: tuple[tuple[int, int], tuple[str, ...]]) -> tuple[Any, ...]:
        (runs, anomalies), selected = item
        run_distance = abs(runs - target_runs)
        group_distance = abs(len(selected) - target_groups)
        anomaly_distance = 0 if target_anomalous_runs is None else abs(
            anomalies - anomaly_target
        )
        normalized_distance = (
            run_distance / max(target_runs, 1)
            + group_distance / max(target_groups, 1)
            + (
                0
                if target_anomalous_runs is None
                else anomaly_distance / max(anomaly_target, 1)
            )
        )
        return (
            normalized_distance,
            run_distance,
            anomaly_distance,
            group_distance,
            selected,
        )

    return set(min(states.items(), key=objective)[1])


def _partition_stats(items: list[RunSummary]) -> dict[str, int]:
    return {
        "runs": len(items),
        "operating_points": len({item.operating_point for item in items}),
        "rows": sum(item.rows for item in items),
        "anomalous_runs": sum(item.has_anomaly for item in items),
        "anomaly_rows": sum(item.anomaly_rows for item in items),
    }


def build_split_manifest(
    root: Path,
    *,
    seed: int = 387,
    target_label: str = DEFAULT_TARGET_LABEL,
    validation_fraction: float = 0.15,
    calibration_fraction: float = 0.15,
    locked_fraction: float = 0.50,
) -> dict[str, Any]:
    """Create a deterministic manifest without mixing complete runs."""
    root = root.resolve()
    paths = discover_experiment_files(root)
    summaries = [_summarize(root, path, target_label) for path in paths]
    normal = [item for item in summaries if item.source_split == "train_normal"]
    tests = [item for item in summaries if item.source_split == "test"]
    if not normal or not tests:
        raise ValueError("Both train_normal and test runs are required")
    contaminated = [item.relative_path for item in normal if item.has_anomaly]
    if contaminated:
        raise ValueError(f"Normal source runs contain target anomalies: {contaminated}")

    # Normal partitions preserve complete runs but may share an operating point.
    # This measures in-distribution threshold generalization; operating-point
    # holdouts are reserved for the explicit OOD experiment.
    normal_groups = {item.relative_path: [item] for item in normal}
    validation_target = max(1, round(len(normal) * validation_fraction))
    validation_groups = _select_group_subset(
        normal_groups,
        target_runs=validation_target,
        target_anomalous_runs=None,
        target_groups=max(1, round(len(normal_groups) * validation_fraction)),
        seed=seed + 1,
    )
    remaining_groups = {
        name: runs for name, runs in normal_groups.items() if name not in validation_groups
    }
    calibration_target = max(1, round(len(normal) * calibration_fraction))
    calibration_groups = _select_group_subset(
        remaining_groups,
        target_runs=calibration_target,
        target_anomalous_runs=None,
        target_groups=max(1, round(len(normal_groups) * calibration_fraction)),
        seed=seed + 2,
    )

    test_groups = _grouped(tests)
    locked_target = max(1, round(len(tests) * locked_fraction))
    anomalous_test_runs = sum(item.has_anomaly for item in tests)
    locked_anomaly_target = round(anomalous_test_runs * locked_fraction)
    locked_groups = _select_group_subset(
        test_groups,
        target_runs=locked_target,
        target_anomalous_runs=locked_anomaly_target,
        target_groups=max(1, round(len(test_groups) * locked_fraction)),
        seed=seed + 3,
    )

    partitions: dict[str, list[RunSummary]] = {
        "fit_normal": [
            item
            for item in normal
            if item.relative_path not in validation_groups | calibration_groups
        ],
        "validation_normal": [
            item for item in normal if item.relative_path in validation_groups
        ],
        "calibration_normal": [
            item for item in normal if item.relative_path in calibration_groups
        ],
        "development_test": [
            item for item in tests if item.operating_point not in locked_groups
        ],
        "locked_test": [item for item in tests if item.operating_point in locked_groups],
    }
    for items in partitions.values():
        items.sort(key=lambda item: item.relative_path)

    assigned = [item.relative_path for items in partitions.values() for item in items]
    if len(assigned) != len(set(assigned)):
        raise AssertionError("A run was assigned to more than one partition")
    if set(assigned) != {item.relative_path for item in summaries}:
        raise AssertionError("One or more runs were not assigned")

    return {
        "schema": SPLIT_SCHEMA,
        "dataset": root.name,
        "seed": seed,
        "target_label": target_label,
        "source_fingerprint_sha256": _source_fingerprint(root, paths),
        "policy": {
            "unit": "complete experiment run",
            "normal_grouping": "complete run",
            "test_grouping": "operating point",
            "validation_fraction": validation_fraction,
            "calibration_fraction": calibration_fraction,
            "locked_fraction": locked_fraction,
            "locked_test_rule": "Never score during model or threshold selection.",
        },
        "partitions": {
            name: [item.relative_path for item in items]
            for name, items in partitions.items()
        },
        "statistics": {
            name: _partition_stats(items) for name, items in partitions.items()
        },
    }


def write_split_manifest(manifest: dict[str, Any], path: Path) -> None:
    """Write a manifest with stable key order and LF line endings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def load_split_manifest(path: Path) -> dict[str, Any]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema") != SPLIT_SCHEMA:
        raise ValueError(f"Unsupported split manifest schema: {manifest.get('schema')}")
    return manifest


def partition_paths(
    root: Path, manifest: dict[str, Any], partition: str
) -> list[Path]:
    """Resolve one named partition beneath its verified dataset root."""
    values = manifest.get("partitions", {}).get(partition)
    if values is None:
        raise KeyError(f"Unknown partition: {partition}")
    root = root.resolve()
    result = []
    for relative in values:
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Manifest path escapes dataset root: {relative}")
        result.append(path)
    return result
