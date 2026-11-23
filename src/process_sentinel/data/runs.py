"""Load NoBOOM experiment runs into an explicit numeric contract.

AI assistance: OpenAI Codex generated the initial implementation on
November 23, 2026. Student review status: pending a guided code walkthrough
and sign-off before submission.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


TIME_COLUMN = "Time"
LABEL_PREFIX = "Label ("
DEFAULT_TARGET_LABEL = "Label (advanced/hard fault)"


@dataclass(frozen=True)
class RunData:
    """One complete experiment run with aligned features and labels."""

    path: Path
    operating_point: str
    timestamps: np.ndarray
    features: np.ndarray
    labels: np.ndarray
    feature_names: tuple[str, ...]

    @property
    def has_anomaly(self) -> bool:
        return bool(np.any(self.labels > 0))


def split_name(path: Path) -> str:
    """Classify a NoBOOM filename without inspecting its labels."""
    if path.name.startswith("train_normal_"):
        return "train_normal"
    if path.name.startswith("test_"):
        return "test"
    if path.name.startswith("train_"):
        return "train_anomalous"
    return "other"


def discover_experiment_files(root: Path) -> list[Path]:
    """Return every recognized experiment CSV in deterministic order."""
    return sorted(
        path
        for path in root.resolve().rglob("*.csv")
        if split_name(path) != "other"
    )


def feature_names(columns: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    """Return process-sensor columns, excluding time and all labels."""
    return tuple(
        name
        for name in columns
        if name != TIME_COLUMN and not name.startswith(LABEL_PREFIX)
    )


def load_run(
    path: Path,
    target_label: str = DEFAULT_TARGET_LABEL,
    expected_features: tuple[str, ...] | None = None,
) -> RunData:
    """Load and validate one complete run.

    Labels retain NoBOOM's phases: zero is nominal and values one through
    three represent progressively later anomaly phases.
    """
    path = path.resolve()
    frame = pd.read_csv(path, low_memory=False)
    if TIME_COLUMN not in frame:
        raise ValueError(f"{path} is missing {TIME_COLUMN!r}")
    if target_label not in frame:
        raise ValueError(f"{path} is missing target label {target_label!r}")

    names = feature_names(tuple(map(str, frame.columns)))
    if expected_features is not None and names != expected_features:
        raise ValueError(f"{path} feature schema differs from the training schema")
    if not names:
        raise ValueError(f"{path} contains no process features")

    numeric = frame.loc[:, names].apply(pd.to_numeric, errors="coerce")
    values = numeric.to_numpy(dtype=np.float64, na_value=np.nan)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{path} contains missing, nonnumeric, or infinite features")

    labels = pd.to_numeric(frame[target_label], errors="coerce").to_numpy(
        dtype=np.float64, na_value=np.nan
    )
    if not np.all(np.isfinite(labels)):
        raise ValueError(f"{path} contains invalid target labels")
    integer_labels = labels.astype(np.int8)
    if not np.array_equal(labels, integer_labels.astype(float)):
        raise ValueError(f"{path} contains non-integer target labels")
    if np.any((integer_labels < 0) | (integer_labels > 3)):
        raise ValueError(f"{path} contains target labels outside 0..3")

    return RunData(
        path=path,
        operating_point=path.parent.name,
        timestamps=frame[TIME_COLUMN].astype(str).to_numpy(),
        features=values,
        labels=integer_labels,
        feature_names=names,
    )
