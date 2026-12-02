"""Data discovery and validation for real 3W well-event instances."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import pandas as pd

from .schema import EXPECTED_COLUMNS, NORMAL_CLASS, REAL_ANOMALY_CODES, SENSOR_COLUMNS


@dataclass(frozen=True)
class InstanceRecord:
    """Identity of one real event-instance CSV."""

    path: Path
    event_code: int
    well: str


def _parse_instance(path: Path, event_code: int) -> InstanceRecord:
    try:
        well, _ = path.stem.split("_", maxsplit=1)
    except ValueError as error:
        raise ValueError(f"Invalid 3W instance filename: {path.name}") from error
    if not well.startswith("WELL-"):
        raise ValueError(f"Invalid 3W well identifier: {well}")
    return InstanceRecord(path.resolve(), event_code, well)


def discover_real_fault_instances(root: Path) -> list[InstanceRecord]:
    """Return Benchmark 2 candidate instances in deterministic paper order."""
    root = root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"3W data directory does not exist: {root}")
    records: list[InstanceRecord] = []
    for event_code in REAL_ANOMALY_CODES:
        event_root = root / str(event_code)
        if not event_root.is_dir():
            raise FileNotFoundError(f"Missing 3W event directory: {event_root}")
        for path in sorted(event_root.glob("*.csv"), key=lambda item: item.name):
            if path.stem.startswith(("SIMULATED", "DRAWN")):
                continue
            records.append(_parse_instance(path, event_code))
    return records


def load_instance(record: InstanceRecord | Path) -> pd.DataFrame:
    """Load one instance while preserving the authors' column representation."""
    path = record.path if isinstance(record, InstanceRecord) else Path(record)
    frame = pd.read_csv(path, sep=",", header=0)
    actual = tuple(frame.columns)
    if actual != EXPECTED_COLUMNS:
        raise ValueError(
            f"Unexpected columns in {path}: expected {EXPECTED_COLUMNS}, got {actual}"
        )
    for column in (*SENSOR_COLUMNS, "class"):
        if not pd.api.types.is_numeric_dtype(frame[column]):
            raise ValueError(f"Column {column!r} in {path} must be numeric")
    if frame.empty:
        raise ValueError(f"3W instance is empty: {path}")
    return frame


def is_benchmark_eligible(frame: pd.DataFrame) -> bool:
    """Require 20 minutes of normal readings at one observation per second."""
    return bool(frame["class"].eq(NORMAL_CLASS).sum() >= 20 * 60)


def dataset_fingerprint(records: list[InstanceRecord], root: Path) -> str:
    """Hash candidate paths and bytes so a result identifies its exact source."""
    digest = sha256()
    for record in records:
        relative = str(record.path.relative_to(root.resolve())).replace("\\", "/")
        digest.update(relative.encode("utf-8"))
        with record.path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()

# AI assistance: OpenAI Codex contributed to this file. See ATTRIBUTION.md.
