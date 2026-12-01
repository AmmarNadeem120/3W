"""Discovery and eligibility tests for 3W data."""

from pathlib import Path

import pandas as pd

from process_sentinel.three_w.data import (
    audit_instance,
    discover_real_fault_instances,
)
from process_sentinel.three_w.schema import EXPECTED_COLUMNS, SENSOR_COLUMNS


def _write_instance(path: Path, normal_rows: int) -> None:
    rows = normal_rows + 10
    data = {"timestamp": list(range(rows))}
    for sensor in SENSOR_COLUMNS:
        data[sensor] = [1.0] * rows
    data["class"] = [0.0] * normal_rows + [1.0] * 10
    pd.DataFrame(data, columns=EXPECTED_COLUMNS).to_csv(path, index=False)


def test_discovery_excludes_simulated_and_drawn_instances(tmp_path: Path) -> None:
    for event_code in (1, 2, 5, 6, 7, 8):
        (tmp_path / str(event_code)).mkdir()
    _write_instance(tmp_path / "1" / "WELL-00001_20200101000000.csv", 1200)
    _write_instance(tmp_path / "1" / "SIMULATED_00001.csv", 1200)
    _write_instance(tmp_path / "1" / "DRAWN_00001.csv", 1200)

    records = discover_real_fault_instances(tmp_path)

    assert len(records) == 1
    assert records[0].well == "WELL-00001"


def test_audit_requires_twenty_minutes_of_normal_data(tmp_path: Path) -> None:
    path = tmp_path / "instance.csv"
    _write_instance(path, 1199)
    frame = pd.read_csv(path)

    report = audit_instance(frame, event_code=1)

    assert report["normal_observations"] == 1199
    assert report["eligible"] is False

# AI assistance: OpenAI Codex contributed to this file. See ATTRIBUTION.md.
