"""Verify physical-well partitions before building extension windows.

AI assistance: OpenAI Codex drafted the split validation.
"""

from __future__ import annotations

import json
from pathlib import Path

from .data import (
    InstanceRecord,
    audit_instance,
    dataset_fingerprint,
    discover_real_fault_instances,
    load_instance,
)


PARTITIONS = ("development", "validation", "test")


def partition_by_well(
    records: list[InstanceRecord], wells_by_partition: dict[str, list[str]]
) -> dict[str, list[InstanceRecord]]:
    """Assign each eligible instance using its physical well identifier."""
    if set(wells_by_partition) != set(PARTITIONS):
        raise ValueError("The split must define development, validation, and test")

    partition_by_id: dict[str, str] = {}
    for partition in PARTITIONS:
        wells = wells_by_partition[partition]
        if not wells:
            raise ValueError(f"The {partition} partition must contain at least one well")
        for well in wells:
            if well in partition_by_id:
                raise ValueError(f"Well {well} is listed more than once")
            partition_by_id[well] = partition

    eligible_wells = {record.well for record in records}
    missing = sorted(eligible_wells - partition_by_id.keys())
    unexpected = sorted(partition_by_id.keys() - eligible_wells)
    if missing or unexpected:
        raise ValueError(
            f"Split differs from eligible wells: missing={missing}, unexpected={unexpected}"
        )

    partitions: dict[str, list[InstanceRecord]] = {name: [] for name in PARTITIONS}
    for record in records:
        partitions[partition_by_id[record.well]].append(record)
    return partitions


def load_well_split(data_root: Path, config_path: Path) -> dict[str, list[InstanceRecord]]:
    """Check the dataset fingerprint and return only eligible grouped records."""
    config = json.loads(config_path.read_text(encoding="utf-8"))
    candidates = discover_real_fault_instances(data_root)
    if dataset_fingerprint(candidates, data_root) != config["dataset_sha256"]:
        raise ValueError("3W candidate data differ from the frozen split fingerprint")
    eligible = [
        record
        for record in candidates
        if audit_instance(load_instance(record), record.event_code)["eligible"]
    ]
    return partition_by_well(eligible, config["wells_by_partition"])
