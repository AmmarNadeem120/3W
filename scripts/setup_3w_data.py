#!/usr/bin/env python
"""Extract only the 52 real instances used by 3W Benchmark 2."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import multivolumefile
import py7zr

from process_sentinel.three_w.data import (
    audit_instance,
    discover_real_fault_instances,
    load_instance,
)


BENCHMARK_MEMBER = re.compile(r"data/(1|2|5|6|7|8)/WELL-[^/]+\.csv")
EXPECTED_CANDIDATES = 52
EXPECTED_ELIGIBLE = 36


def extract_benchmark_data(archive_prefix: Path, destination: Path) -> Path:
    """Selectively extract the real Benchmark 2 members from multipart 7z."""
    first_volume = Path(f"{archive_prefix}.001")
    if not first_volume.is_file():
        raise FileNotFoundError(f"First archive volume not found: {first_volume}")
    destination.mkdir(parents=True, exist_ok=True)

    with multivolumefile.open(archive_prefix, mode="rb") as volumes:
        with py7zr.SevenZipFile(volumes, mode="r") as archive:
            members = [
                name for name in archive.getnames() if BENCHMARK_MEMBER.fullmatch(name)
            ]
            if len(members) != EXPECTED_CANDIDATES:
                raise ValueError(
                    f"Expected {EXPECTED_CANDIDATES} real candidates, found {len(members)}"
                )
            missing = [name for name in members if not (destination / name).is_file()]
            if missing:
                archive.extract(path=destination, targets=missing)

    data_root = destination / "data"
    records = discover_real_fault_instances(data_root)
    eligible = sum(
        audit_instance(load_instance(record), record.event_code)["eligible"]
        for record in records
    )
    if len(records) != EXPECTED_CANDIDATES or eligible != EXPECTED_ELIGIBLE:
        raise AssertionError(
            "Extracted data do not match the paper: "
            f"candidates={len(records)}, eligible={eligible}"
        )
    return data_root


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "archive_prefix",
        type=Path,
        help="Path ending in data.7z, without the .001 volume suffix",
    )
    parser.add_argument(
        "--destination",
        type=Path,
        default=Path("data/raw/3w-benchmark2"),
    )
    args = parser.parse_args()
    root = extract_benchmark_data(args.archive_prefix, args.destination)
    print(f"data_root={root.resolve()}")
    print(f"candidate_instances={EXPECTED_CANDIDATES}")
    print(f"eligible_instances={EXPECTED_ELIGIBLE}")


if __name__ == "__main__":
    main()
