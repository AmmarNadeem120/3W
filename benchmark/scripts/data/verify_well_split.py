#!/usr/bin/env python
"""Audit eligibility and event coverage for the frozen 3W well split.

AI assistance: OpenAI Codex drafted this audit entry point.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from process_sentinel.three_w.split import load_well_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument(
        "--split", type=Path, default=Path("benchmark/configs/3w_extension_split.json")
    )
    args = parser.parse_args()
    partitions = load_well_split(args.data_root, args.split)
    summary = {
        name: {
            "wells": len({record.well for record in records}),
            "instances": len(records),
            "instances_by_event": dict(sorted(Counter(r.event_code for r in records).items())),
        }
        for name, records in partitions.items()
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
