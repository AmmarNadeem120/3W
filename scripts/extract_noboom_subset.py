#!/usr/bin/env python3
"""Extract the selected NoBOOM subset after verifying the release checksum.

AI assistance: OpenAI Codex generated this CLI wrapper on November 22, 2026.
Student review status: pending a guided code walkthrough and sign-off before
submission.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from process_sentinel.data.extract import extract_dataset


DEFAULT_DATASET = "batch_dist_ternary_1_butanol_2_propanol_water"
NOBOOM_V1_SHA256 = "812153A4EF49CF84CC27581D904CC85AD7FCAD1ECB222E16CE91B605E143B40F"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        default=Path("data/raw/noboom-v1.0.0.zip"),
    )
    parser.add_argument(
        "--destination-root",
        type=Path,
        default=Path("data/raw/noboom-v1.0.0"),
    )
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--expected-sha256", default=NOBOOM_V1_SHA256)
    args = parser.parse_args()

    result = extract_dataset(
        args.archive,
        args.destination_root,
        args.dataset,
        args.expected_sha256,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
