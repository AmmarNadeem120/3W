#!/usr/bin/env python3
"""Reproduce the NoBOOM batch-bpw threshold baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from process_sentinel.experiments.noboom_threshold import (
    run_noboom_threshold_reproduction,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/noboom_threshold_reproduction.yaml"),
    )
    args = parser.parse_args()
    result = run_noboom_threshold_reproduction(args.config)
    print(
        json.dumps(
            {
                "selected_configuration": result["selected"]["configuration"],
                "metrics": result["selected"]["metrics"],
                "published_comparison": result["published_comparison"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
