#!/usr/bin/env python3
"""Train and evaluate the official-protocol NoBOOM TCN challenger."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from process_sentinel.experiments.noboom_tcn import run_noboom_tcn_challenger


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/noboom_tcn_challenger.yaml"),
    )
    args = parser.parse_args()
    result = run_noboom_tcn_challenger(args.config)
    print(
        json.dumps(
            {
                "raw": result["raw_threshold"],
                "controlled": result["controlled"],
                "best_published_comparison": result["best_published_comparison"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
