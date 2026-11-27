#!/usr/bin/env python3
"""Refine one NoBOOM ensemble to beat all five published metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from process_sentinel.experiments.noboom_balanced import (
    run_noboom_balanced_refinement,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/noboom_balanced_refinement.yaml"),
    )
    args = parser.parse_args()
    result = run_noboom_balanced_refinement(args.config)
    print(
        json.dumps(
            {
                "selected": result["selected"],
                "eligible_policy_count": result["eligible_policy_count"],
                "best_published_comparison": result["best_published_comparison"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
