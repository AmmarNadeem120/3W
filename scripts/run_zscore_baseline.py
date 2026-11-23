#!/usr/bin/env python3
"""Fit and evaluate only the sensor z-score baseline.

AI assistance: OpenAI Codex generated this CLI wrapper on November 23, 2026.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from process_sentinel.experiments.zscore import run_zscore_baseline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/zscore_baseline.yaml")
    )
    args = parser.parse_args()
    result = run_zscore_baseline(args.config)
    print(
        json.dumps(
            {
                "qualified": result["qualified"],
                "threshold": result["threshold"],
                "validation_false_positive_rate": result["validation_normal"][
                    "point_false_positive_rate"
                ],
                "development_average_precision": result["development"][
                    "average_precision"
                ],
                "development_event_recall": result["development"]["event_recall"],
                "locked_test_scored": result["locked_test_scored"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
