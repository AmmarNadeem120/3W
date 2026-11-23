#!/usr/bin/env python3
"""Fit and evaluate only the PCA reconstruction baseline.

AI assistance: OpenAI Codex generated this CLI wrapper on November 23, 2026.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from process_sentinel.experiments.pca import run_pca_baseline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/pca_baseline.yaml")
    )
    args = parser.parse_args()
    result = run_pca_baseline(args.config)
    print(
        json.dumps(
            {
                "qualified": result["qualified"],
                "selected_model": result["selected_model"],
                "development_leader": result["development_leader"],
                "artifact_configuration": result["artifact_configuration"],
                "locked_test_scored": result["locked_test_scored"],
                "candidates": {
                    name: {
                        "components": values["metadata"]["components"],
                        "variance_retained": values["metadata"][
                            "explained_variance_observed"
                        ],
                        "validation_false_positive_rate": values[
                            "validation_normal"
                        ]["point_false_positive_rate"],
                        "development_average_precision": values["development"][
                            "average_precision"
                        ],
                        "development_event_recall": values["development"][
                            "event_recall"
                        ],
                    }
                    for name, values in result["candidates"].items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
