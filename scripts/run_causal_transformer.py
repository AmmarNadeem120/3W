#!/usr/bin/env python3
"""Train and evaluate the causal temporal Transformer configurations.

AI assistance: OpenAI Codex generated this CLI wrapper on November 23, 2026.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from process_sentinel.experiments.temporal import run_temporal_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/causal_transformer.yaml")
    )
    args = parser.parse_args()
    result = run_temporal_experiment(args.config)
    print(
        json.dumps(
            {
                "selected_configuration": result["selected_configuration"],
                "development_leader": result["development_leader"],
                "qualified": result["qualified"],
                "locked_test_scored": result["locked_test_scored"],
                "environment": result["environment"],
                "candidates": {
                    name: {
                        "parameters": values["parameter_count"],
                        "best_epoch": values["best_epoch"],
                        "best_validation_loss": values["best_validation_loss"],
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
