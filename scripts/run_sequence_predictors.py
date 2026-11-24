#!/usr/bin/env python3
"""Train published-style LSTM-P and causal TCN predictor challengers.

AI assistance: OpenAI Codex generated the initial implementation on November
24, 2026.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from process_sentinel.experiments.sequence import run_sequence_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/sequence_predictors.yaml")
    )
    args = parser.parse_args()
    result = run_sequence_experiment(args.config)
    print(
        json.dumps(
            {
                "selected_configuration": result["selected_configuration"],
                "development_leader": result["development_leader"],
                "qualified": result["qualified"],
                "candidates": {
                    name: {
                        "auprc": values["development"]["average_precision"],
                        "f1": values["development"]["point_f1"],
                        "event_recall": values["development"]["event_recall"],
                        "validation_fpr": values["validation_normal"][
                            "point_false_positive_rate"
                        ],
                    }
                    for name, values in result["candidates"].items()
                },
                "locked_test_scored": result["locked_test_scored"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
