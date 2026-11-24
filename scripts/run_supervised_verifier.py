#!/usr/bin/env python3
"""Train and nested-cross-validate the causal supervised fault verifier.

AI assistance: OpenAI Codex generated the initial implementation on
November 23, 2026.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from process_sentinel.experiments.supervised import run_supervised_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/supervised_verifier.yaml")
    )
    args = parser.parse_args()
    result = run_supervised_experiment(args.config)
    print(
        json.dumps(
            {
                "selected_configuration": result["selected_configuration"],
                "cross_validated_auprc": result["cross_validated"][
                    "average_precision"
                ],
                "cross_validated_f1": result["cross_validated"]["point_f1"],
                "cross_validated_event_recall": result["cross_validated"][
                    "event_recall"
                ],
                "validation_false_positive_rate": result["validation_normal"][
                    "point_false_positive_rate"
                ],
                "locked_test_scored": result["locked_test_scored"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
