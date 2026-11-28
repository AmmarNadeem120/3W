#!/usr/bin/env python3
"""Evaluate all ProcessSentinel models on the unified NoBOOM benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from process_sentinel.experiments.unified_noboom import (
    run_unified_noboom_evaluation,
    run_unified_sequence_extension,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/unified_noboom_evaluation.yaml"),
    )
    parser.add_argument(
        "--sequence-only",
        action="store_true",
        help="Train LSTM/TCN additions and merge them into the existing report.",
    )
    args = parser.parse_args()
    runner = (
        run_unified_sequence_extension
        if args.sequence_only
        else run_unified_noboom_evaluation
    )
    result = runner(args.config)
    print(
        json.dumps(
            {
                key: {
                    metric: values["mean"]
                    for metric, values in model["metric_summary"].items()
                    if metric
                    in {
                        "normalized_alarm",
                        "event_recall",
                        "average_alarm_segments_per_detected_event",
                        "early_detection_frequency",
                        "late_detection_frequency",
                    }
                }
                for key, model in result["models"].items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
