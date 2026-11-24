#!/usr/bin/env python3
"""Cross-validate causal alarm-control policies for every completed model.

AI assistance: OpenAI Codex generated the initial implementation on
November 23, 2026.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from process_sentinel.experiments.alarm_control import run_alarm_control_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/alarm_control.yaml")
    )
    args = parser.parse_args()
    result = run_alarm_control_experiment(args.config)
    print(
        json.dumps(
            {
                name: {
                    "raw_alarm_per_event": values["raw_development"][
                        "alarm_score_per_event"
                    ],
                    "cross_validated_alarm_per_event": values[
                        "cross_validated_development"
                    ]["alarm_score_per_event"],
                    "cross_validated_event_recall": values[
                        "cross_validated_development"
                    ]["event_recall"],
                    "cross_validated_alarm_segments_per_event": values[
                        "cross_validated_development"
                    ]["average_alarm_segments_per_detected_event"],
                }
                for name, values in result["models"].items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
