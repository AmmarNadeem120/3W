#!/usr/bin/env python3
"""Run the configured development-only baseline comparison.

AI assistance: OpenAI Codex generated this CLI wrapper on November 23, 2026.
Student review status: pending a guided code walkthrough and sign-off before
submission.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from process_sentinel.experiments import run_baseline_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/baseline.yaml"))
    args = parser.parse_args()
    result = run_baseline_experiment(args.config)
    print(
        json.dumps(
            {
                "selected_model": result["selected_model"],
                "development_leader": result["development_leader"],
                "selection_status": result["selection_status"],
                "evaluation_partition": result["evaluation_partition"],
                "locked_audit_scored": result["locked_audit_scored"],
                "models": {
                    name: {
                        "average_precision": values["development"][
                            "average_precision"
                        ],
                        "event_recall": values["development"]["event_recall"],
                        "early_detection_frequency": values["development"][
                            "early_detection_frequency"
                        ],
                    }
                    for name, values in result["models"].items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
