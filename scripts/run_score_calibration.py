#!/usr/bin/env python3
"""Cross-validate stage-aware, sensor-tail anomaly-score calibration.

AI assistance: OpenAI Codex generated the initial implementation on
November 23, 2026.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from process_sentinel.experiments.score_calibration import (
    run_score_calibration_experiment,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/score_calibration.yaml")
    )
    args = parser.parse_args()
    result = run_score_calibration_experiment(args.config)
    print(
        json.dumps(
            {
                name: {
                    "raw_auprc": values["raw_development"]["average_precision"],
                    "cross_validated_auprc": values["cross_validated_development"][
                        "average_precision"
                    ],
                    "raw_f1": values["raw_development"]["point_f1"],
                    "cross_validated_f1": values["cross_validated_development"][
                        "point_f1"
                    ],
                    "selected_configuration": values["final_configuration"],
                }
                for name, values in result["models"].items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
