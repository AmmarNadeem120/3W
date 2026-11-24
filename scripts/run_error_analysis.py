#!/usr/bin/env python3
"""Analyze failures, phases, operating points, and sensor explanations.

AI assistance: OpenAI Codex generated the initial implementation on November
24, 2026.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from process_sentinel.experiments.error_analysis import run_error_analysis


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/error_analysis.yaml")
    )
    args = parser.parse_args()
    result = run_error_analysis(args.config)
    print(
        json.dumps(
            {
                "locked_test_scored": result["locked_test_scored"],
                "hardest_operating_points": result["hardest_operating_points"],
                "explanation_validation": result["explanation_validation"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
