#!/usr/bin/env python3
"""Evaluate the frozen operational policy once on the locked partition.

AI assistance: OpenAI Codex generated the initial implementation on November
24, 2026.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from process_sentinel.experiments.locked import run_locked_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/locked_evaluation.yaml")
    )
    args = parser.parse_args()
    result = run_locked_evaluation(args.config)
    print(
        json.dumps(
            {
                "selected_model": result["selected_model"],
                "locked_test": result["metrics"],
                "selection_artifact_sha256": result["selection_artifact_sha256"],
                "locked_test_scored": result["locked_test_scored"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
