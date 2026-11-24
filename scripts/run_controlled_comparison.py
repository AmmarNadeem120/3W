#!/usr/bin/env python3
"""Build the controlled model comparison and freeze final selection.

AI assistance: OpenAI Codex generated the initial implementation on November
24, 2026.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from process_sentinel.experiments.comparison import run_controlled_comparison


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/controlled_comparison.yaml")
    )
    args = parser.parse_args()
    result = run_controlled_comparison(args.config)
    print(
        json.dumps(
            {
                "selected_model": result["selected_model"],
                "selection_reason": result["selection_reason"],
                "research_leader": result["research_leader"],
                "locked_test_scored": result["locked_test_scored"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
