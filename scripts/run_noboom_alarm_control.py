#!/usr/bin/env python3
"""Optimize causal alarm control on the matched NoBOOM threshold score."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from process_sentinel.experiments.noboom_alarm_control import (
    run_noboom_alarm_control,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/noboom_alarm_control.yaml"),
    )
    args = parser.parse_args()
    result = run_noboom_alarm_control(args.config)
    print(
        json.dumps(
            {
                "selected_policy": result["selected"]["name"],
                "metrics": result["selected"]["metrics"],
                "published_comparison": result["published_comparison"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
