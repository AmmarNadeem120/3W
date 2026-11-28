#!/usr/bin/env python3
"""Run the controlled BPW dual-scale component ablation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from process_sentinel.experiments.noboom_ablation import (
    run_noboom_component_ablation,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/noboom_component_ablation.yaml"),
    )
    args = parser.parse_args()
    result = run_noboom_component_ablation(args.config)
    print(json.dumps(result["variants"], indent=2))


if __name__ == "__main__":
    main()
