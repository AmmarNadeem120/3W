#!/usr/bin/env python3
"""Search multi-scale NoBOOM threshold ensembles and causal policies."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from process_sentinel.experiments.noboom_multiscale import (
    run_noboom_multiscale_ensemble,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/noboom_multiscale_ensemble.yaml"),
    )
    args = parser.parse_args()
    result = run_noboom_multiscale_ensemble(args.config)
    print(
        json.dumps(
            {
                "selected": result["selected"],
                "best_published_comparison": result["best_published_comparison"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
