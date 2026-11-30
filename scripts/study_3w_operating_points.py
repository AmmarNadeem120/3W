#!/usr/bin/env python
"""Run the separate validation-calibrated 3W operating-point study.

AI assistance: OpenAI Codex drafted this experiment entry point.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from process_sentinel.three_w.operating_points import run_operating_point_study


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=Path(
        "runs/3w-benchmark2-comparison/predictions_by_window.csv"
    ))
    parser.add_argument("--isolation-scores", type=Path, default=Path(
        "runs/3w-benchmark2-legacy/isolation_forest_scores.csv"
    ))
    parser.add_argument("--flagship-predictions", type=Path,
                        help="Compare the frozen flagship's decisions on the same test wells")
    parser.add_argument("--split", type=Path, default=Path("configs/3w_extension_split.json"))
    parser.add_argument("--output", type=Path, default=Path(
        "reports/3w_operating_points.json"
    ))
    args = parser.parse_args()
    result = run_operating_point_study(
        args.predictions, args.isolation_scores, args.split, flagship_predictions=args.flagship_predictions,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for budget, report in result["budgets"].items():
        print(budget, report["selected_model"])
        for model, metrics in report["test"].items():
            print(f"  {model}: micro-F1={metrics['micro_f1']:.6f}, "
                  f"fault-F1={metrics['fault_f1']:.6f}, FPR={metrics['false_positive_rate']:.6f}")


if __name__ == "__main__":
    main()
