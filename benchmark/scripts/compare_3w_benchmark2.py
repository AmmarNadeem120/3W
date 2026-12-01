#!/usr/bin/env python
"""Compare fixed new model candidates against the exact 3W Benchmark 2 control.

AI assistance: OpenAI Codex drafted this experiment entry point.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from process_sentinel.three_w.benchmark2_comparison import run_comparison
from process_sentinel.three_w.benchmark2_models import ComparisonSettings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("--control", type=Path, default=Path(
        "runs/3w-benchmark2-legacy/predictions_by_window.csv"
    ))
    parser.add_argument("--config", type=Path, default=Path(
        "benchmark/configs/3w_benchmark2_comparison.json"
    ))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    torch.set_num_threads(1)
    settings = ComparisonSettings(**json.loads(args.config.read_text(encoding="utf-8")))
    if args.output is None:
        args.output = Path("runs/3w-benchmark2-comparison" + ("-cuda" if args.device == "cuda" else ""))
    report = run_comparison(args.data_root, args.control, settings, device=args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    forecasts = report.pop("window_predictions")
    pd.DataFrame(forecasts).to_csv(args.output / "predictions_by_window.csv", index=False)
    metrics = report.pop("instance_metrics")
    pd.DataFrame(metrics).to_csv(args.output / "metrics_by_instance.csv", index=False)
    (args.output / "training.json").write_text(
        json.dumps(report.pop("fit_details"), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (args.output / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(pd.DataFrame.from_dict(report["summary"], orient="index").to_string())


if __name__ == "__main__":
    main()
