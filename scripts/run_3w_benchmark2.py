#!/usr/bin/env python
"""Run and validate the exact 3W Benchmark 2 reproduction."""

from __future__ import annotations

import argparse
from pathlib import Path

from process_sentinel.three_w.reproduction import (
    run_benchmark2,
    validate_reference,
    write_result,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data_root", type=Path)
    parser.add_argument(
        "--json-out", type=Path, default=Path("reports/3w_benchmark2.json")
    )
    parser.add_argument(
        "--csv-out", type=Path, default=Path("reports/3w_benchmark2_rows.csv")
    )
    parser.add_argument("--tsfresh-jobs", type=int, default=0)
    parser.add_argument("--classifier-jobs", type=int, default=None)
    parser.add_argument("--skip-fingerprint", action="store_true")
    parser.add_argument("--validate-reference", action="store_true")
    args = parser.parse_args()

    result = run_benchmark2(
        args.data_root,
        tsfresh_jobs=args.tsfresh_jobs,
        classifier_jobs=args.classifier_jobs,
        include_fingerprint=not args.skip_fingerprint,
    )
    write_result(result, args.json_out, args.csv_out)
    if args.validate_reference:
        validate_reference(result)
    isolation = next(
        item for item in result["summary"] if item["classifier"] == "Isolation Forest"
    )
    print(f"used_instances={result['used_instances']}")
    print(f"ignored_instances={result['ignored_instances']}")
    print(f"isolation_forest_mean_f1={isolation['paper_f1']['mean']:.6f}")
    print(
        "isolation_forest_sd_f1="
        f"{isolation['paper_f1']['sample_standard_deviation']:.6f}"
    )


if __name__ == "__main__":
    main()
