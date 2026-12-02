"""Copy the reproduced results from runs/ into docs/, or check them against the saved copies.

Every file under docs/results/ and docs/validation/results/ is a snapshot of an output that
src/reproduce.ps1 writes under runs/. Without --check this script refreshes those snapshots.
With --check it compares each fresh output with the saved copy and reports any difference,
ignoring timing measurements and file digests.

AI assistance: Claude (Anthropic) wrote this script.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import pandas as pd

RESULTS = Path("docs/results")
VALIDATION = Path("docs/validation/results")
# docs snapshot -> run output, or a dict of sections assembled from several run outputs
SNAPSHOTS = {
    RESULTS / "3w_benchmark2_legacy.json": "3w-benchmark2-legacy/summary.json",
    RESULTS / "3w_benchmark2_comparison.json": "3w-benchmark2-comparison-cuda/summary.json",
    RESULTS / "3w_cuda_training.json": "3w-cuda-training.json",
    RESULTS / "3w_fernandes_lof_predictions.csv": "3w-fernandes/predictions.csv",
    RESULTS / "3w_main_validation.json": "3w-main-validation/summary.json",
    RESULTS / "3w_sensor_dynamics.json": {
        "fixed_fusion": "3w-sensor-dynamics/summary.json",
        "short_window": "3w-sensor-dynamics-multiscale/summary.json",
    },
    RESULTS / "3w_borderline_alarm_screening.json": {"temporal_changes": "3w-sensor-change/summary.json"},
    RESULTS / "3w_relationship_weight_audit.json": "3w-weight-audit/weight_audit.json",
    RESULTS / "3w_flagship_ablation.json": "3w-flagship-ablation/summary.json",
    RESULTS / "3w_prediction_latency.json": "3w-prediction-latency.json",
    **{VALIDATION / "ensemble_overlap" / name: f"3w-claim-7/{name}" for name in (
        "raw_split_check.json", "validation_policy.json", "validation_scores.csv",
        "test_summary.json", "test_predictions.csv",
    )},
    **{VALIDATION / "sampler_overlap" / name: f"3w-sampler-overlap/{name}" for name in ("summary.json", "predictions.csv")},
}
FULL_AUDIT = {VALIDATION / "matched_cutoffs" / name: f"3w-matched-cutoffs/{name}" for name in (
    "validation_policy.json", "test_summary.json", "test_predictions.csv",
)}
VOLATILE = ("seconds", "timing", "latency", "_ms", "median_ms", "memory", "elapsed")


def volatile(key: str) -> bool:
    return any(word in key.lower() for word in VOLATILE)


def fresh_text(runs: Path, source) -> str:
    if isinstance(source, dict):
        return json.dumps({key: json.loads((runs / path).read_text(encoding="utf-8")) for key, path in source.items()},
                          indent=2, allow_nan=False) + "\n"
    return (runs / source).read_text(encoding="utf-8")


def compare(a, b, path, out, digests):
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b)):
            if volatile(key):
                continue
            if key.endswith("sha256"):
                digests.append(f"{path}/{key}") if a.get(key) != b.get(key) else None
                continue
            if key not in a or key not in b:
                out.append(f"{path}/{key}: present in only one file")
            else:
                compare(a[key], b[key], f"{path}/{key}", out, digests)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: {len(a)} vs {len(b)} items")
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, f"{path}[{i}]", out, digests)
    elif isinstance(a, float) or isinstance(b, float):
        if not (isinstance(a, (int, float)) and isinstance(b, (int, float)) and math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)):
            out.append(f"{path}: {a!r} vs {b!r}")
    elif a != b:
        out.append(f"{path}: {a!r} vs {b!r}")


def compare_csv(fresh: Path, saved: Path, out):
    a, b = pd.read_csv(fresh), pd.read_csv(saved)
    keep = [c for c in b.columns if not volatile(c)]
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        out.append(f"columns or rows differ ({a.shape} vs {b.shape})")
        return
    for column in keep:
        x, y = a[column], b[column]
        if pd.api.types.is_float_dtype(x) or pd.api.types.is_float_dtype(y):
            bad = ~((x - y).abs() <= 1e-9 * y.abs().clip(lower=1) ) & ~(x.isna() & y.isna())
        else:
            bad = x.astype(str) != y.astype(str)
        if bad.any():
            out.append(f"column {column}: {int(bad.sum())} rows differ")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--check", action="store_true", help="Compare with the saved copies instead of overwriting them")
    parser.add_argument("--full-audit", action="store_true", help="Include the auxiliary matched cutoff audit")
    args = parser.parse_args()
    snapshots = SNAPSHOTS | FULL_AUDIT if args.full_audit else SNAPSHOTS
    failures = 0
    for target, source in snapshots.items():
        text = fresh_text(args.runs, source)
        if not args.check:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8", newline="\n")
            continue
        problems, digests = [], []
        if target.suffix == ".csv":
            fresh = args.runs / source
            compare_csv(fresh, target, problems)
        else:
            compare(json.loads(text), json.loads(target.read_text(encoding="utf-8")), "", problems, digests)
        status = "REPRODUCED" if not problems else "DIFFERS"
        note = f" (provenance digests differ: {len(digests)})" if digests else ""
        print(f"{status:10s} {target.as_posix()}{note}")
        for line in problems[:10]:
            print(f"    {line}")
        failures += bool(problems)
    if args.check:
        print(f"{len(snapshots) - failures} of {len(snapshots)} saved results reproduced")
        sys.exit(1 if failures else 0)
    print(f"Refreshed {len(snapshots)} result files from {args.runs}")


if __name__ == "__main__":
    main()
