"""Select temporal change rules on simulation and evaluate on fixed real windows."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

from threadpoolctl import threadpool_limits

from process_sentinel.three_w.detection_evaluation import simulation_components
from process_sentinel.three_w.sensor_change import (
    REFERENCE_VIEWS,
    VIEWS,
    ChangeRule,
    evaluate_change_rules,
    score_change_components,
    select_change_rules,
)
from benchmark.scripts.studies.ridge_weight_selection import load_alarm


def write(path, contents):
    path.write_text(json.dumps(contents, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate", "evaluate"))
    parser.add_argument("data_root", type=Path)
    parser.add_argument("--original", type=Path, default=Path("runs/3w-sensor-dynamics-multiscale/calibration.json"))
    parser.add_argument("--control", type=Path, default=Path("runs/3w-benchmark2-legacy/predictions_by_window.csv"))
    parser.add_argument("--output", type=Path, default=Path("runs/3w-sensor-change"))
    parser.add_argument("--recent-reference", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    original = args.original.read_bytes()
    source = json.loads(original)
    parent = load_alarm(source)
    digest = sha256(original).hexdigest()
    calibration = args.output / "calibration.json"
    with threadpool_limits(limits=1):
        if args.phase == "calibrate":
            components, provenance = simulation_components(
                args.data_root, lambda train, test: score_change_components(
                    train, test, parent, recent_reference=args.recent_reference,
                ),
            )
            selected = select_change_rules(
                components, parent, source["false_positive_rate_budget"],
                views=REFERENCE_VIEWS if args.recent_reference else VIEWS,
            )
            write(calibration, {
                **provenance, **selected, "original_sha256": digest,
                "recent_reference": args.recent_reference,
            })
            print(json.dumps(selected["selected"], indent=2))
            return
        frozen = calibration.read_bytes()
        selected = json.loads(frozen)
        if selected["original_sha256"] != digest:
            raise ValueError("Calibration requires a different frozen parent")
        variants = {name: ChangeRule(**row["rule"]) for name, row in selected["selected"].items()}
        report, windows = evaluate_change_rules(
            args.data_root, args.control, parent, variants,
            recent_reference=selected.get("recent_reference", False),
        )
    report["calibration_sha256"] = sha256(frozen).hexdigest()
    report["simulation"] = {key: value for key, value in selected.items() if key != "grid"}
    write(args.output / "summary.json", report)
    windows.to_csv(args.output / "predictions_by_window.csv", index=False)
    for name, model in report["models"].items():
        print(name, model["paper_mean"]["paper_f1"], model["pooled_fault_metrics"]["confusion"])


if __name__ == "__main__":
    main()

# AI assistance: OpenAI Codex contributed to this file. See ATTRIBUTION.md.
