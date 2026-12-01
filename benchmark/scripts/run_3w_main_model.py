"""Run the frozen main 3W detector against the original benchmark replay."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

from threadpoolctl import threadpool_limits
import torch

from process_sentinel.three_w.sensor_change import (
    BASE, FULL_WINDOW_BASE, FULL_WINDOW_SCREEN, SCREEN, ChangeRule, evaluate_change_rules,
)
from process_sentinel.three_w.sensor_dynamics import DynamicsAlarm


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("--config", type=Path, default=Path("benchmark/configs/3w_main_model.json"))
    parser.add_argument("--control", type=Path, default=Path("runs/3w-benchmark2-legacy/predictions_by_window.csv"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output is None:
        args.output = Path("runs/3w-main-model" + ("-cuda" if args.device == "cuda" else ""))
    frozen_bytes = args.config.read_bytes()
    config = json.loads(frozen_bytes)
    relationship = config["relationship"]
    parent = DynamicsAlarm(**config["parent"], pca_weight=relationship["weight"])
    rule = ChangeRule(**config["screen"])
    if rule.kind != SCREEN or rule.threshold != parent.log_threshold:
        raise ValueError("The screen must use the base detector's cutoff")
    model_name = SCREEN if parent.suffix_seconds else FULL_WINDOW_SCREEN
    base_name = BASE if parent.suffix_seconds else FULL_WINDOW_BASE

    with threadpool_limits(limits=1):
        report, windows = evaluate_change_rules(
            args.data_root, args.control, parent, {model_name: rule},
            relationship_view=relationship["view"], device=args.device, base_name=base_name,
        )

    args.output.mkdir(parents=True, exist_ok=True)
    report["config_sha256"] = sha256(frozen_bytes).hexdigest()
    report["frozen_config"] = config
    report["ridge_fit_device"] = torch.cuda.get_device_name(0) if args.device == "cuda" else "cpu"
    (args.output / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    windows.to_csv(args.output / "predictions_by_window.csv", index=False)
    metrics = report["models"][model_name]
    confusion = metrics["pooled_fault_metrics"]["confusion"]
    correct = confusion["true_positive"] + confusion["true_negative"]
    print(f"{model_name}: {correct}/{sum(confusion.values())} correct, "
          f"{metrics['paper_mean']['paper_f1']:.6f} mean micro-F1, "
          f"{confusion['false_positive']} false alarms")


if __name__ == "__main__":
    main()

# AI assistance: OpenAI Codex contributed to this file. See ATTRIBUTION.md.
