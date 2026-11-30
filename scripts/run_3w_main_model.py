"""Run the frozen main 3W detector against the original benchmark replay."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

from threadpoolctl import threadpool_limits

from process_sentinel.three_w.sensor_change import SCREEN, ChangeRule, evaluate_change_rules
from process_sentinel.three_w.sensor_dynamics import DynamicsAlarm


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/3w_main_model.json"))
    parser.add_argument("--control", type=Path, default=Path("runs/3w-benchmark2-legacy/predictions_by_window.csv"))
    parser.add_argument("--output", type=Path, default=Path("runs/3w-main-model"))
    args = parser.parse_args()
    frozen_bytes = args.config.read_bytes()
    config = json.loads(frozen_bytes)
    relationship = config["relationship"]
    parent = DynamicsAlarm(**config["parent"], pca_weight=relationship["weight"])
    rule = ChangeRule(**config["screen"])
    if rule.kind != SCREEN or rule.threshold != parent.log_threshold:
        raise ValueError("The main model must screen the frozen short-window detector at its original cutoff")

    with threadpool_limits(limits=1):
        report, windows = evaluate_change_rules(
            args.data_root, args.control, parent, {SCREEN: rule},
            relationship_view=relationship["view"],
        )

    args.output.mkdir(parents=True, exist_ok=True)
    report["config_sha256"] = sha256(frozen_bytes).hexdigest()
    report["frozen_config"] = config
    (args.output / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    windows.to_csv(args.output / "predictions_by_window.csv", index=False)
    metrics = report["models"][SCREEN]
    confusion = metrics["pooled_fault_metrics"]["confusion"]
    correct = confusion["true_positive"] + confusion["true_negative"]
    print(f"{SCREEN}: {correct}/{sum(confusion.values())} correct, "
          f"{metrics['paper_mean']['paper_f1']:.6f} mean micro-F1, "
          f"{confusion['false_positive']} false alarms")


if __name__ == "__main__":
    main()
