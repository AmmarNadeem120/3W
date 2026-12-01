"""Inventory all flagship errors and plot three representative windows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from process_sentinel.three_w.sensor_change import FULL_WINDOW_BASE, FULL_WINDOW_SCREEN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=Path("runs/3w-main-model-cuda/predictions_by_window.csv"))
    parser.add_argument("--output", type=Path, default=Path("research/results"))
    args = parser.parse_args()
    directory = args.output / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    config = json.loads(Path("benchmark/configs/3w_main_model.json").read_text())
    rule = config["screen"]
    cutoff = np.exp(rule["threshold"])
    band_end = np.exp(rule["threshold"] + rule["band_or_weight"])
    evidence = np.exp(rule["evidence"])
    all_rows = pd.read_csv(args.predictions)
    official = all_rows.loc[all_rows["model"].eq(FULL_WINDOW_SCREEN)].copy()
    if len(official) != 432:
        raise ValueError("Expected 432 main predictions")
    official["event"] = official["instance_path"].str.split("/", n=1).str[0]
    official["fault"] = official["actual"].eq(-1)
    official["alarm"] = official["predicted"].eq(-1)
    official["error"] = official["fault"] != official["alarm"]
    misses = official.loc[official["fault"] & official["error"]]
    false_alarms = official.loc[~official["fault"] & official["error"]]

    def mechanism(row):
        if row.base_ratio <= cutoff:
            return "Base score below cutoff"
        if row.base_ratio > band_end:
            return "Base score above screening band"
        if row.auxiliary_ratio > evidence:
            return "Shift corroborated borderline alarm"
        return "Shift below screening requirement"

    errors = official.loc[official["error"]].copy()
    errors["decision_path"] = [mechanism(row) for row in errors.itertuples()]
    errors.to_csv(args.output / "3w_main_error_windows.csv", index=False)

    totals = []
    for event, rows in official.groupby("event"):
        faults, normal = rows["fault"], ~rows["fault"]
        totals.append({
            "event": event,
            "faults": int(faults.sum()), "normal": int(normal.sum()),
            "misses": int((faults & rows["error"]).sum()),
            "false_alarms": int((normal & rows["error"]).sum()),
        })
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), sharey=True, layout="constrained")
    for axis, numerator, denominator, color, title in (
        (axes[0], "false_alarms", "normal", "#315984", "False alarms on normal windows"),
        (axes[1], "misses", "faults", "#af542e", "Missed fault windows"),
    ):
        axis.barh([r["event"] for r in totals], [100 * r[numerator] / r[denominator] for r in totals], color=color)
        for loc, row in enumerate(totals):
            axis.text(100 * row[numerator] / row[denominator] + 1, loc, f"{row[numerator]}/{row[denominator]}", va="center")
        axis.set_xlim(0, 49)
        axis.set_title(title, loc="left", weight="bold")
        axis.set_xlabel("Percent of windows")
        axis.grid(axis="x", color="#e1e6ea", linewidth=0.7)
        axis.set_axisbelow(True)
    axes[0].set_ylabel("3W event code")
    axes[0].invert_yaxis()
    fig.savefig(directory / "3w_main_errors_by_event.png", dpi=170)
    plt.close(fig)

    parent = all_rows.loc[all_rows["model"].eq(FULL_WINDOW_BASE), ["instance_path", "sample", "predicted"]]
    compared = official.merge(
        parent.rename(columns={"predicted": "parent_predicted"}), on=["instance_path", "sample"], validate="one_to_one",
    )
    examples = (
        ("Strong false alarm", false_alarms.sort_values("base_ratio", ascending=False).iloc[0]),
        ("Miss at fault onset", misses.sort_values(["seconds_after_fault_onset", "base_ratio"], ascending=[True, False]).iloc[0]),
        ("Borderline alarm cleared", compared.loc[~compared["fault"] & ~compared["alarm"] & compared["parent_predicted"].eq(-1)].iloc[0]),
    )
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), layout="constrained")
    descriptions = []
    for axis, (label, target) in zip(axes, examples):
        trace = official.loc[official["instance_path"].eq(target["instance_path"])]
        time = trace["seconds_after_fault_onset"] / 60
        near = time.between(-35, 75)
        axis.axvline(0, color="#777777", linewidth=1)
        axis.axhspan(cutoff, band_end, color="#f2c550", alpha=0.36)
        axis.axhline(cutoff, color="#594e38", linestyle="--", linewidth=1)
        for fault, color, name in ((False, "#315984", "Normal"), (True, "#af542e", "Fault")):
            use = trace["fault"].eq(fault) & near
            axis.scatter(time[use], trace.loc[use, "base_ratio"], c=color, label=name, s=26, zorder=3)
        axis.scatter(target["seconds_after_fault_onset"] / 60, target["base_ratio"],
                     s=100, facecolor="none", edgecolor="#181a1d", linewidth=1.4, zorder=4)
        axis.set(yscale="log", title=f"{label}\nEvent {target['event']}", xlabel="Minutes relative to annotated onset")
        if label == "Borderline alarm cleared":
            axis.text(0.04, 0.96, f"Base {target['base_ratio']:.5f}\nShift {target['auxiliary_ratio']:.2f} < {evidence:.2f}",
                      va="top", transform=axis.transAxes, fontsize=9)
        descriptions.append({
            "example": label, **{key: target[key].item() if isinstance(target[key], np.generic) else target[key] for key in (
                "instance_path", "sample", "seconds_after_fault_onset", "base_ratio", "auxiliary_ratio", "period",
            )},
            "decision_path": mechanism(target),
        })
    axes[0].set_ylabel("Base score ratio (log axis)")
    axes[0].legend(frameon=False, loc="best")
    fig.savefig(directory / "3w_main_error_cases.png", dpi=170)
    plt.close(fig)
    result = {
        "total_errors": len(errors),
        "by_event": totals,
        "misses_by_period": misses["period"].value_counts().to_dict(),
        "errors_by_decision_path": errors["decision_path"].value_counts().to_dict(),
        "examples": descriptions,
    }
    (args.output / "3w_main_errors.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

# AI assistance: OpenAI Codex contributed to this file. See ATTRIBUTION.md.
