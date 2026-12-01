"""Plot representative Benchmark 2 failures without selecting a model or cutoff."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from process_sentinel.three_w.sensor_dynamics import FULL


def analyze(predictions: Path, calibration: Path, output: Path) -> dict:
    all_rows = pd.read_csv(predictions)
    rows = all_rows.loc[all_rows["model"] == FULL].copy()
    rows["event_code"] = rows["instance_path"].str.split("/").str[0]
    rows["fault_window"] = rows["actual"].eq(-1)
    rows["missed_fault"] = rows["fault_window"] & rows["predicted"].eq(1)
    rows["false_alarm"] = ~rows["fault_window"] & rows["predicted"].eq(-1)
    by_event = rows.groupby("event_code")[["fault_window", "missed_fault", "false_alarm"]].sum()
    false_alarm = rows.loc[rows["false_alarm"]].sort_values("score", ascending=False).iloc[0]
    missed = rows.loc[rows["missed_fault"]].sort_values(
        ["seconds_after_fault_onset", "score"], ascending=[True, False]
    ).iloc[0]
    settings = json.loads(calibration.read_text(encoding="utf-8"))["selected"]
    weights = {
        "Level": 1 - settings["pca_weight"] - settings["forecast_weight"],
        "PCA": settings["pca_weight"],
        "Forecast": settings["forecast_weight"],
    }
    palette = {"Level": "#315984", "PCA": "#367766", "Forecast": "#b35b30"}

    def contributions(case: pd.DataFrame) -> dict[str, np.ndarray]:
        scores = {
            view: case[f"{view.lower()}_log_distance"].to_numpy() for view in weights
        }
        return {
            view: weight * (part if view == "Level" else np.clip(part, np.log(.5), np.log(3)))
            for (view, weight), part in zip(weights.items(), scores.values())
        }

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 6.2), height_ratios=[1.2, 1], layout="constrained")
    examples = []
    for column, (label, target) in enumerate((
        ("False alarm before onset", false_alarm), ("Missed fault window", missed),
    )):
        path = target["instance_path"]
        case = rows.loc[rows["instance_path"] == path].sort_values("sample")
        minute = case["seconds_after_fault_onset"] / 60
        log_score = np.log(case["score"])
        cutoff = np.log(case["threshold"].iloc[0])
        score_axis, detail_axis = axes[:, column]
        score_axis.axhline(cutoff, color="#583f43", ls="--", lw=1.2, label="Alarm cutoff")
        score_axis.axvline(0, color="#808080", linewidth=1, label="Annotated onset")
        score_axis.plot(minute, log_score, color="#a6afb9", lw=1)
        for is_fault, color, name in ((False, "#315984", "Normal"), (True, "#bf492c", "Fault")):
            mask = case["fault_window"].eq(is_fault)
            score_axis.scatter(minute[mask], log_score[mask], color=color, label=name, s=24, zorder=3)
        score_axis.scatter(
            target["seconds_after_fault_onset"] / 60, np.log(target["score"]), s=100,
            edgecolor="#151821", linewidths=1.5, facecolor="none", zorder=4,
        )
        score_axis.set(title=f"{label} · event {target['event_code']}", ylabel="Log window score")
        score_axis.set_xlabel("Window end relative to fault onset (min)")
        if column == 0:
            score_axis.set_xlim(float(minute.min()) - 3, 120)
            score_axis.set_title(f"{label} · event {target['event_code']} (near onset)")
            score_axis.legend(loc="best", frameon=False, fontsize=8)

        parts = contributions(case.loc[case["sample"] == target["sample"]])
        part_values = {key: float(values[0]) for key, values in parts.items()}
        observed_log_score = float(np.log(target["score"]))
        if not np.isclose(sum(part_values.values()), observed_log_score):
            raise ValueError(f"Score contributions do not reconcile for {path}")
        detail_axis.barh(list(part_values), list(part_values.values()), color=list(palette.values()))
        detail_axis.axvline(0, color="#444444", linewidth=0.7)
        detail_axis.set_xlabel("Contribution to the circled log score")
        detail_axis.invert_yaxis()
        examples.append({
            "case": label, "instance_path": path, "sample": int(target["sample"]),
            "seconds_after_fault_onset": float(target["seconds_after_fault_onset"]),
            "period": target["period"], "window_score": float(target["score"]),
            "threshold": float(target["threshold"]), "log_contributions": part_values,
        })
    fig.suptitle("Why two Benchmark 2 windows were misclassified", fontsize=15, fontweight="bold")
    fig.savefig(output / "3w_sensor_dynamics_failures.png", dpi=165)
    plt.close(fig)
    return {"by_event_code": by_event.to_dict(orient="index"), "examples": examples}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, default=Path("runs/3w-sensor-dynamics"), nargs="?")
    args = parser.parse_args()
    result = analyze(
        args.run / "predictions_by_window.csv", args.run / "calibration.json", args.run
    )
    (args.run / "failure_cases.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

# AI assistance: OpenAI Codex contributed to this file. See ATTRIBUTION.md.
