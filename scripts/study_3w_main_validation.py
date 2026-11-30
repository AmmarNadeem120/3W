"""Compare optimizers and screen settings on disjoint simulated recordings."""

from __future__ import annotations

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch
from torch import nn

from process_sentinel.three_w.benchmark2_comparison import CONTROL, scaled_windows
from process_sentinel.three_w.detection_evaluation import (
    benchmark_control_cases, instance_metrics, paired_well_intervals, simulation_components, summarize_models,
)
from process_sentinel.three_w.sensor_change import ChangeRule, score_change_components
from process_sentinel.three_w.sensor_dynamics import DynamicsAlarm


MAIN = "Frozen main model"
OPTIMIZERS = {"SGD with momentum": torch.optim.SGD, "Adam": torch.optim.Adam, "AdamW": torch.optim.AdamW}
SCREEN_WIDTHS = (0.025, 0.15, 0.30)
SCREEN_RATIOS = (1.25, 1.5, 2.0)
EPOCHS = 30
BATCH_SIZE = 128
LEARNING_RATE = 0.01
DECAY = 0.0001
SEEDS = (1, 2, 3)


def features(parent):
    suffix = f"{parent.neighbors}_{parent.metric}"
    return [
        f"level_{suffix}", f"level{parent.suffix_seconds}_{suffix}", f"cross_sensor_{suffix}",
        f"forecast_{suffix}", "block_shift", "increment", "persistent_level",
    ]


class ScoreFusion(nn.Module):
    """Learn a bounded correction around the flagship's existing base score."""

    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, 8), nn.Tanh(), nn.Linear(8, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, feature_rows, base):
        return base + 0.5 * torch.tanh(self.net(feature_rows).squeeze(-1))


def inputs(components, columns):
    return np.clip(components[columns].to_numpy(), -3, 5)


def outcome(alarms, fault):
    tp = int((alarms & fault).sum())
    fp = int((alarms & ~fault).sum())
    return {
        "correct": int((alarms == fault).sum()), "faults": tp, "false_alarms": fp,
        "windows": len(fault), "mean_micro_f1": float((alarms == fault).mean()),
        "fault_precision": tp / max(1, tp + fp), "fault_recall": tp / int(fault.sum()),
        "false_positive_rate": fp / int((~fault).sum()),
    }


def fit_fusion(train, validation, columns, name, parent_cutoff, budget):
    scaler = StandardScaler().fit(inputs(train, columns))
    x = torch.as_tensor(scaler.transform(inputs(train, columns)), dtype=torch.float32)
    val_x = torch.as_tensor(scaler.transform(inputs(validation, columns)), dtype=torch.float32)
    base = torch.as_tensor(train["base"].to_numpy() - parent_cutoff, dtype=torch.float32)
    val_base = torch.as_tensor(validation["base"].to_numpy() - parent_cutoff, dtype=torch.float32)
    target = torch.tensor(train["actual"].eq(-1).to_numpy(), dtype=torch.float32)
    val_fault = validation["actual"].eq(-1).to_numpy()
    logits = []
    states = []
    final_losses = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = ScoreFusion(x.shape[1])
        kwargs = {"momentum": 0.9} if name == "SGD with momentum" else {}
        optimizer = OPTIMIZERS[name](model.parameters(), lr=LEARNING_RATE, weight_decay=DECAY, **kwargs)
        batches = torch.Generator().manual_seed(seed)
        for _ in range(EPOCHS):
            for batch in torch.randperm(len(target), generator=batches).split(BATCH_SIZE):
                loss = nn.functional.binary_cross_entropy_with_logits(model(x[batch], base[batch]), target[batch])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        with torch.inference_mode():
            final_losses.append(float(nn.functional.binary_cross_entropy_with_logits(model(x, base), target)))
            logits.append(model(val_x, val_base).numpy())
        states.append({key: value.tolist() for key, value in model.state_dict().items()})
    scores = np.mean(logits, axis=0)
    cutoffs = np.arange(-0.8, 1.201, 0.025)
    grid = [{"cutoff": float(cutoff), **outcome(scores > cutoff, val_fault)} for cutoff in cutoffs]
    best = max((row for row in grid if row["false_alarms"] <= budget), key=lambda row: (
        row["correct"], row["faults"], -row["false_alarms"], -abs(row["cutoff"]),
    ))
    return {
        "optimizer": name, "validation": best, "training_loss_by_seed": final_losses,
        "state_by_seed": states, "scaler_mean": scaler.mean_.tolist(), "scaler_scale": scaler.scale_.tolist(),
    }


def select(components, parent, rule):
    cases = components["instance_path"].drop_duplicates().sort_values()
    fit, validate = train_test_split(cases, test_size=0.25, random_state=1, stratify=cases.str.split("/").str[0])
    if set(fit) & set(validate):
        raise ValueError("Simulation recording overlaps between train and validation")
    train = components.loc[components["instance_path"].isin(fit)]
    val = components.loc[components["instance_path"].isin(validate)]
    val_fault = val["actual"].eq(-1).to_numpy()
    baseline = outcome(rule.predict(val), val_fault)
    budget = baseline["false_alarms"]
    sweep = []
    for band in SCREEN_WIDTHS:
        for ratio in SCREEN_RATIOS:
            candidate = replace(rule, band_or_weight=band, evidence=float(np.log(ratio)))
            sweep.append({"band_log": band, "shift_ratio": ratio, **outcome(candidate.predict(val), val_fault)})
    pick = min(
        (row for row in sweep if row["false_alarms"] <= budget),
        key=lambda row: (-row["correct"], row["false_alarms"], row["band_log"], row["shift_ratio"]),
    )
    columns = features(parent)
    optimizers = {name: fit_fusion(train, val, columns, name, parent.log_threshold, budget) for name in OPTIMIZERS}
    return {
        "train_simulation_recordings": fit.tolist(), "validation_simulation_recordings": validate.tolist(),
        "training_recipe": {
            "epochs": EPOCHS, "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE,
            "weight_decay": DECAY, "seeds": list(SEEDS), "sgd_momentum": 0.9,
        },
        "validation_main": baseline, "screen_sweep": sweep, "selected_screen": pick, "optimizers": optimizers,
    }


def evaluate(root, control, parent, rule, frozen):
    selected = frozen["selected_screen"]
    screen = replace(rule, band_or_weight=selected["band_log"], evidence=float(np.log(selected["shift_ratio"])))
    columns = features(parent)
    fits = {}
    for name, settings in frozen["optimizers"].items():
        fits[name] = []
        for state in settings["state_by_seed"]:
            nn_model = ScoreFusion(len(columns)).eval()
            nn_model.load_state_dict({key: torch.tensor(param) for key, param in state.items()})
            fits[name].append(nn_model)
    rows = []
    for _, samples, reference in benchmark_control_cases(root, control):
        rows.append(reference)
        train, test, _ = scaled_windows(samples)
        components, _, _ = score_change_components(train, test, parent, relationship_view="cross_sensor")
        decisions = {MAIN: rule.predict(components), "Validation-selected screen": screen.predict(components)}
        for name, models in fits.items():
            saved = frozen["optimizers"][name]
            x = torch.as_tensor((inputs(components, columns) - saved["scaler_mean"]) / saved["scaler_scale"], dtype=torch.float32)
            base = torch.as_tensor(components["base"].to_numpy() - parent.log_threshold, dtype=torch.float32)
            with torch.inference_mode():
                score = np.mean([model(x, base).numpy() for model in models], axis=0)
            decisions[f"Learned fusion, {name}"] = score > saved["validation"]["cutoff"]
        rows.extend(reference.assign(model=name, predicted=np.where(alarms, -1, 1)) for name, alarms in decisions.items())
    windows = pd.concat(rows, ignore_index=True)
    if not windows.groupby("model").size().eq(432).all():
        raise ValueError("Expected the fixed 432-window test cohort")
    cases = instance_metrics(windows)
    return {
        "models": summarize_models(cases, windows),
        "paired_against_main": paired_well_intervals(cases, baseline_model=MAIN),
        "paired_against_isolation_forest": paired_well_intervals(cases, baseline_model=CONTROL),
    }, windows


def write(path, result):
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("calibrate", "evaluate"))
    cli.add_argument("data_root", type=Path)
    cli.add_argument("--output", type=Path, default=Path("runs/3w-main-validation"))
    cli.add_argument("--config", type=Path, default=Path("configs/3w_main_model.json"))
    cli.add_argument("--control", type=Path, default=Path("runs/3w-benchmark2-legacy/predictions_by_window.csv"))
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = args.config.read_bytes()
    settings = json.loads(config)
    parent = DynamicsAlarm(**settings["parent"], pca_weight=settings["relationship"]["weight"])
    rule = ChangeRule(**settings["screen"])
    digest = sha256(config).hexdigest()
    frozen = args.output / "frozen.json"
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        if args.phase == "calibrate":
            components, provenance = simulation_components(
                args.data_root, lambda train, test: score_change_components(
                    train, test, parent, relationship_view=settings["relationship"]["view"],
                ),
            )
            selection = select(components, parent, rule)
            write(frozen, {**provenance, **selection, "main_config_sha256": digest})
            print(selection["selected_screen"])
            return
        if (calibration := json.loads(frozen.read_text(encoding="utf-8")))["main_config_sha256"] != digest:
            raise ValueError("Main settings changed after validation")
        report, windows = evaluate(args.data_root, args.control, parent, rule, calibration)
    report["calibration_sha256"] = sha256(frozen.read_bytes()).hexdigest()
    validation_rows = {name: fit["validation"] for name, fit in calibration["optimizers"].items()}
    best = max((row["correct"], -row["false_alarms"]) for row in validation_rows.values())
    report["validation"] = {
        **{key: calibration[key] for key in (
            "training_recipe", "validation_main", "screen_sweep", "selected_screen",
        )},
        "train_recordings": len(calibration["train_simulation_recordings"]),
        "validation_recordings": len(calibration["validation_simulation_recordings"]),
        "optimizers": validation_rows,
        "top_optimizers": [name for name, row in validation_rows.items() if (row["correct"], -row["false_alarms"]) == best],
        "optimizer_training_loss_by_seed": {
            name: saved["training_loss_by_seed"] for name, saved in calibration["optimizers"].items()
        },
    }
    write(args.output / "summary.json", report)
    windows.to_csv(args.output / "predictions_by_window.csv", index=False)
    for name, metrics in report["models"].items():
        print(name, metrics["paper_mean"]["paper_f1"], metrics["pooled_fault_metrics"]["confusion"])


if __name__ == "__main__":
    main()
