"""Plot per-epoch nominal training losses for the two neural forecasters."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--training", type=Path, default=Path("runs/3w-benchmark2-comparison/training.json"),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("research/results/figures/3w_training_curves.png"),
    )
    args = parser.parse_args()
    fits = json.loads(args.training.read_text(encoding="utf-8"))
    if len(fits) != 36 or len({fit["instance_path"] for fit in fits}) != 36:
        raise ValueError("Expected loss histories for the same 36 Benchmark 2 recordings")

    figure, axis = plt.subplots(figsize=(8.5, 4.6), layout="constrained")
    for name, color in (("Stacked LSTM", "#23577e"), ("Causal Transformer", "#a05130")):
        runs = np.asarray([fit["training_loss_by_epoch"][name] for fit in fits])
        if runs.ndim != 2 or not np.isfinite(runs).all() or np.any(runs <= 0):
            raise ValueError(f"Expected one finite, positive MSE history per recording for {name}")
        epochs = np.arange(1, runs.shape[1] + 1)
        bottom, median, top = np.quantile(runs, [0.25, 0.5, 0.75], axis=0)
        axis.fill_between(epochs, bottom, top, color=color, alpha=0.15)
        axis.plot(epochs, median, color=color, linewidth=2.3, label=name)
        print(f"{name}: median training MSE {median[0]:.6f} -> {median[-1]:.6f}")

    axis.set_title("Next-reading forecast error during training", loc="left", weight="bold")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Mean squared error on normal training readings")
    axis.set_yscale("log")
    axis.set_xticks([1, 5, 10, 15, 20])
    axis.grid(axis="y", color="#d6dce0", linewidth=0.7)
    axis.legend(title="Median and middle 50% of 36 recordings", frameon=False)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    main()

# AI assistance: OpenAI Codex contributed to this file. See ATTRIBUTION.md.
