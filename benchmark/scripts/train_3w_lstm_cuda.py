"""Train the existing stacked LSTM on CUDA and evaluate Benchmark 2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from process_sentinel.three_w.benchmark2_comparison import scaled_windows
from process_sentinel.three_w.benchmark2_models import (
    ComparisonSettings, StackedLSTM, neural_window_scores, train_neural_detector,
)
from process_sentinel.three_w.detection_evaluation import benchmark_control_cases, instance_metrics, summarize_models


MODEL = "Stacked LSTM trained on CUDA"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("--control", type=Path, default=Path("runs/3w-benchmark2-legacy/predictions_by_window.csv"))
    parser.add_argument("--output", type=Path, default=Path("runs/3w-lstm-cuda"))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("This experiment requires CUDA-enabled PyTorch and a usable GPU")

    args.output.mkdir(parents=True, exist_ok=True)
    settings = ComparisonSettings(**json.loads(Path("benchmark/configs/3w_benchmark2_comparison.json").read_text()))
    device = torch.device("cuda:0")
    torch.set_num_threads(1)
    properties = torch.cuda.get_device_properties(device)
    torch.cuda.reset_peak_memory_stats(device)
    print(f"Training with PyTorch {torch.__version__}, CUDA {torch.version.cuda}, {properties.name}")
    rows, fits = [], []
    with threadpool_limits(limits=1):
        for _, samples, reference in benchmark_control_cases(args.data_root, args.control):
            train, test, _ = scaled_windows(samples)
            nominal = torch.as_tensor(train, dtype=torch.float32)
            torch.manual_seed(settings.seed)
            model = StackedLSTM(train.shape[-1], settings).to(device)
            initial_head = model.head.weight.detach().clone()
            torch.cuda.synchronize(device)
            start = perf_counter()
            losses = train_neural_detector(
                model, nominal[:, :-1], nominal[:, 1:], settings, settings.forecast_batch_size,
            )
            torch.cuda.synchronize(device)
            seconds = perf_counter() - start
            gradient = model.head.weight.grad
            if gradient is None or gradient.device != device or torch.equal(initial_head, model.head.weight):
                raise ValueError("Expected an updated CUDA parameter and gradient after training")
            cutoff = float(neural_window_scores(model, train, forecast=True).max())
            scores = neural_window_scores(model, test, forecast=True)
            alarms = scores > cutoff
            rows.append(reference.assign(
                model=MODEL, predicted=np.where(alarms, -1, 1), score=scores, threshold=cutoff,
            ))
            fits.append({
                "instance_path": reference["instance_path"].iloc[0],
                "parameter_device": str(model.head.weight.device),
                "gradient_device": str(gradient.device),
                "training_seconds": seconds,
                "loss_by_epoch": losses,
            })
            print(f"Trained {fits[-1]['instance_path']} on {device}")
    windows = pd.concat(rows, ignore_index=True)
    if len(fits) != 36 or len(windows) != 432 or any(len(fit["loss_by_epoch"]) != settings.training_epochs for fit in fits):
        raise ValueError("Incomplete CUDA training or benchmark predictions")
    cases = instance_metrics(windows)
    metrics = summarize_models(cases, windows)[MODEL]
    report = {
        "device": str(device), "gpu": properties.name,
        "compute_capability": [properties.major, properties.minor],
        "torch_version": torch.__version__, "torch_cuda_version": torch.version.cuda,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "fits": fits, "settings": vars(settings), "metrics": metrics,
    }
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    windows.to_csv(args.output / "predictions_by_window.csv", index=False)
    print(f"All {len(fits)} fits updated CUDA parameters. Mean micro-F1 {metrics['paper_mean']['paper_f1']:.6f}")


if __name__ == "__main__":
    main()

# AI assistance: OpenAI Codex contributed to this file. See ATTRIBUTION.md.
