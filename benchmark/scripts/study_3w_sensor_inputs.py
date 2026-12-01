"""Measure two data-quality treatments and Gaussian training augmentation."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from process_sentinel.three_w.benchmark2_comparison import CONTROL, scaled_windows
from process_sentinel.three_w.benchmark2_models import (
    ComparisonSettings,
    DenoisingAutoencoder,
    neural_window_scores,
    train_neural_detector,
)
from process_sentinel.three_w.detection_evaluation import (
    aligned_benchmark_cases,
    instance_metrics,
    summarize_models,
)
from process_sentinel.three_w.schema import SENSOR_COLUMNS
from process_sentinel.three_w.sensor_dynamics import FULL, DynamicsAlarm, component_scores


DATA_TREATMENTS = {
    "Notebook zero fill": (False, False),
    "Causal missing-value fill": (True, False),
    "Nominal tail clipping": (False, True),
    "Causal fill and tail clipping": (True, True),
}


def prepare_windows(frame, samples, causal_fill: bool, clip_tails: bool):
    """Fit fill values and clipping limits using the nine nominal windows."""
    columns = list(SENSOR_COLUMNS)
    raw = frame.loc[:, columns].to_numpy(dtype=float)
    train = np.stack([raw[window.start:window.end] for window in samples.train_metadata])
    test = np.stack([raw[window.start:window.end] for window in samples.test_metadata])
    nominal = pd.DataFrame(train.reshape(-1, len(columns)), columns=columns)
    fallback = nominal.median().fillna(0).to_numpy()
    low, high = nominal.quantile([0.01, 0.99]).to_numpy()
    span = high - low
    # Expand the nominal range to target large excursions while leaving
    # unobserved and exactly constant sensors to the existing scaler.
    bounded = np.isfinite(span) & (span > 0)
    minimum, maximum = low[bounded] - 3 * span[bounded], high[bounded] + 3 * span[bounded]

    def prepare(windows: np.ndarray, long: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        missing = np.isnan(windows)
        changed_by_fill = 0
        changed_by_clipping = 0
        if causal_fill:
            row = np.arange(windows.shape[1])[None, :, None]
            last_seen = np.maximum.accumulate(np.where(missing, -1, row), axis=1)
            carried = np.take_along_axis(windows, np.maximum(last_seen, 0), axis=1)
            windows = np.where(last_seen >= 0, carried, fallback)
            changed_by_fill = int((missing & (windows != 0)).sum())
        if clip_tails:
            values = windows[:, :, bounded]
            clipped = np.clip(values, minimum, maximum)
            changed_by_clipping = int((np.isfinite(values) & (values != clipped)).sum())
            windows[:, :, bounded] = clipped
        values = np.nan_to_num(windows, nan=0).reshape(-1, len(columns))
        return long.assign(**dict(zip(columns, values.T))), {
            "changed_by_fill": changed_by_fill, "changed_by_clipping": changed_by_clipping,
        }

    train_long, train_counts = prepare(train, samples.train_long)
    test_long, test_counts = prepare(test, samples.test_long)
    return replace(samples, train_long=train_long, test_long=test_long), train_counts, test_counts


def autoencoder(train: np.ndarray, settings: ComparisonSettings, noise: float):
    rows = torch.as_tensor(train, dtype=torch.float32).reshape(-1, train.shape[2])
    torch.manual_seed(settings.seed)
    model = DenoisingAutoencoder(train.shape[2], settings.hidden_width)
    train_neural_detector(
        model, rows, rows, settings, settings.denoising_batch_size, noise,
        noise_generator=torch.Generator().manual_seed(settings.seed + 1),
    )
    cutoff = float(neural_window_scores(model, train, forecast=False).max())
    return model, cutoff


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("--run", type=Path, default=Path("runs/3w-sensor-dynamics"))
    args = parser.parse_args()
    existing = pd.read_csv(args.run / "predictions_by_window.csv")
    reference = existing.loc[existing["model"] == CONTROL]
    frozen = json.loads((args.run / "calibration.json").read_text(encoding="utf-8"))["selected"]
    alarm = DynamicsAlarm(**{
        key: frozen[key] for key in ("neighbors", "metric", "pca_weight", "forecast_weight", "log_threshold")
    })
    settings = ComparisonSettings(**json.loads(
        Path("benchmark/configs/3w_benchmark2_comparison.json").read_text(encoding="utf-8")
    ))
    predictions = []
    stress_predictions = []
    changes = []
    test_noise = np.random.default_rng(settings.seed)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for frame, samples, expected in aligned_benchmark_cases(args.data_root, reference):
            for name, (fill, clip) in DATA_TREATMENTS.items():
                prepared, train_counts, test_counts = prepare_windows(frame, samples, fill, clip)
                train, test, _ = scaled_windows(prepared)
                features, _, _ = component_scores(train, test, ((alarm.neighbors, alarm.metric),))
                score = alarm.scores(features)
                predictions.append(expected.assign(
                    model=name, predicted=np.where(score > alarm.log_threshold, -1, 1),
                    score=np.exp(score), threshold=np.exp(alarm.log_threshold),
                ))
                changes.append({
                    "model": name, "instance_path": expected["instance_path"].iloc[0],
                    **{f"train_{key}": value for key, value in train_counts.items()},
                    **{f"test_{key}": value for key, value in test_counts.items()},
                })
            train, test, _ = scaled_windows(samples)
            noisy = test + 0.20 * test_noise.standard_normal(test.shape)
            for name, noise in (("Clean autoencoder", 0.0), ("Gaussian-augmented autoencoder", settings.denoising_noise_std)):
                model, cutoff = autoencoder(train, settings, noise)
                for values, destination in ((test, predictions), (noisy, stress_predictions)):
                    score = neural_window_scores(model, values, forecast=False)
                    destination.append(expected.assign(
                        model=name, predicted=np.where(score > cutoff, -1, 1),
                        score=score, threshold=cutoff,
                    ))
    combined = pd.concat(predictions, ignore_index=True)
    stress = pd.concat(stress_predictions, ignore_index=True)
    cases = instance_metrics(combined)
    source = existing.loc[existing["model"] == FULL, "predicted"].to_numpy()
    rerun = combined.loc[combined["model"] == "Notebook zero fill", "predicted"].to_numpy()
    if not np.array_equal(source, rerun):
        raise ValueError("Preprocessing control failed to reproduce the frozen detector")
    report = {
        "models": summarize_models(cases, combined),
        "gaussian_test_stress": {
            "noise_std": 0.20,
            "models": summarize_models(instance_metrics(stress), stress),
        },
        "sensor_values_changed": pd.DataFrame(changes).groupby("model").sum(numeric_only=True)
        .to_dict(orient="index"),
    }
    (args.run / "sensor_inputs.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    cases.to_csv(args.run / "sensor_inputs_by_instance.csv", index=False)
    for name, result in report["models"].items():
        metrics = result["pooled_fault_metrics"]
        print(f"{name}: micro-F1={result['paper_mean']['paper_f1']:.6f}, "
              f"FPR={metrics['false_positive_rate']:.6f}")


if __name__ == "__main__":
    main()

# AI assistance: OpenAI Codex contributed to this file. See ATTRIBUTION.md.
