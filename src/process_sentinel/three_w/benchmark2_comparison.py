"""Compare new detectors on the authors' original train and test windows.

AI assistance: OpenAI Codex drafted the comparison and provenance checks.
"""

from __future__ import annotations

import csv
import hashlib
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import torch

from .benchmark2_models import (
    CausalTransformer,
    ComparisonSettings,
    DenoisingAutoencoder,
    StackedLSTM,
    equal_weight_ensemble,
    neural_window_scores,
    pca_window_scores,
    train_neural_detector,
)
from .data import audit_instance, dataset_fingerprint, discover_real_fault_instances, load_instance
from .features import fit_benchmark2_sensor_scaler
from .metrics import fault_classification_metrics, paper_micro_metrics
from .sampling import BenchmarkSamples, extract_benchmark2_samples


CONTROL = "Published Isolation Forest"
PCA_MODEL = "PCA reconstruction"
DAE_MODEL = "Denoising autoencoder"
TRANSFORMER = "Causal Transformer"
LSTM = "Stacked LSTM"
FULL_ENSEMBLE = "Four-model ensemble"
PUBLISHED_DATA_SHA256 = "d004951f822e71d7360e3b3c13bd316e12ec91583effcfb9bc93d539788cb235"


def load_control(path: Path) -> dict[str, dict[int, tuple[int, int]]]:
    """Read only the verified Isolation Forest rows from the legacy replay."""
    instances: dict[str, dict[int, tuple[int, int]]] = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["classifier"] != "Isolation Forest":
                continue
            sample = int(row["sample"])
            actual, predicted = int(row["actual"]), int(row["predicted"])
            if (actual, predicted) != (
                int(row["expected_actual"]), int(row["expected_prediction"])
            ):
                raise ValueError("Control predictions disagree with the authors' notebook")
            case = instances[row["instance_path"]]
            if sample in case or abs(actual) != 1 or abs(predicted) != 1:
                raise ValueError("Invalid or duplicate Isolation Forest control row")
            case[sample] = actual, predicted
    return dict(instances)


def fit_window_transform(samples: BenchmarkSamples):
    """Fit scaling on train rows and return the transform for prepared windows."""
    return fit_training_window_transform(samples.train_long)


def fit_training_window_transform(train_long: pd.DataFrame):
    """Fit a reusable transform on indexed training windows."""
    sensors, scaler = fit_benchmark2_sensor_scaler(train_long)
    # StandardScaler substitutes a scale of one for numerically constant
    # columns. At extreme sensor magnitudes their centering residual can
    # still overflow a float32 training loss.
    resolved = np.isclose(scaler.scale_, np.sqrt(scaler.var_), rtol=1e-12, atol=0.0)
    selected = tuple(sensor for sensor, keep in zip(sensors, resolved) if keep)
    if not selected:
        raise ValueError("No sensors have a resolvable nominal scale")

    def transform(frame: pd.DataFrame, count: int) -> np.ndarray:
        expected = np.repeat(np.arange(count), 180)
        if not np.array_equal(frame["id"].to_numpy(), expected):
            raise ValueError("Expected consecutive 180-observation Benchmark 2 windows")
        standardized = scaler.transform(frame.loc[:, list(sensors)])
        return standardized[:, resolved].reshape(count, 180, len(selected))

    return transform, selected


def scaled_windows(
    samples: BenchmarkSamples,
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    """Preserve notebook window IDs and fit scaling on train rows only."""
    transform, selected = fit_window_transform(samples)
    return (
        transform(samples.train_long, len(samples.train_labels)),
        transform(samples.test_long, len(samples.test_labels)),
        selected,
    )


def score_candidates(
    train: np.ndarray, test: np.ndarray, settings: ComparisonSettings, *, device: str = "cuda",
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, Any]]:
    """Fit every candidate on one instance's nominal training windows (CUDA GPU only)."""
    if device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Detector training runs on a CUDA GPU")
    sensors = train.shape[-1]
    pca_train, pca_test, explained, pca_timing = pca_window_scores(train, test, device=device)
    scores = {PCA_MODEL: (pca_train, pca_test)}
    histories = {}
    gpu_updates = {}
    timings = {PCA_MODEL: pca_timing}

    def train_and_score(
        name: str, model: torch.nn.Module, inputs: torch.Tensor, targets: torch.Tensor,
        *, batch_size: int, forecast: bool, noise_std: float = 0.0,
    ) -> None:
        model.to(device)
        parameter = next(model.parameters())
        before = parameter.detach().clone()
        start = perf_counter()
        histories[name] = train_neural_detector(
            model, inputs, targets, settings, batch_size, noise_std
        )
        train_score = neural_window_scores(model, train, forecast=forecast)
        training_seconds = perf_counter() - start
        start = perf_counter()
        test_score = neural_window_scores(model, test, forecast=forecast)
        if parameter.grad is None or not parameter.grad.is_cuda or torch.equal(before, parameter):
            raise ValueError(f"No CUDA weight update for {name}")
        gpu_updates[name] = str(parameter.device)
        testing_seconds = perf_counter() - start
        scores[name] = train_score, test_score
        timings[name] = {"training_seconds": training_seconds, "testing_seconds": testing_seconds}

    nominal = torch.as_tensor(train, dtype=torch.float32)
    rows = nominal.reshape(-1, sensors)
    torch.manual_seed(settings.seed)
    train_and_score(
        DAE_MODEL, DenoisingAutoencoder(sensors, settings.hidden_width), rows, rows,
        batch_size=settings.denoising_batch_size, forecast=False,
        noise_std=settings.denoising_noise_std,
    )
    context, future = nominal[:, :-1], nominal[:, 1:]
    torch.manual_seed(settings.seed)
    train_and_score(
        TRANSFORMER, CausalTransformer(sensors, context.shape[1], settings), context, future,
        batch_size=settings.forecast_batch_size, forecast=True,
    )
    torch.manual_seed(settings.seed)
    train_and_score(
        LSTM, StackedLSTM(sensors, settings), context, future,
        batch_size=settings.forecast_batch_size, forecast=True,
    )

    members = (PCA_MODEL, DAE_MODEL, TRANSFORMER, LSTM)
    train_scores, test_scores = zip(*(scores[member] for member in members))
    start = perf_counter()
    scores[FULL_ENSEMBLE] = equal_weight_ensemble(list(train_scores), list(test_scores))
    fusion_seconds = perf_counter() - start
    timings[FULL_ENSEMBLE] = {
        "training_seconds": sum(timings[member]["training_seconds"] for member in members),
        "testing_seconds": fusion_seconds
        + sum(timings[member]["testing_seconds"] for member in members),
    }
    return scores, {
        "explained_variance_ratio": explained,
        "training_loss_by_epoch": histories,
        "verified_cuda_updates": gpu_updates,
        "model_timing_by_instance": timings,
    }


def run_comparison(
    data_root: Path, control_path: Path, settings: ComparisonSettings, *, device: str = "cuda",
) -> dict[str, Any]:
    """Measure per-instance micro-F1 exactly as in the published experiment."""
    candidates = discover_real_fault_instances(data_root)
    fingerprint = dataset_fingerprint(candidates, data_root)
    if fingerprint != PUBLISHED_DATA_SHA256:
        raise ValueError("The candidate data do not match the published Benchmark 2 fingerprint")
    control = load_control(control_path)
    if len(control) != 36:
        raise ValueError("Expected 36 instances in the published Isolation Forest control")

    instance_metrics = []
    window_predictions = []
    fit_details = []
    for record in candidates:
        frame = load_instance(record)
        if not audit_instance(frame, record.event_code)["eligible"]:
            continue
        path = record.path.relative_to(data_root.resolve()).as_posix()
        samples = extract_benchmark2_samples(frame, record.event_code)
        train, test, sensors = scaled_windows(samples)
        truth = np.where(samples.test_labels == 0, 1, -1)
        case = control.pop(path)
        if set(case) != set(range(len(truth))):
            raise ValueError(f"Control window IDs differ for {path}")
        actual, predicted = np.asarray([case[index] for index in range(len(truth))]).T
        if not np.array_equal(actual, truth):
            raise ValueError(f"Control window labels differ for {path}")

        scores, metadata = score_candidates(train, test, settings, device=device)
        fit_details.append({"instance_path": path, "sensors": sensors, **metadata})
        detections: dict[str, tuple[np.ndarray, np.ndarray | None, float | None]] = {
            CONTROL: (predicted, None, None),
        }
        for name, (normal_scores, test_scores) in scores.items():
            if not (np.isfinite(normal_scores).all() and np.isfinite(test_scores).all()):
                raise ValueError(f"Nonfinite anomaly scores for {name} on {path}")
            threshold = max(float(normal_scores.max()), 1e-12)
            detections[name] = np.where(test_scores > threshold, -1, 1), test_scores, threshold

        for name, (labels, anomaly_scores, threshold) in detections.items():
            fault = fault_classification_metrics(truth, labels)
            instance_metrics.append({
                "instance_path": path,
                "well": record.well,
                "event_code": record.event_code,
                "model": name,
                "micro_f1": paper_micro_metrics(truth, labels)["paper_f1"],
                **{metric: fault[metric] for metric in (
                    "fault_precision", "fault_recall", "fault_f1", "false_positive_rate"
                )},
            })
            for index, window in enumerate(samples.test_metadata):
                window_predictions.append({
                    "instance_path": path,
                    "model": name,
                    "sample": window.sample_id,
                    "start": window.start,
                    "end": window.end,
                    "period": window.period,
                    "actual": int(truth[index]),
                    "predicted": int(labels[index]),
                    "score": float(anomaly_scores[index]) if anomaly_scores is not None else None,
                    "threshold": threshold,
                })
        print(f"Compared {path}", flush=True)
    if control:
        raise ValueError("Control contains instances outside the eligible dataset")

    grouped = pd.DataFrame(instance_metrics).groupby("model")
    means = grouped[["micro_f1", "fault_precision", "fault_recall",
                     "fault_f1", "false_positive_rate"]].mean()
    means["micro_f1_sample_sd"] = grouped["micro_f1"].std()
    baseline = means.loc[CONTROL, "micro_f1"]
    if round(baseline, 6) != 0.726852 or round(means.loc[CONTROL, "micro_f1_sample_sd"], 6) != 0.182151:
        raise ValueError("The replayed Isolation Forest does not reproduce the published control")
    means["micro_f1_difference_from_control"] = means["micro_f1"] - baseline
    return {
        "dataset_sha256": fingerprint,
        "control_sha256": hashlib.sha256(control_path.read_bytes()).hexdigest(),
        "instances": len(fit_details),
        "settings": asdict(settings),
        "fit_device": torch.cuda.get_device_name(0),
        "packages": {
            "numpy": np.__version__, "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__, "torch": torch.__version__,
        },
        "summary": means.sort_values("micro_f1", ascending=False).to_dict(orient="index"),
        "instance_metrics": instance_metrics,
        "window_predictions": window_predictions,
        "fit_details": fit_details,
    }
