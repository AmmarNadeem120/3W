"""Time one 180-reading prediction, including transforms, across the explorer's models."""

import argparse
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from src.replays.latency_measurement import REPEATS, WARMUP_PREDICTIONS, timed_prediction
from oil_well_fault_detection.three_w.benchmark2_comparison import (
    CONTROL, ENSEMBLE_MEMBERS, FULL_ENSEMBLE, fit_window_transform,
)
from oil_well_fault_detection.three_w.benchmark2_models import (
    CausalTransformer, ComparisonSettings, DenoisingAutoencoder, StackedLSTM,
    fit_pca_window_scorer, log_average_ensemble, neural_window_scores, train_neural_detector,
)
from oil_well_fault_detection.three_w.detection_evaluation import benchmark_control_cases
from oil_well_fault_detection.three_w.sensor_change import FULL_WINDOW_SCREEN, ChangeRule, fit_change_scorer
from oil_well_fault_detection.three_w.sensor_dynamics import DynamicsAlarm


def neural_scorers(train, recipe, *, fit_device="cuda"):
    """Fit the four neural/reconstruction models and return per-window CPU scorers."""
    nominal = torch.as_tensor(train, dtype=torch.float32)
    width = train.shape[-1]
    pca_scores = fit_pca_window_scorer(train, device=fit_device, score_on_cpu=True)
    scorers = {"PCA reconstruction": pca_scores}
    cutoffs = {"PCA reconstruction": pca_scores(train)}
    for name, model_type, forecast in (
        ("Denoising autoencoder", DenoisingAutoencoder, False),
        ("Stacked LSTM", StackedLSTM, True),
        ("Causal Transformer", CausalTransformer, True),
    ):
        torch.manual_seed(recipe.seed)
        if name == "Causal Transformer":
            model = model_type(width, train.shape[1] - 1, recipe)
        else:
            model = model_type(width, recipe if forecast else recipe.hidden_width)
        past = nominal[:, :-1] if forecast else nominal.reshape(-1, width)
        target = nominal[:, 1:] if forecast else past
        batch = recipe.forecast_batch_size if forecast else recipe.denoising_batch_size
        train_neural_detector(model.to(fit_device), past, target, recipe, batch, 0 if forecast else recipe.denoising_noise_std)
        cutoffs[name] = neural_window_scores(model, train, forecast=forecast)
        model.cpu()
        scorers[name] = lambda test, model=model, forecast=forecast: neural_window_scores(model, test, forecast=forecast)
    return {
        **scorers,
        FULL_ENSEMBLE: lambda test: log_average_ensemble(
            [cutoffs[name] for name in ENSEMBLE_MEMBERS], [scorers[name](test) for name in ENSEMBLE_MEMBERS],
        )[1],
    }


def project_latencies(data_root, runs, ensemble_multiplier):
    recipe = ComparisonSettings(**json.loads(Path("models/3w_benchmark2_comparison.json").read_text()))
    configuration = json.loads(Path("models/3w_main_model.json").read_text())
    alarm = DynamicsAlarm(**configuration["parent"], pca_weight=configuration["relationship"]["weight"])
    rule = ChangeRule(**configuration["screen"])
    comparison = pd.read_csv(runs / "3w-benchmark2-comparison-cuda/predictions_by_window.csv")
    ridge = pd.read_csv(runs / "3w-main-model-cuda/predictions_by_window.csv")
    reference = pd.concat([comparison.loc[comparison.model.ne(CONTROL)], ridge.loc[ridge.model.eq(FULL_WINDOW_SCREEN)]])
    reference = reference.set_index(["instance_path", "model", "sample"]).sort_index()
    tuned = pd.read_csv(runs / "3w-claim-7/test_predictions.csv").set_index(["instance_path", "sample"]).sort_index()
    torch.set_num_threads(1)
    rows = []
    with threadpool_limits(limits=1):
        for _, samples, control in benchmark_control_cases(
            data_root, runs / "3w-benchmark2-legacy/predictions_by_window.csv",
        ):
            path = control.instance_path.iloc[0]
            transform, _ = fit_window_transform(samples)
            train = transform(samples.train_long, len(samples.train_labels))
            scorers = neural_scorers(train, recipe, fit_device="cuda")
            score_ridge = fit_change_scorer(train, alarm, relationship_view="cross_sensor", device="cuda")
            scorers[FULL_WINDOW_SCREEN] = lambda test: rule.predict(score_ridge(test))
            for name, score in scorers.items():
                expected = reference.loc[(path, name)]
                threshold = expected.threshold.iloc[0]
                predicted_windows = expected.predicted
                if name == FULL_ENSEMBLE:
                    threshold *= ensemble_multiplier
                    tuned_windows = tuned.loc[path]
                    if not tuned_windows.actual.equals(expected.actual):
                        raise ValueError(f"Tuned ensemble timing labels differ for {path}")
                    predicted_windows = tuned_windows.original_validation_selected

                def predict(window):
                    result = score(transform(window, 1))[0]
                    return -1 if (result if name == FULL_WINDOW_SCREEN else result > threshold) else 1

                for sample, window in samples.test_long.groupby("id", sort=True):
                    prediction, elapsed = timed_prediction(predict, window.assign(id=0))
                    if prediction != predicted_windows.loc[sample]:
                        raise ValueError(f"Timed decision differs from saved run for {name}, {path}, window {sample}")
                    rows.append({"model": name, "instance_path": path, "sample": sample, "latency_ms": elapsed})
            print(f"Timed {path}", flush=True)
    return pd.DataFrame(rows)


def timing_environment():
    cpu = platform.processor()
    if platform.system() == "Windows":
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return {
        "cpu": cpu or platform.machine(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "torch_cpu_threads": torch.get_num_threads(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("docs/results/3w_prediction_latency.json"))
    args = parser.parse_args()
    directory = args.runs / "3w-prediction-latency"
    ensemble_study = json.loads((args.runs / "3w-claim-7/test_summary.json").read_text(encoding="utf-8"))
    published = [
        pd.read_csv(directory / filename).assign(model=model) for filename, model in (
            ("vargas.csv", "Vargas Isolation Forest"), ("fernandes.csv", "Fernandes Local Outlier Factor"),
        )
    ]
    multiplier = ensemble_study["validation_multiplier"]
    timings = pd.concat([*published, project_latencies(args.data_root, args.runs, multiplier)], ignore_index=True)
    windows = timings.loc[timings.model.eq(FULL_WINDOW_SCREEN), ["instance_path", "sample"]]
    keys = pd.MultiIndex.from_frame(windows).sort_values()
    for name, rows in timings.groupby("model"):
        observed = pd.MultiIndex.from_frame(rows[["instance_path", "sample"]]).sort_values()
        if len(keys) != 432 or not keys.is_unique or not keys.equals(observed):
            raise ValueError(f"Unmatched timing windows for {name}")
    if timings.model.nunique() != 8:
        raise ValueError("Expected all eight explorer models")
    if not np.isfinite(timings.latency_ms).all() or not timings.latency_ms.gt(0).all():
        raise ValueError("Each benchmark window needs a finite, positive latency")
    timings.to_csv(directory / "all_windows.csv", index=False)
    summary = timings.groupby("model").latency_ms.median().to_dict()
    report = {
        "windows_per_model": len(keys), "sensor_readings_per_window": 180, "warmed_repeats": REPEATS,
        "warmup_predictions_per_window": WARMUP_PREDICTIONS,
        "cpu_threads": 1, "cpu_inference": True, "project_fit_device": torch.cuda.get_device_name(0),
        "timing_environment": timing_environment(),
        "ensemble_cutoff_multiplier": multiplier,
        "ensemble_validation_policy_sha256": ensemble_study["validation_policy_sha256"],
        "includes": ["standardization", "feature extraction", "scoring", "decision threshold"],
        "excludes": ["loading CSV files", "slicing recordings into windows", "model fitting"],
        "median_ms_per_prediction": summary,
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
