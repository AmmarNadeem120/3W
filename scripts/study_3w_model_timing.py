"""Measure single-threaded steady-state scoring across runnable 3W models."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
import torch

from process_sentinel.three_w.benchmark2_comparison import scaled_windows
from process_sentinel.three_w.benchmark2_models import (
    CausalTransformer, ComparisonSettings, DenoisingAutoencoder, StackedLSTM,
    equal_weight_ensemble, neural_window_scores, train_neural_detector,
)
from process_sentinel.three_w.detection_evaluation import benchmark_control_cases
from process_sentinel.three_w.sensor_change import ChangeRule, fit_change_scorer
from process_sentinel.three_w.sensor_dynamics import DynamicsAlarm, StackedAlarm, fit_component_scorer

from study_3w_main_validation import ScoreFusion, features, inputs
from study_3w_screen_refinement import Refinement


def measure(score, test, repeats):
    score(test)
    seconds = []
    for _ in range(repeats):
        start = perf_counter()
        score(test)
        seconds.append(perf_counter() - start)
    return 1000 * float(np.median(seconds))


def neural_scorers(train, recipe):
    nominal = torch.as_tensor(train, dtype=torch.float32)
    width = train.shape[-1]
    pca = PCA(n_components=width // 2, svd_solver="full").fit(train.reshape(-1, width))

    def pca_scores(test):
        rows = test.reshape(-1, width)
        rebuilt = pca.transform(rows) @ pca.components_ + pca.mean_
        return np.square(test - rebuilt.reshape(test.shape)).mean(axis=(1, 2))

    scorers = {"PCA reconstruction": pca_scores}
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
        train_neural_detector(model, past, target, recipe, batch, 0 if forecast else recipe.denoising_noise_std)
        scorers[name] = lambda test, model=model, forecast=forecast: neural_window_scores(model, test, forecast=forecast)

    cutoffs = {name: function(train) for name, function in scorers.items()}

    def ensemble(test, names):
        return equal_weight_ensemble([cutoffs[n] for n in names], [scorers[n](test) for n in names])[1]

    def weighted(test):
        lstm = np.log1p(scorers["Stacked LSTM"](test) / max(cutoffs["Stacked LSTM"].max(), 1e-12))
        transformer = np.log1p(scorers["Causal Transformer"](test) / max(cutoffs["Causal Transformer"].max(), 1e-12))
        return 0.25 * lstm + 0.75 * transformer

    return {
        **scorers,
        "Four-model ensemble": lambda test: ensemble(test, tuple(scorers)),
        "Weighted LSTM and Transformer": weighted,
    }


def dynamics_scorers(train, alarm, rule, stacked, refinements, learned):
    original = replace(alarm, suffix_seconds=0, suffix_weight=0.0, forecast_weight=0.30)
    original_scoring = fit_component_scorer(train, ((9, "euclidean"),))
    stacked_scoring = fit_component_scorer(train)
    short_pca = fit_component_scorer(train, ((9, "euclidean"),), suffix_lengths=(30,))
    short_ridge = fit_component_scorer(train, ((9, "euclidean"),), suffix_lengths=(30,), relationship_view="cross_sensor")

    change = fit_change_scorer(train, alarm, relationship_view="cross_sensor")
    scorers = {
        "Sensor dynamics, fixed blend": lambda test: original.scores(original_scoring(test)),
        "Sensor dynamics, logistic blend": lambda test: stacked.scores(stacked_scoring(test)),
        "Short window with PCA": lambda test: alarm.scores(short_pca(test)),
        "Short window with cross-sensor ridge": lambda test: alarm.scores(short_ridge(test), relationship_view="cross_sensor"),
        "Main cross-sensor screened detector": lambda test: rule.predict(change(test)),
        **{name: (lambda test, model=model: model.predict(change(test), rule)) for name, model in refinements.items()},
    }
    for name, (models, settings) in learned.items():
        def score(test, models=models, settings=settings):
            scores = change(test)
            x = torch.as_tensor(
                (inputs(scores, features(alarm)) - settings["scaler_mean"]) / settings["scaler_scale"], dtype=torch.float32,
            )
            base = torch.as_tensor(scores["base"].to_numpy() - alarm.log_threshold, dtype=torch.float32)
            with torch.inference_mode():
                return np.mean([model(x, base).numpy() for model in models], axis=0) > settings["validation"]["cutoff"]
        scorers[f"Learned fusion, {name}"] = score
    return scorers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/3w-model-timing"))
    args = parser.parse_args()
    recipe = ComparisonSettings(**json.loads(Path("configs/3w_benchmark2_comparison.json").read_text()))
    config = json.loads(Path("configs/3w_main_model.json").read_text())
    alarm = DynamicsAlarm(**config["parent"], pca_weight=config["relationship"]["weight"])
    rule = ChangeRule(**config["screen"])
    stacked = StackedAlarm(**json.loads(Path("runs/3w-sensor-dynamics-stacking/calibration-stacked.json").read_text())["alarm"])
    refinements = {
        name: Refinement(**row["rule"])
        for name, row in json.loads(Path("runs/3w-screen-refinement/calibration.json").read_text())["selected"].items()
    }
    learned = {}
    for name, settings in json.loads(Path("runs/3w-main-validation/frozen.json").read_text())["optimizers"].items():
        models = []
        for state in settings["state_by_seed"]:
            model = ScoreFusion(len(features(alarm))).eval()
            model.load_state_dict({key: torch.tensor(value) for key, value in state.items()})
            models.append(model)
        learned[name] = (models, settings)
    torch.set_num_threads(1)
    rows = []
    with threadpool_limits(limits=1):
        for _, samples, control in benchmark_control_cases(
            args.data_root, Path("runs/3w-benchmark2-legacy/predictions_by_window.csv"),
        ):
            path = control["instance_path"].iloc[0]
            train, test, _ = scaled_windows(samples)
            scores = {
                **neural_scorers(train, recipe),
                **dynamics_scorers(train, alarm, rule, stacked, refinements, learned),
            }
            rows.extend({
                "instance_path": path, "model": name, "repeated_scoring_ms": measure(score, test, 5),
            } for name, score in scores.items())
            print(f"Timed {path}")
    frame = pd.DataFrame(rows)
    legacy = pd.read_csv("runs/3w-benchmark2-legacy-score-study/scores_by_instance.csv")
    stage = frame.groupby("model")["repeated_scoring_ms"].agg(["median", "mean"])
    stage["p95"] = frame.groupby("model")["repeated_scoring_ms"].quantile(0.95)
    for column in stage:
        stage[f"{column}_ms"] = stage[column]
    stage = stage.loc[:, ["median_ms", "mean_ms", "p95_ms"]]
    report = {
        "models": stage.to_dict(orient="index"),
        "legacy_exact_classifier_scoring_ms": (
            1000 * legacy.groupby("CLASSIFIER")["TESTING[s]"].mean()
        ).to_dict(),
        "protocol": {
            "platform": platform.platform(), "torch": torch.__version__, "sklearn": sklearn.__version__,
            "recordings": 36, "windows_in_each_batch": 12, "repeats": 5, "threads": 1,
            "window_preprocessing_outside_timer": True,
        },
    }
    args.output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output / "case_timings.csv", index=False)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(stage.to_string())


if __name__ == "__main__":
    main()
