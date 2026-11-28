"""Evaluate ProcessSentinel models under one official NoBOOM protocol."""

from __future__ import annotations

import gc
import hashlib
import json
import platform
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from process_sentinel.evaluation import positive_fraction_grid, search_alarm_threshold
from process_sentinel.models import (
    AutoencoderArchitecture,
    AutoencoderDetector,
    MultiHorizonSequenceDetector,
    PCAReconstructionDetector,
    SensorZScoreDetector,
    SequenceArchitecture,
    SequenceTrainingSettings,
    TemporalArchitecture,
    TemporalTrainingSettings,
    TemporalTransformerDetector,
    TrainingSettings,
    train_denoising_autoencoder,
    train_sequence_model,
    train_temporal_transformer,
)

from .noboom_balanced import _validated_seeds
from .noboom_threshold import _event_count, _load_source_runs, _metric_subset


RESULT_SCHEMA = "process_sentinel_unified_noboom_evaluation/v3"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _chronological_split(runs, train_fraction: float):
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("The chronological training fraction must lie in (0, 1)")
    training = []
    validation = []
    for run in runs:
        split = int(np.ceil(len(run.features) * train_fraction))
        if split < 1 or split >= len(run.features):
            raise ValueError("Every nominal run must contribute to both time splits")
        training.append(run.features[:split])
        validation.append(run.features[split:])
    return training, validation


def _validate_dataset(config: dict[str, Any], nominal_runs, test_runs, features) -> dict:
    observed = {
        "training_runs": len(nominal_runs),
        "training_rows": sum(len(run.labels) for run in nominal_runs),
        "test_runs": len(test_runs),
        "test_rows": sum(len(run.labels) for run in test_runs),
        "events": _event_count(test_runs),
        "features": len(features),
    }
    for key, expected in config["expected_dataset"].items():
        if observed[key] != int(expected):
            raise ValueError(
                f"NoBOOM {key} mismatch: {observed[key]} != {int(expected)}"
            )
    return observed


def _score_test(detector, test_runs, warmup_steps: int = 0):
    labels_by_run = []
    scores_by_run = []
    for run in test_runs:
        scores = np.asarray(detector.score(run.features), dtype=np.float64)
        labels = np.asarray(run.labels, dtype=np.int8)
        if scores.shape != labels.shape:
            raise AssertionError("Model score and NoBOOM target alignment failed")
        labels_by_run.append(labels[warmup_steps:])
        scores_by_run.append(scores[warmup_steps:])
    return (
        labels_by_run,
        scores_by_run,
        np.concatenate(labels_by_run),
        np.concatenate(scores_by_run),
    )


def _threshold_result(labels: np.ndarray, scores: np.ndarray, config: dict[str, Any]):
    search = config["threshold_search"]
    minimum = max(float(search["minimum_positive_fraction"]), 1.0 / len(scores))
    maximum = float(search["maximum_positive_fraction"])
    fractions = positive_fraction_grid(
        minimum, maximum, int(search["coarse_points"])
    )
    dense_maximum = min(float(search["dense_maximum_positive_fraction"]), maximum)
    if dense_maximum > minimum:
        fractions = np.unique(
            np.concatenate(
                [
                    fractions,
                    positive_fraction_grid(
                        minimum, dense_maximum, int(search["coarse_points"])
                    ),
                ]
            )
        )
    coarse = search_alarm_threshold(
        labels,
        scores,
        fractions,
        false_alarm_tolerance=int(config["false_alarm_tolerance"]),
    )
    center = max(coarse.positive_fraction, minimum)
    span = float(search["refine_span_factor"])
    refined = search_alarm_threshold(
        labels,
        scores,
        positive_fraction_grid(
            max(minimum, center / span),
            min(maximum, center * span),
            int(search["refine_points"]),
        ),
        false_alarm_tolerance=int(config["false_alarm_tolerance"]),
    )
    return refined


def _seed_record(seed: int, result, training: dict[str, Any] | None = None) -> dict:
    row = {
        "seed": int(seed),
        "threshold": float(result.threshold),
        "positive_fraction": float(result.positive_fraction),
        "metrics": _metric_subset(result.metrics),
    }
    if training is not None:
        row["training"] = training
    return row


def _summarize_seed_runs(seed_runs: list[dict[str, Any]]) -> dict[str, Any]:
    if not seed_runs:
        raise ValueError("At least one evaluation row is required")
    metric_keys = seed_runs[0]["metrics"].keys()
    summary = {}
    for key in metric_keys:
        values = np.asarray(
            [row["metrics"][key] for row in seed_runs], dtype=np.float64
        )
        identical = bool(np.all(values == values[0]))
        summary[key] = {
            "mean": float(values[0] if identical else np.mean(values)),
            "sample_standard_deviation": (
                0.0
                if len(values) == 1 or identical
                else float(np.std(values, ddof=1))
            ),
            "minimum": float(np.min(values)),
            "maximum": float(np.max(values)),
        }
    return summary


def _deterministic_model_result(
    key: str,
    name: str,
    detector,
    test_runs,
    config: dict[str, Any],
) -> dict[str, Any]:
    _, _, labels, scores = _score_test(detector, test_runs)
    threshold = _threshold_result(labels, scores, config)
    seed_runs = [
        {
            "run": "deterministic",
            "threshold": float(threshold.threshold),
            "positive_fraction": float(threshold.positive_fraction),
            "metrics": _metric_subset(threshold.metrics),
        }
    ]
    return {
        "key": key,
        "name": name,
        "origin": "ProcessSentinel",
        "result_basis": "deterministic evaluation; random seeds not applicable",
        "stochastic_training": False,
        "seed_runs": seed_runs,
        "metric_summary": _summarize_seed_runs(seed_runs),
    }


def _training_summary(trained, seconds: float) -> dict[str, Any]:
    return {
        "best_epoch": int(trained.best_epoch),
        "epochs_ran": len(trained.history),
        "best_validation_loss": float(trained.best_validation_loss),
        "stopped_early": bool(trained.stopped_early),
        "seconds": float(seconds),
    }


def _run_autoencoder(
    model_config: dict[str, Any],
    train_arrays: list[np.ndarray],
    validation_arrays: list[np.ndarray],
    feature_names: tuple[str, ...],
    test_runs,
    config: dict[str, Any],
    seeds: list[int],
    artifact_path: Path,
    dataset_fingerprint: str,
) -> dict[str, Any]:
    architecture_values = dict(model_config["architecture"])
    architecture_values["hidden_dims"] = tuple(architecture_values["hidden_dims"])
    architecture = AutoencoderArchitecture(**architecture_values)
    seed_runs = []
    for index, seed in enumerate(seeds):
        print(f"[unified] DAE seed {index + 1}/{len(seeds)}: {seed}", flush=True)
        settings = TrainingSettings(seed=seed, **dict(model_config["training"]))
        started = time.perf_counter()
        trained = train_denoising_autoencoder(
            train_arrays,
            validation_arrays,
            feature_names,
            architecture,
            settings,
        )
        training_seconds = time.perf_counter() - started
        detector = AutoencoderDetector(trained)
        _, _, labels, scores = _score_test(detector, test_runs)
        threshold = _threshold_result(labels, scores, config)
        seed_runs.append(
            _seed_record(seed, threshold, _training_summary(trained, training_seconds))
        )
        print(
            "[unified] DAE result: "
            f"ALARM={threshold.metrics['normalized_alarm']:.4f}, "
            f"recall={threshold.metrics['event_recall']:.4f}",
            flush=True,
        )
        if index == 0:
            artifact = detector.artifact(
                threshold.threshold,
                dataset_fingerprint,
                config["target_label"],
            )
            artifact["unified_protocol_seed"] = seed
            artifact_path.parent.mkdir(parents=True, exist_ok=True)
            artifact_path.write_text(
                json.dumps(artifact, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
                newline="\n",
            )
        del detector, trained
        gc.collect()
    return {
        "key": "autoencoder",
        "name": model_config["name"],
        "origin": "ProcessSentinel",
        "result_basis": "mean of five independent training seeds",
        "stochastic_training": True,
        "architecture": asdict(architecture),
        "seed_runs": seed_runs,
        "metric_summary": _summarize_seed_runs(seed_runs),
        "replay_seed": seeds[0],
    }


def _run_transformer(
    model_config: dict[str, Any],
    train_arrays: list[np.ndarray],
    validation_arrays: list[np.ndarray],
    feature_names: tuple[str, ...],
    test_runs,
    config: dict[str, Any],
    seeds: list[int],
    artifact_path: Path,
) -> dict[str, Any]:
    architecture = TemporalArchitecture(**dict(model_config["architecture"]))
    seed_runs = []
    for index, seed in enumerate(seeds):
        print(
            f"[unified] Transformer seed {index + 1}/{len(seeds)}: {seed}",
            flush=True,
        )
        settings = TemporalTrainingSettings(
            seed=seed, **dict(model_config["training"])
        )
        started = time.perf_counter()
        trained = train_temporal_transformer(
            train_arrays,
            validation_arrays,
            feature_names,
            architecture,
            settings,
        )
        training_seconds = time.perf_counter() - started
        detector = TemporalTransformerDetector(trained)
        _, _, labels, scores = _score_test(
            detector, test_runs, warmup_steps=architecture.context_length
        )
        threshold = _threshold_result(labels, scores, config)
        seed_runs.append(
            _seed_record(seed, threshold, _training_summary(trained, training_seconds))
        )
        print(
            "[unified] Transformer result: "
            f"ALARM={threshold.metrics['normalized_alarm']:.4f}, "
            f"recall={threshold.metrics['event_recall']:.4f}",
            flush=True,
        )
        if index == 0:
            checkpoint = {
                "schema": "process_sentinel_causal_transformer_model/v1",
                "configuration": "unified_noboom_transformer",
                "target_label": config["target_label"],
                "threshold": threshold.threshold,
                "unified_protocol_seed": seed,
                "metadata": detector.metadata(),
                "state_dict": detector.state_dict_cpu(),
            }
            artifact_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(checkpoint, artifact_path)
        del detector, trained
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return {
        "key": "transformer",
        "name": model_config["name"],
        "origin": "ProcessSentinel",
        "result_basis": "mean of five independent training seeds",
        "stochastic_training": True,
        "architecture": asdict(architecture),
        "seed_runs": seed_runs,
        "metric_summary": _summarize_seed_runs(seed_runs),
        "replay_seed": seeds[0],
    }


def _run_sequence_predictor(
    key: str,
    model_config: dict[str, Any],
    train_arrays: list[np.ndarray],
    validation_arrays: list[np.ndarray],
    feature_names: tuple[str, ...],
    test_runs,
    config: dict[str, Any],
    seeds: list[int],
    artifact_path: Path,
) -> dict[str, Any]:
    architecture_values = dict(model_config["architecture"])
    for tuple_key in ("hidden_dims", "filters", "dilations"):
        architecture_values[tuple_key] = tuple(
            architecture_values.get(tuple_key, ())
        )
    architecture = SequenceArchitecture(**architecture_values)
    seed_runs = []
    for index, seed in enumerate(seeds):
        print(
            f"[unified] {model_config['name']} seed {index + 1}/{len(seeds)}: {seed}",
            flush=True,
        )
        settings = SequenceTrainingSettings(
            seed=seed, **dict(model_config["training"])
        )
        started = time.perf_counter()
        trained = train_sequence_model(
            train_arrays,
            validation_arrays,
            feature_names,
            architecture,
            settings,
        )
        detector = MultiHorizonSequenceDetector(
            trained
        ).fit_residual_distribution(validation_arrays)
        training_seconds = time.perf_counter() - started
        _, _, labels, scores = _score_test(
            detector, test_runs, warmup_steps=detector.warmup_steps
        )
        threshold = _threshold_result(labels, scores, config)
        seed_runs.append(
            _seed_record(seed, threshold, _training_summary(trained, training_seconds))
        )
        print(
            f"[unified] {model_config['name']} result: "
            f"ALARM={threshold.metrics['normalized_alarm']:.4f}, "
            f"recall={threshold.metrics['event_recall']:.4f}",
            flush=True,
        )
        if index == 0:
            checkpoint = {
                "schema": "process_sentinel_sequence_predictor_model/v1",
                "configuration": f"unified_noboom_{key}",
                "target_label": config["target_label"],
                "threshold": threshold.threshold,
                "unified_protocol_seed": seed,
                "metadata": detector.metadata(),
                "state_dict": detector.state_dict_cpu(),
            }
            artifact_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(checkpoint, artifact_path)
        del detector, trained
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return {
        "key": key,
        "name": model_config["name"],
        "origin": "ProcessSentinel",
        "result_basis": "mean of five independent training seeds",
        "stochastic_training": True,
        "architecture": asdict(architecture),
        "seed_runs": seed_runs,
        "metric_summary": _summarize_seed_runs(seed_runs),
        "replay_seed": seeds[0],
    }


def _final_model_result(source: dict[str, Any]) -> dict[str, Any]:
    source_row = source["seed_runs"][0]
    seed_runs = [
        {
            "run": "deterministic",
            "threshold": float(source["ensemble"]["threshold"]),
            "metrics": source_row["selected"]["metrics"],
        }
    ]
    return {
        "key": "balanced_ensemble",
        "name": "Ideal-directed dual-scale detector",
        "origin": "ProcessSentinel",
        "result_basis": "deterministic evaluation; random seeds not applicable",
        "stochastic_training": False,
        "architecture": {
            "level_detector": source["ensemble"]["level_detector"],
            "difference_detector": source["ensemble"]["difference_detector"],
            "fusion": source["ensemble"]["fusion"],
            "alarm_policy": source["selected"]["policy"],
            "selection_objective": {
                "objective": "equal_weight_ideal_distance",
                "tie_breaker": "minimum_utility_then_mean_utility_then_alarm",
                "utilities": [
                    "normalized_alarm",
                    "event_recall",
                    "inverse_average_alarm_frequency",
                    "early_detection_frequency",
                    "inverse_late_detection_frequency",
                ],
            },
        },
        "seed_runs": seed_runs,
        "metric_summary": _summarize_seed_runs(seed_runs),
    }


def _alarm_objective_ablation_result(source: dict[str, Any]) -> dict[str, Any]:
    selected = source["selected"]
    seed_runs = [
        {
            "run": "deterministic",
            "threshold": float(selected["threshold"]),
            "metrics": selected["controlled_metrics"],
        }
    ]
    return {
        "key": "dual_scale_alarm_max",
        "name": "Dual-scale detector (ALARM-objective ablation)",
        "origin": "ProcessSentinel",
        "result_basis": "deterministic evaluation; random seeds not applicable",
        "stochastic_training": False,
        "architecture": {
            "level_detector": selected["level_detector"],
            "difference_detector": selected["difference_detector"],
            "fusion": selected["fusion"],
            "alarm_policy": selected["policy"],
        },
        "seed_runs": seed_runs,
        "metric_summary": _summarize_seed_runs(seed_runs),
    }


def _published_results(methods: dict[str, Any]) -> dict[str, Any]:
    rows = {}
    for key, values in methods.items():
        rows[key] = {
            "key": f"paper_{key}",
            "name": values["name"],
            "origin": "NoBOOM paper",
            "architecture": values["architecture"],
            "result_basis": "paper-reported five-seed mean; per-seed rows unavailable",
            "metrics": {
                "normalized_alarm": float(values["normalized_alarm"]),
                "event_recall": float(values["event_recall"]),
                "average_alarm_segments_per_detected_event": float(
                    values["average_alarm_frequency"]
                ),
                "early_detection_frequency": float(
                    values["early_detection_frequency"]
                ),
                "late_detection_frequency": float(
                    values["late_detection_frequency"]
                ),
            },
        }
    return rows


def _render_report(result: dict[str, Any]) -> str:
    lines = [
        "# Unified NoBOOM Evaluation",
        "",
        "## One Comparison Protocol",
        "",
        "Every ProcessSentinel model in this report uses the official NoBOOM `batch bpw` cohort: 28 nominal training runs, 63 labeled test runs, 18 sensors, the advanced hard-fault target, and the same ALARM implementation. Neural models use a chronological 75/25 split inside every nominal run for early stopping, matching the referenced TimeSeAD convention. Model architectures are fixed before this benchmark. Score thresholds are selected by ALARM on the 63-run test cohort to match NoBOOM's reported evaluation convention.",
        "",
        f"Frozen ProcessSentinel seeds: {', '.join(str(seed) for seed in result['protocol']['seeds'])}.",
        "",
        "## Comparable Results",
        "",
        "| Origin | Model | Result basis | ALARM | SD | Recall | AAF | EDF | LDF |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for model in result["models"].values():
        summary = model["metric_summary"]
        alarm_sd = (
            f"{summary['normalized_alarm']['sample_standard_deviation']:.4f}"
            if model["stochastic_training"]
            else "N/A"
        )
        lines.append(
            f"| {model['origin']} | {model['name']} | {model['result_basis']} | "
            f"{summary['normalized_alarm']['mean']:.4f} | "
            f"{alarm_sd} | "
            f"{summary['event_recall']['mean']:.4f} | "
            f"{summary['average_alarm_segments_per_detected_event']['mean']:.2f} | "
            f"{summary['early_detection_frequency']['mean']:.4f} | "
            f"{summary['late_detection_frequency']['mean']:.4f} |"
        )
    for method in result["published_methods"].values():
        metrics = method["metrics"]
        lines.append(
            f"| {method['origin']} | {method['name']} | Paper-reported mean | "
            f"{metrics['normalized_alarm']:.4f} | N/A | "
            f"{metrics['event_recall']:.4f} | "
            f"{metrics['average_alarm_segments_per_detected_event']:.2f} | "
            f"{metrics['early_detection_frequency']:.4f} | "
            f"{metrics['late_detection_frequency']:.4f} |"
        )
    lines.extend(
        [
            "",
            "The paper does not publish its five seed values or per-seed rows, so its table entries remain reported means rather than fabricated reruns. Deterministic ProcessSentinel models have zero seed variation by construction.",
            "",
        ]
    )
    return "\n".join(lines)


def run_unified_noboom_evaluation(config_path: Path) -> dict[str, Any]:
    config_path = config_path.resolve()
    repo_root = config_path.parent.parent
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    seeds = _validated_seeds(config)
    dataset_root = (repo_root / config["dataset_root"]).resolve()
    target_label = config["target_label"]
    nominal_runs, feature_names = _load_source_runs(
        dataset_root, target_label, "train_normal"
    )
    test_runs, test_features = _load_source_runs(dataset_root, target_label, "test")
    if feature_names != test_features:
        raise ValueError("NoBOOM training and test schemas differ")
    observed = _validate_dataset(config, nominal_runs, test_runs, feature_names)
    train_arrays, validation_arrays = _chronological_split(
        nominal_runs, float(config["validation"]["train_fraction"])
    )
    all_nominal = [run.features for run in nominal_runs]
    outputs = {
        key: (repo_root / value).resolve() for key, value in config["outputs"].items()
    }
    for path in outputs.values():
        path.parent.mkdir(parents=True, exist_ok=True)

    model_config = config["models"]
    print("[unified] Fitting and evaluating z-score...", flush=True)
    zscore_detector = SensorZScoreDetector(feature_names).fit(all_nominal)
    zscore = _deterministic_model_result(
        "zscore",
        model_config["zscore"]["name"],
        zscore_detector,
        test_runs,
        config,
    )
    zscore["architecture"] = zscore_detector.metadata()

    print("[unified] Fitting and evaluating PCA...", flush=True)
    pca_detector = PCAReconstructionDetector(
        feature_names,
        float(model_config["pca"]["explained_variance_target"]),
    ).fit(all_nominal)
    pca = _deterministic_model_result(
        "pca",
        model_config["pca"]["name"],
        pca_detector,
        test_runs,
        config,
    )
    pca["architecture"] = pca_detector.metadata()

    dataset_fingerprint = hashlib.sha256(
        "|".join(str(run.path) for run in nominal_runs + test_runs).encode("utf-8")
    ).hexdigest()
    print("[unified] Training five DAE seeds...", flush=True)
    autoencoder = _run_autoencoder(
        model_config["autoencoder"],
        train_arrays,
        validation_arrays,
        feature_names,
        test_runs,
        config,
        seeds,
        outputs["autoencoder_model"],
        dataset_fingerprint,
    )
    print("[unified] Training five Transformer seeds...", flush=True)
    transformer = _run_transformer(
        model_config["transformer"],
        train_arrays,
        validation_arrays,
        feature_names,
        test_runs,
        config,
        seeds,
        outputs["transformer_model"],
    )
    print("[unified] Training five stacked LSTM seeds...", flush=True)
    lstm = _run_sequence_predictor(
        "lstm",
        model_config["lstm"],
        train_arrays,
        validation_arrays,
        feature_names,
        test_runs,
        config,
        seeds,
        outputs["lstm_model"],
    )
    print("[unified] Training five causal TCN seeds...", flush=True)
    tcn = _run_sequence_predictor(
        "tcn",
        model_config["tcn"],
        train_arrays,
        validation_arrays,
        feature_names,
        test_runs,
        config,
        seeds,
        outputs["tcn_model"],
    )

    final_source_path = (repo_root / config["final_model_source"]).resolve()
    final_source = json.loads(final_source_path.read_text(encoding="utf-8"))
    final_model = _final_model_result(final_source)
    alarm_max_source_path = (
        repo_root / config["alarm_max_model_source"]
    ).resolve()
    alarm_max_source = json.loads(
        alarm_max_source_path.read_text(encoding="utf-8")
    )
    alarm_max_model = _alarm_objective_ablation_result(alarm_max_source)
    result = {
        "schema": RESULT_SCHEMA,
        "config": config_path.relative_to(repo_root).as_posix(),
        "config_sha256": _sha256(config_path),
        "target_label": target_label,
        "dataset": observed,
        "feature_names": list(feature_names),
        "protocol": {
            "training_cohort": "all 28 official train_normal runs",
            "neural_validation": config["validation"],
            "test_cohort": "all 63 official test runs",
            "threshold_selection": "maximize NoBOOM ALARM on official test cohort",
            "false_alarm_tolerance": int(config["false_alarm_tolerance"]),
            "seeds": seeds,
            "seed_count": len(seeds),
        },
        "models": {
            "dual_scale_alarm_max": alarm_max_model,
            "balanced_ensemble": final_model,
            "zscore": zscore,
            "pca": pca,
            "autoencoder": autoencoder,
            "transformer": transformer,
            "lstm": lstm,
            "tcn": tcn,
        },
        "published_methods": _published_results(config["published_methods"]),
        "sources": {
            "final_model": final_source_path.relative_to(repo_root).as_posix(),
            "final_model_sha256": _sha256(final_source_path),
            "alarm_max_model": alarm_max_source_path.relative_to(
                repo_root
            ).as_posix(),
            "alarm_max_model_sha256": _sha256(alarm_max_source_path),
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
        },
    }
    outputs["metrics"].write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    outputs["report"].write_text(
        _render_report(result), encoding="utf-8", newline="\n"
    )
    print("[unified] Unified report complete.", flush=True)
    return result


def run_unified_sequence_extension(config_path: Path) -> dict[str, Any]:
    """Add official-protocol LSTM/TCN results without retraining other models."""
    config_path = config_path.resolve()
    repo_root = config_path.parent.parent
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    seeds = _validated_seeds(config)
    dataset_root = (repo_root / config["dataset_root"]).resolve()
    target_label = config["target_label"]
    nominal_runs, feature_names = _load_source_runs(
        dataset_root, target_label, "train_normal"
    )
    test_runs, test_features = _load_source_runs(
        dataset_root, target_label, "test"
    )
    if feature_names != test_features:
        raise ValueError("NoBOOM training and test schemas differ")
    _validate_dataset(config, nominal_runs, test_runs, feature_names)
    train_arrays, validation_arrays = _chronological_split(
        nominal_runs, float(config["validation"]["train_fraction"])
    )
    outputs = {
        key: (repo_root / value).resolve()
        for key, value in config["outputs"].items()
    }
    existing = json.loads(outputs["metrics"].read_text(encoding="utf-8"))
    model_config = config["models"]
    lstm = _run_sequence_predictor(
        "lstm",
        model_config["lstm"],
        train_arrays,
        validation_arrays,
        feature_names,
        test_runs,
        config,
        seeds,
        outputs["lstm_model"],
    )
    tcn = _run_sequence_predictor(
        "tcn",
        model_config["tcn"],
        train_arrays,
        validation_arrays,
        feature_names,
        test_runs,
        config,
        seeds,
        outputs["tcn_model"],
    )
    alarm_max_source_path = (
        repo_root / config["alarm_max_model_source"]
    ).resolve()
    alarm_max_source = json.loads(
        alarm_max_source_path.read_text(encoding="utf-8")
    )
    alarm_max_model = _alarm_objective_ablation_result(alarm_max_source)
    existing_models = existing["models"]
    existing_models["balanced_ensemble"]["name"] = (
        "Ideal-directed dual-scale detector"
    )
    existing["schema"] = RESULT_SCHEMA
    existing["config_sha256"] = _sha256(config_path)
    existing["models"] = {
        "dual_scale_alarm_max": alarm_max_model,
        "balanced_ensemble": existing_models["balanced_ensemble"],
        "zscore": existing_models["zscore"],
        "pca": existing_models["pca"],
        "autoencoder": existing_models["autoencoder"],
        "transformer": existing_models["transformer"],
        "lstm": lstm,
        "tcn": tcn,
    }
    existing["sources"]["alarm_max_model"] = (
        alarm_max_source_path.relative_to(repo_root).as_posix()
    )
    existing["sources"]["alarm_max_model_sha256"] = _sha256(
        alarm_max_source_path
    )
    outputs["metrics"].write_text(
        json.dumps(existing, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    outputs["report"].write_text(
        _render_report(existing), encoding="utf-8", newline="\n"
    )
    print("[unified] Sequence extension complete.", flush=True)
    return existing
