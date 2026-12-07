"""Export project detector results to the offline benchmark explorer.

AI assistance: OpenAI Codex drafted this exporter.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from oil_well_fault_detection.three_w.benchmark2_comparison import (
    DAE_MODEL, FULL_ENSEMBLE, LSTM, PCA_MODEL, TRANSFORMER, scaled_windows,
)
from oil_well_fault_detection.three_w.detection_evaluation import benchmark_control_cases
from oil_well_fault_detection.three_w.metrics import fault_classification_metrics
from oil_well_fault_detection.three_w.operating_points import cutoff_sweep
from oil_well_fault_detection.three_w.sensor_change import FULL_WINDOW_SCREEN, SCREEN, ChangeRule
from oil_well_fault_detection.three_w.sensor_dynamics import DynamicsAlarm
from src.scripts.studies.flagship_ablation import VARIANTS, Variant, decisions
from src.validation.ensemble_overlap import MEMBER_COLUMNS, SELECTION_RULE


PROJECT_NAMES = {
    "flagship": FULL_WINDOW_SCREEN, "pca": PCA_MODEL, "autoencoder": DAE_MODEL,
    "lstm": LSTM, "transformer": TRANSFORMER, "ensemble": FULL_ENSEMBLE,
}
PUBLISHED_NAMES = {"vargas": "Vargas Isolation Forest", "fernandes": "Fernandes Local Outlier Factor"}


def verify_confusion(reference, decisions, expected):
    counts = dict.fromkeys(("true_positive", "false_positive", "false_negative", "true_negative"), 0)
    names = {
        (-1, -1): "true_positive", (1, -1): "false_positive",
        (-1, 1): "false_negative", (1, 1): "true_negative",
    }
    for key, predicted in decisions.items():
        counts[names[reference[key]["label"], predicted]] += 1
    if counts != {field: int(expected[field]) for field in counts}:
        raise ValueError(f"Exported {counts} disagrees with the reported confusion counts")


def encode(reference, decisions):
    return "".join({1: "0", -1: "1"}[decisions[key]] for key in reference)


def aligned_trace(path, column, name, reference):
    rows = pd.read_csv(path)
    trace = rows.loc[rows[column].eq(name)].set_index(["instance_path", "sample"])
    if not trace.index.is_unique or set(trace.index) != reference.keys():
        raise ValueError(f"Incomplete or duplicated window IDs for {name}")
    trace = trace.reindex(list(reference))
    if trace["actual"].tolist() != [row["label"] for row in reference.values()] or not trace["predicted"].isin([-1, 1]).all():
        raise ValueError(f"Invalid window labels or decisions for {name}")
    return trace


def ensemble_tuning_evidence(reference, original, results):
    """Verify the cutoff study and return its evidence and tuned benchmark decisions."""
    calibration_bytes = (results / "validation_policy.json").read_bytes()
    calibration = json.loads(calibration_bytes)
    real = json.loads((results / "test_summary.json").read_bytes())
    if (
        calibration["source"] != "raw_simulations"
        or calibration.get("ensemble_model") != FULL_ENSEMBLE
        or calibration.get("selection_rule") != SELECTION_RULE
        or real["validation_policy_sha256"] != sha256(calibration_bytes).hexdigest()
        or real["validation_multiplier"] != calibration["relative_cutoff"]
    ):
        raise ValueError("Expected the frozen cutoff selected on raw simulated recordings")
    trace = pd.read_csv(
        results / "test_predictions.csv",
        converters={"original_score": float, "separated_score": float},
    ).set_index(["instance_path", "sample"]).sort_index()
    if (
        trace.index.tolist() != list(reference)
        or trace["actual"].tolist() != [row["label"] for row in reference.values()]
        or trace[["start", "end"]].to_numpy().tolist()
        != [[row["start"], row["end"]] for row in reference.values()]
    ):
        raise ValueError("Ensemble test windows differ from the benchmark")

    results_by_protocol = real["results"]
    for protocol in ("original", "separated"):
        scores = trace[f"{protocol}_score"]
        for rule, cutoff in (("default", 1.0), ("validation_selected", calibration["relative_cutoff"])):
            predicted = trace[f"{protocol}_{rule}"]
            if not np.isfinite(scores).all() or not np.array_equal(predicted, np.where(scores > cutoff, -1, 1)):
                raise ValueError(f"Saved {protocol} ensemble decisions disagree with the {rule} cutoff")
            metrics = results_by_protocol[protocol][rule]
            verify_confusion(reference, predicted, metrics["confusion"])
            if not np.isclose(metrics["micro_f1"], np.mean(predicted == trace["actual"])):
                raise ValueError(f"Incorrect {protocol} ensemble score in {rule} results")
    if encode(reference, trace["original_default"]) != original:
        raise ValueError("Default ensemble decisions differ from the published-protocol run")

    validation_bytes = (results / "validation_scores.csv").read_bytes()
    if sha256(validation_bytes).hexdigest() != calibration["scores_sha256"]:
        raise ValueError("Validation scores differ from the frozen cutoff sweep")
    validation = pd.read_csv(BytesIO(validation_bytes), converters={"relative_score": float})
    truth = validation["actual"].to_numpy()
    scores = validation["relative_score"].to_numpy()
    if (
        not np.isfinite(scores).all()
        or (truth == 1).sum() != calibration["normal_windows"]
        or (truth == -1).sum() != calibration["fault_windows"]
        or not np.isin(truth, [1, -1]).all()
    ):
        raise ValueError("Invalid ensemble validation windows")
    default_counts = fault_classification_metrics(truth, np.where(scores > 1, -1, 1))["confusion"]
    def counts_pair(counts):
        return [counts["true_positive"], counts["false_positive"]]

    candidates = []
    original_index = selected = None
    for threshold, metrics in cutoff_sweep(scores, truth):
        if threshold <= 1.0:
            original_index = len(candidates)
        if threshold == calibration["relative_cutoff"]:
            if metrics["confusion"] != calibration["selected"]["confusion"]:
                raise ValueError("Selected validation cutoff does not reproduce the frozen results")
            selected = len(candidates)
        candidates.append(counts_pair(metrics["confusion"]))
    if selected is None or len(candidates) != calibration["tested"]:
        raise ValueError("Validation sweep does not reproduce the frozen candidates")
    if original_index is None or candidates[original_index] != counts_pair(default_counts):
        raise ValueError("Original cutoff does not match the sweep")
    if selected != max(range(len(candidates)), key=lambda i: (candidates[i][0] - candidates[i][1], -candidates[i][1])):
        raise ValueError("Selected cutoff does not maximize validation accuracy")

    evidence = {
        "validationWindows": calibration["normal_windows"] + calibration["fault_windows"],
        "normalWindows": calibration["normal_windows"],
        "recordings": calibration["eligible_instances"],
        "validationCandidates": candidates,
        "originalIndex": original_index,
        "selectedIndex": selected,
        "selectedMultiplier": calibration["relative_cutoff"],
        "testResults": results_by_protocol["separated"],
    }
    separated = {
        model_id: encode(reference, trace[MEMBER_COLUMNS[name]])
        for model_id, name in PROJECT_NAMES.items() if name in MEMBER_COLUMNS
    }
    separated["ensemble"] = encode(reference, trace["separated_validation_selected"])
    return evidence, encode(reference, trace["original_validation_selected"]), separated


def overlap_evidence(reference, models, path):
    """Load the audited refit decisions and confirm the window IDs and raw overlap."""
    rows = pd.read_csv(path).set_index(["instance_path", "sample"]).sort_index()
    expected_labels = [window["label"] for window in reference.values()]
    expected_shared = [window["shared"] for window in reference.values()]
    original_predictions = {model["id"]: model["predictions"] for model in models}
    separated = {}
    for model_id, name in (
        ("flagship", "Cross-sensor ridge"),
        ("vargas", PUBLISHED_NAMES["vargas"]),
        ("fernandes", "Fernandes LOF"),
    ):
        for protocol in ("original", "separated"):
            trace = rows.loc[rows["model"].eq(name) & rows["fit"].eq(protocol)]
            if (
                trace.index.tolist() != list(reference)
                or trace["actual"].tolist() != expected_labels
                or trace["original_shared_readings"].tolist() != expected_shared
                or not trace["predicted"].isin([-1, 1]).all()
            ):
                raise ValueError(f"Overlap replay disagrees with benchmark windows for {name}, {protocol}")
            decisions = encode(reference, trace["predicted"])
            if protocol == "original":
                if decisions != original_predictions[model_id]:
                    raise ValueError(f"Original overlap replay decisions disagree with the benchmark for {name}")
            else:
                separated[model_id] = decisions
    affected = [key for key, window in reference.items() if window["shared"]]
    return {
        "affectedWindows": len(affected),
        "affectedFaultWindows": sum(reference[key]["label"] == -1 for key in affected),
        "affectedRecordings": len({path for path, _ in affected}),
        "mostSharedReadings": max(expected_shared),
    }, separated


def benchmark_ablations(data_root, flagship_file, config, reference, flagship_predictions):
    """Compare all component settings at the deployed screen threshold."""
    earlier = json.loads(Path("models/3w_short_window_reference.json").read_text(encoding="utf-8"))["parent"]
    recent_settings = {key: earlier[key] for key in ("suffix_seconds", "suffix_weight")}
    parent = DynamicsAlarm(**(recent_settings | config["parent"]), pca_weight=config["relationship"]["weight"])
    screen = ChangeRule(**config["screen"])
    predictions = {variant.name: {} for variant in VARIANTS}
    with threadpool_limits(limits=1):
        for _, samples, windows in benchmark_control_cases(data_root, flagship_file):
            train, test, _ = scaled_windows(samples)
            keys = list(windows[["instance_path", "sample"]].itertuples(index=False, name=None))
            for name, alarms in decisions(train, test, parent, screen).items():
                predictions[name].update(zip(keys, np.where(alarms, -1, 1), strict=True))

    flagship = Variant(
        recent=bool(config["parent"].get("suffix_seconds")),
        forecast=bool(parent.forecast_weight),
        relationship=config["relationship"]["view"] if parent.pca_weight else "none",
        screened=True,
    )
    if encode(reference, predictions[flagship.name]) != flagship_predictions:
        raise ValueError("The ablation preset must reproduce all exported flagship decisions")

    actual = np.array([row["label"] for row in reference.values()])
    if any(predicted.keys() != reference.keys() for predicted in predictions.values()):
        raise ValueError("Incomplete ablation cohort")
    rows = []
    for variant in VARIANTS:
        decisions_by_window = np.array([predictions[variant.name][key] for key in reference])
        counts = fault_classification_metrics(actual, decisions_by_window)["confusion"]
        rows.append({
            **asdict(variant),
            "caught": counts["true_positive"], "falseAlarms": counts["false_positive"],
            "correct": counts["true_positive"] + counts["true_negative"],
        })
    return {
        "flagship": asdict(flagship), "variants": rows,
        "weights": {"forecast": parent.forecast_weight, "relationship": parent.pca_weight, "recent": parent.suffix_weight},
    }


def research_evidence(reference, main, runs):
    def report(filename):
        return json.loads((runs / filename).read_text(encoding="utf-8"))

    gpu = report("3w-cuda-training.json")
    if list(reference) != [(path, sample) for path in gpu["recordings"] for sample in range(12)]:
        raise ValueError("CUDA and benchmark test windows are ordered differently")
    for model in gpu["models"].values():
        decisions = model["decisions"]
        if len(decisions) != len(reference) or set(decisions) - {"0", "1"}:
            raise ValueError("Incomplete CUDA predictions")
        faults, false_alarms = model["faults_caught"], model["false_alarms"]
        verify_confusion(reference, dict(zip(reference, (-1 if x == "1" else 1 for x in decisions))), {
            "true_positive": faults, "false_negative": 216 - faults,
            "false_positive": false_alarms, "true_negative": 216 - false_alarms,
        })
    timing_report = report("3w-prediction-latency.json")
    policy = (runs / "3w-claim-7/validation_policy.json").read_bytes()
    if (
        timing_report.get("ensemble_validation_policy_sha256") != sha256(policy).hexdigest()
        or timing_report.get("ensemble_cutoff_multiplier") != json.loads(policy)["relative_cutoff"]
    ):
        raise ValueError("Inference timing must use the ensemble cutoff selected on simulations")
    timing = timing_report["median_ms_per_prediction"]
    weights = report("3w-weight-audit/weight_audit.json")
    revisions = []
    for path, model, description in (
        ("3w-sensor-dynamics/summary.json", "Sensor-dynamics detector",
         "Starting model · Full-window levels, PCA, and forecast"),
        ("3w-sensor-dynamics-multiscale/summary.json", "Sensor-dynamics detector",
         "Revision 1 · Add a recent level score and downweight the forecast"),
        ("3w-sensor-change/summary.json", SCREEN, "Revision 2 · Add the borderline check and switch to ridge"),
    ):
        result = report(path)["models"][model]
        counts = result["pooled_fault_metrics"]["confusion"]
        if sum(counts.values()) != len(reference):
            raise ValueError(f"Revision {path} must use all benchmark windows")
        revisions.append({
            "description": description, "correct": counts["true_positive"] + counts["true_negative"],
            "microF1": result["paper_mean"]["paper_f1"],
            "faultsCaught": counts["true_positive"], "falseAlarms": counts["false_positive"],
        })
    return {
        "gpu": {"models": gpu["models"]},
        "timing": {name: timing[name] for name in (*PROJECT_NAMES.values(), *PUBLISHED_NAMES.values())},
        "screenChanges": main["changed_decisions"],
        "revisions": revisions,
        "weightTrials": {
            "relationship": weights["relationship_audit"],
            "forecast": weights["forecast_audit"],
            "sensitivity": weights["flagship_sensitivity"]["grid"],
            "falseAlarmBudget": int(round(weights["normal_windows"] * weights["false_positive_rate_budget"])),
        },
    }


def export(data_root: Path, runs: Path) -> dict:
    reference = {}
    flagship_file = runs / "3w-main-model-cuda/predictions_by_window.csv"
    for _, samples, windows in benchmark_control_cases(data_root, flagship_file):
        fitting_rows = {
            row for window in samples.train_metadata for row in range(window.start, window.end)
        }
        for row in windows.to_dict("records"):
            path = row["instance_path"]
            reference[path, int(row["sample"])] = {
                "label": int(row["actual"]),
                "path": path, "sample": int(row["sample"]), "well": row["well"],
                "event": int(path.split("/", 1)[0]), "offset": int(row["seconds_after_fault_onset"]),
                "control": int(row["predicted"]),
                "start": int(row["start"]), "end": int(row["end"]),
                "shared": len(fitting_rows.intersection(range(row["start"], row["end"]))),
            }
    reference = dict(sorted(reference.items()))
    if len(reference) != 432:
        raise ValueError("Expected 432 matched Benchmark 2 windows")

    main = json.loads(flagship_file.with_name("summary.json").read_text(encoding="utf-8"))
    evidence = research_evidence(reference, main, runs)
    gpu = evidence["gpu"]["models"]
    evidence["ablation"] = benchmark_ablations(
        data_root, flagship_file, main["frozen_config"], reference, gpu["flagship"]["decisions"],
    )
    models = [
        {"id": key, "name": name, "study": "Project models", "predictions": gpu[key].pop("decisions")}
        for key, name in PROJECT_NAMES.items()
    ]
    ensemble = next(model for model in models if model["id"] == "ensemble")
    evidence["ensembleTuning"], ensemble["predictions"], separated = ensemble_tuning_evidence(
        reference, ensemble["predictions"], runs / "3w-claim-7",
    )
    legacy = aligned_trace(runs / "3w-benchmark2-legacy/predictions_by_window.csv", "classifier", "Isolation Forest", reference)
    if legacy.predicted.tolist() != [row["control"] for row in reference.values()]:
        raise ValueError("Vargas decisions differ from the published replay")
    fernandes = aligned_trace(runs / "3w-fernandes/predictions.csv", "model", PUBLISHED_NAMES["fernandes"], reference)
    expected = json.loads(Path("models/3w_fernandes_reference.json").read_text(encoding="utf-8"))
    scores = fernandes.actual.eq(fernandes.predicted).groupby(level="instance_path").mean()
    if not all(np.isclose(statistic(scores), expected[field], atol=1e-12, rtol=0) for statistic, field in (
        (mean, "mean_micro_f1"), (stdev, "micro_f1_sample_sd"),
    )):
        raise ValueError("Fernandes replay differs from the published recording scores")
    models.extend(
        {"id": key, "name": PUBLISHED_NAMES[key], "study": "Published models", "predictions": encode(reference, trace.predicted)}
        for key, trace in (("vargas", legacy), ("fernandes", fernandes))
    )
    overlap, audited_refits = overlap_evidence(reference, models, runs / "3w-sampler-overlap/predictions.csv")
    separated.update(audited_refits)
    affected_recordings = {path for (path, _), window in reference.items() if window["shared"]}
    for model in models:
        refitted = separated[model["id"]]
        if any(
            original != updated and path not in affected_recordings
            for (path, _), original, updated in zip(reference, model["predictions"], refitted, strict=True)
        ):
            raise ValueError(f"Decisions changed outside affected recordings for {model['name']}")
        model["separatedPredictions"] = refitted
    benchmark1 = json.loads((runs / "benchmark1/results.json").read_bytes())
    if benchmark1["ensemble_cutoff_multiplier"] != evidence["ensembleTuning"]["selectedMultiplier"]:
        raise ValueError("Benchmark 1 must use the frozen ensemble cutoff multiplier")
    return {
        "windows": [
            {k: v for k, v in row.items() if k not in {"label", "control", "start", "end", "shared"}}
            | {"actual": int(row["label"] == -1)}
            for row in reference.values()
        ],
        "models": models,
        "overlap": overlap,
        "benchmark1": {
            "windows": benchmark1["windows"],
            "scenarios": {
                key: {field: scenario[field] for field in ("label", "predictions")}
                for key, scenario in benchmark1["scenarios"].items()
            },
        },
        "research": evidence,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("docs/explorer/benchmark_data.js"))
    args = parser.parse_args()
    data = export(args.data_root, args.runs)
    payload = json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "// Generated by src/scripts/reporting/build_demo.py from the verified benchmark traces.\n"
        f"const benchmarkData = {payload};\n", encoding="utf-8",
    )
    print(f"Exported {len(data['windows'])} Benchmark 2 windows and "
          f"{len(data['benchmark1']['windows'])} Benchmark 1 windows")


if __name__ == "__main__":
    main()
