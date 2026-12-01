"""Export project detector results to the offline benchmark explorer.

AI assistance: OpenAI Codex drafted this exporter.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from process_sentinel.three_w.benchmark2_comparison import DAE_MODEL, LSTM, PCA_MODEL, TRANSFORMER, scaled_windows
from process_sentinel.three_w.detection_evaluation import benchmark_control_cases
from process_sentinel.three_w.metrics import fault_classification_metrics
from process_sentinel.three_w.operating_points import FOUR_MODEL_ENSEMBLE, cutoff_sweep, threshold_for_budget
from process_sentinel.three_w.sensor_change import FULL_WINDOW_SCREEN, ChangeRule
from process_sentinel.three_w.sensor_dynamics import DynamicsAlarm
from benchmark.scripts.studies.flagship_ablation import VARIANTS, Variant, decisions


PROJECT_NAMES = {
    "flagship": FULL_WINDOW_SCREEN, "pca": PCA_MODEL, "autoencoder": DAE_MODEL,
    "lstm": LSTM, "transformer": TRANSFORMER, "ensemble": FOUR_MODEL_ENSEMBLE,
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
    return "".join({1: "0", -1: "1", None: "-"}[decisions.get(key)] for key in reference)


def aligned_trace(path, column, name, reference):
    rows = pd.read_csv(path)
    trace = rows.loc[rows[column].eq(name)].set_index(["instance_path", "sample"])
    if not trace.index.is_unique or set(trace.index) != reference.keys():
        raise ValueError(f"Incomplete or duplicated window IDs for {name}")
    trace = trace.reindex(list(reference))
    if trace["actual"].tolist() != [row["label"] for row in reference.values()] or not trace["predicted"].isin([-1, 1]).all():
        raise ValueError(f"Invalid window labels or decisions for {name}")
    return trace


def tuned_ensemble(reference, operating):
    split = Path("benchmark/configs/3w_extension_split.json")
    if sha256(split.read_bytes()).hexdigest() != operating["split_sha256"]:
        raise ValueError("Ensemble wells differ from the saved cutoff study")
    cutoff_study = operating["four_model_cutoff_check"]
    wells = json.loads(split.read_text(encoding="utf-8"))["wells_by_partition"]
    trace = aligned_trace(Path("research/results/3w_ensemble_cutoff_scores.csv"), "model", FOUR_MODEL_ENSEMBLE, reference)
    relative_scores = trace.relative_score
    if not (relative_scores.gt(1) == trace.predicted.eq(-1)).all():
        raise ValueError("Ensemble scores disagree with the original alarms")
    partitions = pd.Series([row["well"] for row in reference.values()], index=trace.index)
    validation = partitions.isin(wells["validation"])
    test = partitions.isin(wells["test"])
    scores, truth = relative_scores[validation].to_numpy(), trace.actual[validation].to_numpy()
    budget = int(np.count_nonzero(truth == 1)) // 20
    cutoff, _ = threshold_for_budget(scores, truth, budget)
    if not np.isclose(cutoff, cutoff_study["calibrated"]["relative_cutoff"], atol=0, rtol=1e-14):
        raise ValueError("Validation must select the saved ensemble cutoff")
    for result in cutoff_study.values():
        for name, mask in (("validation", validation), ("test", test)):
            alarms = np.where(relative_scores[mask] > result["relative_cutoff"], -1, 1)
            verify_confusion(reference, dict(zip(trace.index[mask], alarms, strict=True)), result[name]["confusion"])
    grid = [{"cutoff": value, **metrics["confusion"]} for value, metrics in cutoff_sweep(scores, truth)]
    selected = next(i for i, item in enumerate(grid) if item["cutoff"] == cutoff)
    predictions = dict(zip(trace.index[test], np.where(relative_scores[test] > cutoff, -1, 1), strict=True))
    return encode(reference, predictions), {
        "cutoff": cutoff, "tested": len(grid), "validationWindows": len(scores),
        "nearSelected": grid[max(0, selected - 2):selected + 2],
    }


def benchmark_ablations(data_root, flagship_file, config, reference, flagship_predictions):
    """Compare all component settings at the deployed screen threshold."""
    earlier = json.loads(Path("benchmark/configs/3w_short_window_reference.json").read_text(encoding="utf-8"))["parent"]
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
    rows = []
    for variant in VARIANTS:
        predicted = predictions[variant.name]
        if predicted.keys() != reference.keys():
            raise ValueError(f"Incomplete ablation cohort for {variant.name}")
        counts = fault_classification_metrics(actual, np.array([predicted[key] for key in reference]))["confusion"]
        rows.append({
            **asdict(variant),
            "caught": counts["true_positive"], "falseAlarms": counts["false_positive"],
            "correct": counts["true_positive"] + counts["true_negative"],
        })
    return {
        "flagship": asdict(flagship), "variants": rows,
        "weights": {"forecast": parent.forecast_weight, "relationship": parent.pca_weight, "recent": parent.suffix_weight},
    }


def research_evidence(reference, main, operating):
    def report(filename):
        return json.loads((Path("research/results") / filename).read_text(encoding="utf-8"))

    gpu = report("3w_cuda_training.json")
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
    timing = report("3w_prediction_latency.json")["median_ms_per_prediction"]
    cutoff = operating["four_model_cutoff_check"]
    validation = report("3w_main_validation.json")["validation"]
    return {
        "gpu": {"models": gpu["models"]},
        "timing": {name: timing[name] for name in (*PROJECT_NAMES.values(), *PUBLISHED_NAMES.values())},
        "screen": {"candidates": validation["screen_sweep"], "selected": validation["selected_screen"]},
        "screenChanges": main["changed_decisions"],
        "cutoffStudy": [cutoff["default"]["test"], cutoff["calibrated"]["test"], operating["flagship_on_same_test_windows"]],
        "relationshipWeights": report("3w_relationship_weight_audit.json")["relationship_audit"],
    }


def export(data_root: Path, runs: Path) -> dict:
    reference = {}
    flagship_file = runs / "3w-main-model-cuda/predictions_by_window.csv"
    for _, _, windows in benchmark_control_cases(data_root, flagship_file):
        for row in windows.to_dict("records"):
            path = row["instance_path"]
            reference[path, int(row["sample"])] = {
                "label": int(row["actual"]),
                "path": path, "sample": int(row["sample"]), "well": row["well"],
                "event": int(path.split("/", 1)[0]), "offset": int(row["seconds_after_fault_onset"]),
                "control": int(row["predicted"]),
            }
    reference = dict(sorted(reference.items()))
    if len(reference) != 432:
        raise ValueError("Expected 432 matched Benchmark 2 windows")

    main = json.loads(flagship_file.with_name("summary.json").read_text(encoding="utf-8"))
    operating = json.loads(Path("research/results/3w_operating_points.json").read_text(encoding="utf-8"))
    evidence = research_evidence(reference, main, operating)
    gpu = evidence["gpu"]["models"]
    evidence["ablation"] = benchmark_ablations(
        data_root, flagship_file, main["frozen_config"], reference, gpu["flagship"]["decisions"],
    )
    models = [
        {"id": key, "name": name, "study": "Project models", "predictions": gpu[key].pop("decisions")}
        for key, name in PROJECT_NAMES.items()
    ]
    ensemble = next(model for model in models if model["id"] == "ensemble")
    ensemble["predictions"], evidence["ensembleTuning"] = tuned_ensemble(reference, operating)
    legacy = aligned_trace(runs / "3w-benchmark2-legacy/predictions_by_window.csv", "classifier", "Isolation Forest", reference)
    if legacy.predicted.tolist() != [row["control"] for row in reference.values()]:
        raise ValueError("Vargas decisions differ from the published replay")
    fernandes = aligned_trace(Path("research/results/3w_fernandes_lof_predictions.csv"), "model", PUBLISHED_NAMES["fernandes"], reference)
    expected = json.loads(Path("benchmark/configs/3w_fernandes_reference.json").read_text(encoding="utf-8"))
    scores = fernandes.actual.eq(fernandes.predicted).groupby(level="instance_path").mean()
    if not all(np.isclose(statistic(scores), expected[field], atol=1e-12, rtol=0) for statistic, field in (
        (mean, "mean_micro_f1"), (stdev, "micro_f1_sample_sd"),
    )):
        raise ValueError("Fernandes replay differs from the published recording scores")
    models.extend(
        {"id": key, "name": PUBLISHED_NAMES[key], "study": "Published models", "predictions": encode(reference, trace.predicted)}
        for key, trace in (("vargas", legacy), ("fernandes", fernandes))
    )
    return {
        "windows": [
            {k: v for k, v in row.items() if k not in {"label", "control"}}
            | {"actual": int(row["label"] == -1)}
            for row in reference.values()
        ],
        "models": models,
        "research": evidence,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("demo/benchmark_data.js"))
    args = parser.parse_args()
    data = export(args.data_root, args.runs)
    payload = json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "// Generated by benchmark/scripts/reporting/build_demo.py from the verified benchmark traces.\n"
        f"const benchmarkData = {payload};\n", encoding="utf-8",
    )
    print(f"Exported {len(data['models'])} model runs and {len(data['windows'])} labeled windows")


if __name__ == "__main__":
    main()
