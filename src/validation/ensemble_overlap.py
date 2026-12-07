"""Claim 7: tune the log-average ensemble's alarm cutoff on simulations, then test it on real data.

Phases, run in this order:
  split-check  confirm fitting windows precede scored windows and the two cohorts share no files
  calibrate    fit and score the 426 simulated recordings, select and freeze the cutoff multiplier
  evaluate     score the 432 real windows under both protocols with the frozen cutoff and save the four member refits

AI assistance: OpenAI Codex drafted this study; Claude (Anthropic) merged its helpers into
this file and added the split-check phase.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from oil_well_fault_detection.three_w.benchmark2_comparison import (
    DAE_MODEL, FULL_ENSEMBLE, LSTM, PCA_MODEL, PUBLISHED_DATA_SHA256, TRANSFORMER,
    fit_training_window_transform, score_candidates,
)
from oil_well_fault_detection.three_w.benchmark2_models import ComparisonSettings
from oil_well_fault_detection.three_w.data import dataset_fingerprint
from oil_well_fault_detection.three_w.detection_evaluation import aligned_benchmark_cases, simulation_cases
from oil_well_fault_detection.three_w.operating_points import cutoff_sweep, summarize_decisions
from src.validation.audit_sampler_overlap import separated_fit


CONFIG = Path("models/3w_benchmark2_comparison.json")
SIMULATION_SHA256 = "2fe9e9dc8bac5a6ac83b9f70856a395fcfe80d0241fc3f57f73217ec376ad559"
RESULTS = Path("runs/3w-claim-7")
REAL_TRACE = Path("runs/3w-benchmark2-comparison-cuda/predictions_by_window.csv")
INDEX = ["instance_path", "sample"]
SELECTION_RULE = "highest_accuracy_then_fewest_false_alarms"
MEMBER_COLUMNS = {
    PCA_MODEL: "separated_pca",
    DAE_MODEL: "separated_autoencoder",
    LSTM: "separated_lstm",
    TRANSFORMER: "separated_transformer",
}


def relative_scores(score, cutoff):
    if (np.asarray(cutoff) <= 0).any():
        raise ValueError("The original ensemble cutoff must be positive")
    ratio = np.asarray(score) / np.asarray(cutoff)
    if not np.isfinite(ratio).all() or (ratio < 0).any():
        raise ValueError("Ensemble anomaly score ratios must be finite and nonnegative")
    return ratio


def ensemble_ratios(scores):
    normal, sampled = scores[FULL_ENSEMBLE]
    return relative_scores(sampled, max(float(normal.max()), 1e-12))


def write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    pending.replace(path)


def select_cutoff(trace):
    """Maximize validation accuracy, breaking ties by fewer false alarms."""
    scores, truth = trace.relative_score.to_numpy(), trace.actual.to_numpy()
    normal = int(np.count_nonzero(truth == 1))
    fault = int(np.count_nonzero(truth == -1))
    if (normal, fault) != (2556, 2556):
        raise ValueError("Expected six normal and six fault windows per simulated recording")
    candidates = list(cutoff_sweep(scores, truth))

    def ranking(index):
        _, metrics = candidates[index]
        return metrics["micro_f1"], -metrics["confusion"]["false_positive"]

    index = max(range(len(candidates)), key=ranking)
    cutoff, selected = candidates[index]
    grid = [{"cutoff": threshold, **metrics["confusion"]} for threshold, metrics in candidates]
    start = min(max(0, index - 2), len(grid) - 4)
    return {
        "normal_windows": normal, "fault_windows": fault, "selection_rule": SELECTION_RULE,
        "tested": len(grid), "relative_cutoff": cutoff, "selected": selected,
        "near_selected": grid[start:start + 4],
    }


def validated_real_trace(predictions, policy):
    """Verify the saved real ensemble trace and expose its matched window metadata."""
    summary = json.loads(predictions.with_name("summary.json").read_text(encoding="utf-8"))
    if (
        summary["dataset_sha256"] != PUBLISHED_DATA_SHA256
        or policy["settings_sha256"] != sha256(CONFIG.read_bytes()).hexdigest()
        or summary["fit_device"] != policy["hardware"]
        or summary["packages"]["torch"] != policy["torch"]
        or summary["settings"] != json.loads(CONFIG.read_bytes())
    ):
        raise ValueError("The real trace must use the pinned benchmark and match the calibration fit settings")
    all_models = pd.read_csv(predictions).set_index(INDEX).sort_index()
    trace = all_models.loc[all_models.model.eq(FULL_ENSEMBLE)]
    recordings = trace.index.get_level_values("instance_path").unique().tolist()
    if len(recordings) != 36 or trace.index.tolist() != [(name, sample) for name in recordings for sample in range(12)]:
        raise ValueError("Expected 12 real windows from each of the 36 benchmark recordings")
    scores = relative_scores(trace.score, trace.threshold)
    if not np.array_equal(np.where(scores > 1, -1, 1), trace.predicted):
        raise ValueError("The original cutoff must reproduce the saved ensemble decisions")
    members = all_models.loc[all_models.model.isin(MEMBER_COLUMNS)]
    member_predictions = members.pivot(columns="model", values="predicted")
    if (
        set(member_predictions.columns) != set(MEMBER_COLUMNS)
        or not member_predictions.index.equals(trace.index)
        or not member_predictions.isin([-1, 1]).all().all()
        or not members["actual"].eq(trace["actual"].reindex(members.index)).all()
    ):
        raise ValueError("Standalone model decisions must match the original test windows")
    return trace, scores, member_predictions.rename(columns=MEMBER_COLUMNS)


def runtime(device):
    return {"device": device, "hardware": torch.cuda.get_device_name(0),
            "torch": str(torch.__version__)}


def settings_for(policy):
    config = CONFIG.read_bytes()
    if (
        sha256(config).hexdigest() != policy["settings_sha256"]
        or any(policy[key] != value for key, value in runtime(policy["device"]).items())
    ):
        raise ValueError("Use the same ensemble settings and runtime as calibration")
    return ComparisonSettings(**json.loads(config))


def clean_fit(frame, samples):
    """Nine healthy fitting windows that end before the first scored window."""
    fitting = samples.train_metadata
    first_test = min(w.start for w in samples.test_metadata)
    moved = max(w.end for w in fitting) > first_test
    if moved:
        size = fitting[0].end - fitting[0].start
        return separated_fit(frame, min(w.start for w in fitting), first_test, len(fitting), size), True
    fit_rows = [index for window in fitting for index in range(window.start, window.end)]
    if not frame["class"].iloc[fit_rows].eq(0).all():
        raise ValueError("Every local fitting observation must be healthy")
    return samples.train_long, False


def score_clean_fit(clean, samples, settings, device):
    transform, _ = fit_training_window_transform(clean)
    train = transform(clean, len(samples.train_metadata))
    test = transform(samples.test_long, len(samples.test_metadata))
    scores, _ = score_candidates(train, test, settings, device=device)
    return scores


def calibrate(root, device, output):
    """Fit and select from raw simulated recordings, with no real input."""
    config = CONFIG.read_bytes()
    settings = ComparisonSettings(**json.loads(config))
    records, rows = [], []
    root = root.resolve()
    refitted = 0
    event_counts = {}
    for record, frame, samples in simulation_cases(root):
        name = record.path.relative_to(root).as_posix()
        clean, moved = clean_fit(frame, samples)
        scores = ensemble_ratios(score_clean_fit(clean, samples, settings, device))
        rows.append(pd.DataFrame({
            "instance_path": name,
            "sample": [w.sample_id for w in samples.test_metadata],
            "actual": np.where(samples.test_labels == 0, 1, -1),
            "relative_score": scores,
            "refitted": moved,
        }))
        records.append(record)
        refitted += moved
        event_counts[record.event_code] = event_counts.get(record.event_code, 0) + 1
        if len(records) % 50 == 0:
            print(f"Fitted and scored {len(records)} of 426 simulations", flush=True)
    fingerprint = dataset_fingerprint(records, root)
    if fingerprint != SIMULATION_SHA256:
        raise ValueError("Simulation inputs differ from the frozen validation cohort")
    clean_trace = pd.concat(rows).set_index(INDEX).sort_index()
    if not clean_trace.index.is_unique:
        raise ValueError("Each simulated validation window needs a unique recording and sample ID")
    select = select_cutoff(clean_trace)
    output.mkdir(parents=True, exist_ok=True)
    clean_scores = output / "validation_scores.csv"
    clean_trace.to_csv(clean_scores, lineterminator="\n")
    result = {
        "eligible_instances": len(records),
        "eligible_by_event_code": event_counts,
        "eligible_data_sha256": fingerprint,
        "source": "raw_simulations",
        "ensemble_model": FULL_ENSEMBLE,
        **runtime(device),
        "settings_sha256": sha256(config).hexdigest(),
        "scores_sha256": sha256(clean_scores.read_bytes()).hexdigest(),
        "refitted_recordings": refitted,
        **select,
    }
    write_report(output / "validation_policy.json", result)
    print(f"Frozen simulation multiplier {result['relative_cutoff']:.9g}", flush=True)


def evaluate(root, predictions, output):
    frozen = (output / "validation_policy.json").read_bytes()
    policy = json.loads(frozen)
    if (
        policy.get("source") != "raw_simulations"
        or policy.get("ensemble_model") != FULL_ENSEMBLE
        or policy.get("selection_rule") != SELECTION_RULE
    ):
        raise ValueError("Run calibration on raw simulations before evaluating the real recordings")
    if sha256((output / "validation_scores.csv").read_bytes()).hexdigest() != policy["scores_sha256"]:
        raise ValueError("The validation scores changed after selecting the cutoff")
    settings = settings_for(policy)
    trace, original_scores, member_predictions = validated_real_trace(predictions, policy)
    trace = trace.assign(original_score=original_scores).join(member_predictions)
    rows = []
    for frame, samples, expected in aligned_benchmark_cases(root, trace.reset_index()):
        clean, moved = clean_fit(frame, samples)
        separated_score = expected["original_score"]
        if moved:
            scores = score_clean_fit(clean, samples, settings, policy["device"])
            separated_score = ensemble_ratios(scores)
            for model, column in MEMBER_COLUMNS.items():
                normal, scored = scores[model]
                if not (np.isfinite(normal).all() and np.isfinite(scored).all()):
                    raise ValueError(f"Nonfinite anomaly scores for {model}")
                expected[column] = np.where(scored > max(float(normal.max()), 1e-12), -1, 1)
        rows.append(expected.assign(separated_score=separated_score, refitted=moved))
    paired = pd.concat(rows).set_index(INDEX).sort_index()
    if not paired.index.equals(trace.index) or not paired.actual.equals(trace.actual):
        raise ValueError("The paired real evaluations must use identical windows and labels")
    metrics = {}
    for protocol in ("original", "separated"):
        scores = paired[f"{protocol}_score"].to_numpy()
        metrics[protocol] = {}
        for rule, cutoff in (("default", 1.0), ("validation_selected", policy["relative_cutoff"])):
            decisions = np.where(scores > cutoff, -1, 1)
            paired[f"{protocol}_{rule}"] = decisions
            metrics[protocol][rule] = summarize_decisions(paired, decisions)
    filenames = ["actual", "start", "end", "refitted", "original_score", "separated_score",
                 "original_default", "original_validation_selected", "separated_default", "separated_validation_selected",
                 *MEMBER_COLUMNS.values()]
    paired[filenames].to_csv(output / "test_predictions.csv", lineterminator="\n")
    write_report(output / "test_summary.json", {
        "validation_policy_sha256": sha256(frozen).hexdigest(),
        "original_real_scores_sha256": sha256(predictions.read_bytes()).hexdigest(),
        "validation_multiplier": policy["relative_cutoff"],
        "test_windows": len(paired),
        "refitted_recordings": paired.loc[paired.refitted].index.get_level_values("instance_path").nunique(),
        "results": metrics,
    })
    for protocol, rules in metrics.items():
        for rule, result in rules.items():
            print(protocol, rule, result["micro_f1"], result["confusion"])


def split_check(sim_root, real_root, predictions, output):
    """Check that fitting precedes scoring in every recording and that the cohorts share no files."""
    def cohort(cases):
        summary = {"recordings": 0, "healthy_fitting_windows": 0, "evaluation_windows": 0,
                   "moved_recordings": 0, "all_fitting_timestamps_precede_scored_timestamps": True}
        digests = set()
        for path, frame, samples in cases:
            clean, moved = clean_fit(frame, samples)
            times = pd.to_datetime(frame["timestamp"])
            first_scored = min(times.iloc[w.start] for w in samples.test_metadata)
            last_fitted = (
                times.loc[clean.index].max() if moved
                else max(times.iloc[w.start:w.end].max() for w in samples.train_metadata)
            )
            if last_fitted >= first_scored:
                summary["all_fitting_timestamps_precede_scored_timestamps"] = False
            summary["recordings"] += 1
            summary["healthy_fitting_windows"] += len(samples.train_metadata)
            summary["evaluation_windows"] += len(samples.test_metadata)
            summary["moved_recordings"] += moved
            digests.add(sha256(path.read_bytes()).hexdigest())
        return summary, digests

    sim_root, real_root = sim_root.resolve(), real_root.resolve()
    validation, sim_files = cohort((record.path, frame, samples) for record, frame, samples in simulation_cases(sim_root))
    trace = pd.read_csv(predictions).query("model == @FULL_ENSEMBLE")
    test, real_files = cohort(
        (real_root / expected["instance_path"].iloc[0], frame, samples)
        for frame, samples, expected in aligned_benchmark_cases(real_root, trace)
    )
    report = {"validation": validation, "test": test, "shared_raw_recording_files": len(sim_files & real_files)}
    write_report(output / "raw_split_check.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    commands = argparse.ArgumentParser(description=__doc__)
    sub = commands.add_subparsers(dest="phase", required=True)
    check = sub.add_parser("split-check")
    check.add_argument("simulated_root", type=Path)
    check.add_argument("data_root", type=Path)
    check.add_argument("--predictions", type=Path, default=REAL_TRACE)
    check.add_argument("--output", type=Path, default=RESULTS)
    select = sub.add_parser("calibrate")
    select.add_argument("data_root", type=Path)
    select.add_argument("--output", type=Path, default=RESULTS)
    test = sub.add_parser("evaluate")
    test.add_argument("data_root", type=Path)
    test.add_argument("--predictions", type=Path, default=REAL_TRACE)
    test.add_argument("--output", type=Path, default=RESULTS)
    args = commands.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        if args.phase == "split-check":
            split_check(args.simulated_root, args.data_root, args.predictions, args.output)
        elif args.phase == "calibrate":
            calibrate(args.data_root, "cuda", args.output)
        else:
            evaluate(args.data_root, args.predictions, args.output)
