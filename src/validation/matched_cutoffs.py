"""Apply Claim 7's simulation-only cutoff rule to both paper models and the ensemble.

AI assistance: OpenAI Codex implemented this matched comparison.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from process_sentinel.three_w.data import dataset_fingerprint
from process_sentinel.three_w.detection_evaluation import aligned_benchmark_cases, simulation_cases
from process_sentinel.three_w.operating_points import summarize_decisions
from src.validation.ensemble_overlap import INDEX, SIMULATION_SHA256, clean_fit, select_cutoff, write_report


PAPERS = {"vargas": "Vargas Isolation Forest", "fernandes": "Fernandes LOF"}
ENSEMBLE = "ensemble"
CONTEXT = ["actual", "start", "end", "fit_starts"]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_trace(path):
    trace = pd.read_csv(path, converters={"relative_score": float, "separated_score": float})
    trace = trace.set_index(INDEX).sort_index()
    if not trace.index.is_unique:
        raise ValueError(f"Duplicate windows in {path}")
    return trace


def paper_traces(directory, phase):
    return {paper: read_trace(directory / f"{paper}_{phase}.csv") for paper in PAPERS}


def sampling_rows(frame, samples, path):
    clean, moved = clean_fit(frame, samples)
    raw_starts = (
        [rows.index.min() for _, rows in clean.groupby("id")]
        if moved else [window.start for window in samples.train_metadata]
    )
    starts = ";".join(map(str, raw_starts))
    for window, label in zip(samples.test_metadata, samples.test_labels):
        yield (path, window.sample_id, 1 if label == 0 else -1, window.start, window.end, starts, moved)


def check_alignment(ensemble, papers, raw_rows):
    expected = pd.DataFrame(raw_rows, columns=INDEX + CONTEXT + ["refitted"]).set_index(INDEX).sort_index()
    pd.testing.assert_frame_equal(expected[["actual", "refitted"]], ensemble[["actual", "refitted"]])
    for trace in papers.values():
        pd.testing.assert_frame_equal(expected[CONTEXT], trace[CONTEXT])
        if not np.array_equal(np.where(trace.relative_score > 1, -1, 1), trace.predicted):
            raise ValueError("Cutoff 1 differs from the historical model's native decisions")
    return expected


def calibrate(root, scores, ensemble_dir, output):
    root = root.resolve()
    source = ensemble_dir / "validation_scores.csv"
    ensemble_policy = json.loads((ensemble_dir / "validation_policy.json").read_bytes())
    if ensemble_policy["source"] != "raw_simulations" or ensemble_policy["scores_sha256"] != digest(source):
        raise ValueError("Expected the frozen ensemble scores from simulation-only calibration")
    ensemble = read_trace(source)
    papers = paper_traces(scores, "simulation")
    records, rows = [], []
    for record, frame, samples in simulation_cases(root):
        records.append(record)
        rows.extend(sampling_rows(frame, samples, record.path.relative_to(root).as_posix()))
    if dataset_fingerprint(records, root) != SIMULATION_SHA256:
        raise ValueError("Expected the pinned 426 simulation recordings")
    check_alignment(ensemble, papers, rows)
    traces = {**papers, ENSEMBLE: ensemble}
    policies = {name: select_cutoff(trace) for name, trace in traces.items()}
    selected = policies[ENSEMBLE]
    for field in ("relative_cutoff", "tested", "selected"):
        if selected[field] != ensemble_policy[field]:
            raise ValueError(f"Ensemble calibration does not reproduce the saved {field}")
    write_report(output / "validation_policy.json", {
        "recordings": len(records),
        "windows": len(ensemble),
        "eligible_data_sha256": SIMULATION_SHA256,
        "selection": "Maximize correct decisions under a 5% false-alarm cap, then fewer false alarms, then higher fault F1.",
        "validation_score_sha256": {
            **{paper: digest(scores / f"{paper}_simulation.csv") for paper in PAPERS},
            ENSEMBLE: digest(source),
        },
        "models": policies,
    })
    for model, policy in policies.items():
        print(model, policy["tested"], policy["relative_cutoff"], policy["selected"]["confusion"])


def evaluate(root, scores, ensemble_dir, replay, output):
    frozen = output / "validation_policy.json"
    policy = json.loads(frozen.read_bytes())
    if policy["eligible_data_sha256"] != SIMULATION_SHA256:
        raise ValueError("Calibration must use the pinned simulated recordings")
    validation_files = {
        **{paper: scores / f"{paper}_simulation.csv" for paper in PAPERS},
        ENSEMBLE: ensemble_dir / "validation_scores.csv",
    }
    if {name: digest(path) for name, path in validation_files.items()} != policy["validation_score_sha256"]:
        raise ValueError("Validation scores changed after freezing the cutoffs")
    split = json.loads((ensemble_dir / "raw_split_check.json").read_bytes())
    if split["shared_raw_recording_files"] or not all(
        split[phase]["all_fitting_timestamps_precede_scored_timestamps"] for phase in ("validation", "test")
    ):
        raise ValueError("Expected disjoint simulated and real cohorts with earlier local fits")
    ensemble = read_trace(ensemble_dir / "test_predictions.csv")
    papers = paper_traces(scores, "real")
    raw_rows = (
        row
        for frame, samples, windows in aligned_benchmark_cases(root, ensemble.reset_index())
        for row in sampling_rows(frame, samples, windows.instance_path.iloc[0])
    )
    paired = check_alignment(ensemble, papers, raw_rows).drop(columns="fit_starts")
    pd.testing.assert_frame_equal(paired[["start", "end"]], ensemble[["start", "end"]])
    historical = pd.read_csv(replay).query("fit == 'separated'")
    for paper, name in PAPERS.items():
        reference = historical.loc[historical.model.eq(name)].set_index(INDEX).sort_index()
        pd.testing.assert_series_equal(reference.predicted, papers[paper].predicted)
    traces = {**papers, ENSEMBLE: ensemble.rename(columns={"separated_score": "relative_score"})}
    results = {}
    for model, trace in traces.items():
        score = trace.relative_score.to_numpy()
        paired[f"{model}_score"] = score
        results[model] = {}
        for rule, cutoff in (("native", 1.0), ("tuned", policy["models"][model]["relative_cutoff"])):
            decision = np.where(score > cutoff, -1, 1)
            if model == ENSEMBLE:
                column = "separated_default" if rule == "native" else "separated_validation_selected"
                np.testing.assert_array_equal(decision, ensemble[column])
            paired[f"{model}_{rule}"] = decision
            results[model][rule] = summarize_decisions(paired, decision)
    paired.to_csv(output / "test_predictions.csv", lineterminator="\n")
    write_report(output / "test_summary.json", {
        "validation_policy_sha256": digest(frozen),
        "recordings": split["test"]["recordings"],
        "windows": len(paired),
        "fit": "Earlier healthy windows from each scored recording",
        "results": results,
    })
    for model, rules in results.items():
        for rule, result in rules.items():
            print(model, rule, result["micro_f1"], result["confusion"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate", "evaluate"))
    parser.add_argument("data_root", type=Path)
    parser.add_argument("--scores", type=Path, default=Path("runs/3w-matched-cutoffs"))
    parser.add_argument("--ensemble", type=Path, default=Path("docs/validation/results/ensemble_overlap"))
    parser.add_argument("--replay", type=Path, default=Path("docs/validation/results/sampler_overlap/predictions.csv"))
    parser.add_argument("--output", type=Path, default=Path("runs/3w-matched-cutoffs"))
    args = parser.parse_args()
    if args.phase == "calibrate":
        calibrate(args.data_root, args.scores, args.ensemble, args.output)
    else:
        evaluate(args.data_root, args.scores, args.ensemble, args.replay, args.output)
