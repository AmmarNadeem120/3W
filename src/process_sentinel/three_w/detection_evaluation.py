"""Paper metrics and event-level alarm evaluation on fixed Benchmark 2 windows.

AI assistance: OpenAI Codex implemented the benchmark alarm accounting.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .benchmark2_comparison import CONTROL, PUBLISHED_DATA_SHA256, load_control, scaled_windows
from .data import InstanceRecord, dataset_fingerprint, discover_real_fault_instances, load_instance
from .metrics import fault_classification_metrics, paper_micro_metrics
from .sampling import extract_benchmark2_samples
from .schema import REAL_ANOMALY_CODES, transition_code


def window_features(windows: np.ndarray) -> np.ndarray:
    """Calculate six per-sensor statistics for each benchmark window."""
    return np.concatenate([
        np.median(windows, axis=1), windows.mean(axis=1),
        windows.std(axis=1), windows.var(axis=1),
        windows.max(axis=1), windows.min(axis=1),
    ], axis=1)


def aligned_benchmark_cases(data_root: Path, reference: pd.DataFrame):
    """Yield each recording with the verified samples and its fixed prediction rows."""
    by_path = {
        path: rows.sort_values("sample")
        for path, rows in reference.groupby("instance_path")
    }
    candidates = discover_real_fault_instances(data_root)
    if dataset_fingerprint(candidates, data_root) != PUBLISHED_DATA_SHA256 or len(by_path) != 36:
        raise ValueError("Expected the verified real Benchmark 2 data")
    has_boundaries = {"start", "end"}.issubset(reference.columns)
    for record in candidates:
        path = record.path.relative_to(data_root.resolve()).as_posix()
        expected = by_path.pop(path, None)
        if expected is None:
            continue
        frame = load_instance(record)
        samples = extract_benchmark2_samples(frame, record.event_code)
        bounds = [(row.sample_id, row.start, row.end) for row in samples.test_metadata]
        window_ids = [window.sample_id for window in samples.test_metadata]
        if window_ids != expected["sample"].tolist() or not np.array_equal(
            expected["actual"], np.where(samples.test_labels == 0, 1, -1)
        ):
            raise ValueError(f"Changed test window IDs or labels for {path}")
        if has_boundaries:
            reference_bounds = list(expected[["sample", "start", "end"]].itertuples(index=False, name=None))
            if bounds != reference_bounds:
                raise ValueError(f"Changed test boundaries for {path}")
        else:
            expected = expected.assign(
                start=[window.start for window in samples.test_metadata],
                end=[window.end for window in samples.test_metadata],
                period=[window.period for window in samples.test_metadata],
            )
        yield frame, samples, expected
    if by_path:
        raise ValueError("Unmatched fixed benchmark windows")


def benchmark_control_cases(data_root: Path, predictions: Path):
    """Yield the original Isolation Forest control with annotated onset timing."""
    rows = pd.read_csv(predictions)
    if "model" in rows:
        reference = rows.loc[rows["model"] == CONTROL]
    else:
        reference = pd.DataFrame.from_records([
            {"instance_path": path, "sample": sample, "model": CONTROL, "actual": actual, "predicted": predicted}
            for path, case in load_control(predictions).items()
            for sample, (actual, predicted) in case.items()
        ])
    for frame, samples, expected in aligned_benchmark_cases(data_root, reference):
        path = expected["instance_path"].iloc[0]
        event_code = int(path.split("/")[0])
        timestamps = pd.to_datetime(frame["timestamp"], format="mixed")
        event = frame["class"].isin([event_code, transition_code(event_code)])
        onset = timestamps.iloc[np.flatnonzero(event)[0]]
        window_end = timestamps.iloc[expected["end"].to_numpy(dtype=int) - 1]
        elapsed = (window_end - onset).dt.total_seconds().to_numpy()
        if (elapsed[expected["actual"].to_numpy() == -1] < 0).any():
            raise ValueError(f"Fault-labeled window ends before annotated onset in {path}")
        well = Path(path).stem.split("_", maxsplit=1)[0]
        yield frame, samples, expected.assign(seconds_after_fault_onset=elapsed, well=well)


def simulation_cases(data_root: Path):
    """Yield each eligible simulated recording and its Benchmark 2 windows."""
    records = [
        InstanceRecord(path, event, "simulation", path.stem)
        for event in REAL_ANOMALY_CODES
        for path in sorted((data_root.resolve() / str(event)).glob("SIMULATED*.csv"))
    ]
    if len(records) != 865:
        raise ValueError(f"Expected 865 simulation candidates, found {len(records)}")
    eligible = 0
    for record in records:
        frame = load_instance(record)
        if int(frame["class"].eq(0).sum()) < 1200:
            continue
        samples = extract_benchmark2_samples(frame, record.event_code)
        if (len(samples.train_labels), len(samples.test_labels)) != (9, 12):
            raise ValueError(f"Unexpected simulation windows in {record.path}")
        eligible += 1
        yield record, frame, samples
    if eligible != 426:
        raise ValueError(f"Expected 426 eligible simulations, got {eligible}")


def simulation_components(data_root: Path, score_windows) -> tuple[pd.DataFrame, dict]:
    """Evaluate the chosen scorer on the pinned 426 eligible simulated recordings."""
    rows = []
    eligible = []
    for record, _, samples in simulation_cases(data_root):
        train, test, _ = scaled_windows(samples)
        scores, _, _ = score_windows(train, test)
        rows.append(scores.assign(
            instance_path=record.path.relative_to(data_root.resolve()).as_posix(),
            actual=np.where(samples.test_labels == 0, 1, -1),
        ))
        eligible.append(record)
    return pd.concat(rows, ignore_index=True), {
        "eligible_instances": len(eligible),
        "eligible_by_event_code": dict(Counter(record.event_code for record in eligible)),
        "eligible_data_sha256": dataset_fingerprint(eligible, data_root),
    }


def instance_metrics(windows: pd.DataFrame) -> pd.DataFrame:
    output = []
    for (model, instance), case in windows.groupby(["model", "instance_path"]):
        truth = case["actual"].to_numpy()
        prediction = case["predicted"].to_numpy()
        metrics = fault_classification_metrics(truth, prediction)
        first_true_alarm = case.loc[
            (truth == -1) & (prediction == -1), "seconds_after_fault_onset"
        ].min()
        first_fault_window = case.loc[truth == -1, "seconds_after_fault_onset"].min()
        output.append({
            "model": model, "instance_path": instance, "well": case["well"].iloc[0],
            **paper_micro_metrics(truth, prediction),
            **{key: value for key, value in metrics.items() if key != "confusion"},
            **metrics["confusion"],
            "detected_first_sampled_fault_window": first_true_alarm == first_fault_window,
            "first_detected_window_delay_seconds": first_true_alarm,
        })
    return pd.DataFrame(output)



def summarize_models(cases: pd.DataFrame, windows: pd.DataFrame) -> dict[str, Any]:
    paper_metrics = ["paper_precision", "paper_recall", "paper_f1"]
    report = {}
    for model, group in cases.groupby("model"):
        alarm_delays = group["first_detected_window_delay_seconds"].dropna()
        rows = windows.loc[windows["model"] == model]
        faults = rows.loc[rows["actual"].eq(-1)]
        event_types = faults["instance_path"].str.split("/").str[0]
        pooled = fault_classification_metrics(rows["actual"], rows["predicted"])
        pooled.pop("event_detected")
        report[model] = {
            "paper_mean": group[paper_metrics].mean().to_dict(),
            "paper_sample_sd": group[paper_metrics].std(ddof=1).to_dict(),
            "pooled_fault_metrics": pooled,
            "instances": len(group),
            "events_detected": int(group["event_detected"].sum()),
            "detected_without_false_alarm": int((group["event_detected"] & group["false_positive"].eq(0)).sum()),
            "macro_event_recall": float(faults["predicted"].eq(-1).groupby(event_types).mean().mean()),
            "events_detected_at_first_sampled_fault_window": int(
                group["detected_first_sampled_fault_window"].sum()
            ),
            "events_with_false_alarm": int((group["false_positive"] > 0).sum()),
            "median_first_detected_window_delay_seconds": (
                float(alarm_delays.median()) if len(alarm_delays) else None
            ),
        }
    return report


def paired_well_intervals(
    cases: pd.DataFrame, repeats: int = 10000, baseline_model: str = CONTROL,
) -> dict[str, Any]:
    """Bootstrap paired model-minus-control differences with physical wells as clusters."""
    columns = ["paper_f1", "false_positive_rate", "fault_f1"]
    baseline = cases.loc[cases["model"] == baseline_model].set_index("instance_path")
    well_sizes = baseline.groupby("well").size()
    draws = np.random.default_rng(1).integers(0, len(well_sizes), size=(repeats, len(well_sizes)))
    denominators = well_sizes.to_numpy()[draws].sum(axis=1)
    output = {}
    for model, rows in cases.loc[cases["model"] != baseline_model].groupby("model"):
        current = rows.set_index("instance_path")
        delta = current[columns] - baseline[columns]
        sums = delta.groupby(baseline["well"]).sum().reindex(well_sizes.index).to_numpy()
        means = sums[draws].sum(axis=1) / denominators[:, None]
        output[model] = {
            metric: {
                "difference": float(delta[metric].mean()),
                "paired_well_95_percent_interval": np.quantile(means[:, index], [0.025, 0.975]).tolist(),
            }
            for index, metric in enumerate(columns)
        }
    return output
