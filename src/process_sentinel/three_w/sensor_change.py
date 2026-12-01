"""Normal-window scores for sustained level shifts and transient changes."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product
from time import perf_counter

import numpy as np
import pandas as pd

from .benchmark2_comparison import CONTROL, scaled_windows
from .detection_evaluation import (
    benchmark_control_cases,
    instance_metrics,
    paired_well_intervals,
    summarize_models,
    window_features,
)
from .sensor_dynamics import DynamicsAlarm, _fit_prototypes, fit_component_scorer


BASE = "Frozen short-window detector"
RESCUE = "Short-window detector with shift confirmation"
SCREEN = "Short-window detector with borderline alarm screening"
FULL_WINDOW_BASE = "Full-window cross-sensor ridge before screening"
FULL_WINDOW_SCREEN = "Full-window screened cross-sensor ridge"
BLEND = "Short-window detector with change score fusion"
VIEWS = ("block_shift", "persistent_level", "increment")
RECENT_REFERENCES = (3, 5, 7)
REFERENCE_VIEWS = tuple(f"recent_{count}_normals" for count in RECENT_REFERENCES)


def _change_features(windows: np.ndarray) -> dict[str, np.ndarray]:
    """Represent ordered changes, persistent levels, and short-term increments."""
    block_medians = np.median(windows.reshape(len(windows), 6, 30, windows.shape[-1]), axis=2)
    shifts = np.diff(block_medians, axis=1)
    # Keep the final two changes and the displacement across the entire window.
    block_shift = np.concatenate([
        shifts[:, -1], shifts[:, -2], block_medians[:, -1] - block_medians[:, 0],
        np.abs(shifts).max(axis=1),
    ], axis=1)
    quantiles = np.quantile(windows[:, -60:], (0.10, 0.25, 0.50, 0.75, 0.90), axis=1)
    recent_increment = windows[:, -45:] - windows[:, -50:-5]
    return {
        "block_shift": block_shift,
        "persistent_level": quantiles.transpose(1, 0, 2).reshape(len(windows), -1),
        "increment": window_features(recent_increment),
    }


def fit_change_scorer(
    train: np.ndarray, parent: DynamicsAlarm, *,
    recent_reference: bool = False, relationship_view: str = "pca", device: str = "cpu",
):
    base_scorer = fit_component_scorer(
        train, ((parent.neighbors, parent.metric),),
        suffix_lengths=(parent.suffix_seconds,) if parent.suffix_seconds else (),
        relationship_view=relationship_view, device=device,
    )
    if recent_reference:
        recent = parent.suffix_seconds
        nominal, nominal_end = window_features(train), window_features(train[:, -recent:])
        fitted = {
            name: (_fit_prototypes(nominal[-count:], count, parent.metric),
                   _fit_prototypes(nominal_end[-count:], count, parent.metric))
            for count, name in zip(RECENT_REFERENCES, REFERENCE_VIEWS)
        }

        def secondary(test):
            observed, observed_end = window_features(test), window_features(test[:, -recent:])
            return {
                name: (1 - parent.suffix_weight) * level(observed) + parent.suffix_weight * end(observed_end)
                for name, (level, end) in fitted.items()
            }
    else:
        fitted = {
            name: _fit_prototypes(values, parent.neighbors, parent.metric)
            for name, values in _change_features(train).items()
        }

        def secondary(test):
            return {name: fitted[name](values) for name, values in _change_features(test).items()}

    def predict(test):
        scores = base_scorer(test).assign(**secondary(test))
        scores["base"] = parent.scores(scores, relationship_view=relationship_view)
        return scores

    return predict


def score_change_components(
    train: np.ndarray, test: np.ndarray, parent: DynamicsAlarm, *,
    recent_reference: bool = False, relationship_view: str = "pca", device: str = "cpu",
):
    start = perf_counter()
    predict = fit_change_scorer(train, parent, recent_reference=recent_reference, relationship_view=relationship_view, device=device)
    fitted = perf_counter()
    scores = predict(test)
    return scores, fitted - start, perf_counter() - fitted


@dataclass(frozen=True)
class ChangeRule:
    kind: str
    view: str
    band_or_weight: float
    evidence: float
    threshold: float

    def predict(self, components: pd.DataFrame) -> np.ndarray:
        base = components["base"].to_numpy()
        auxiliary = components[self.view].to_numpy()
        if self.kind == RESCUE:
            return (base > self.threshold) | (
                (base > self.threshold - self.band_or_weight) & (auxiliary > self.evidence)
            )
        if self.kind == SCREEN:
            return (base > self.threshold) & (
                (base > self.threshold + self.band_or_weight) | (auxiliary > self.evidence)
            )
        if self.kind == BLEND:
            correction = self.band_or_weight * np.clip(auxiliary - self.evidence, -1, 2)
            return base + correction > self.threshold
        raise ValueError(f"Unknown decision rule {self.kind}")


def evaluate_change_rules(
    data_root, control, parent, variants, *, recent_reference=False, relationship_view="pca", device="cpu",
    base_name=BASE,
):
    """Compare fitted change rules on the same verified Benchmark 2 windows."""
    rows = []
    changes = []
    for _, samples, control_rows in benchmark_control_cases(data_root, control):
        rows.append(control_rows)
        train, test, _ = scaled_windows(samples)
        scores, _, _ = score_change_components(
            train, test, parent, recent_reference=recent_reference, relationship_view=relationship_view, device=device,
        )
        original = scores["base"].to_numpy() > parent.log_threshold
        decisions = {base_name: original}
        decisions.update({name: rule.predict(scores) for name, rule in variants.items()})
        for name, alarms in decisions.items():
            variant = variants.get(name)
            result = control_rows.assign(
                model=name, predicted=np.where(alarms, -1, 1),
                score=np.nan, threshold=np.nan,
                base_ratio=np.exp(scores["base"].to_numpy()),
                auxiliary_ratio=np.exp(scores[variant.view].to_numpy()) if variant else np.nan,
            )
            rows.append(result)
            for probe in result.loc[alarms != original].to_dict("records"):
                changes.append({
                    key: probe[key] for key in (
                        "instance_path", "sample", "period", "actual", "predicted", "model",
                        "seconds_after_fault_onset", "base_ratio", "auxiliary_ratio",
                    )
                })
    windows = pd.concat(rows, ignore_index=True)
    if len(windows) != 432 * (2 + len(variants)):
        raise ValueError("Expected 432 fixed real windows for each candidate and baseline")
    cases = instance_metrics(windows)
    return {
        "models": summarize_models(cases, windows),
        "paired_against_unscreened": paired_well_intervals(cases, baseline_model=base_name),
        "paired_against_isolation_forest": paired_well_intervals(cases, baseline_model=CONTROL),
        "changed_decisions": changes,
    }, windows


def select_change_rules(
    components: pd.DataFrame, parent: DynamicsAlarm, false_positive_ceiling: float,
    *, views: tuple[str, ...] = VIEWS,
) -> dict:
    """Freeze one candidate per hypothesis from labeled simulation windows."""
    paths = components["instance_path"]
    if paths.nunique() != 426 or not paths.str.contains("/SIMULATED", regex=False).all():
        raise ValueError("Expected exactly 426 simulated recordings")
    fault = components["actual"].eq(-1).to_numpy()
    first_fault = components.index.isin(components.loc[fault].drop_duplicates("instance_path").index)
    base = components["base"].to_numpy()
    parent_decisions = base > parent.log_threshold
    evidence_levels = np.log([1.25, 1.5, 2, 3, 4, 6, 8, 12])
    rules = [
        ChangeRule(kind, view, band, float(evidence), parent.log_threshold)
        for kind, view, band, evidence in product(
            (RESCUE, SCREEN), views, (0.025, 0.050, 0.10, 0.20, 0.35, 0.50), evidence_levels,
        )
    ]
    rules.extend(
        ChangeRule(BLEND, view, weight, float(evidence), float(np.log(cutoff)))
        for view, weight, evidence, cutoff in product(
            views, (0.025, 0.05, 0.10, 0.20), np.log([1.25, 1.5, 2, 3]),
            (2.90, 3.00, 3.10, 3.20, 3.25, 3.30, 3.40, 3.50, 3.60),
        )
    )

    def outcome(fired: np.ndarray) -> dict:
        return {
            "correct": int((fired == fault).sum()),
            "false_alarms": int((fired & ~fault).sum()),
            "first_fault_detected": int((fired & first_fault).sum()),
            "decisions_changed": int((fired != parent_decisions).sum()),
        }

    reference = outcome(parent_decisions)
    normal_count = int((~fault).sum())
    budget = min(reference["false_alarms"], int(np.floor(false_positive_ceiling * normal_count)))
    grid = [{"rule": asdict(rule), **outcome(rule.predict(components))} for rule in rules]
    selected = {}
    for kind in (RESCUE, SCREEN, BLEND):
        feasible = [row for row in grid if row["rule"]["kind"] == kind and row["false_alarms"] <= budget]
        if feasible:
            selected[kind] = min(feasible, key=lambda row: (
                -row["correct"], -row["first_fault_detected"], row["false_alarms"],
                -row["decisions_changed"], abs(row["rule"]["threshold"] - parent.log_threshold),
            ))
    if not selected:
        raise ValueError("No simulation candidate met the false-alarm budget")
    return {
        "selected": selected,
        "grid": grid,
        "parent_simulation_metrics": reference,
        "normal_count": normal_count,
        "normal_alarm_budget": budget,
        "simulation_windows": len(components),
    }

# AI assistance: OpenAI Codex contributed to this file. See ATTRIBUTION.md.
