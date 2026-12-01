"""Exact modernized implementation of the 3W Benchmark 2 window sampler."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .schema import NORMAL_CLASS, SENSOR_COLUMNS, transition_code


@dataclass(frozen=True)
class SampleMetadata:
    sample_id: int
    period: str
    label: int
    start: int
    end: int


@dataclass(frozen=True)
class BenchmarkSamples:
    train_long: pd.DataFrame
    train_labels: np.ndarray
    train_metadata: tuple[SampleMetadata, ...]
    test_long: pd.DataFrame
    test_labels: np.ndarray
    test_metadata: tuple[SampleMetadata, ...]


def _bounds(labels: np.ndarray, code: int) -> tuple[int, int] | None:
    indexes = np.flatnonzero(labels == code)
    if not len(indexes):
        return None
    return int(indexes[0]), int(indexes[-1])


def _append_window(
    frames: list[pd.DataFrame],
    metadata: list[SampleMetadata],
    values: pd.DataFrame,
    sample_id: int,
    period: str,
    label: int,
    start: int,
    sample_size: int,
) -> None:
    end = start + sample_size
    window = values.iloc[start:end, :].copy()
    if len(window) != sample_size:
        raise ValueError(
            f"Incomplete {period} window {start}:{end} ({len(window)} rows)"
        )
    window.insert(loc=0, column="id", value=sample_id)
    frames.append(window)
    metadata.append(SampleMetadata(sample_id, period, label, start, end))


def _long_frame(frames: list[pd.DataFrame], columns: tuple[str, ...]) -> pd.DataFrame:
    if frames:
        return pd.concat(frames, ignore_index=True)
    return pd.DataFrame(columns=("id", *columns))


def extract_benchmark2_samples(
    frame: pd.DataFrame,
    event_code: int,
    *,
    sample_size: int = 3 * 60,
    split_fraction: float = 0.6,
    maximum_samples_per_period: int = 15,
) -> BenchmarkSamples:
    """Reproduce the paper notebook's within-instance sampling exactly.

    This intentionally preserves the notebook's window-capacity arithmetic and
    period-specific strides. It is a compatibility layer, not the grouped
    extension protocol.
    """
    if sample_size < 1 or maximum_samples_per_period < 2:
        raise ValueError("Positive sample size and at least two samples are required")
    if not 0.0 < split_fraction < 1.0:
        raise ValueError("Split fraction must be between zero and one")
    if "timestamp" not in frame or "class" not in frame:
        raise ValueError("A canonical 3W instance is required")
    if any(column not in frame for column in SENSOR_COLUMNS):
        raise ValueError("A canonical 3W sensor schema is required")

    labels = frame["class"].to_numpy(dtype=float, copy=False)
    normal_bounds = _bounds(labels, NORMAL_CLASS)
    if normal_bounds is None:
        raise ValueError("Benchmark 2 requires an initial normal period")
    normal_first, normal_last = normal_bounds

    # The original notebook fills sensor NaNs before selecting variables.
    values = frame.drop(columns="class").fillna(0)
    value_columns = tuple(values.columns)

    maximum_normal = normal_last - normal_first + 1 - sample_size
    if maximum_normal > 0:
        normal_samples = min(maximum_samples_per_period, maximum_normal)
        train_samples = int(split_fraction * normal_samples)
        test_samples = normal_samples - train_samples
    else:
        normal_samples = train_samples = test_samples = 0

    transient_label = transition_code(event_code)
    transient_bounds = _bounds(labels, transient_label)
    if transient_bounds is not None:
        transient_first, transient_last = transient_bounds
        transient_first = max(0, transient_first - (sample_size - 1))
        maximum_transient = transient_last - transient_first + 1 - sample_size
    else:
        transient_first = transient_last = 0
        maximum_transient = 0

    regime_bounds = _bounds(labels, event_code)
    if regime_bounds is not None:
        regime_first, regime_last = regime_bounds
        regime_first = max(0, regime_first - (sample_size - 1))
        regime_last = min(len(labels) - 1, regime_last + (sample_size - 1))
        maximum_regime = regime_last - regime_first + 1 - sample_size
    else:
        regime_first = regime_last = 0
        maximum_regime = 0

    transient_samples = int(np.ceil(test_samples / 2))
    regime_samples = test_samples - transient_samples
    if maximum_transient >= transient_samples and maximum_regime < regime_samples:
        regime_samples = maximum_regime
        transient_samples = min(test_samples - regime_samples, maximum_transient)
    elif maximum_transient < transient_samples and maximum_regime >= regime_samples:
        transient_samples = maximum_transient
        regime_samples = min(test_samples - transient_samples, maximum_regime)
    elif maximum_transient < transient_samples and maximum_regime < regime_samples:
        transient_samples = maximum_transient
        regime_samples = maximum_regime
        test_samples = transient_samples + regime_samples

    train_frames: list[pd.DataFrame] = []
    train_metadata: list[SampleMetadata] = []
    test_frames: list[pd.DataFrame] = []
    test_metadata: list[SampleMetadata] = []
    train_labels: list[int] = []
    test_labels: list[int] = []

    if normal_samples > 0:
        step_max = (
            1
            if normal_samples == maximum_normal
            else (maximum_normal - 1) // (maximum_samples_per_period - 1)
        )
        step = min(sample_size, step_max)
        for index in range(train_samples):
            start = (
                normal_last
                - sample_size
                + 1
                - (normal_samples - 1 - index) * step
            )
            _append_window(
                train_frames,
                train_metadata,
                values,
                index,
                "normal_train",
                NORMAL_CLASS,
                start,
                sample_size,
            )
            train_labels.append(NORMAL_CLASS)

        for sample_id, index in enumerate(
            range(train_samples, train_samples + test_samples)
        ):
            start = (
                normal_last
                - sample_size
                + 1
                - (normal_samples - 1 - index) * step
            )
            _append_window(
                test_frames,
                test_metadata,
                values,
                sample_id,
                "normal_test",
                NORMAL_CLASS,
                start,
                sample_size,
            )
            test_labels.append(NORMAL_CLASS)

    next_test_id = len(test_labels)
    if transient_samples > 0:
        step_max = (
            1
            if transient_samples == maximum_transient
            else (maximum_transient - 1) // (maximum_samples_per_period - 1)
        )
        for index in range(transient_samples):
            start = transient_first + index * step_max
            _append_window(
                test_frames,
                test_metadata,
                values,
                next_test_id,
                "transition",
                transient_label,
                start,
                sample_size,
            )
            test_labels.append(transient_label)
            next_test_id += 1

    if regime_samples > 0:
        step_max = (
            1
            if regime_samples == maximum_regime
            else (maximum_regime - 1) // (maximum_samples_per_period - 1)
        )
        step = min(sample_size, step_max)
        for index in range(regime_samples):
            start = regime_first + index * step
            _append_window(
                test_frames,
                test_metadata,
                values,
                next_test_id,
                "in_regime",
                event_code,
                start,
                sample_size,
            )
            test_labels.append(event_code)
            next_test_id += 1

    return BenchmarkSamples(
        train_long=_long_frame(train_frames, value_columns),
        train_labels=np.asarray(train_labels, dtype=np.int16),
        train_metadata=tuple(train_metadata),
        test_long=_long_frame(test_frames, value_columns),
        test_labels=np.asarray(test_labels, dtype=np.int16),
        test_metadata=tuple(test_metadata),
    )

# AI assistance: OpenAI Codex contributed to this file. See ATTRIBUTION.md.
