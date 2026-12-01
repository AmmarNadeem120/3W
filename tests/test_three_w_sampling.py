"""Regression tests for the authors' Benchmark 2 sampling rules."""

import numpy as np
import pandas as pd

from process_sentinel.three_w.sampling import extract_benchmark2_samples
from process_sentinel.three_w.schema import SENSOR_COLUMNS


def _instance() -> pd.DataFrame:
    normal = np.zeros(1500)
    transition = np.full(500, 101.0)
    regime = np.full(500, 1.0)
    labels = np.concatenate([normal, transition, regime])
    rows = len(labels)
    data = {"timestamp": np.arange(rows)}
    for index, sensor in enumerate(SENSOR_COLUMNS, start=1):
        data[sensor] = np.arange(rows, dtype=float) * index
    data["class"] = labels
    return pd.DataFrame(data)


def test_sampler_balances_normal_and_abnormal_test_windows() -> None:
    samples = extract_benchmark2_samples(_instance(), event_code=1)

    assert len(samples.train_labels) == 9
    assert len(samples.test_labels) == 12
    assert np.count_nonzero(samples.test_labels == 0) == 6
    assert np.count_nonzero(samples.test_labels != 0) == 6
    assert len(samples.train_long) == 9 * 180
    assert len(samples.test_long) == 12 * 180
    assert [item.period for item in samples.test_metadata] == [
        *("normal_test" for _ in range(6)),
        *("transition" for _ in range(3)),
        *("in_regime" for _ in range(3)),
    ]


def test_sampler_fills_sensor_missing_values_like_notebook() -> None:
    frame = _instance()
    frame.loc[0, SENSOR_COLUMNS[0]] = np.nan

    samples = extract_benchmark2_samples(frame, event_code=1)

    assert not samples.train_long.loc[:, SENSOR_COLUMNS].isna().any().any()
    assert not samples.test_long.loc[:, SENSOR_COLUMNS].isna().any().any()

# AI assistance: OpenAI Codex contributed to this file. See ATTRIBUTION.md.
