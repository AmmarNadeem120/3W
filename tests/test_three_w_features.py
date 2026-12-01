"""Paper-compatible feature preprocessing tests."""

import numpy as np
import pandas as pd

from process_sentinel.three_w.benchmark2_comparison import scaled_windows
from process_sentinel.three_w.sampling import extract_benchmark2_samples
from process_sentinel.three_w.schema import SENSOR_COLUMNS


def test_feature_preprocessing_drops_constant_sensors_and_scales_train() -> None:
    labels = np.concatenate(
        [np.zeros(1500), np.full(500, 101.0), np.full(500, 1.0)]
    )
    data = {"timestamp": np.arange(len(labels))}
    for index, sensor in enumerate(SENSOR_COLUMNS):
        data[sensor] = (
            np.ones(len(labels))
            if index == 0
            else np.arange(len(labels), dtype=float) * (index + 1)
        )
    data["class"] = labels
    samples = extract_benchmark2_samples(pd.DataFrame(data), event_code=1)

    train, test, sensors = scaled_windows(samples)

    assert sensors == SENSOR_COLUMNS[1:]
    assert np.allclose(train.mean(axis=(0, 1)), 0.0)
    assert np.allclose(train.std(axis=(0, 1)), 1.0)
    assert np.all(test.mean(axis=(0, 1)) > 0.0)

# AI assistance: OpenAI Codex contributed to this file. See ATTRIBUTION.md.
