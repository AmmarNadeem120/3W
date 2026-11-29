"""Paper-compatible feature preprocessing tests."""

import numpy as np
import pandas as pd

from process_sentinel.three_w import features
from process_sentinel.three_w.sampling import extract_benchmark2_samples
from process_sentinel.three_w.schema import SENSOR_COLUMNS


def test_feature_preprocessing_drops_constant_sensors_and_scales_train(
    monkeypatch,
) -> None:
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

    captured = []

    def fake_extract(frame: pd.DataFrame, n_jobs: int) -> pd.DataFrame:
        captured.append(frame.copy())
        return pd.DataFrame({"feature": frame.groupby("id")[SENSOR_COLUMNS[1]].mean()})

    monkeypatch.setattr(features, "_extract_tsfresh", fake_extract)
    result = features.extract_benchmark2_features(samples)

    assert result.excluded_sensors == (SENSOR_COLUMNS[0],)
    assert SENSOR_COLUMNS[0] not in captured[0]
    assert abs(float(captured[0][SENSOR_COLUMNS[1]].mean())) < 1e-6
    assert abs(float(captured[0][SENSOR_COLUMNS[1]].std(ddof=0)) - 1.0) < 1e-6
