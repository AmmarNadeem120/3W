"""Paper-compatible normalization for Benchmark 2 sensor windows."""

from __future__ import annotations

import pandas as pd
from sklearn.preprocessing import StandardScaler

from .schema import SENSOR_COLUMNS


def fit_benchmark2_sensor_scaler(
    train: pd.DataFrame,
    maximum_nan_fraction: float = 0.1,
    minimum_standard_deviation: float = 0.01,
) -> tuple[tuple[str, ...], StandardScaler]:
    """Fit the paper's sensor filter and scaler on nominal training rows."""
    sensor_train = train.loc[:, SENSOR_COLUMNS]
    usable = sensor_train.isna().mean(axis=0) <= maximum_nan_fraction
    usable &= sensor_train.std(axis=0, ddof=0) > minimum_standard_deviation
    selected = tuple(name for name in SENSOR_COLUMNS if bool(usable[name]))
    if not selected:
        raise ValueError("No sensors survive Benchmark 2 feature filtering")
    return selected, StandardScaler().fit(sensor_train.loc[:, list(selected)])

# AI assistance: OpenAI Codex contributed to this file. See ATTRIBUTION.md.
