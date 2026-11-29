"""Paper-compatible normalization and tsfresh feature extraction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .sampling import BenchmarkSamples
from .schema import SENSOR_COLUMNS


@dataclass(frozen=True)
class BenchmarkFeatures:
    train: pd.DataFrame
    test: pd.DataFrame
    selected_sensors: tuple[str, ...]
    excluded_sensors: tuple[str, ...]
    scaler_mean: tuple[float, ...]
    scaler_scale: tuple[float, ...]


def _extract_tsfresh(frame: pd.DataFrame, n_jobs: int) -> pd.DataFrame:
    try:
        from tsfresh.feature_extraction import MinimalFCParameters, extract_features
        from tsfresh.utilities.dataframe_functions import impute
    except ImportError as error:
        raise RuntimeError(
            "Benchmark 2 reproduction requires tsfresh; install project dependencies"
        ) from error

    settings = MinimalFCParameters()
    settings.pop("sum_values", None)
    settings.pop("length", None)
    features = extract_features(
        frame,
        column_id="id",
        column_sort="timestamp",
        default_fc_parameters=settings,
        impute_function=impute,
        n_jobs=n_jobs,
        disable_progressbar=True,
    )
    return features.sort_index().reset_index(drop=True)


def extract_benchmark2_features(
    samples: BenchmarkSamples,
    *,
    maximum_nan_fraction: float = 0.1,
    minimum_standard_deviation: float = 0.01,
    n_jobs: int = 0,
) -> BenchmarkFeatures:
    """Fit every transformation on this instance's normal training windows."""
    if samples.train_long.empty or samples.test_long.empty:
        raise ValueError("Nonempty train and test windows are required")
    train = samples.train_long.copy()
    test = samples.test_long.copy()

    # This ordering intentionally matches the paper notebook. Because the
    # sampler already filled NaNs with zero, this NaN filter normally has no
    # effect but remains part of the compatibility contract.
    sensor_train = train.loc[:, SENSOR_COLUMNS]
    usable = sensor_train.isna().mean(axis=0) <= maximum_nan_fraction
    usable &= sensor_train.std(axis=0, ddof=0) > minimum_standard_deviation
    selected = tuple(name for name in SENSOR_COLUMNS if bool(usable[name]))
    excluded = tuple(name for name in SENSOR_COLUMNS if name not in selected)
    if not selected:
        raise ValueError("No sensors survive Benchmark 2 feature filtering")
    train.drop(columns=list(excluded), inplace=True)
    test.drop(columns=list(excluded), inplace=True)

    scaler = StandardScaler()
    train.loc[:, list(selected)] = scaler.fit_transform(
        train.loc[:, list(selected)]
    ).astype(np.float32)
    test.loc[:, list(selected)] = scaler.transform(
        test.loc[:, list(selected)]
    ).astype(np.float32)

    return BenchmarkFeatures(
        train=_extract_tsfresh(train, n_jobs),
        test=_extract_tsfresh(test, n_jobs),
        selected_sensors=selected,
        excluded_sensors=excluded,
        scaler_mean=tuple(float(value) for value in scaler.mean_),
        scaler_scale=tuple(float(value) for value in scaler.scale_),
    )
