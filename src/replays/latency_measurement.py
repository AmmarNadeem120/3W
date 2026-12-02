"""Measure a warmed prediction request without including model fitting."""

import csv
from statistics import median
from time import perf_counter


WARMUP_PREDICTIONS = 1
REPEATS = 3
KEEP_RAW_SAMPLE = "    df_samples_test[good_vars] = scaler.transform(df_samples_test[good_vars])"


def timed_prediction(predict, window, repeats=REPEATS):
    for _ in range(WARMUP_PREDICTIONS):
        prediction = predict(window)
    measurements = []
    for _ in range(repeats):
        start = perf_counter()
        observed = predict(window)
        measurements.append(1000 * (perf_counter() - start))
        if observed != prediction:
            raise ValueError("A timed prediction differs from its warm-up prediction")
    return prediction, median(measurements)


def notebook_latencies(scope, classifier, prepared, expected, instance_path):
    """Time the authors' fitted scaler, tsfresh extractor and classifier as one request."""
    raw = scope["latency_raw_samples"]
    sensors = scope["good_vars"]

    def predict(window):
        samples = window.copy()
        samples[sensors] = scope["scaler"].transform(samples[sensors]).astype("float32")
        features = scope["extract_features"](
            samples, column_id="id", column_sort="timestamp",
            default_fc_parameters=scope["df_fc_p"], impute_function=scope["impute"],
            n_jobs=0, disable_progressbar=True,
        )
        return classifier.predict(features[prepared.columns].reset_index(drop=True))[0]

    rows = []
    for sample, (_, window) in enumerate(raw.groupby("id", sort=True)):
        prediction, elapsed = timed_prediction(predict, window)
        if prediction != expected[sample]:
            raise ValueError("Single-window decision differs from replay for {} #{}".format(instance_path, sample))
        rows.append({"instance_path": instance_path, "sample": sample, "latency_ms": elapsed})
    return rows


def write_notebook_latencies(output, rows):
    if len(rows) != 432:
        raise ValueError("Expected all 432 timed prediction requests")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["instance_path", "sample", "latency_ms"])
        writer.writeheader()
        writer.writerows(rows)
