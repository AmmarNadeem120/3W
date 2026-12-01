"""Measure pinned notebook classifiers with nested subsets of normal training windows."""

import csv
from textwrap import dedent
import warnings


TRAINING_SIZES = (3, 5, 7, 9)
WINDOW_ORDER = (0, 8, 4, 2, 6, 1, 7, 3, 5)
PREPROCESS_START = "    # Drops the bad vars"
PREPROCESS_END = "    X_test = X_test.reset_index(drop=True)"


def instrument_preprocessing(source, scope):
    """Use the pinned notebook's scaler and feature extraction for each refit."""
    start = source.index(PREPROCESS_START)
    end = source.index(PREPROCESS_END, start) + len(PREPROCESS_END)
    scope["curve_preprocess"] = compile(dedent(source[start:end]), "training-size preprocessing", "exec")
    return source[:start] + (
        "    curve_train = df_samples_train.copy()\n"
        "    curve_test = df_samples_test.copy()\n"
    ) + source[start:]


def notebook_curve(scope, classifier, model_name, path, labels, original_predictions):
    from sklearn.base import clone

    raw_train = scope["curve_train"]
    if sorted(raw_train["id"].unique()) != list(range(TRAINING_SIZES[-1])) or len(labels) != 12:
        raise ValueError("Unexpected notebook training or test windows")
    for size in TRAINING_SIZES:
        if size == TRAINING_SIZES[-1]:
            predictions = original_predictions
        else:
            reduced = scope.copy()
            reduced.update(
                df_samples_train=raw_train.loc[raw_train["id"].isin(WINDOW_ORDER[:size])].copy(),
                df_samples_test=scope["curve_test"].copy(),
                disable_progressbar=True,
            )
            exec(scope["curve_preprocess"], reduced)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="n_neighbors .* is greater than the total number of samples")
                fitted = clone(classifier).fit(reduced["X_train"])
            predictions = fitted.predict(reduced["X_test"])
        for sample, (actual, predicted) in enumerate(zip(labels, predictions)):
            yield {"model": model_name, "instance_path": path, "training_windows": size,
                   "sample": sample, "actual": int(actual), "predicted": int(predicted)}


def write_notebook_curve(output, rows):
    if len(rows) != len(TRAINING_SIZES) * 432:
        raise ValueError("Incomplete notebook learning curve")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
