"""Replay Fernandes's real-data LOF and verify the authors' recording scores.

AI assistance: OpenAI Codex drafted this replay wrapper.
"""

import argparse
import csv
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import re
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn import preprocessing
from sklearn.covariance import EllipticEnvelope
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from threadpoolctl import threadpool_limits
from tsfresh.feature_extraction import MinimalFCParameters, extract_features
from tsfresh.utilities.dataframe_functions import impute

from latency_measurement import KEEP_RAW_SAMPLE, notebook_latencies, write_notebook_latencies
from notebook_learning_curve import instrument_preprocessing, notebook_curve, write_notebook_curve


FEATURES = ("median", "mean", "standard_deviation", "variance", "root_mean_square", "maximum", "minimum")
KEY = ["instance_path", "sample"]


def verified_bytes(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected source fingerprint for {path}")
    return data


def replay(notebook, data_root, latency_rows=None, curve_rows=None):
    predictions = []
    namespace = globals().copy()

    def capture(X_train, y_train, X_test, y_test, scores, clfs):
        model = clfs["Local Outlier Factor"]
        # The notebook asks for 20 neighbors. scikit-learn uses eight with nine training windows.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="n_neighbors .* is greater than the total number of samples")
            model.fit(X_train, y_train)
        recording = namespace["instance_path"].relative_to(data_root).as_posix()
        predicted = model.predict(X_test)
        outlier_score = -model.decision_function(X_test)
        if not np.array_equal(outlier_score > 0, predicted == -1):
            raise ValueError("Fernandes scores disagree with its alarm decisions")
        if latency_rows is not None:
            latency_rows.extend(notebook_latencies(namespace, model, X_test, predicted, recording))
        if curve_rows is not None:
            curve_rows.extend(notebook_curve(
                namespace, model, "Fernandes Local Outlier Factor", recording, y_test, predicted,
            ))
        predictions.extend(
            (recording, sample, int(actual), int(decision), float(score))
            for sample, (actual, decision, score) in enumerate(zip(y_test, predicted, outlier_score))
        )
        return scores

    namespace["capture"] = capture
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter("ignore", FutureWarning)
        for index in (7, 8, 9, 10, 12, 13):
            source = "".join(notebook["cells"][index]["source"])
            if index == 13:
                source = source.replace("train_test_calc_scores(", "capture(")
                if latency_rows is not None:
                    source = source.replace(KEEP_RAW_SAMPLE, "    latency_raw_samples = df_samples_test.copy()\n" + KEEP_RAW_SAMPLE, 1)
                if curve_rows is not None:
                    source = instrument_preprocessing(source, namespace)
            exec(compile(source, f"Fernandes notebook cell {index}", "exec"), namespace)
            if index == 7:
                namespace["data_path"] = data_root
                if tuple(namespace["df_fc_p"]) != FEATURES:
                    raise ValueError("The active tsfresh feature set differs from the published notebook")
    return pd.DataFrame(predictions, columns=[*KEY, "actual", "predicted", "outlier_score"]).set_index(KEY).sort_index()


def verify(notebook, scores_path, control_path, predictions):
    # The published score CSV follows the notebook's saved iteration order.
    recordings = []
    log = "".join(notebook["cells"][13]["outputs"][0]["text"])
    for line in log.splitlines():
        match = re.fullmatch(r"Instância \d+: data[\\/](.+)", line)
        if match:
            recordings.append(match[1].replace("\\", "/"))
        elif "insuficiente" in line:
            recordings.pop()
    with scores_path.open(newline="", encoding="utf-8-sig") as source:
        scores = [float(row["F1"]) for row in csv.DictReader(source) if row["CLASSIFICADOR"] == "Local Outlier Factor"]
    if len(recordings) != 36 or len(scores) != 36:
        raise ValueError("Expected 36 published recording scores")
    published = pd.Series(scores, index=recordings).sort_index()
    actual = predictions.actual
    control = pd.read_csv(control_path)
    control = control.loc[control.model.eq("Published Isolation Forest")].set_index(KEY).sort_index()
    if len(predictions) != 432 or not actual.equals(control.actual):
        raise ValueError("Replay does not match the canonical benchmark window IDs or labels")
    reproduced = actual.eq(predictions.predicted).groupby(level="instance_path").mean()
    pd.testing.assert_series_equal(reproduced, published, check_names=False, rtol=0, atol=1e-12)
    print(f"Matched {len(published)} of {len(published)} published recording scores. Mean micro-F1 {reproduced.mean():.8f}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("--notebook", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--control", type=Path, default=Path("runs/3w-main-model-cuda/predictions_by_window.csv"))
    parser.add_argument("--output", type=Path, default=Path("research/results/3w_fernandes_lof_predictions.csv"))
    parser.add_argument("--latency-output", type=Path)
    parser.add_argument("--learning-curve-output", type=Path)
    parser.add_argument("--score-output", type=Path)
    args = parser.parse_args()
    if sys.version_info[:3] != (3, 8, 11):
        parser.error("Use the isolated Python 3.8.11 replay environment")
    reference = json.loads(Path("benchmark/configs/3w_fernandes_reference.json").read_text(encoding="utf-8"))
    notebook = json.loads(verified_bytes(args.notebook, reference["notebook_sha256"]))
    verified_bytes(args.scores, reference["published_scores_sha256"])
    latency_rows = [] if args.latency_output else None
    curve_rows = [] if args.learning_curve_output else None
    predictions = replay(notebook, args.data_root, latency_rows, curve_rows)
    verify(notebook, args.scores, args.control, predictions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as output:
        predictions[["actual", "predicted"]].assign(model="Fernandes Local Outlier Factor").to_csv(output, line_terminator="\n")
    if args.score_output:
        args.score_output.parent.mkdir(parents=True, exist_ok=True)
        predictions.to_csv(args.score_output)
    if args.latency_output:
        write_notebook_latencies(args.latency_output, latency_rows)
    if args.learning_curve_output:
        write_notebook_curve(args.learning_curve_output, curve_rows)


if __name__ == "__main__":
    main()
