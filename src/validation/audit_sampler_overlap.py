"""Measure original and nonoverlapping fits using the authors' notebook cells.

AI assistance: OpenAI Codex implemented the notebook audit.
"""

import argparse
import csv
from hashlib import sha256
import json
from math import ceil, floor
from pathlib import Path
import sys
import warnings

if sys.version_info[:3] == (3, 6, 8):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "replays"))
    from replay_vargas import load_scipy_libraries

    load_scipy_libraries()

import numpy as np
import pandas as pd
import sklearn
from sklearn import preprocessing
from sklearn.covariance import EllipticEnvelope
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM


def separated_fit(data, first, test_start, count, window_size):
    """Keep nine fitting windows and place them entirely before the first test row."""
    latest = test_start - window_size
    starts = [first + (latest - first) * i // (count - 1) for i in range(count)]
    if len(set(starts)) != count or latest < first:
        raise ValueError("Insufficient nominal history before the initial test window")
    windows = []
    for sample, start in enumerate(starts):
        raw = data.iloc[start:start + window_size]
        if not raw["class"].eq(0).all():
            raise ValueError("A replacement fitting window includes abnormal readings")
        window = raw.drop(columns="class").fillna(0)
        window.insert(0, "id", sample)
        windows.append(window)
    clean = pd.concat(windows)
    if clean.index.max() >= test_start:
        raise ValueError("The replacement fitting windows still overlap test rows")
    return clean


def replay(notebook, paper, root, separated):
    from tsfresh.feature_extraction import MinimalFCParameters, extract_features
    from tsfresh.utilities.dataframe_functions import impute

    vargas = paper == "vargas"
    settings, loader, sampler, loop = (9, 11, 12, 15) if vargas else (7, 9, 10, 13)

    def check_impute(features):
        if not np.isfinite(features.values).all():
            raise ValueError("Historical feature imputation would use statistics from scored windows")
        return impute(features)

    namespace = dict(globals(), MinimalFCParameters=MinimalFCParameters,
                     extract_features=extract_features, impute=check_impute)

    def execute(index, original_call=True):
        source = "".join(notebook["cells"][index]["source"])
        if not original_call:
            source = source.replace("train_test_calc_scores(", "capture(")
        exec(compile(source, "notebook cell {}".format(index), "exec"), namespace)

    for index in (settings, loader, sampler):
        execute(index)
    namespace["real_instances"] = pd.DataFrame(
        [(code, path) for code in namespace["abnormal_classes_codes"]
         for path in sorted((root / str(code)).glob("WELL-*.csv"))],
        columns=["class_code", "instance_path"],
    )
    extract = namespace["extract_samples"]
    selected_rows = sha256()
    overlaps = {}
    result = []

    def samples(data, code):
        train, train_labels, test, test_labels = extract(data, code)
        instance = namespace["instance_path"].relative_to(root).as_posix()
        fit_rows = set(train.index)
        if len(train_labels) != 9 or len(test_labels) != 12 or not data.loc[list(fit_rows), "class"].eq(0).all():
            raise ValueError("Unexpected Benchmark 2 window counts or training labels")
        selected_rows.update(json.dumps([
            instance, train.index.tolist(), test.index.tolist(), test_labels,
        ]).encode())
        for sample, rows in test.groupby("id"):
            shared = len(fit_rows.intersection(rows.index))
            if shared:
                if test_labels[sample] != 0:
                    raise ValueError("An evaluation fault window shares training rows")
                overlaps[instance, sample] = shared
        if separated and int(train.index.max()) >= int(test.index.min()):
            train = separated_fit(data, int(train.index.min()), int(test.index.min()),
                                  len(train_labels), namespace["sample_size"])
        return train, train_labels, test, test_labels

    def capture(x_train, y_train, x_test, y_test, scores, models):
        model = models["Isolation Forest" if vargas else "Local Outlier Factor"]
        if vargas:
            model.fit(x_train)
        else:
            model.fit(x_train, y_train)
        instance = namespace["instance_path"].relative_to(root).as_posix()
        result.extend(
            (instance, sample, actual, label, overlaps.get((instance, sample), 0))
            for sample, (actual, label) in enumerate(zip(y_test, model.predict(x_test)))
        )
        return scores

    namespace.update(extract_samples=samples, capture=capture)
    execute(loop, original_call=False)
    if len(result) != 432 or len(overlaps) != 16 or len({path for path, _ in overlaps}) != 13:
        raise ValueError("Unexpected overlap summary")
    print("{} rows SHA-256: {}".format(paper, selected_rows.hexdigest()))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paper", choices=("vargas", "fernandes"))
    parser.add_argument("notebook", type=Path)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.paper == "vargas":
        config = json.loads(Path("data/3w_source.json").read_bytes())
        expected, version, library = config["notebook"]["sha256"], (3, 6, 8), "0.20.2"
    else:
        config = json.loads(Path("models/3w_fernandes_reference.json").read_bytes())
        expected, version, library = config["notebook_sha256"], (3, 8, 11), "0.24.2"
    if sys.version_info[:3] != version or sklearn.__version__ != library:
        parser.error("Use the corresponding historical replay environment")
    raw = args.notebook.read_bytes()
    if sha256(raw).hexdigest() != expected:
        parser.error("Unexpected source notebook SHA-256")
    notebook = json.loads(raw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        warnings.filterwarnings("ignore", message="n_neighbors .* is greater than the total number of samples")
        results = {
            mode: replay(notebook, args.paper, args.data_root.resolve(), mode == "separated")
            for mode in ("original", "separated")
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pending = args.output.with_suffix(".tmp")
    with pending.open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("fit", "instance_path", "sample", "actual", "predicted", "original_shared_readings"))
        for mode, rows in results.items():
            writer.writerows((mode, *row) for row in rows)
    pending.replace(args.output)


if __name__ == "__main__":
    main()
