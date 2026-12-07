"""Run Vargas's published event-1 demonstration and export its held-out folds.

AI assistance: OpenAI Codex implemented fold export and replay verification.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import warnings

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay_vargas import load_scipy_libraries

load_scipy_libraries()

import numpy as np
import pandas as pd
import sklearn
from sklearn import preprocessing
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from tsfresh.feature_extraction import MinimalFCParameters, extract_features
from tsfresh.utilities.dataframe_functions import impute


SOURCES = (
    ("real", "WELL-*.csv", 5), ("simulated", "SIMULATED*.csv", 114), ("drawn", "DRAWN*.csv", 10),
)


def published_means(notebook, cell):
    table = "".join(notebook["cells"][cell]["outputs"][0]["data"]["text/plain"])
    return {
        name.strip(): float(value)
        for name, value in re.findall(r"(?m)^(.+?)\s+(0\.\d+)\s+0\.\d+\s+0\.\d+\s+\d", table)
    }


def replay(notebook, roots, output):
    instances = []
    for root, (source, pattern, count) in zip(roots, SOURCES):
        paths = sorted((root / "1").glob(pattern))
        if len(paths) != count:
            raise ValueError("Expected {} {} Benchmark 1 event-1 recordings at {}".format(count, source, root))
        instances.append(pd.DataFrame({"class_code": [1] * count, "instance_path": paths}))
    real, simulated, drawn = instances
    namespace = dict(globals(), real_instances=real, simul_instances=simulated, drawn_instances=drawn)
    arrays, folds, accuracies = {}, [], []

    def code(cell):
        return "".join(notebook["cells"][cell]["source"])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for cell in (9, 12, 13, 14, 15, 17, 19):
            exec(compile(code(cell), "Vargas cell {}".format(cell), "exec"), namespace)

        def training_windows(recordings):
            # The original sampler appends into one growing table. Run it per
            # recording in the same order, then concatenate once.
            windows, labels, sample_id = [], [], 0
            for instance in set(recordings["instance_id"]):
                rows = recordings.loc[recordings["instance_id"] == instance]
                window, label, sample_id = namespace["extract_samples_train"](
                    rows, pd.DataFrame(), pd.DataFrame(), sample_id,
                )
                if len(window):
                    windows.append(window)
                    labels.append(label)
            return pd.concat(windows), pd.concat(labels, ignore_index=True), sample_id

        def capture(X_train, y_train, X_test, y_test, scores, models, scenario):
            fold = next(iter(namespace["test_i"]))
            prefix = "s{}_f{}".format(scenario, fold)
            file = real.iloc[fold].instance_path
            good_vars = namespace["good_vars"]
            normal = np.unique(namespace["df_samples_train"]["id"])[y_train == 0]
            # Both window tables are built in sample-ID order by the notebook.
            # Preserve double precision for modern detectors through the notebook's input conversion.
            train = namespace["project_train"]
            test = namespace["project_test"]
            healthy = train.loc[train["id"].isin(normal), good_vars].values
            arrays[prefix + "_train"] = healthy.reshape(-1, namespace["sample_size_normal_period"], len(good_vars))
            arrays[prefix + "_test"] = test[good_vars].values.reshape(len(y_test), namespace["sample_size_default"], len(good_vars))
            ends = pd.to_datetime(test.groupby("id")["timestamp"].last())
            raw = namespace["df_instances_test"]
            onset = pd.to_datetime(raw.loc[raw["class"].isin([1, 101]), "timestamp"].iloc[0])
            truth = (y_test == 1).astype(int)
            if not np.isin(y_train, (0, 1)).all() or not np.isin(y_test, (0, 1)).all():
                raise ValueError("Unexpected Benchmark 1 labels")
            decisions = {}
            for name, model in models.items():
                prediction = model.fit(X_train, y_train).predict(X_test)
                decisions[name] = "".join(str(int(value == 1)) for value in prediction)
                accuracies.append((scenario, name, float(np.mean(prediction == y_test))))
            folds.append({
                "prefix": prefix, "scenario": scenario, "recording": file.name, "sensors": good_vars,
                "test_labels": truth.tolist(), "offsets": [int(value.total_seconds()) for value in ends - onset],
                "vargas": decisions,
            })
            print("Replayed scenario {}, held out {}".format(scenario, file.name), flush=True)
            return scores

        source = code(20)
        start = source.index("        # Extracts samples from each training instance")
        end = source.index("        # Extracts samples from the testing instance")
        source = source[:start] + ("        df_samples_train, df_y_train, sample_id = "
                                   "training_windows(df_instances_train)\n\n") + source[end:]
        marker = "        # Changes types of the good vars"
        if source.count(marker) != 1 or source.count("scores = train_test_calc_scores(") != 1:
            raise ValueError("Unexpected source notebook loop")
        source = source.replace(marker, "        project_train = df_samples_train\n"
                                "        project_test = df_samples_test\n"
                                "        df_samples_train = df_samples_train.copy()\n"
                                "        df_samples_test = df_samples_test.copy()\n" + marker)
        namespace.update(capture=capture, training_windows=training_windows)
        exec(compile(source.replace("scores = train_test_calc_scores(", "scores = capture("),
                     "Vargas cell 20", "exec"), namespace)
    if len(folds) != 35 or {len(fold["test_labels"]) for fold in folds} != {45}:
        raise ValueError("Expected five held-out recordings of 45 windows in each of seven scenarios")
    table = pd.DataFrame(accuracies, columns=["scenario", "classifier", "accuracy"])
    checks = {}
    for column, cell in (("scenario", 28), ("classifier", 31)):
        expected = published_means(notebook, cell)
        actual = {str(key): value for key, value in table.groupby(column)["accuracy"].mean().items()}
        if actual.keys() != expected.keys():
            raise ValueError("Missing published Benchmark 1 {} results".format(column))
        checks[column] = {key: {"published": expected[key], "replay": value}
                          for key, value in actual.items()}
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(output / "folds.npz"), **arrays)
    (output / "replay.json").write_text(json.dumps({"folds": folds, "published_check": checks}, indent=2) + "\n")
    print(json.dumps(checks, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    parser.add_argument("real", type=Path)
    parser.add_argument("simulated", type=Path)
    parser.add_argument("drawn", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = args.notebook.read_bytes()
    pinned = json.loads(Path("data/3w_source.json").read_bytes())["benchmark1_notebook"]
    if sha256(source).hexdigest() != pinned["sha256"] or sklearn.__version__ != "0.20.2":
        parser.error("Use the pinned Vargas notebook and the historical replay environment")
    replay(json.loads(source), (args.real, args.simulated, args.drawn), args.output)


if __name__ == "__main__":
    main()
