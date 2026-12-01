#!/usr/bin/env python
"""Execute the pinned 3W Benchmark 2 notebook headlessly on Python 3.6.8.

AI assistance: OpenAI Codex drafted the replay harness and result validation.
"""

import argparse
import ast
import base64
import hashlib
import io
import json
import math
import os
import platform
import re
import sys
from importlib.util import find_spec
from pathlib import Path

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from latency_measurement import KEEP_RAW_SAMPLE, notebook_latencies, write_notebook_latencies
from notebook_learning_curve import instrument_preprocessing, notebook_curve, write_notebook_curve


REPO = Path(__file__).resolve().parents[2]
LEGACY = REPO / "external" / "3w-benchmark2-legacy"
STAC_SHA256 = "2307c6541b63347d61c1e842a63e5c2c9b0a995e6e40499f7058211123111dff"


def add_stac_compatibility(stac):
    """Translate the notebook's Holm call to the historical public STAC API."""
    original_holm = stac.holm_test

    class IndexablePivots(dict):
        def keys(self):
            return list(super().keys())

        def values(self):
            return list(super().values())

    def holm_test(group_count, pivots, names, control_index):
        if len(pivots) != group_count or len(names) != group_count:
            raise ValueError("Every classifier must have a ranking pivot")
        return original_holm(IndexablePivots(zip(names, pivots)), names[control_index])

    stac.holm_test = holm_test


def notebook_output(cell, field):
    outputs = cell.get("outputs", ())
    if field == "stdout":
        return "".join("".join(output.get("text", "")) for output in outputs)
    return "".join("".join(output.get("data", {}).get(field, "")) for output in outputs)


def expected_f1(cell):
    text = notebook_output(cell, "text/plain")
    first_table = text.split("\n\n", 1)[0]
    return dict(re.findall(r"^(.+?) {2,}(\d\.\d{6})\s", first_table, flags=re.MULTILINE))


def fingerprint_data(data_root, paths):
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda path: (int(path.parent.name), path.name)):
        digest.update(path.relative_to(data_root).as_posix().encode("utf-8"))
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def reference_predictions(cell, classifiers):
    """Read the orange prediction and green label markers in the saved plots."""
    import numpy as np
    from matplotlib.image import imread

    references = {}
    positions = (93, 148, 204, 259, 315, 370, 425, 481, 536, 591, 647, 702)
    for output in cell["outputs"]:
        if output["output_type"] == "stream":
            paths = re.findall(r"(?m)^instance \d+: ../data/(.*\.csv)$",
                               "".join(output["text"]))
            instance_path = paths[-1]
            models = iter(classifiers)
            continue
        raw_image = base64.b64decode(output["data"]["image/png"])
        rgba = imread(io.BytesIO(raw_image), format="png")
        if rgba.shape[:2] != (115, 742):
            raise ValueError("Unexpected size in the notebook's prediction plots")
        red, green, blue = np.rint(rgba[:, :, :3] * 255).astype(int).transpose(2, 0, 1)
        predictions = (red > 220) & (green > 120) & (green < 220) & (blue < 130)
        actuals = (
            (green > 95) & (red < 165) & (blue < 165)
            & (green > red + 40) & (green > blue + 40)
        )

        def labels(markers):
            values = []
            for x in positions:
                top = markers[20:33, x - 4:x + 5].any()
                bottom = markers[65:80, x - 4:x + 5].any()
                if top == bottom:
                    raise ValueError("Ambiguous marker in the notebook's prediction plots")
                values.append(-1 if top else 1)
            return values

        key = (instance_path, next(models))
        if key in references:
            raise ValueError("Duplicate instance and classifier in the notebook's plots")
        references[key] = list(zip(labels(actuals), labels(predictions)))
    return references


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", type=Path, default=LEGACY / "downloads" /
                        "demo_2_benchmark_anomaly_detection.ipynb")
    parser.add_argument("--stac", type=Path, default=LEGACY / "stac" /
                        "nonparametric_tests.py")
    parser.add_argument("--data-root", type=Path, default=REPO / "data" / "raw" /
                        "3w-benchmark2" / "data")
    parser.add_argument("--output", type=Path, default=REPO / "runs" /
                        "3w-benchmark2-legacy")
    parser.add_argument("--latency-output", type=Path)
    parser.add_argument("--learning-curve-output", type=Path)
    args = parser.parse_args()
    latency_output = args.latency_output.resolve() if args.latency_output else None
    curve_output = args.learning_curve_output.resolve() if args.learning_curve_output else None
    latency_rows = []
    curve_rows = []
    if latency_output or curve_output:
        for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
            os.environ[variable] = "1"
    if sys.version_info[:3] != (3, 6, 8):
        parser.error("the legacy replay requires Python 3.6.8")
    data_root = args.data_root.resolve()
    if not data_root.is_dir() or data_root.name != "data":
        parser.error("--data-root must point to the extracted directory named data")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(output / "matplotlib"))
    config = json.loads((REPO / "benchmark" / "configs" / "3w_source.json").read_text(encoding="utf-8"))
    notebook_bytes = args.notebook.read_bytes()
    if hashlib.sha256(notebook_bytes).hexdigest() != config["notebook"]["sha256"]:
        parser.error("notebook checksum differs from the pinned source")
    if hashlib.sha256(args.stac.read_bytes()).hexdigest() != STAC_SHA256:
        parser.error("STAC checksum differs from the pinned source")
    sys.path.insert(0, str(args.stac.resolve().parent))
    notebook = json.loads(notebook_bytes.decode("utf-8"))
    cells = notebook["cells"]

    if sys.platform == "win32":
        from ctypes import WinDLL

        # The SciPy 1.3.0 wheel stores native dependencies outside the importer path.
        libraries = Path(find_spec("scipy").origin).parent / "extra-dll"
        for dll in sorted(
            libraries.glob("*.dll"),
            key=lambda path: not path.name.startswith(("libopenblas", "msvcp")),
        ):
            WinDLL(str(dll))

    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    def close_shown_figures():
        plt.close("all")

    plt.show = close_shown_figures
    # The notebook uses ../data and writes its original CSV in the working directory.
    work_dir = data_root.parent / ("legacy-notebook-" + output.name)
    work_dir.mkdir(exist_ok=True)
    os.chdir(str(work_dir))
    scope = {"__name__": "__main__"}
    identities = []
    predictions = {}
    isolation_scores = {}
    for index, cell in enumerate(cells):
        if cell["cell_type"] != "code" or index == 8:
            # Cell 8 sets Jupyter's inline plotting format. Agg handles figures here.
            continue
        print("Running notebook cell {}".format(index), flush=True)
        source = "".join(cell["source"])
        if index == 15 and latency_output:
            source = source.replace(KEEP_RAW_SAMPLE, "    latency_raw_samples = df_samples_test.copy()\n" + KEEP_RAW_SAMPLE, 1)
        if index == 15 and curve_output:
            source = instrument_preprocessing(source, scope)
        exec(compile(source, "benchmark2.ipynb:cell-{}".format(index), "exec"), scope)
        if index == 6:
            add_stac_compatibility(scope["stac"])
        if index == 13:
            original_score = scope["train_test_calc_scores"]
            original_metric = scope["precision_recall_fscore_support"]

            def score_and_record(*score_args):
                relative = (work_dir / scope["instance_path"]).resolve().relative_to(data_root)
                path = relative.as_posix()
                model_order = iter(scope["clfs"])

                def record_predictions(y_true, y_pred, **kwargs):
                    predictions[path, next(model_order)] = list(zip(y_true, y_pred))
                    return original_metric(y_true, y_pred, **kwargs)

                scope["precision_recall_fscore_support"] = record_predictions
                scores = original_score(*score_args)
                # The notebook has already fitted the model and made its
                # timed predictions. Export a signed margin for ROC analysis.
                forest = scope["clfs"]["Isolation Forest"]
                isolation_scores[path] = -forest.decision_function(score_args[2]) / abs(forest.offset_)
                if latency_output or curve_output:
                    labels, predicted = zip(*predictions[path, "Isolation Forest"])
                    if latency_output:
                        latency_rows.extend(notebook_latencies(scope, forest, score_args[2], predicted, path))
                    if curve_output:
                        curve_rows.extend(notebook_curve(scope, forest, "Vargas Isolation Forest", path, labels, predicted))
                identities.extend([path] * len(scope["clfs"]))
                return scores

            scope["train_test_calc_scores"] = score_and_record
    plt.close("all")

    import numpy
    import pandas
    import scipy
    import sklearn
    import tsfresh

    scores = scope["scores"]
    scores.insert(0, "instance_path", identities)
    scores.to_csv(str(output / "scores_by_instance.csv"), index=False)
    mean_f1 = expected_f1(cells[24])
    sd_f1 = expected_f1(cells[25])
    if set(mean_f1) != set(sd_f1) or set(mean_f1) != set(scope["clfs"]):
        raise ValueError("Could not read the six saved reference rows")
    models = {}
    for name, rows in scores.groupby("CLASSIFIER"):
        f1 = rows["F1"]
        models[name] = {
            "scored_instances": int(f1.count()),
            "f1_mean": float(f1.mean()),
            "f1_sample_sd": float(f1.std()),
            "expected_f1_mean": float(mean_f1[name]),
            "expected_f1_sample_sd": float(sd_f1[name]),
            "matches_to_six_decimals": (
                format(f1.mean(), ".6f") == mean_f1[name]
                and format(f1.std(), ".6f") == sd_f1[name]
            ),
        }
    reference = reference_predictions(cells[15], scope["clfs"])
    if set(reference) != set(predictions):
        raise ValueError("The replay did not produce predictions for all reference runs")
    window_rows = []
    for (path, name), expected_windows in reference.items():
        windows = predictions[path, name]
        if len(windows) != len(expected_windows):
            raise ValueError("The replay and saved plots differ in window count")
        for index, ((actual, predicted), (expected_actual, expected_prediction)) in enumerate(
            zip(windows, expected_windows)
        ):
            window_rows.append({
                "instance_path": path,
                "classifier": name,
                "sample": index,
                "actual": actual,
                "predicted": predicted,
                "expected_actual": expected_actual,
                "expected_prediction": expected_prediction,
            })
    windows = pandas.DataFrame(window_rows)
    windows.to_csv(str(output / "predictions_by_window.csv"), index=False)
    isolation = windows.loc[windows["classifier"] == "Isolation Forest"].copy()
    isolation["score"] = [
        isolation_scores[path][sample]
        for path, sample in zip(isolation["instance_path"], isolation["sample"])
    ]
    if not numpy.isfinite(isolation["score"]).all() or not (
        (isolation["score"] > 0) == (isolation["predicted"] == -1)
    ).all():
        raise ValueError("Isolation Forest margins disagree with the replay decisions")
    isolation.to_csv(str(output / "isolation_forest_scores.csv"), index=False)
    labels_match = bool((windows["actual"] == windows["expected_actual"]).all())
    window_match = windows["predicted"] == windows["expected_prediction"]
    for name in models:
        models[name]["mismatched_window_predictions"] = int(
            ((windows["classifier"] == name) & ~window_match).sum()
        )
    expected_friedman = float(notebook_output(cells[28], "stdout").split()[-1])
    expected_holm = re.findall(
        r"(?m)^([^\n:]+):[^\S\n]*\n\s+p_values: ([^\n]+)\n\s+adj_p_values: ([^\n]+)",
        notebook_output(cells[30], "stdout"),
    )
    holm = {
        pair: {"raw_p_value": float(raw), "adjusted_p_value": float(adjusted)}
        for pair, raw, adjusted in zip(scope["comp"], scope["p_values"], scope["adj_p_values"])
    }
    stats_match = math.isclose(scope["p_value"], expected_friedman, abs_tol=1e-14)
    stats_match = stats_match and list(holm) == [pair for pair, _, _ in expected_holm]
    stats_match = stats_match and all(
        math.isclose(holm[pair]["raw_p_value"], float(raw), abs_tol=1e-14)
        and math.isclose(holm[pair]["adjusted_p_value"], float(adjusted), abs_tol=1e-14)
        for pair, raw, adjusted in expected_holm
    )
    paths = [(work_dir / path).resolve() for path in scope["real_instances"]["instance_path"]]
    expected_counts = [int(count) for count in re.findall(
        r"instances: (\d+)", notebook_output(cells[18], "stdout")
    )]
    counts = [scope["used_instances"], scope["ignored_instances"]]
    expected_features = ast.literal_eval(notebook_output(cells[19], "stdout").split(": ", 1)[1])
    features = list(scope["df_fc_p"])
    feature_match = features == expected_features
    matched = counts == expected_counts and all(
        row["matches_to_six_decimals"] for row in models.values()
    )
    summary = {
        "source_commit": config["commit"],
        "notebook_sha256": config["notebook"]["sha256"],
        "dataset_sha256": fingerprint_data(data_root, paths),
        "stac_sha256": STAC_SHA256,
        "environment": {
            "platform": platform.system() + " " + platform.machine(),
            "python": platform.python_version(),
            "numpy": numpy.__version__,
            "pandas": pandas.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "tsfresh": tsfresh.__version__,
        },
        "used_instances": counts[0],
        "ignored_instances": counts[1],
        "feature_calculators": features,
        "matches_notebook_feature_calculators": feature_match,
        "models": models,
        "matches_notebook_f1_summaries": matched,
        "matches_notebook_window_labels": labels_match,
        "window_prediction_count": len(windows),
        "mismatched_window_predictions": int((~window_match).sum()),
        "friedman_p_value": float(scope["p_value"]),
        "expected_friedman_p_value": expected_friedman,
        "holm_test": holm,
        "matches_notebook_statistical_tests": stats_match,
    }
    content = json.dumps(summary, indent=2, allow_nan=False)
    (output / "summary.json").write_text(content + "\n", encoding="utf-8")
    if latency_output:
        write_notebook_latencies(latency_output, latency_rows)
    if curve_output:
        write_notebook_curve(curve_output, curve_rows)
    print(content)
    return 0 if matched and feature_match and stats_match and labels_match and window_match.all() else 1


if __name__ == "__main__":
    sys.exit(main())
