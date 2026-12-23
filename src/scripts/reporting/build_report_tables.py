"""Build the 3W report tables from committed results without refitting models."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from itertools import product
from math import isclose
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "docs/results"
VALIDATION = ROOT / "docs/validation/results"
TARGET = ROOT / "docs/report_tables.tex"
BASELINES = (
    ("Vargas Isolation Forest", "Vargas Isolation Forest"),
    ("Fernandes LOF", "Fernandes LOF"),
    ("Cross-sensor ridge", "Screened cross-sensor"),
)
PROTOCOLS = ("original", "separated")
EVENTS = (
    ("1", "Abrupt increase of basic sediment and water"),
    ("2", "Spurious downhole safety valve closure"),
    ("5", "Rapid productivity loss"),
    ("6", "Quick restriction in production choke"),
    ("7", "Scaling in production choke"),
    ("8", "Hydrate in production line"),
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def percent(value):
    return f"{100 * value:.2f}" + r"\%"


def score_row(label, correct, faults, alarms, *, emphasize=False):
    require(correct == 216 + faults - alarms, f"Inconsistent accuracy for {label}")
    values = [correct, percent(correct / 432), faults, alarms]
    if emphasize:
        for index in (0, 1, 3):
            values[index] = r"\textbf{" + str(values[index]) + "}"
    return (label, *values)


def count(rows):
    return (
        sum(actual == predicted for actual, predicted in rows),
        rows.count((-1, -1)),
        rows.count((1, -1)),
    )


def matched_results():
    """Check all six runs use the same labeled windows before comparing counts."""
    runs = defaultdict(dict)
    flags = {}
    path = VALIDATION / "sampler_overlap/predictions.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            run = (row["model"], row["fit"])
            key = (row["instance_path"], int(row["sample"]))
            decision = (int(row["actual"]), int(row["predicted"]))
            shared = int(row["original_shared_readings"])
            require(key not in runs[run] and set(decision) <= {-1, 1}, f"Invalid row: {row}")
            require(flags.setdefault(key, shared) == shared, f"Overlap flags disagree: {key}")
            runs[run][key] = decision

    require(set(runs) == set(product((name for name, _ in BASELINES), PROTOCOLS)), "Wrong runs")
    reference = {key: pair[0] for key, pair in next(iter(runs.values())).items()}
    groups = Counter((path, actual) for (path, _), actual in reference.items())
    require(len(reference) == 432 and len(groups) == 72 and set(groups.values()) == {6}, "Wrong cohort")
    affected = {key: shared for key, shared in flags.items() if shared}
    require(len(affected) == 16 and max(affected.values()) == 107, "Wrong overlap counts")
    require(len({key[0] for key in affected}) == 13, "Wrong overlap recording count")
    require(all(reference[key] == 1 for key in affected), "Fault window shares fitting rows")

    saved = read_json(VALIDATION / "sampler_overlap/summary.json")
    for (model, protocol), decisions in runs.items():
        labels = {key: pair[0] for key, pair in decisions.items()}
        require(labels == reference, f"Unmatched window labels: {model}, {protocol}")
        row = saved[model][protocol]
        correct, tp, fp = count(list(decisions.values()))
        require((correct, tp, fp) == (row["correct"], row["faults_caught"], row["false_alarms"]),
                f"Saved summary differs from decisions: {model}, {protocol}")
        expected_rates = {
            "mean_micro_f1": correct / 432,
            "fault_precision": tp / (tp + fp) if tp + fp else 0.0,
            "fault_recall": tp / 216,
            "false_positive_rate": fp / 216,
            "fault_f1": 2 * tp / (tp + fp + 216),
        }
        require(all(isclose(row[key], value, abs_tol=1e-12) for key, value in expected_rates.items()),
                f"Saved rates differ from decisions: {model}, {protocol}")
    return runs, reference, saved


def document_tables():
    runs, reference, matched = matched_results()
    simulation = read_json(VALIDATION / "ensemble_overlap/validation_policy.json")
    ensemble = read_json(VALIDATION / "ensemble_overlap/test_summary.json")["results"]
    cuda = read_json(RESULTS / "3w_cuda_training.json")["models"]
    legacy = read_json(RESULTS / "3w_benchmark2_legacy.json")["models"]
    screen = read_json(RESULTS / "3w_main_validation.json")
    ablation = read_json(RESULTS / "3w_final_flagship_ablation.json")
    weights = read_json(RESULTS / "3w_relationship_weight_audit.json")
    dynamics = read_json(RESULTS / "3w_sensor_dynamics.json")
    changes = read_json(RESULTS / "3w_borderline_alarm_screening.json")["temporal_changes"]
    timing = read_json(RESULTS / "3w_prediction_latency.json")["median_ms_per_prediction"]
    screened = "Cross-sensor ridge"

    main, rates, by_event = [], [], []
    for protocol, label in zip(PROTOCOLS, ("Published fitting windows", "Fitting windows without overlap"), strict=True):
        heading = rf"\multicolumn{{5}}{{@{{}}l}}{{\textit{{{label}}}}} \\"
        main.append(heading)
        rates.append(heading)
        for model, name in BASELINES:
            row = matched[model][protocol]
            main.append(score_row(name, row["correct"], row["faults_caught"], row["false_alarms"], emphasize=model == screened))
            rates.append((name, *(percent(row[key]) for key in ("fault_precision", "fault_recall", "false_positive_rate", "fault_f1"))))
        if protocol == "original":
            main.append(r"\addlinespace")
            rates.append(r"\addlinespace")

    for event, _ in EVENTS:
        keys = [key for key in reference if key[0].split("/", 1)[0] == event]
        submitted = [count([runs[model, "original"][key] for key in keys])[1:] for model, _ in BASELINES]
        by_event.append((event, len(keys) // 12, len(keys) // 2, *(f"{tp} / {fp}" for tp, fp in submitted)))

    def ensemble_row(protocol, variant, label):
        c = ensemble[protocol][variant]["confusion"]
        return score_row(label, c["true_positive"] + c["true_negative"], c["true_positive"], c["false_positive"])

    neural = []
    for key, label in (("pca", "PCA reconstruction"), ("autoencoder", "Denoising autoencoder"),
                       ("lstm", "Stacked LSTM"), ("transformer", "Causal Transformer")):
        row = cuda[key]
        neural.append(score_row(label, round(432 * row["micro_f1"]), row["faults_caught"], row["false_alarms"]))
    neural.extend(ensemble_row("original", variant, label) for variant, label in (
        ("default", "Log-average ensemble, default"), ("validation_selected", "Log-average ensemble, tuned"),
    ))

    cohort = Counter(path.split("/", 1)[0] for path in {key[0] for key in reference})
    replay = [(name, percent(row["f1_mean"]), f"{100 * row['f1_sample_sd']:.2f}", row["mismatched_window_predictions"])
              for name, row in legacy.items()]
    weight_rows = []
    for label, data in (
        ("Forecast (PCA fixed)", weights["forecast_audit"]),
        ("Relationship off", [weights["relationship_audit"]["off"]]),
        ("PCA relationship", weights["relationship_audit"]["pca"]),
        ("Ridge relationship", weights["relationship_audit"]["cross_sensor_ridge"]),
    ):
        weight_rows.extend((label, percent(r["weight"]), r["correct"], r["faults_caught"], r["false_alarms"]) for r in data)
    screen_rows = [(f"{r['band_log']:.3f}", f"{r['shift_ratio']:.2f}", r["correct"], r["faults"], r["false_alarms"])
                   for r in screen["validation"]["screen_sweep"]]

    revision_rows = []
    for label, data in (
        ("Initial full-window model", dynamics["fixed_fusion"]["models"]["Sensor-dynamics detector"]),
        ("Revision 1: short-window model", dynamics["short_window"]["models"]["Sensor-dynamics detector"]),
        ("Revision 2: add screening", changes["models"]["Short-window detector with borderline alarm screening"]),
        ("Final full-window screened detector", screen["models"]["Frozen main model"]),
    ):
        c = data["pooled_fault_metrics"]["confusion"]
        revision_rows.append(score_row(label, c["true_positive"] + c["true_negative"], c["true_positive"], c["false_positive"]))

    ablation_rows = []
    registry = set()
    for row in ablation["variants"]:
        key = tuple(row[name] for name in ("recent", "forecast", "relationship", "screened"))
        require(key not in registry and row["correct"] == 216 + row["caught"] - row["falseAlarms"], "Invalid ablation variant")
        registry.add(key)
        recent, forecast, relationship, screened_variant = key
        values = (
            "on" if recent else "off", "on" if forecast else "off",
            {"none": "none", "pca": "PCA", "cross_sensor": "ridge"}[relationship],
            "on" if screened_variant else "off", row["correct"], row["caught"], row["falseAlarms"],
        )
        if all(row[k] == v for k, v in ablation["flagship"].items()):
            baseline = matched[screened]["original"]
            require((row["correct"], row["caught"], row["falseAlarms"]) ==
                    (baseline["correct"], baseline["faults_caught"], baseline["false_alarms"]), "Ablation control differs")
            values = tuple(r"\textbf{" + str(value) + "}" for value in values)
        ablation_rows.append(values)
    require(registry == set(product((False, True), (False, True), ("none", "pca", "cross_sensor"), (False, True))),
            "Incomplete ablation grid")

    return {
        "MainRows": main, "NeuralRows": neural, "ReplayRows": replay,
        "CohortRows": [(event, label, cohort[event], simulation["eligible_by_event_code"].get(event, 0)) for event, label in EVENTS],
        "EnsembleRows": [ensemble_row(p, v, f"{name}, {label}")
                         for p, name in zip(PROTOCOLS, ("Published fit", "Separated fit"), strict=True)
                         for v, label in (("default", "default"), ("validation_selected", "tuned"))],
        "TimingRows": [(name, f"{ms:.2f}") for name, ms in sorted(timing.items(), key=lambda pair: pair[1])],
        "WeightRows": weight_rows, "ScreenRows": screen_rows, "RevisionRows": revision_rows,
        "AblationRows": ablation_rows, "RateRows": rates, "EventRows": by_event,
    }


def render(tables):
    lines = ["% Generated by src/scripts/reporting/build_report_tables.py; do not edit."]
    for name, rows in tables.items():
        lines.append(rf"\newcommand{{\{name}}}{{%")
        for row in rows:
            lines.append(row if isinstance(row, str) else " & ".join(map(str, row)) + r" \\")
        lines.append("}")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify existing tables without replacing them")
    args = parser.parse_args()
    text = render(document_tables())
    if args.check:
        if not TARGET.is_file() or TARGET.read_text(encoding="utf-8") != text:
            parser.error("saved report tables do not match the verified evidence")
        print("Verified 432 matched windows across six runs and all generated report tables.")
    else:
        TARGET.write_text(text, encoding="utf-8", newline="\n")
        print(f"Wrote {TARGET.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
