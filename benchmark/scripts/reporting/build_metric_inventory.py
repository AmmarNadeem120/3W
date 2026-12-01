"""Compile existing full-cohort 3W experiments with consistent metric definitions."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from process_sentinel.three_w.benchmark2_comparison import (
    CONTROL, DAE_MODEL, FULL_ENSEMBLE, LSTM, PCA_MODEL, TRANSFORMER,
)
from process_sentinel.three_w.detection_evaluation import instance_metrics, summarize_models


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def metric_table(rows, *, full_cohort):
    """Render the same classification measures for every detector in a cohort."""
    columns = "Detector | Micro-F1 | Fault precision | Fault recall | Fault F1 | FPR | TP / FP / FN / TN"
    alignment = "--- | ---: | ---: | ---: | ---: | ---: | ---:"
    extras = ("episodes_caught", "caught_on_first_sampled_fault_window", "median_delay_seconds_among_caught")
    if full_cohort:
        columns += " | Episodes caught | First sampled | Median delay (s)"
        alignment += " | ---: | ---: | ---:"
    yield f"| {columns} |"
    yield f"| {alignment} |"
    for row in rows:
        model = row["model"].replace("|", "\\|")
        values = [model, *(
            f"{row[key]:.2%}" for key in
            ("paper_mean_micro_f1", "fault_precision", "fault_recall", "fault_f1", "false_positive_rate")
        )]
        values.append(" / ".join(str(row[key]) for key in (
            "true_positive", "false_positive", "false_negative", "true_negative",
        )))
        if full_cohort:
            values.extend("—" if pd.isna(row[key]) else f"{row[key]:g}" for key in extras)
        if model == "Short-window detector with borderline alarm screening" or model.startswith("Screened cross-sensor ridge"):
            values = [f"**{value}**" for value in values]
        yield "| " + " | ".join(values) + " |"


def write_metric_tables(inventory):
    lines = [
        "# Metrics for retained 3W benchmark runs", "",
        "The full-cohort tables cover the same 432 real test windows across 36 recordings. "
        "Each row is a model in a named experiment. Controls repeat where they were measured "
        "with that study. The flagship uses a fixed screened cross-sensor ridge configuration.", "",
        "Micro-F1 averages the paper's per-recording micro-F1. Fault precision, recall, F1, "
        "and false-positive rate (FPR) pool all the windows in the stated cohort. TP and FN "
        "count fault windows. FP and TN count normal windows. First sampled counts recordings "
        "that alarmed on the first sampled fault. Median delay is computed among recordings "
        "with a detected fault.", "",
        "[Full CSV with dispersion and per-recording summary measures](3w_all_model_metrics.csv)"
        " · [Metric definitions](3w_comprehensive_audit.md#full-cohort-results-and-metric-definitions)", "",
        "## Full Benchmark 2 results", "",
    ]
    flagship = inventory.loc[
        (inventory["experiment"] == "Project GPU fits")
        & (inventory["model"] == "Full-window screened cross-sensor ridge")
    ]
    lines += ["### Flagship", "", *metric_table(flagship.to_dict("records"), full_cohort=True), ""]
    lines += ["### Alarm reliability by recording and event type", "",
              "A recording counts as detected without a false alarm when at least one of its six sampled "
              "fault windows raised an alarm and all six sampled normal windows stayed clear. Macro event recall "
              "averages the six event-specific recall rates equally. These measures use the annotated windows only.", "",
              "| Run | Detector | Detected without false alarm / 36 | Average recall across event types |",
              "| --- | --- | ---: | ---: |"]
    for row in inventory.dropna(subset=["macro_event_recall"]).to_dict("records"):
        lines.append(f"| {row['experiment']} | {row['model']} | {int(row['detected_without_false_alarm'])} "
                     f"| {row['macro_event_recall']:.2%} |")
    lines.append("")
    standalone = inventory.loc[
        (inventory["experiment"] == "Original neural comparison")
        & inventory["model"].isin((LSTM, TRANSFORMER, PCA_MODEL, DAE_MODEL))
    ].to_dict("records")
    lines += [
        "### Standalone architecture comparison", "",
        "Each candidate shares the same recordings, nominal fit windows, labels, "
        "and test windows. [Experimental controls](3w_benchmark2_comparison.md#experimental-controls)", "",
        *metric_table(standalone, full_cohort=True), "",
        "Mean micro-precision and micro-recall equal mean micro-F1 on this single-label task. "
        "The sample SD below is the same for all three micro measures.", "",
        "| Detector | Micro-F1 sample SD (percentage points) | Recordings with a false alarm / 36 |",
        "| --- | ---: | ---: |",
    ]
    for row in standalone:
        lines.append(
            f"| {row['model']} | {100 * row['paper_micro_f1_sd']:.2f} | "
            f"{row['recordings_with_false_alarm']:g} |"
        )
    lines.append("")
    for experiment, rows in inventory.groupby("experiment", sort=False):
        lines += [f"### {experiment}", "", *metric_table(rows.to_dict("records"), full_cohort=True), ""]

    comparison = read("research/results/3w_operating_points.json")
    subset = [
        ("Vargas Isolation Forest, original cutoff", comparison["published_test_operating_point"]),
        ("Four-model ensemble, original cutoff", comparison["four_model_cutoff_check"]["default"]["test"]),
        ("Four-model ensemble, validation-selected cutoff", comparison["four_model_cutoff_check"]["calibrated"]["test"]),
        ("Screened cross-sensor ridge, frozen", comparison["flagship_on_same_test_windows"]),
    ]
    for policy, run in comparison["budgets"].items():
        budget = {"5_percent_target": "5% validation budget", "published_control_validation_rate": "control's validation budget"}[policy]
        subset.extend((f"{name.replace('isolation_score', 'Recalibrated Isolation Forest')} ({budget})", scores)
                      for name, scores in run["test"].items())
    rows = [
        {"model": name, "paper_mean_micro_f1": result["micro_f1"], **result, **result["confusion"]}
        for name, result in subset
    ]
    lines += [
        "## Cutoff experiment on 108 test windows", "",
        "These results use nine recordings from the five designated test wells, with 54 normal and "
        "54 fault windows. Cutoff selection used three other wells. The per-recording model fits follow "
        "the original protocol. [Cutoff study](3w_operating_points.md#validation-only-threshold-study)", "",
        *metric_table(rows, full_cohort=False), "",
        "## Published reference", "",
        "Fernandes et al. reported 87.04% mean micro-F1. The Fernandes replay row uses local window "
        "decisions from the authors' notebook, checked against all 36 published recording scores. "
        "[Replay and scope](3w_borderline_alarm_screening.md#simulation-and-real-comparison)",
    ]
    Path("research/results/3w_all_model_metrics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    groups = {
        "PCA replacement": read("research/results/3w_pca_replacement.json")["evaluation"]["models"],
        "Screened ridge ablation and refinements": read("research/results/3w_screen_refinement.json")["models"],
        "CUDA training": {"Stacked LSTM trained on CUDA": read("research/results/3w_lstm_cuda.json")["metrics"]},
        "Flagship factorial ablation": read("research/results/3w_flagship_ablation.json")["models"],
    }
    for key, run in read("research/results/3w_sensor_dynamics.json").items():
        if "models" in run:
            groups[f"Sensor dynamics, {key}"] = run["models"]
    for key, run in read("research/results/3w_short_window_followup.json").items():
        groups[f"Short-window refinement, {key}"] = run["models"]
    for key, run in read("research/results/3w_borderline_alarm_screening.json").items():
        groups[f"Screening investigation, {key}"] = run["models"]

    legacy = pd.read_csv("runs/3w-benchmark2-legacy/predictions_by_window.csv")
    main_windows = pd.read_csv("runs/3w-main-model-cuda/predictions_by_window.csv")
    metadata = main_windows.loc[main_windows["model"].eq("Published Isolation Forest"), [
        "instance_path", "sample", "well", "seconds_after_fault_onset",
    ]]
    neural = pd.read_csv("runs/3w-benchmark2-comparison/predictions_by_window.csv")
    # Older saved runs also included an exploratory two-model reconstruction blend.
    neural = neural.loc[neural["model"].isin((CONTROL, PCA_MODEL, DAE_MODEL, LSTM, TRANSFORMER, FULL_ENSEMBLE))].merge(
        metadata, on=["instance_path", "sample"], validate="many_to_one",
    )
    if len(neural) != 2592:
        raise ValueError("Expected six model results on each original comparison window")
    groups["Original neural comparison"] = summarize_models(instance_metrics(neural), neural)
    original = legacy.rename(columns={"classifier": "model"}).merge(
        metadata, on=["instance_path", "sample"], validate="many_to_one",
    )
    if len(original) != 2592 or not original["predicted"].eq(original["expected_prediction"]).all():
        raise ValueError("Exact legacy predictions did not match the published notebook")
    groups["Vargas exact replay"] = summarize_models(instance_metrics(original), original)
    fernandes = pd.read_csv("research/results/3w_fernandes_lof_predictions.csv").merge(
        metadata, on=["instance_path", "sample"], validate="one_to_one",
    )
    groups["Fernandes notebook replay"] = summarize_models(instance_metrics(fernandes), fernandes)
    gpu = read("research/results/3w_cuda_training.json")
    names = {"pca": PCA_MODEL, "autoencoder": DAE_MODEL, "transformer": TRANSFORMER, "lstm": LSTM,
             "ensemble": FULL_ENSEMBLE, "flagship": "Full-window screened cross-sensor ridge"}
    template = main_windows.loc[main_windows["model"].eq(CONTROL)].sort_values(["instance_path", "sample"])
    if list(zip(template.instance_path, template["sample"])) != [
        (path, sample) for path in gpu["recordings"] for sample in range(12)
    ]:
        raise ValueError("GPU evidence differs from the benchmark recording order")
    gpu_rows = pd.concat([template.assign(model=names[key], predicted=[-1 if bit == "1" else 1 for bit in item["decisions"]])
                          for key, item in gpu["models"].items()])
    groups["Project GPU fits"] = summarize_models(instance_metrics(gpu_rows), gpu_rows)

    inventory = []
    for experiment, models in groups.items():
        for name, model in models.items():
            instances = model["instances"]
            pooled = model["pooled_fault_metrics"]
            confusion = pooled["confusion"]
            if instances != 36 or sum(confusion.values()) != 432:
                raise ValueError(f"Unexpected test cohort for {experiment} / {name}")
            inventory.append({
                "experiment": experiment, "model": name,
                "paper_mean_micro_precision": model["paper_mean"]["paper_precision"],
                "paper_mean_micro_recall": model["paper_mean"]["paper_recall"],
                "paper_mean_micro_f1": model["paper_mean"]["paper_f1"],
                "paper_micro_precision_sd": model["paper_sample_sd"]["paper_precision"],
                "paper_micro_recall_sd": model["paper_sample_sd"]["paper_recall"],
                "paper_micro_f1_sd": model["paper_sample_sd"]["paper_f1"],
                "fault_precision": pooled["fault_precision"], "fault_recall": pooled["fault_recall"],
                "fault_f1": pooled["fault_f1"], "false_positive_rate": pooled["false_positive_rate"],
                **confusion,
                "recordings": instances,
                "episodes_caught": model["events_detected"],
                "detected_without_false_alarm": model.get("detected_without_false_alarm"),
                "macro_event_recall": model.get("macro_event_recall"),
                "caught_on_first_sampled_fault_window": model["events_detected_at_first_sampled_fault_window"],
                "recordings_with_false_alarm": model["events_with_false_alarm"],
                "median_delay_seconds_among_caught": model["median_first_detected_window_delay_seconds"],
            })
    frame = pd.DataFrame(inventory)
    frame.to_csv("research/results/3w_all_model_metrics.csv", index=False)
    write_metric_tables(frame)
    print(f"Compiled {len(frame)} verified full-cohort model/experiment rows")


if __name__ == "__main__":
    main()

# AI assistance: OpenAI Codex contributed to this file. See ATTRIBUTION.md.
