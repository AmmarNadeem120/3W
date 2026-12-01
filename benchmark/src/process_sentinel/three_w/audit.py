"""Dataset-level evidence for 3W eligibility and preprocessing decisions."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from .data import audit_instance, discover_real_fault_instances, load_instance
from .schema import NORMAL_CLASS, SENSOR_COLUMNS


def audit_dataset(root: Path) -> dict[str, Any]:
    records = discover_real_fault_instances(root)
    rows: list[dict[str, Any]] = []
    missing_values = Counter({sensor: 0 for sensor in SENSOR_COLUMNS})
    total_values = Counter({sensor: 0 for sensor in SENSOR_COLUMNS})
    all_missing_instances = Counter({sensor: 0 for sensor in SENSOR_COLUMNS})
    low_variance_instances = Counter({sensor: 0 for sensor in SENSOR_COLUMNS})
    normal_means: dict[str, list[float]] = {sensor: [] for sensor in SENSOR_COLUMNS}
    normal_scales: dict[str, list[float]] = {sensor: [] for sensor in SENSOR_COLUMNS}

    for record in records:
        frame = load_instance(record)
        item = record.serializable(root.resolve())
        item.update(audit_instance(frame, record.event_code))
        rows.append(item)
        if not item["eligible"]:
            continue
        normal = frame.loc[frame["class"] == NORMAL_CLASS, SENSOR_COLUMNS]
        for sensor in SENSOR_COLUMNS:
            values = normal[sensor].to_numpy(dtype=float, copy=False)
            finite = values[np.isfinite(values)]
            missing_values[sensor] += int(np.count_nonzero(~np.isfinite(values)))
            total_values[sensor] += int(len(values))
            if not len(finite):
                all_missing_instances[sensor] += 1
                continue
            mean = float(np.mean(finite))
            scale = float(np.std(finite))
            normal_means[sensor].append(mean)
            normal_scales[sensor].append(scale)
            if scale <= 0.01:
                low_variance_instances[sensor] += 1

    eligible = [row for row in rows if row["eligible"]]
    ineligible = [row for row in rows if not row["eligible"]]
    well_counts = Counter(row["well"] for row in eligible)
    event_counts = Counter(str(row["event_code"]) for row in eligible)

    sensor_summary = {}
    for sensor in SENSOR_COLUMNS:
        means = normal_means[sensor]
        scales = normal_scales[sensor]
        sensor_summary[sensor] = {
            "missing_values": missing_values[sensor],
            "normal_values": total_values[sensor],
            "missing_fraction": (
                missing_values[sensor] / total_values[sensor]
                if total_values[sensor]
                else 0.0
            ),
            "all_missing_instances": all_missing_instances[sensor],
            "low_variance_instances": low_variance_instances[sensor],
            "normal_mean_min": min(means) if means else None,
            "normal_mean_max": max(means) if means else None,
            "normal_scale_min": min(scales) if scales else None,
            "normal_scale_max": max(scales) if scales else None,
        }

    return {
        "candidate_instances": len(rows),
        "eligible_instances": len(eligible),
        "ineligible_instances": len(ineligible),
        "unique_eligible_wells": len(well_counts),
        "eligible_instances_by_well": dict(sorted(well_counts.items())),
        "eligible_instances_by_event": dict(sorted(event_counts.items())),
        "eligible_rows": int(sum(row["rows"] for row in eligible)),
        "sensor_summary_on_eligible_normal_periods": sensor_summary,
        "instances": rows,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# 3W Benchmark 2 Data Audit",
        "",
        "## Eligibility",
        "",
        f"- Candidate real instances: {report['candidate_instances']}",
        f"- Eligible instances: {report['eligible_instances']}",
        f"- Ineligible instances: {report['ineligible_instances']}",
        f"- Unique eligible wells: {report['unique_eligible_wells']}",
        f"- Observations in eligible instances: {report['eligible_rows']:,}",
        "",
        "## Eligible Instances by Event",
        "",
        "| Event code | Instances |",
        "|---:|---:|",
    ]
    lines.extend(
        f"| {event} | {count} |"
        for event, count in report["eligible_instances_by_event"].items()
    )
    lines.extend(
        [
            "",
            "## Eligible Instances by Well",
            "",
            "| Well | Instances |",
            "|---|---:|",
        ]
    )
    lines.extend(
        f"| {well} | {count} |"
        for well, count in report["eligible_instances_by_well"].items()
    )
    lines.extend(
        [
            "",
            "## Sensor Quality on Eligible Normal Periods",
            "",
            "| Sensor | Missing fraction | All-missing instances | Low-variance instances | Normal mean range | Normal scale range |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for sensor, values in report["sensor_summary_on_eligible_normal_periods"].items():
        mean_range = (
            f"[{values['normal_mean_min']:.4g}, {values['normal_mean_max']:.4g}]"
            if values["normal_mean_min"] is not None
            else "N/A"
        )
        scale_range = (
            f"[{values['normal_scale_min']:.4g}, {values['normal_scale_max']:.4g}]"
            if values["normal_scale_min"] is not None
            else "N/A"
        )
        lines.append(
            f"| {sensor} | {values['missing_fraction']:.4f} | "
            f"{values['all_missing_instances']} | {values['low_variance_instances']} | "
            f"{mean_range} | {scale_range} |"
        )
    lines.extend(
        [
            "",
            "The audit describes the data; it does not by itself establish that a preprocessing choice improves a model. Claim 5 requires a controlled downstream impact comparison.",
            "",
        ]
    )
    return "\n".join(lines)

# AI assistance: OpenAI Codex contributed to this file. See ATTRIBUTION.md.
