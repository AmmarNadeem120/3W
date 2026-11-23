#!/usr/bin/env python3
"""Write JSON and Markdown evidence for an extracted NoBOOM dataset.

AI assistance: OpenAI Codex generated this CLI wrapper on November 22, 2026.
Student review status: pending a guided code walkthrough and sign-off before
submission.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from process_sentinel.data import audit_dataset, render_markdown
from process_sentinel.data.audit import ADVANCED_LABEL_COLUMNS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("--json-out", type=Path, required=True)
    parser.add_argument("--markdown-out", type=Path, required=True)
    parser.add_argument(
        "--target-label",
        action="append",
        choices=ADVANCED_LABEL_COLUMNS,
        help="Target label used for the clean-training gate; repeat to combine labels",
    )
    args = parser.parse_args()

    target_labels = tuple(args.target_label or [ADVANCED_LABEL_COLUMNS[0]])
    report = audit_dataset(args.dataset_root, target_labels)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    args.markdown_out.write_text(
        render_markdown(report), encoding="utf-8", newline="\n"
    )

    print(
        json.dumps(
            {
                "dataset": report["dataset"],
                "feasibility_gate": report["feasibility_gate"],
                "runs": report["experiment_files"],
                "rows": report["total_rows"],
                "features": report["feature_count"],
                "json_out": str(args.json_out),
                "markdown_out": str(args.markdown_out),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
