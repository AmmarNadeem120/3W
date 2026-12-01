#!/usr/bin/env python
"""Write auditable JSON and Markdown summaries of the real 3W instances."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from process_sentinel.three_w.audit import audit_dataset, render_markdown


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data_root", type=Path)
    parser.add_argument(
        "--json-out", type=Path, default=Path("research/results/3w_data_audit.json")
    )
    parser.add_argument(
        "--markdown-out", type=Path, default=Path("research/results/3w_data_audit.md")
    )
    args = parser.parse_args()
    report = audit_dataset(args.data_root)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args.markdown_out.write_text(render_markdown(report), encoding="utf-8")
    print(f"eligible_instances={report['eligible_instances']}")
    print(f"unique_eligible_wells={report['unique_eligible_wells']}")


if __name__ == "__main__":
    main()

# AI assistance: OpenAI Codex contributed to this file. See ATTRIBUTION.md.
