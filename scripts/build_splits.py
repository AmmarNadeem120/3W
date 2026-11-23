#!/usr/bin/env python3
"""Build the immutable run-level split manifest used by experiments.

AI assistance: OpenAI Codex generated this CLI wrapper on November 23, 2026.
Student review status: pending a guided code walkthrough and sign-off before
submission.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from process_sentinel.data import build_split_manifest, write_split_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=387)
    args = parser.parse_args()

    manifest = build_split_manifest(args.dataset_root, seed=args.seed)
    write_split_manifest(manifest, args.output)
    print(json.dumps(manifest["statistics"], indent=2))
    print(f"wrote={args.output}")


if __name__ == "__main__":
    main()
