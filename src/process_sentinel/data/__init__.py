"""Dataset inspection and preprocessing utilities.

AI assistance: OpenAI Codex generated the initial module scaffold on
November 22, 2026. Student review status: pending a guided code walkthrough
and sign-off before submission.
"""

from .audit import audit_dataset, render_markdown
from .extract import extract_dataset, sha256_file
from .runs import DEFAULT_TARGET_LABEL, RunData, discover_experiment_files, load_run
from .splits import (
    build_split_manifest,
    load_split_manifest,
    partition_paths,
    write_split_manifest,
)

__all__ = [
    "DEFAULT_TARGET_LABEL",
    "RunData",
    "audit_dataset",
    "build_split_manifest",
    "discover_experiment_files",
    "extract_dataset",
    "load_run",
    "load_split_manifest",
    "partition_paths",
    "render_markdown",
    "sha256_file",
    "write_split_manifest",
]
