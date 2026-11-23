"""Tests for checksum validation and bounded NoBOOM extraction.

AI assistance: OpenAI Codex generated these tests on November 22, 2026. The
student review status is pending a guided code walkthrough and sign-off before
submission.
"""

from pathlib import Path
from zipfile import ZipFile

import pytest

from process_sentinel.data import extract_dataset, sha256_file


def test_extracts_only_requested_dataset(tmp_path: Path) -> None:
    archive_path = tmp_path / "release.zip"
    with ZipFile(archive_path, "w") as archive:
        archive.writestr("noboom/selected/operating_point_001/run.csv", "x\n1\n")
        archive.writestr("noboom/other/operating_point_001/run.csv", "x\n2\n")

    destination = tmp_path / "raw"
    result = extract_dataset(
        archive_path,
        destination,
        "selected",
        sha256_file(archive_path),
    )

    assert result["extracted_files"] == 1
    assert (destination / "selected" / "operating_point_001" / "run.csv").is_file()
    assert not (destination / "other").exists()


def test_rejects_checksum_mismatch(tmp_path: Path) -> None:
    archive_path = tmp_path / "release.zip"
    with ZipFile(archive_path, "w") as archive:
        archive.writestr("noboom/selected/run.csv", "x\n1\n")

    with pytest.raises(ValueError, match="checksum mismatch"):
        extract_dataset(archive_path, tmp_path / "raw", "selected", "0" * 64)


def test_rejects_archive_path_traversal(tmp_path: Path) -> None:
    archive_path = tmp_path / "release.zip"
    with ZipFile(archive_path, "w") as archive:
        archive.writestr("noboom/selected/../escape.txt", "unsafe")

    with pytest.raises(ValueError, match="Unsafe archive entry"):
        extract_dataset(archive_path, tmp_path / "raw", "selected")
