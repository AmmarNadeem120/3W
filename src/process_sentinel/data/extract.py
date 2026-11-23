"""Safely extract one dataset from the NoBOOM release archive.

AI assistance: OpenAI Codex generated the initial implementation on
November 22, 2026. The student reviewed the archive-boundary checks and must
update the expected checksum when selecting a different dataset release.
"""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path, PurePosixPath
from typing import Any
from zipfile import ZipFile


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Return the uppercase SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest().upper()


def extract_dataset(
    archive_path: Path,
    destination_root: Path,
    dataset: str,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Extract exactly one NoBOOM dataset with path-traversal protection."""
    archive_path = archive_path.resolve()
    destination_root = destination_root.resolve()
    digest = sha256_file(archive_path)
    if expected_sha256 and digest != expected_sha256.upper():
        raise ValueError(
            f"Archive checksum mismatch: expected {expected_sha256.upper()}, got {digest}"
        )

    target = (destination_root / dataset).resolve()
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"Refusing to overwrite extracted dataset: {target}")
    target.mkdir(parents=True, exist_ok=True)
    prefix = f"noboom/{dataset}/"
    extracted_files = 0
    extracted_bytes = 0

    with ZipFile(archive_path) as archive:
        entries = [
            entry
            for entry in archive.infolist()
            if entry.filename.startswith(prefix) and not entry.is_dir()
        ]
        if not entries:
            raise ValueError(f"Dataset {dataset!r} was not found in {archive_path}")

        for entry in entries:
            relative = PurePosixPath(entry.filename.removeprefix(prefix))
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Unsafe archive entry: {entry.filename}")
            destination = (target / Path(*relative.parts)).resolve()
            if not destination.is_relative_to(target):
                raise ValueError(f"Archive entry escapes destination: {entry.filename}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(entry) as source, destination.open("wb") as output:
                shutil.copyfileobj(source, output)
            extracted_files += 1
            extracted_bytes += entry.file_size

    return {
        "archive": str(archive_path),
        "archive_sha256": digest,
        "dataset": dataset,
        "destination": str(target),
        "extracted_files": extracted_files,
        "extracted_bytes": extracted_bytes,
    }
