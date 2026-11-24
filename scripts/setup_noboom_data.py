#!/usr/bin/env python3
"""Download, extract, and verify the exact NoBOOM project subset.

AI assistance: OpenAI Codex generated the initial implementation on
November 23, 2026.
"""

from __future__ import annotations

import argparse
import json
import shutil
import urllib.request
from pathlib import Path

from process_sentinel.data import (
    build_split_manifest,
    extract_dataset,
    load_split_manifest,
    sha256_file,
)


DATASET = "batch_dist_ternary_1_butanol_2_propanol_water"
DOWNLOAD_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "faebs94/noboom-anomaly-detection-in-chemical-processes?datasetVersionNumber=1"
)
SHA256 = "812153A4EF49CF84CC27581D904CC85AD7FCAD1ECB222E16CE91B605E143B40F"


def _download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    if partial.exists():
        partial.unlink()
    request = urllib.request.Request(url, headers={"User-Agent": "ProcessSentinel/0.1"})
    try:
        with urllib.request.urlopen(request) as response, partial.open("wb") as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)
        digest = sha256_file(partial)
        if digest != SHA256:
            raise ValueError(f"Downloaded checksum mismatch: expected {SHA256}, got {digest}")
        partial.replace(destination)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


def _verify_dataset(target: Path, manifest_path: Path) -> dict:
    manifest = load_split_manifest(manifest_path)
    policy = manifest["policy"]
    rebuilt = build_split_manifest(
        target,
        seed=int(manifest["seed"]),
        target_label=manifest["target_label"],
        validation_fraction=float(policy["validation_fraction"]),
        calibration_fraction=float(policy["calibration_fraction"]),
        locked_fraction=float(policy["locked_fraction"]),
    )
    if rebuilt["source_fingerprint_sha256"] != manifest["source_fingerprint_sha256"]:
        raise ValueError("Extracted data does not match the committed source fingerprint")
    if rebuilt["partitions"] != manifest["partitions"]:
        raise ValueError("Rebuilt partitions do not match the committed split manifest")
    return {
        "dataset_fingerprint_sha256": rebuilt["source_fingerprint_sha256"],
        "runs": sum(row["runs"] for row in rebuilt["statistics"].values()),
        "rows": sum(row["rows"] for row in rebuilt["statistics"].values()),
        "split_manifest_verified": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", type=Path, default=Path("data/raw/noboom-v1.0.0.zip")
    )
    parser.add_argument(
        "--destination-root", type=Path, default=Path("data/raw/noboom-v1.0.0")
    )
    parser.add_argument(
        "--manifest", type=Path, default=Path("configs/splits/bpw_v1.json")
    )
    parser.add_argument("--force-download", action="store_true")
    args = parser.parse_args()

    archive = args.archive.resolve()
    if archive.exists() and sha256_file(archive) != SHA256:
        if not args.force_download:
            raise ValueError(
                "Existing archive has the wrong checksum; rerun with --force-download"
            )
        archive.unlink()
    if not archive.exists():
        _download(DOWNLOAD_URL, archive)

    target = (args.destination_root.resolve() / DATASET).resolve()
    extraction = None
    if not target.exists() or not any(target.iterdir()):
        extraction = extract_dataset(
            archive, args.destination_root, DATASET, expected_sha256=SHA256
        )
    verification = _verify_dataset(target, args.manifest.resolve())
    print(
        json.dumps(
            {
                "archive": str(archive),
                "archive_sha256": sha256_file(archive),
                "dataset": str(target),
                "extracted_now": extraction is not None,
                **verification,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
