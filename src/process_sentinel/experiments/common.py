"""Shared artifact loading for retained development experiments."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from process_sentinel.models import (
    PCAReconstructionDetector,
    SensorZScoreDetector,
    load_autoencoder_artifact,
    load_sequence_checkpoint,
    load_temporal_checkpoint,
)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _validate_artifact(
    artifact: dict[str, Any], manifest: dict[str, Any], target_label: str
) -> None:
    if artifact.get("dataset_fingerprint_sha256") != manifest[
        "source_fingerprint_sha256"
    ]:
        raise ValueError("Model artifact and split manifest describe different data")
    if artifact.get("target_label") != target_label:
        raise ValueError("Model artifact and experiment use different target labels")


def load_completed_detectors(
    repo_root: Path,
    config: dict[str, Any],
    manifest: dict[str, Any],
    target_label: str,
    feature_names: tuple[str, ...],
    fit_runs,
) -> dict[str, dict[str, Any]]:
    """Reconstruct retained detectors and validate their dataset contracts."""
    paths = {
        name: (repo_root / relative).resolve()
        for name, relative in config["models"].items()
    }
    fit_arrays = [run.features for run in fit_runs]
    artifacts = {
        "zscore": _read_json(paths["zscore"]),
        "pca": _read_json(paths["pca"]),
        "autoencoder": _read_json(paths["autoencoder"]),
        "transformer": _read_json(paths["transformer"].with_suffix(".json")),
    }
    for artifact in artifacts.values():
        _validate_artifact(artifact, manifest, target_label)

    result = {
        "zscore": {
            "detector": SensorZScoreDetector(feature_names).fit(fit_arrays),
            "threshold": float(artifacts["zscore"]["threshold"]),
        },
        "pca": {
            "detector": PCAReconstructionDetector(
                feature_names,
                float(artifacts["pca"]["explained_variance_target"]),
            ).fit(fit_arrays),
            "threshold": float(artifacts["pca"]["threshold"]),
        },
        "autoencoder": {
            "detector": load_autoencoder_artifact(paths["autoencoder"]),
            "threshold": float(artifacts["autoencoder"]["threshold"]),
        },
        "transformer": {
            "detector": load_temporal_checkpoint(paths["transformer"], device="cpu"),
            "threshold": float(artifacts["transformer"]["threshold"]),
        },
    }
    if "sequence" in paths:
        artifact = _read_json(paths["sequence"].with_suffix(".json"))
        _validate_artifact(artifact, manifest, target_label)
        result["sequence"] = {
            "detector": load_sequence_checkpoint(paths["sequence"], device="cpu"),
            "threshold": float(artifact["threshold"]),
        }
    return result
