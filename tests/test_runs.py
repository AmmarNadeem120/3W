"""Tests for strict NoBOOM run loading.

AI assistance: OpenAI Codex generated these tests on November 23, 2026. The
student review status is pending a guided code walkthrough and sign-off before
submission.
"""

from pathlib import Path

import numpy as np
import pytest

from process_sentinel.data import DEFAULT_TARGET_LABEL, load_run


def _write_run(path: Path, feature_value: str = "1.0") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "Time,Label (advanced/hard fault),Label (advanced/soft fault),sensor_a\n"
        f"00:00:00,0,0,{feature_value}\n"
        f"00:00:01,1,0,{feature_value}\n",
        encoding="utf-8",
    )


def test_load_run_preserves_phased_labels(tmp_path: Path) -> None:
    path = tmp_path / "operating_point_001" / "test_anormal_experiment_001.csv"
    _write_run(path)

    run = load_run(path)

    assert run.operating_point == "operating_point_001"
    assert run.feature_names == ("sensor_a",)
    assert np.array_equal(run.labels, np.array([0, 1], dtype=np.int8))
    assert run.has_anomaly


def test_load_run_rejects_nonnumeric_feature(tmp_path: Path) -> None:
    path = tmp_path / "operating_point_001" / "test_anormal_experiment_001.csv"
    _write_run(path, "bad")

    with pytest.raises(ValueError, match="nonnumeric"):
        load_run(path, DEFAULT_TARGET_LABEL)
