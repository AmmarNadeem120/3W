"""Tests for deterministic, non-overlapping complete-run manifests.

AI assistance: OpenAI Codex generated these tests on November 23, 2026. The
student review status is pending a guided code walkthrough and sign-off before
submission.
"""

from pathlib import Path

from process_sentinel.data import build_split_manifest


def _write_run(path: Path, labels: list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        f"00:00:{index:02d},{label},0,{float(index)}\n"
        for index, label in enumerate(labels)
    ]
    path.write_text(
        "Time,Label (advanced/hard fault),Label (advanced/soft fault),sensor\n"
        + "".join(rows),
        encoding="utf-8",
    )


def test_split_manifest_is_deterministic_and_complete(tmp_path: Path) -> None:
    for index in range(6):
        point = tmp_path / f"operating_point_{index:03d}"
        _write_run(point / "train_normal_experiment_001.csv", [0, 0, 0])
    for index in range(8):
        point = tmp_path / f"operating_point_{index + 10:03d}"
        labels = [0, 1, 2, 3] if index < 6 else [0, 0, 0, 0]
        _write_run(point / "test_anormal_experiment_001.csv", labels)

    first = build_split_manifest(tmp_path, seed=387)
    second = build_split_manifest(tmp_path, seed=387)

    assert first == second
    partitions = first["partitions"]
    assigned = [path for values in partitions.values() for path in values]
    assert len(assigned) == 14
    assert len(assigned) == len(set(assigned))
    assert len(partitions["validation_normal"]) == 1
    assert len(partitions["calibration_normal"]) == 1
    assert len(partitions["locked_test"]) == 4
    assert first["statistics"]["locked_test"]["operating_points"] == 4

    development_points = {
        Path(path).parent.name for path in partitions["development_test"]
    }
    locked_points = {Path(path).parent.name for path in partitions["locked_test"]}
    assert development_points.isdisjoint(locked_points)


def test_split_manifest_rejects_target_contaminated_normal_run(tmp_path: Path) -> None:
    _write_run(
        tmp_path / "operating_point_001" / "train_normal_experiment_001.csv",
        [0, 1],
    )
    _write_run(
        tmp_path / "operating_point_002" / "test_anormal_experiment_001.csv",
        [0, 1],
    )

    try:
        build_split_manifest(tmp_path)
    except ValueError as error:
        assert "Normal source runs contain target anomalies" in str(error)
    else:
        raise AssertionError("Expected target-contaminated training data to fail")
