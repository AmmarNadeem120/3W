"""Tests for the run-level NoBOOM data audit.

AI assistance: OpenAI Codex generated these tests on November 22, 2026. The
student review status is pending a guided code walkthrough and sign-off before
submission.
"""

from pathlib import Path

from process_sentinel.data import audit_dataset, render_markdown


HEADER = (
    "Time,Label (advanced/hard fault),Label (advanced/soft fault),"
    "Label (advanced/controller fault),Label (common/all),sensor_a,sensor_b,"
    "sensor_c,sensor_d,sensor_e\n"
)


def _write_run(path: Path, rows: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(HEADER + "".join(rows), encoding="utf-8")


def test_audit_passes_for_clean_run_level_fixture(tmp_path: Path) -> None:
    normal = "00:00:00,0,0,0,0,1,2,3,4,5\n"
    anomaly = "00:00:01,1,0,0,1,2,3,4,5,6\n"
    for index in range(5):
        _write_run(
            tmp_path / f"operating_point_{index:03d}" / "train_normal_experiment_001.csv",
            [normal, normal],
        )
        _write_run(
            tmp_path / f"operating_point_{index:03d}" / "test_anormal_experiment_001.csv",
            [normal, anomaly],
        )

    report = audit_dataset(tmp_path)

    assert report["feasibility_gate"] == "pass"
    assert report["experiment_files"] == 10
    assert report["feature_count"] == 5
    assert report["split_runs"] == {"test": 5, "train_normal": 5}
    assert report["quality"]["anomalous_test_runs"] == 5
    assert not report["quality"]["contaminated_train_runs"]
    assert "**PASS**" in render_markdown(report)


def test_audit_rejects_contaminated_normal_training_run(tmp_path: Path) -> None:
    _write_run(
        tmp_path / "operating_point_001" / "train_normal_experiment_001.csv",
        ["00:00:00,1,0,0,1,1,2,3,4,5\n"],
    )
    _write_run(
        tmp_path / "operating_point_001" / "test_anormal_experiment_001.csv",
        ["00:00:01,1,0,0,1,2,3,4,5,6\n"],
    )

    report = audit_dataset(tmp_path)

    assert report["feasibility_gate"] == "fail"
    assert report["quality"]["contaminated_train_runs"]


def test_secondary_fault_does_not_contaminate_hard_fault_target(tmp_path: Path) -> None:
    soft_fault = "00:00:00,0,1,0,1,1,2,3,4,5\n"
    hard_fault = "00:00:01,1,0,0,1,2,3,4,5,6\n"
    for index in range(5):
        _write_run(
            tmp_path / f"operating_point_{index:03d}" / "train_normal_experiment_001.csv",
            [soft_fault],
        )
        _write_run(
            tmp_path / f"operating_point_{index:03d}" / "test_anormal_experiment_001.csv",
            [hard_fault],
        )

    report = audit_dataset(tmp_path)

    assert report["feasibility_gate"] == "pass"
    assert report["integrity"]["normal_training_is_target_clean"]
    assert not report["integrity"]["normal_training_is_all_advanced_clean"]
    assert report["quality"]["advanced_contaminated_train_runs"][
        "Label (advanced/soft fault)"
    ]
