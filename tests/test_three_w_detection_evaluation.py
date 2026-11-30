"""Tests for fault-window counts and first sampled detections.

AI assistance: OpenAI Codex drafted this metric regression test.
"""

import pandas as pd

from process_sentinel.three_w.detection_evaluation import instance_metrics, summarize_models


def test_event_requires_detecting_a_fault_window_and_uses_chronological_delay() -> None:
    windows = pd.DataFrame({
        "model": ["test"] * 6,
        "instance_path": ["a"] * 3 + ["b"] * 3,
        "well": ["WELL-00001"] * 3 + ["WELL-00002"] * 3,
        "actual": [1, -1, -1, 1, -1, -1],
        "predicted": [-1, -1, -1, -1, 1, 1],
        "seconds_after_fault_onset": [-1, 20, 3, -1, 0, 20],
    })
    cases = instance_metrics(windows)
    report = summarize_models(cases, windows)["test"]

    assert report["events_detected"] == 1
    assert report["events_with_false_alarm"] == 2
    assert report["events_detected_at_first_sampled_fault_window"] == 1
    assert report["median_first_detected_window_delay_seconds"] == 3
