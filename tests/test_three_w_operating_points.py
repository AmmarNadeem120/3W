"""Regression checks for ties and false-positive budgets in threshold selection.

AI assistance: OpenAI Codex drafted this regression test.
"""

import numpy as np

from process_sentinel.three_w.operating_points import threshold_for_budget


def test_threshold_keeps_tied_normal_scores_below_alarm_budget() -> None:
    scores = np.array([0.1, 0.8, 0.8, 0.95, 0.9, 0.8])
    truth = np.array([1, 1, 1, -1, -1, -1])

    threshold, metrics = threshold_for_budget(scores, truth, max_false_positives=1)

    assert threshold == 0.8
    assert metrics["micro_f1"] == 5 / 6
    assert metrics["confusion"]["false_positive"] == 0
