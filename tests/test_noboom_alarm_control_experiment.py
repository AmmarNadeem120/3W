"""Tests for the matched NoBOOM causal alarm-control experiment."""

from process_sentinel.experiments.noboom_alarm_control import _policies


def test_noboom_alarm_grid_contains_512_unique_policies() -> None:
    settings = {
        "onset_threshold_multipliers": [0.5, 0.75, 1, 1.25, 1.5, 2, 3, 5],
        "persistence": [[1, 1], [3, 2], [5, 3], [10, 5]],
        "release_threshold_ratios": [1.0, 0.8],
        "minimum_alarm_steps": [1, 15],
        "cooldown_steps": [0, 30, 120, 300],
    }

    policies = list(_policies(settings))

    assert len(policies) == 512
    assert len({name for name, _ in policies}) == 512
