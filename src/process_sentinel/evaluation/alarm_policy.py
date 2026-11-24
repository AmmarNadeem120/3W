"""Causal conversion of continuous anomaly scores into stable alarms.

AI assistance: OpenAI Codex generated the initial implementation on
November 23, 2026.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class AlarmPolicy:
    """Configuration for a causal alarm-control state machine."""

    onset_threshold_multiplier: float = 1.0
    persistence_window: int = 1
    persistence_hits: int = 1
    release_threshold_ratio: float = 1.0
    minimum_alarm_steps: int = 1
    cooldown_steps: int = 0

    def validate(self) -> None:
        if self.onset_threshold_multiplier <= 0.0:
            raise ValueError("Onset-threshold multiplier must be positive")
        if self.persistence_window < 1:
            raise ValueError("Persistence window must be positive")
        if not 1 <= self.persistence_hits <= self.persistence_window:
            raise ValueError("Persistence hits must fall within the window")
        if not 0.0 < self.release_threshold_ratio <= 1.0:
            raise ValueError("Release ratio must be in (0, 1]")
        if self.minimum_alarm_steps < 1:
            raise ValueError("Minimum alarm duration must be positive")
        if self.cooldown_steps < 0:
            raise ValueError("Cooldown cannot be negative")

    def metadata(self) -> dict[str, int | float]:
        return asdict(self)


def apply_alarm_policy(
    scores: np.ndarray,
    onset_threshold: float,
    policy: AlarmPolicy,
) -> np.ndarray:
    """Apply one policy causally, resetting all state at the start of a run."""
    values = np.asarray(scores, dtype=float)
    if values.ndim != 1 or not np.all(np.isfinite(values)):
        raise ValueError("Alarm scores must be a finite one-dimensional array")
    if not np.isfinite(onset_threshold):
        raise ValueError("Onset threshold must be finite")
    policy.validate()

    effective_onset = onset_threshold * policy.onset_threshold_multiplier
    release_threshold = effective_onset * policy.release_threshold_ratio
    history: deque[bool] = deque(maxlen=policy.persistence_window)
    alerts = np.zeros(len(values), dtype=bool)
    active = False
    active_steps = 0
    cooldown_remaining = 0

    for index, score in enumerate(values):
        if active:
            if active_steps >= policy.minimum_alarm_steps and score < release_threshold:
                active = False
                active_steps = 0
                cooldown_remaining = policy.cooldown_steps
                history.clear()
            else:
                alerts[index] = True
                active_steps += 1
            continue

        if cooldown_remaining:
            cooldown_remaining -= 1
            continue

        exceeds = bool(score >= effective_onset)
        history.append(exceeds)
        if exceeds and sum(history) >= policy.persistence_hits:
            active = True
            active_steps = 1
            alerts[index] = True
            history.clear()

    return alerts


def apply_alarm_policy_runs(
    scores_by_run: list[np.ndarray],
    onset_threshold: float,
    policy: AlarmPolicy,
) -> list[np.ndarray]:
    """Apply a policy independently to each complete process run."""
    return [apply_alarm_policy(scores, onset_threshold, policy) for scores in scores_by_run]
