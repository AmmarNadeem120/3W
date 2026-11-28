"""Tests for replay-facing transformations.

AI assistance: OpenAI Codex generated these tests on November 24, 2026.
"""

import numpy as np

from process_sentinel.replay import (
    top_contributions,
)


def test_replay_helpers_preserve_shape_and_rank_contributions() -> None:
    contributions = np.asarray([[1.0, 4.0, 2.0]])

    top = top_contributions(contributions, ("a", "b", "c"), 0, limit=2)

    assert [row["sensor"] for row in top] == ["b", "c"]
