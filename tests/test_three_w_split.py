"""Guard the held-out well split against leakage and coverage regressions.

AI assistance: OpenAI Codex drafted these regression tests.
"""

from pathlib import Path

import pytest

from process_sentinel.three_w.data import InstanceRecord
from process_sentinel.three_w.split import partition_by_well


@pytest.fixture
def instances() -> list[InstanceRecord]:
    return [
        InstanceRecord(Path(f"run-{index}.csv"), event, f"WELL-{well:05d}", str(index))
        for index, (event, well) in enumerate(((1, 1), (2, 2), (5, 3), (7, 1)))
    ]


def test_split_keeps_different_events_from_same_well_together(
    instances: list[InstanceRecord],
) -> None:
    partitions = partition_by_well(
        instances,
        {"development": ["WELL-00001"], "validation": ["WELL-00002"], "test": ["WELL-00003"]},
    )

    assert partitions == {
        "development": [instances[0], instances[3]],
        "validation": [instances[1]],
        "test": [instances[2]],
    }


@pytest.mark.parametrize(
    ("test_wells", "error"),
    [
        (["WELL-00001", "WELL-00003"], "listed more than once"),
        (["WELL-00004"], "missing=.*WELL-00003.*unexpected=.*WELL-00004"),
    ],
)
def test_split_rejects_leaked_or_incorrect_well_lists(
    instances: list[InstanceRecord], test_wells: list[str], error: str
) -> None:
    with pytest.raises(ValueError, match=error):
        partition_by_well(
            instances,
            {"development": ["WELL-00001"], "validation": ["WELL-00002"], "test": test_wells},
        )
