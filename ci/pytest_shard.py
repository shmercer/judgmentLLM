"""Partition hosted tests during pytest collection after marker selection."""

import json
from collections.abc import Sequence
from hashlib import sha256
from pathlib import Path

import pytest

ORDINARY_COUNTS = (2, 4, 6, 8)
SERIAL_GROUPS = ("study-lifecycle", "other")
STUDY_LIFECYCLE = {
    "test_study_control_failures.py",
    "test_study_failures.py",
    "test_study_limits.py",
    "test_study_workflow.py",
}


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--ordinary-shard", type=int)
    parser.addoption(
        "--ordinary-shard-count", type=int, choices=ORDINARY_COUNTS, default=2
    )
    parser.addoption("--serial-group", choices=SERIAL_GROUPS)


def duration_buckets(nodes: Sequence[str], count: int) -> dict[str, int]:
    durations: dict[str, int] = json.loads(
        Path(__file__).with_name("ordinary-durations.json").read_text()
    )
    weights = {
        node: durations.get(node, durations.get(node.split("[", 1)[0], 1))
        for node in nodes
    }
    buckets: dict[str, int] = {}
    totals = [0] * count
    for node in sorted(
        nodes, key=lambda node: (-weights[node], sha256(node.encode()).digest())
    ):
        index = min(range(count), key=totals.__getitem__)
        totals[index] += weights[node]
        buckets[node] = index + 1
    return buckets


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    shard = config.getoption("--ordinary-shard")
    count = config.getoption("--ordinary-shard-count")
    group = config.getoption("--serial-group")
    if (shard is None) == (group is None):
        raise pytest.UsageError("Select exactly one ordinary shard or serial group")
    if not isinstance(count, int) or (shard is not None and not isinstance(shard, int)):
        raise pytest.UsageError("Ordinary shard and shard count must be integers")
    if shard is not None and not 1 <= shard <= count:
        raise pytest.UsageError(f"Ordinary shard must be between 1 and {count}")
    balanced = (
        duration_buckets([item.nodeid for item in items], count)
        if shard is not None and count in (6, 8)
        else {}
    )
    selected: list[pytest.Item] = []
    deselected: list[pytest.Item] = []
    for item in items:
        if group is not None:
            matches = (item.path.name in STUDY_LIFECYCLE) == (
                group == "study-lifecycle"
            )
        elif balanced:
            matches = balanced[item.nodeid] == shard
        else:
            matches = sha256(item.nodeid.encode()).digest()[0] % count + 1 == shard
        (selected if matches else deselected).append(item)
    items[:] = selected
    if deselected:
        config.hook.pytest_deselected(items=deselected)
