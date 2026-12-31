"""Partition the ordinary hosted tests during pytest collection."""

from hashlib import sha256

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--ordinary-shard", type=int, required=True)
    parser.addoption("--ordinary-shard-count", type=int, choices=(2, 4), default=2)


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    shard = config.getoption("--ordinary-shard")
    count = config.getoption("--ordinary-shard-count")
    if not isinstance(shard, int) or not isinstance(count, int):
        raise pytest.UsageError("Ordinary shard and shard count must be integers")
    if not 1 <= shard <= count:
        raise pytest.UsageError(f"Ordinary shard must be between 1 and {count}")
    selected: list[pytest.Item] = []
    deselected: list[pytest.Item] = []
    for item in items:
        # A node ID maps to the same shard on every xdist worker.
        bucket = sha256(item.nodeid.encode("utf-8")).digest()[0] % count + 1
        (selected if bucket == shard else deselected).append(item)
    items[:] = selected
    if deselected:
        config.hook.pytest_deselected(items=deselected)
