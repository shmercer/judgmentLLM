"""Research selectors respect physical membership and occurrence orientation."""

import sqlite3
from unittest.mock import Mock

import pytest

from judgmentllm.execution.batch_retry_selection import research_request_uids
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.persistence.repository import Repository


def test_comparative_selector_requires_every_occurrence_of_a_physical_group() -> None:
    with sqlite3.connect(":memory:") as connection:
        connection.executescript(
            """
            CREATE TABLE tasks (run_id TEXT, task_id TEXT, pair_uid TEXT);
            CREATE TABLE request_tasks (run_id TEXT, request_uid TEXT, task_id TEXT);
            INSERT INTO tasks VALUES
              ('study', 'a', 'forward-one'), ('study', 'b', 'forward-two'),
              ('study', 'c', 'reverse-one');
            INSERT INTO request_tasks VALUES
              ('study', 'forward-group', 'a'), ('study', 'forward-group', 'b'),
              ('study', 'reverse-group', 'c');
            """
        )
        repository = Mock(spec=Repository, connection=connection)
        with pytest.raises(
            LifecycleError, match="complete physical request group.*forward-two"
        ):
            research_request_uids(repository, "study", "pair_uid", ("forward-one",))
        assert research_request_uids(
            repository, "study", "pair_uid", ("forward-two", "forward-one")
        ) == ("forward-group",)
        assert research_request_uids(
            repository, "study", "pair_uid", ("reverse-one",)
        ) == ("reverse-group",)
