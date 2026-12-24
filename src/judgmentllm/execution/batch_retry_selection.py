"""Resolve stable research identifiers against original physical membership."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.persistence.repository import Repository


def research_request_uids(
    repository: Repository,
    run_id: str,
    field: Literal["item_id", "pair_uid"],
    identifiers: Sequence[str],
) -> tuple[str, ...]:
    """Map an explicit research subset to complete original physical requests."""
    if field not in ("item_id", "pair_uid"):
        raise ValueError("Unsupported research selector field.")
    wanted = set(identifiers)
    if not wanted or len(wanted) != len(identifiers) or "" in wanted:
        raise LifecycleError("validation", "Select distinct, nonempty research IDs.")
    matched: set[str] = set()
    requests: set[str] = set()
    for start in range(0, len(identifiers), 128):
        page = identifiers[start : start + 128]
        placeholders = ",".join("?" for _ in page)
        for identifier, request_uid in repository.connection.execute(
            f"SELECT t.{field},r.request_uid FROM tasks t JOIN request_tasks r "
            f"ON r.run_id=t.run_id AND r.task_id=t.task_id "
            f"WHERE t.run_id=? AND t.{field} IN ({placeholders})",
            (run_id, *page),
        ):
            matched.add(identifier)
            requests.add(request_uid)
    missing = wanted - matched
    if missing:
        raise LifecycleError(
            "validation",
            f"Research ID is absent from the saved run: {min(missing)!r}.",
        )
    for request_uid in sorted(requests):
        group = {
            row[0]
            for row in repository.connection.execute(
                f"SELECT t.{field} FROM request_tasks r JOIN tasks t "
                f"ON t.run_id=r.run_id AND t.task_id=r.task_id "
                f"WHERE r.run_id=? AND r.request_uid=?",
                (run_id, request_uid),
            )
        }
        if None in group or not group:
            raise LifecycleError(
                "validation", "Selection differs from the saved research route."
            )
        if not group <= wanted:
            members = ", ".join(repr(value) for value in sorted(group))
            raise LifecycleError(
                "validation",
                f"Select the complete physical request group: {members}.",
            )
    return tuple(sorted(requests))
