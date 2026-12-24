"""Resolve stable research identifiers against original physical membership."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal

from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.persistence.repository import Repository
from judgmentllm.planning import stable_id

EMPTY_RETRY_SELECTOR = "native-batch-retry-empty:"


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


def essay_retry_scope(
    repository: Repository, run_id: str, essay_ids: Sequence[str]
) -> tuple[str, tuple[str, ...]]:
    """Check whole groups and recover earlier physical-selector authorizations."""
    scope = research_request_uids(repository, run_id, "item_id", essay_ids)
    full_id = stable_id("native-batch-retry-selector", run_id, scope)
    essay_id = stable_id(
        "native-batch-retry-essay-selector", run_id, tuple(sorted(essay_ids))
    )
    if repository.connection.execute(
        "SELECT 1 FROM batch_facts WHERE run_id=? AND kind='cursor' AND entity_id=?",
        (run_id, EMPTY_RETRY_SELECTOR + essay_id),
    ).fetchone():
        return essay_id, scope
    legacy = repository.connection.execute(
        "SELECT operation_id FROM retry_operations WHERE run_id=? AND operation_id IN (?,?) "
        "ORDER BY operation_id=? DESC LIMIT 1",
        (run_id, essay_id, full_id, essay_id),
    ).fetchone()
    return (str(legacy[0]) if legacy is not None else essay_id), scope


def verified_essay_subset(
    scope: Sequence[str], dispositions: Mapping[str, bool]
) -> tuple[str, ...]:
    """Require a conclusive disposition for each whole request in the essay scope."""
    if set(scope) != set(dispositions):
        raise LifecycleError(
            "validation",
            "The selected essays contain unresolved, disputed, or previously authorized "
            "Batch requests. Inspect the saved run or resume its existing retry.",
        )
    return tuple(sorted(uid for uid, eligible in dispositions.items() if eligible))
