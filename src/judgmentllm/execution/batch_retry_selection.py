"""Resolve stable research identifiers against original physical membership."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from pydantic import TypeAdapter

from judgmentllm.batch_models import AnthropicBatchMemberReceiptV1, BatchMemberReceiptV1
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.persistence.models import IntegrityError
from judgmentllm.persistence.native_batch import read_registered_metadata
from judgmentllm.persistence.repository import Repository
from judgmentllm.planning import stable_id

_RECEIPT = TypeAdapter(AnthropicBatchMemberReceiptV1 | BatchMemberReceiptV1)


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


def resolve_essay_retry(
    repository: Repository, run_id: str, essay_ids: Sequence[str]
) -> tuple[str, tuple[str, ...]]:
    """Resolve an essay selection once while keeping exact request selection strict."""
    original = research_request_uids(repository, run_id, "item_id", essay_ids)
    full_id = stable_id("native-batch-retry-selector", run_id, original)
    essay_id = stable_id(
        "native-batch-retry-essay-selector", run_id, tuple(sorted(essay_ids))
    )
    saved = repository.connection.execute(
        "SELECT operation_id FROM retry_operations WHERE run_id=? AND operation_id IN (?,?) "
        "ORDER BY operation_id=? DESC LIMIT 1",
        (run_id, essay_id, full_id, essay_id),
    ).fetchone()
    if saved is not None:
        # The provider plan restores the originally registered physical membership.
        return str(saved[0]), original

    successful: set[str] = set()
    for start in range(0, len(original), 128):
        page = original[start : start + 128]
        placeholders = ",".join("?" for _ in page)
        rows = repository.connection.execute(
            f"""SELECT a.request_uid,a.attempt_id,r.submission_id,r.observation_id,
                       r.receipt_sha256,r.record_json
                FROM attempts a JOIN batch_member_receipts r
                    ON r.run_id=a.run_id AND r.attempt_id=a.attempt_id
                JOIN submissions s ON s.run_id=r.run_id AND s.submission_id=r.submission_id
                WHERE a.run_id=? AND a.attempt_number=1 AND a.state='normalized'
                    AND a.request_uid IN ({placeholders})
                    AND s.certainty='accepted'
                    AND json_extract(r.record_json,'$.kind')='response'
                    AND json_extract(r.record_json,'$.disposition')<>'withheld'
                    AND EXISTS (
                        SELECT 1 FROM attempt_tasks t
                        WHERE t.run_id=a.run_id AND t.attempt_id=a.attempt_id
                    )
                    AND NOT EXISTS (
                        SELECT 1 FROM attempt_tasks t
                        WHERE t.run_id=a.run_id AND t.attempt_id=a.attempt_id
                            AND NOT EXISTS (
                                SELECT 1 FROM results result WHERE result.run_id=t.run_id
                                    AND result.attempt_id=t.attempt_id AND result.task_id=t.task_id
                                    AND result.observation_id=r.observation_id
                                    AND result.status='complete'
                            )
                    )
                    AND NOT EXISTS (
                        SELECT 1 FROM batch_facts f WHERE f.run_id=a.run_id AND f.kind='conflict'
                            AND (f.entity_id=r.submission_id OR f.entity_id IN (
                                SELECT m.member_key FROM batch_prepared_members m
                                WHERE m.run_id=r.run_id AND m.shard_id=r.shard_id
                            ))
                    )""",
            (run_id, *page),
        )
        for uid, attempt, submission, observation, digest, record in rows:
            retained = read_registered_metadata(repository, run_id, digest)
            receipt = _RECEIPT.validate_json(retained)
            if retained != record.encode() or (
                receipt.identity.run_id,
                receipt.identity.request_uid,
                receipt.identity.attempt_id,
                receipt.identity.submission_id,
                receipt.identity.observation_id,
            ) != (run_id, uid, attempt, submission, observation):
                raise IntegrityError(
                    "Completed Batch evidence differs from its original receipt."
                )
            successful.add(uid)

    if not successful:
        return full_id, original
    selected = tuple(uid for uid in original if uid not in successful)
    if not selected:
        raise LifecycleError(
            "validation",
            "The selected essays have no remaining original requests to retry.",
        )
    # The provider verifier must still admit every remaining explicit request.
    return essay_id, selected
