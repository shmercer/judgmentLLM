"""Bounded researcher-facing pages over verified provider dispositions."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import Field

from judgmentllm._lifecycle_store import status_repository
from judgmentllm.evidence._base import EvidenceModel
from judgmentllm.execution._gemini_batch_retry_evidence import (
    GeminiBatchRetryCandidateV1,
    GeminiBatchRetryInspectionV1,
)
from judgmentllm.execution.anthropic_batch_retry import (
    AnthropicBatchRetryRequestV1,
    AnthropicBatchRetrySelectionV1,
)
from judgmentllm.execution.native_retry_public import NativeRetryUnsettledV1
from judgmentllm.execution.openai_batch_retry import (
    OpenAIBatchRetryRequest,
    OpenAIBatchRetrySelection,
)
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.models import ID
from judgmentllm.persistence.hashing import semantic_digest
from judgmentllm.persistence.models import SHA256
from judgmentllm.persistence.repository import Repository
from judgmentllm.preparation import _load_manifest  # pyright: ignore[reportPrivateUsage]
from judgmentllm.preparation.manifest import NativeBatchManifest

_Inspection = (
    GeminiBatchRetryInspectionV1
    | OpenAIBatchRetrySelection
    | AnthropicBatchRetrySelectionV1
    | NativeRetryUnsettledV1
)
_Row = (
    GeminiBatchRetryCandidateV1 | OpenAIBatchRetryRequest | AnthropicBatchRetryRequestV1
)
_CURSOR = re.compile(r"([0-9a-f]{64}):([1-9][0-9]{0,10})")


class RetryCountV1(EvidenceModel):
    physical_requests: int = Field(ge=0)
    scientific_units: int = Field(ge=0)


class RetryMemberGroupV1(EvidenceModel):
    request_uid: ID
    item_ids: tuple[ID, ...] = ()
    pair_uids: tuple[ID, ...] = ()


class ManagedRetryInspectionPageV1(EvidenceModel):
    retry_inspection_version: Literal[1] = 1
    run_id: ID
    source_manifest_sha256: SHA256
    snapshot_sha256: SHA256
    bundle_id: SHA256 | None = None
    backend: str | None = None
    reason: str | None = None
    dispatch_qualified: bool
    automatic_retry: bool
    total: RetryCountV1
    eligible_explicit: RetryCountV1
    eligible_automatic: RetryCountV1
    active_retries: RetryCountV1
    exhausted_retries: RetryCountV1
    reasons: dict[str, int]
    next_cursor: str | None
    groups: tuple[RetryMemberGroupV1, ...]
    requests: tuple[OpenAIBatchRetryRequest | AnthropicBatchRetryRequestV1, ...] = ()
    candidates: tuple[GeminiBatchRetryCandidateV1, ...] = ()


def _snapshot(repository: Repository, run_id: str) -> tuple[str, str, bool]:
    seal = repository.get_manifest(run_id).artifact.sha256
    event = repository.connection.execute(
        "SELECT coalesce(max(event_seq),0) FROM events WHERE run_id=?", (run_id,)
    ).fetchone()[0]
    manifest = _load_manifest(repository, run_id, unsealed=False)
    if not isinstance(manifest, NativeBatchManifest):
        raise LifecycleError("unsupported_capability", "Use a saved native Batch run.")
    return (
        seal,
        semantic_digest("native-batch-retry-inspection-v1", [run_id, seal, event]),
        manifest.execution.automatic_retry,
    )


def _decision(row: _Row) -> tuple[str, bool, bool]:
    if isinstance(row, GeminiBatchRetryCandidateV1):
        return f"terminal_code_{row.code}", True, row.code == 14
    reason = row.reason
    expiry = reason == "verified_expiration"
    return reason, expiry or reason == "verified_server_error", expiry


def _groups(
    repository: Repository, run_id: str, request_ids: list[str]
) -> dict[str, RetryMemberGroupV1]:
    if not request_ids:
        return {}
    placeholders = ",".join("?" for _ in request_ids)
    rows = repository.connection.execute(
        "SELECT r.request_uid,t.item_id,t.pair_uid FROM request_tasks r "
        "JOIN tasks t ON r.run_id=t.run_id AND r.task_id=t.task_id "
        f"WHERE r.run_id=? AND r.request_uid IN ({placeholders}) "
        "ORDER BY r.request_uid,r.position",
        (run_id, *request_ids),
    )
    items: dict[str, list[str]] = {}
    pairs: dict[str, list[str]] = {}
    for uid, item, pair in rows:
        if item is not None:
            items.setdefault(uid, []).append(item)
        if pair is not None:
            pairs.setdefault(uid, []).append(pair)
    return {
        uid: RetryMemberGroupV1(
            request_uid=uid,
            item_ids=tuple(dict.fromkeys(items.get(uid, []))),
            pair_uids=tuple(dict.fromkeys(pairs.get(uid, []))),
        )
        for uid in request_ids
    }


def inspect_managed_retry_page(
    run_id: str, root: Path, *, page_size: int, cursor: str | None
) -> ManagedRetryInspectionPageV1:
    from judgmentllm.native_batch import managed_batch_retry

    if not 1 <= page_size <= 256:
        raise LifecycleError("validation", "Choose a retry page size from 1 to 256.")
    match = _CURSOR.fullmatch(cursor) if cursor is not None else None
    if cursor is not None and match is None:
        raise LifecycleError("validation", "Use a cursor returned by retry inspection.")
    reasons: Counter[str] = Counter()
    eligible_physical = automatic_physical = 0
    eligible_science: set[str] = set()
    automatic_science: set[str] = set()
    page: list[_Row] = []
    pending: list[_Row] = []
    count = offset = 0
    with status_repository(root) as repository:
        seal, before, opted_in = _snapshot(repository, run_id)
    if match is not None:
        if match[1] != before:
            raise LifecycleError(
                "validation", "Retry evidence changed. Reopen the first page."
            )
        offset = int(match[2])

    def count_eligibility(repository: Repository) -> None:
        nonlocal eligible_physical, automatic_physical
        groups = _groups(repository, run_id, [row.request_uid for row in pending])
        for row in pending:
            _, _, automatic = _decision(row)
            group = groups[row.request_uid]
            units = group.pair_uids or group.item_ids
            eligible_physical += 1
            eligible_science.update(units)
            if automatic:
                automatic_physical += 1
                automatic_science.update(units)
        pending.clear()

    def receive(repository: Repository, row: _Row) -> None:
        nonlocal count
        if offset <= count < offset + page_size:
            page.append(row)
        count += 1
        reason, eligible, _ = _decision(row)
        reasons[reason] += 1
        if eligible:
            pending.append(row)
            if len(pending) == 128:
                count_eligibility(repository)

    inspection = managed_batch_retry(run_id, store=root, inspect=True, _visit=receive)
    if not isinstance(
        inspection,
        (
            GeminiBatchRetryInspectionV1,
            OpenAIBatchRetrySelection,
            AnthropicBatchRetrySelectionV1,
            NativeRetryUnsettledV1,
        ),
    ):
        raise AssertionError("Retry inspection did not return evidence.")
    with status_repository(root) as repository:
        _, after, _ = _snapshot(repository, run_id)
        if after != before:
            raise LifecycleError(
                "validation", "Retry evidence changed. Reopen the first page."
            )
        count_eligibility(repository)
        if (
            isinstance(inspection, AnthropicBatchRetrySelectionV1)
            and not inspection.sources_settled
        ):
            for reason in ("verified_expiration", "verified_server_error"):
                reasons["original_source_unverified"] += reasons.pop(reason, 0)
            page = [
                row.model_copy(update={"reason": "original_source_unverified"})
                if isinstance(row, AnthropicBatchRetryRequestV1) and row.eligible
                else row
                for row in page
            ]
            eligible_physical = automatic_physical = 0
            eligible_science.clear()
            automatic_science.clear()
        physical = repository.connection.execute(
            "SELECT count(*) FROM attempts WHERE run_id=? AND attempt_number=1",
            (run_id,),
        ).fetchone()[0]
        science = repository.connection.execute(
            "SELECT count(DISTINCT coalesce(pair_uid,item_id)) FROM tasks WHERE run_id=?",
            (run_id,),
        ).fetchone()[0]
        retries = {
            bool(terminal): RetryCountV1(
                physical_requests=physical_count, scientific_units=units
            )
            for terminal, physical_count, units in repository.connection.execute(
                "WITH disposition AS (SELECT a.request_uid, EXISTS ("
                "SELECT 1 FROM batch_member_receipts m WHERE m.run_id=a.run_id "
                "AND m.attempt_id=a.attempt_id"
                ") AS terminal FROM attempts a WHERE a.run_id=? AND a.attempt_number=2) "
                "SELECT terminal,count(DISTINCT d.request_uid),"
                "count(DISTINCT coalesce(t.pair_uid,t.item_id)) FROM disposition d "
                "JOIN request_tasks r ON r.run_id=? AND r.request_uid=d.request_uid "
                "JOIN tasks t ON t.run_id=r.run_id AND t.task_id=r.task_id GROUP BY terminal",
                (run_id, run_id),
            )
        }
        zero = RetryCountV1(physical_requests=0, scientific_units=0)
        if count < physical:
            reasons["no_current_retry_candidate"] = physical - count
        page_groups = _groups(repository, run_id, [row.request_uid for row in page])
    end = offset + len(page)
    return ManagedRetryInspectionPageV1(
        run_id=run_id,
        source_manifest_sha256=seal,
        snapshot_sha256=before,
        bundle_id=getattr(inspection, "bundle_id", None),
        backend=getattr(inspection, "backend", None),
        reason=getattr(inspection, "reason", None),
        dispatch_qualified=getattr(inspection, "dispatch_qualified", True),
        automatic_retry=opted_in,
        total=RetryCountV1(physical_requests=physical, scientific_units=science),
        eligible_explicit=RetryCountV1(
            physical_requests=eligible_physical, scientific_units=len(eligible_science)
        ),
        eligible_automatic=RetryCountV1(
            physical_requests=automatic_physical,
            scientific_units=len(automatic_science),
        ),
        active_retries=retries.get(False, zero),
        exhausted_retries=retries.get(True, zero),
        reasons=dict(reasons),
        next_cursor=f"{before}:{end}" if end < count else None,
        groups=tuple(page_groups.values()),
        requests=tuple(
            row for row in page if not isinstance(row, GeminiBatchRetryCandidateV1)
        ),
        candidates=tuple(
            row for row in page if isinstance(row, GeminiBatchRetryCandidateV1)
        ),
    )
