"""Bounded researcher-facing pages over verified provider dispositions."""

from __future__ import annotations

import os
import re
import secrets
import sqlite3
import stat
import tempfile
import time
from collections import Counter
from contextlib import closing
from pathlib import Path
from typing import Literal

from pydantic import Field

from judgmentllm._lifecycle_store import status_repository
from judgmentllm.batch_models import shard_model
from judgmentllm.evidence._base import EvidenceModel
from judgmentllm.execution._gemini_batch_retry_evidence import (
    GeminiBatchRetryCandidateV1,
    GeminiBatchRetryInspectionV1,
)
from judgmentllm.execution.anthropic_batch_retry import (
    AnthropicBatchRetryRequestV1,
    AnthropicBatchRetrySelectionV1,
)
from judgmentllm.execution.native_retry_disposition import partition_disposition
from judgmentllm.execution.native_retry_public import NativeRetryUnsettledV1
from judgmentllm.execution.openai_batch_retry import (
    OpenAIBatchRetryRequest,
    OpenAIBatchRetrySelection,
)
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.models import ID
from judgmentllm.persistence.hashing import semantic_digest
from judgmentllm.persistence.models import SHA256, IntegrityError
from judgmentllm.persistence.native_batch import rows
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
_CURSOR = re.compile(r"([0-9a-f]{64}):([0-9a-f]{48}):([1-9][0-9]{0,10})")
_PAGE_PREFIX = ".judgmentllm-retry-inspection-"
_PAGE_TTL = 24 * 60 * 60
_ROW_MODELS = {
    "openai": OpenAIBatchRetryRequest,
    "anthropic": AnthropicBatchRetryRequestV1,
    "gemini": GeminiBatchRetryCandidateV1,
}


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


def _snapshot(repository: Repository, run_id: str, root: Path) -> tuple[str, str, bool]:
    seal = repository.get_manifest(run_id).artifact.sha256
    event = repository.connection.execute(
        "SELECT coalesce(max(event_seq),0) FROM events WHERE run_id=?", (run_id,)
    ).fetchone()[0]
    fact = repository.connection.execute(
        "SELECT coalesce(max(fact_seq),0) FROM batch_facts WHERE run_id=?", (run_id,)
    ).fetchone()[0]
    manifest = _load_manifest(repository, run_id, unsealed=False)
    if not isinstance(manifest, NativeBatchManifest):
        raise LifecycleError("unsupported_capability", "Use a saved native Batch run.")
    return (
        seal,
        semantic_digest(
            "native-batch-retry-inspection-v1", [str(root), run_id, seal, event, fact]
        ),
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


def _private_page_file(path: Path) -> bool:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    return (
        stat.S_ISREG(info.st_mode)
        and info.st_nlink == 1
        and (
            os.name != "posix"
            or (info.st_uid == os.getuid() and info.st_mode & 0o077 == 0)
        )
    )


def _page_file(token: str) -> Path:
    return Path(tempfile.gettempdir()) / f"{_PAGE_PREFIX}{token}.sqlite3"


def _begin_page_index() -> tuple[str, Path]:
    """Use private, disposable scratch. Inspection does not write to the run."""
    token = secrets.token_hex(24)
    path = _page_file(token)
    now = time.time()
    for stale in path.parent.glob(_PAGE_PREFIX + "*.sqlite3"):
        try:
            if _private_page_file(stale) and now - stale.stat().st_mtime > _PAGE_TTL:
                stale.unlink(missing_ok=True)
        except OSError:
            continue
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(fd)
    return token, path


def _peek_page(
    index: sqlite3.Connection,
    summary: ManagedRetryInspectionPageV1,
    token: str,
    offset: int,
    page_size: int,
) -> ManagedRetryInspectionPageV1:
    rows = index.execute(
        "SELECT ordinal,route,evidence,research_group FROM page_rows WHERE ordinal>? "
        "ORDER BY ordinal LIMIT ?",
        (offset, page_size + 1),
    ).fetchall()
    end = rows[page_size - 1][0] if len(rows) > page_size else None
    page = [
        _ROW_MODELS[route].model_validate_json(evidence)
        for _, route, evidence, _ in rows[:page_size]
    ]
    groups = tuple(
        RetryMemberGroupV1.model_validate_json(group)
        for _, _, _, group in rows[:page_size]
    )
    return summary.model_copy(
        update={
            "next_cursor": f"{summary.snapshot_sha256}:{token}:{end}"
            if end is not None
            else None,
            "groups": groups,
            "requests": tuple(
                row for row in page if not isinstance(row, GeminiBatchRetryCandidateV1)
            ),
            "candidates": tuple(
                row for row in page if isinstance(row, GeminiBatchRetryCandidateV1)
            ),
        }
    )


def _gemini_reason_counts(repository: Repository, run_id: str) -> dict[str, int]:
    return dict(
        repository.connection.execute(
            "SELECT CASE WHEN f.entity_id IS NOT NULL THEN 'disputed_member' "
            "WHEN json_extract(r.record_json,'$.disposition')='withheld' THEN 'member_evidence_withheld' "
            "WHEN json_extract(r.record_json,'$.kind')='response' THEN 'successful' "
            "WHEN r.attempt_id IS NOT NULL AND EXISTS (SELECT 1 FROM attempts retry WHERE retry.run_id=a.run_id "
            "AND retry.request_uid=a.request_uid AND retry.attempt_number=2) THEN 'retry_slot_used' "
            "WHEN r.attempt_id IS NOT NULL THEN 'other_provider_outcome' "
            "WHEN s.certainty='unknown' THEN 'original_acceptance_unresolved' "
            "WHEN coalesce(s.certainty,'not_started')<>'accepted' THEN 'original_not_accepted' "
            "WHEN json_extract(fstatus.record_json,'$.state')='running' OR fstatus.fact_seq IS NULL "
            "THEN 'original_job_pending' "
            "WHEN json_extract(fstatus.record_json,'$.state') IN ('failed','cancelled') "
            "AND json_extract(fstatus.record_json,'$.output_file') IS NULL THEN 'original_terminal_without_output' "
            "ELSE 'missing_member_evidence' END reason,count(*) "
            "FROM attempts a JOIN batch_prepared_members m ON m.run_id=a.run_id AND m.attempt_id=a.attempt_id "
            "LEFT JOIN batch_member_receipts r ON r.run_id=a.run_id AND r.attempt_id=a.attempt_id "
            "LEFT JOIN submissions s ON s.run_id=m.run_id AND s.batch_uid=m.shard_id "
            "LEFT JOIN batch_facts fstatus ON fstatus.fact_seq=(SELECT max(fs.fact_seq) FROM batch_facts fs "
            "WHERE fs.run_id=s.run_id AND fs.kind='status' AND fs.entity_id=s.submission_id) "
            "LEFT JOIN batch_facts f ON f.fact_seq=(SELECT max(fc.fact_seq) FROM batch_facts fc "
            "WHERE fc.run_id=m.run_id AND fc.kind='conflict' AND fc.entity_id IN (m.member_key,s.submission_id)) "
            "WHERE a.run_id=? AND a.attempt_number=1 GROUP BY reason",
            (run_id,),
        )
    )


def _build_page_index(
    index: sqlite3.Connection,
    run_id: str,
    root: Path,
    seal: str,
    before: str,
    opted_in: bool,
) -> ManagedRetryInspectionPageV1:
    from judgmentllm.native_batch import managed_batch_retry

    # Keep uniqueness and exact scientific counts on disk, including overlap between groups.
    index.executescript("""
        PRAGMA temp_store=FILE;
        PRAGMA cache_size=-4096;
        CREATE TABLE page_rows(ordinal INTEGER PRIMARY KEY, uid TEXT UNIQUE,
            route TEXT, evidence TEXT, research_group TEXT);
        CREATE TABLE units(tier TEXT, uid TEXT, PRIMARY KEY(tier,uid)) WITHOUT ROWID;
        CREATE TABLE metadata(summary TEXT NOT NULL);
    """)
    pending: list[_Row] = []
    reasons: Counter[str] = Counter()
    eligible_physical = automatic_physical = 0

    def flush(repository: Repository) -> None:
        nonlocal eligible_physical, automatic_physical
        groups = _groups(repository, run_id, [row.request_uid for row in pending])
        for row in pending:
            group = groups[row.request_uid]
            route = (
                "gemini"
                if isinstance(row, GeminiBatchRetryCandidateV1)
                else (
                    "openai"
                    if isinstance(row, OpenAIBatchRetryRequest)
                    else "anthropic"
                )
            )
            try:
                index.execute(
                    "INSERT INTO page_rows(uid,route,evidence,research_group) VALUES(?,?,?,?)",
                    (
                        row.request_uid,
                        route,
                        row.model_dump_json(),
                        group.model_dump_json(),
                    ),
                )
            except sqlite3.IntegrityError:
                raise IntegrityError(
                    "Retry inspection found duplicate original evidence."
                ) from None
            reason, eligible, automatic = _decision(row)
            reasons[reason] += 1
            if eligible:
                eligible_physical += 1
                units = group.pair_uids or group.item_ids
                index.executemany(
                    "INSERT OR IGNORE INTO units VALUES('explicit',?)",
                    ((uid,) for uid in units),
                )
                if automatic:
                    automatic_physical += 1
                    index.executemany(
                        "INSERT OR IGNORE INTO units VALUES('automatic',?)",
                        ((uid,) for uid in units),
                    )
        pending.clear()

    def receive(repository: Repository, row: _Row) -> None:
        pending.append(row)
        if len(pending) == 128:
            flush(repository)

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
        _, after, _ = _snapshot(repository, run_id, root)
        if after != before:
            raise LifecycleError(
                "validation", "Retry evidence changed. Reopen the first page."
            )
        flush(repository)
        if (
            isinstance(inspection, AnthropicBatchRetrySelectionV1)
            and not inspection.sources_settled
        ):
            for reason in ("verified_expiration", "verified_server_error"):
                reasons["original_source_unverified"] += reasons.pop(reason, 0)
            index.execute(
                "UPDATE page_rows SET evidence=json_set(evidence,'$.reason','original_source_unverified') "
                "WHERE json_extract(evidence,'$.reason') IN ('verified_expiration','verified_server_error')"
            )
            index.execute("DELETE FROM units")
            eligible_physical = automatic_physical = 0
        physical = repository.connection.execute(
            "SELECT count(*) FROM attempts WHERE run_id=? AND attempt_number=1",
            (run_id,),
        ).fetchone()[0]
        science = repository.connection.execute(
            "SELECT count(DISTINCT coalesce(pair_uid,item_id)) FROM tasks WHERE run_id=?",
            (run_id,),
        ).fetchone()[0]
        manifest = _load_manifest(repository, run_id, unsealed=False)
        assert isinstance(manifest, NativeBatchManifest)
        retry_members: Counter[str] = Counter()
        for shard in rows(
            repository,
            "batch_preparations",
            run_id,
            shard_model(manifest.batch_context),
            after=manifest.batch_shard_count - 1,
            bounded_reads=True,
        ):
            state = partition_disposition(repository, shard)
            tier = "exhausted" if state.closed else "active"
            retry_members[tier] += state.members
            science_rows = repository.connection.execute(
                "SELECT coalesce(t.pair_uid,t.item_id) FROM batch_prepared_members m "
                "JOIN attempt_tasks a ON a.run_id=m.run_id AND a.attempt_id=m.attempt_id "
                "JOIN tasks t ON t.run_id=a.run_id AND t.task_id=a.task_id "
                "WHERE m.run_id=? AND m.shard_id=?",
                (run_id, shard.shard_id),
            )
            index.executemany(
                "INSERT OR IGNORE INTO units VALUES(?,?)",
                ((tier, uid) for (uid,) in science_rows),
            )
        if isinstance(inspection, GeminiBatchRetryInspectionV1):
            classified = _gemini_reason_counts(repository, run_id)
            if classified.get("other_provider_outcome", 0) < eligible_physical:
                raise IntegrityError(
                    "Gemini retry evidence differs from its original dispositions."
                )
            if eligible_physical:
                classified["other_provider_outcome"] -= eligible_physical
            reasons.update(
                {reason: count for reason, count in classified.items() if count}
            )
        elif isinstance(inspection, NativeRetryUnsettledV1):
            reasons[inspection.reason] = physical
    counts = dict(index.execute("SELECT tier,count(*) FROM units GROUP BY tier"))
    summary = ManagedRetryInspectionPageV1(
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
            physical_requests=eligible_physical,
            scientific_units=counts.get("explicit", 0),
        ),
        eligible_automatic=RetryCountV1(
            physical_requests=automatic_physical,
            scientific_units=counts.get("automatic", 0),
        ),
        active_retries=RetryCountV1(
            physical_requests=retry_members["active"],
            scientific_units=counts.get("active", 0),
        ),
        exhausted_retries=RetryCountV1(
            physical_requests=retry_members["exhausted"],
            scientific_units=counts.get("exhausted", 0),
        ),
        reasons=dict(reasons),
        next_cursor=None,
        groups=(),
    )
    index.execute("INSERT INTO metadata VALUES (?)", (summary.model_dump_json(),))
    index.commit()
    return summary


def inspect_managed_retry_page(
    run_id: str, root: Path, *, page_size: int, cursor: str | None
) -> ManagedRetryInspectionPageV1:
    if not 1 <= page_size <= 256:
        raise LifecycleError("validation", "Choose a retry page size from 1 to 256.")
    root = root.resolve()
    with status_repository(root) as repository:
        seal, snapshot, opted_in = _snapshot(repository, run_id, root)
    if cursor is not None:
        match = _CURSOR.fullmatch(cursor)
        if match is None:
            raise LifecycleError(
                "validation", "Use a cursor returned by retry inspection."
            )
        if match[1] != snapshot:
            raise LifecycleError(
                "validation", "Retry evidence changed. Reopen the first page."
            )
        token = match[2]
        path = _page_file(token)
        if not _private_page_file(path):
            raise LifecycleError(
                "validation", "Retry inspection cursor expired. Reopen the first page."
            )
        try:
            with closing(
                sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
            ) as index:
                stored = index.execute("SELECT summary FROM metadata").fetchone()
                if stored is None:
                    raise sqlite3.DatabaseError("Missing inspection summary")
                summary = ManagedRetryInspectionPageV1.model_validate_json(stored[0])
                if (
                    summary.run_id,
                    summary.source_manifest_sha256,
                    summary.snapshot_sha256,
                ) != (run_id, seal, snapshot):
                    raise sqlite3.DatabaseError(
                        "Inspection index does not match the original evidence watermark"
                    )
                page = _peek_page(index, summary, token, int(match[3]), page_size)
        except (sqlite3.Error, ValueError):
            raise LifecycleError(
                "validation",
                "Retry inspection cursor is unavailable. Reopen the first page.",
            ) from None
        with status_repository(root) as repository:
            if _snapshot(repository, run_id, root)[1] != snapshot:
                raise LifecycleError(
                    "validation", "Retry evidence changed. Reopen the first page."
                )
        return page
    token, path = _begin_page_index()
    keep = False
    try:
        with closing(sqlite3.connect(path)) as index:
            summary = _build_page_index(index, run_id, root, seal, snapshot, opted_in)
            page = _peek_page(index, summary, token, 0, page_size)
            keep = page.next_cursor is not None
            return page
    finally:
        if not keep:
            path.unlink(missing_ok=True)
