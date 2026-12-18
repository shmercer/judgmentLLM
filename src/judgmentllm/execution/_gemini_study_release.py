"""Verified release of an accepted Gemini job before another job is sent."""

from __future__ import annotations

from typing import TYPE_CHECKING

from judgmentllm.batch_models import BatchCursorV1, BatchMemberReceiptV1
from judgmentllm.persistence.hashing import bytes_digest, canonical_bytes
from judgmentllm.persistence.models import IntegrityError
from judgmentllm.persistence.native_batch import fact, latest

if TYPE_CHECKING:
    from judgmentllm.batch_models import BatchShardV1, BatchStatusEvidenceV1
    from judgmentllm.execution.native_batch import BatchSession
    from judgmentllm.persistence.models import SubmissionRecord

RELEASE = "gemini-wave-release:"


def verified_release(
    session: BatchSession,
    shard: BatchShardV1,
    submission: SubmissionRecord,
    status: BatchStatusEvidenceV1 | None,
    *,
    vertex: bool,
) -> bool:
    from judgmentllm.execution._gemini_study_file import (
        MEDIA,
        GeminiStudyCursorV1,
        GeminiStudyMediaV1,
    )
    from judgmentllm.execution._vertex_batch_results import SCAN, VertexScanV1
    from judgmentllm.execution._vertex_batch_results import SOURCE as vertex_source
    from judgmentllm.execution.batch_exports import _study_member_source  # pyright: ignore[reportPrivateUsage]
    from judgmentllm.execution.gemini_batch import SOURCE as developer_source
    from judgmentllm.vertex_batch_models import VertexBatchStatusV1

    if (
        status is None
        or status.state != "completed"
        or (
            isinstance(status, VertexBatchStatusV1)
            and (
                status.job.state != "JOB_STATE_SUCCEEDED"
                or status.job.output_sha256 is None
            )
        )
    ):
        return False
    repository, run = session.repository, session.run_id
    identifier = submission.submission_id
    cursor = latest(
        repository,
        run,
        "cursor",
        (vertex_source if vertex else developer_source) + identifier,
        BatchCursorV1 if vertex else GeminiStudyCursorV1,
        require_retained=True,
    )
    if cursor is None or not cursor.exhausted or cursor.position != shard.member_count:
        return False
    if cursor.run_id != run or cursor.submission_id != identifier:
        raise IntegrityError("Gemini wave release cursor differs from its accepted job")
    if (
        repository.connection.execute(
            "SELECT 1 FROM batch_facts f JOIN batch_prepared_members m "
            "ON m.run_id=f.run_id AND m.member_key=f.entity_id "
            "WHERE f.run_id=? AND f.kind='conflict' AND m.shard_id=? LIMIT 1",
            (run, shard.shard_id),
        ).fetchone()
        is not None
    ):
        return False
    release = BatchCursorV1.model_validate(
        cursor.model_dump(include=set(BatchCursorV1.model_fields))
    )
    entity = RELEASE + identifier
    kept = latest(
        repository, run, "cursor", entity, BatchCursorV1, require_retained=True
    )
    if kept is not None:
        if kept != release:
            raise IntegrityError(
                "Gemini wave release differs from its committed source"
            )
        return True

    original = session.wait_create_receipt(shard, submission)
    if vertex:
        scan = latest(
            repository,
            run,
            "cursor",
            SCAN + identifier,
            VertexScanV1,
            require_retained=True,
        )
        if scan is None or bytes_digest(canonical_bytes(scan)) != cursor.index_sha256:
            raise IntegrityError(
                "Gemini wave release differs from its verified snapshot scan"
            )
    else:
        media = latest(
            repository,
            run,
            "cursor",
            MEDIA + identifier,
            GeminiStudyMediaV1,
            require_retained=True,
        )
        if media is None or media.incomplete:
            return False
        if (
            media.binding.create_sha256 != bytes_digest(canonical_bytes(original))
            or media.binding.status_sha256 != bytes_digest(canonical_bytes(status))
            or bytes_digest(canonical_bytes(media.index)) != cursor.index_sha256
        ):
            raise IntegrityError("Gemini wave release differs from its verified File")
    through = repository.connection.execute(
        "SELECT max(fact_seq) FROM batch_facts WHERE run_id=?", (run,)
    ).fetchone()[0]
    source_id, positions = _study_member_source(
        repository, session.store, run, through, identifier, vertex=vertex
    )
    if cursor.source_id != source_id:
        raise IntegrityError(
            "Gemini wave release differs from its indexed result source"
        )
    if len(positions) != shard.member_count:
        return False

    records = repository.connection.execute(
        "SELECT r.member_key,r.record_json,r.receipt_sha256,m.attempt_id,"
        "json_extract(m.record_json,'$.request_uid') "
        "FROM batch_member_receipts r JOIN batch_prepared_members m "
        "ON m.run_id=r.run_id AND m.member_key=r.member_key "
        "WHERE r.run_id=? AND r.submission_id=? AND m.shard_id=? AND EXISTS("
        "SELECT 1 FROM events e WHERE e.run_id=r.run_id AND e.entity_kind='observation' "
        "AND e.entity_id=r.observation_id AND e.kind='observation_recorded')",
        (run, identifier, shard.shard_id),
    )
    count = 0
    for key, raw, digest, attempt, request in records:
        session.budget.read_ready()
        receipt = BatchMemberReceiptV1.model_validate_json(raw)
        position = positions.pop(key, None)
        if (
            position is None
            or receipt.source_id != source_id
            or receipt.member_key != key
            or receipt.identity.submission_id != identifier
            or receipt.identity.attempt_id != attempt
            or receipt.identity.request_uid != request
            or position[:2] != (receipt.source_position, receipt.retained.sha256)
            or bytes_digest(canonical_bytes(receipt)) != digest
            or session.store.read(repository.get_registered_artifact(run, digest))
            != raw.encode()
        ):
            raise IntegrityError(
                "Gemini wave release differs from a scientific member receipt"
            )
        if receipt.disposition == "withheld":
            return False
        count += 1
    if positions or count != shard.member_count:
        return False
    fact(
        repository,
        run,
        session.token,
        "cursor",
        entity,
        release,
        settle=session.budget.read_ready,
    )
    return True
