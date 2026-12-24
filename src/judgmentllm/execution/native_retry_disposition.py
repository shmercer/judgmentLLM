"""Read checked partition settlement and forward exposure from the owner journal."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from judgmentllm.batch_models import (
    BatchCursorV1,
    BatchDiagnosticV1,
    BatchOperationIntentV1,
    BatchOperationReceiptV1,
    BatchShardV1,
    GeminiStudyExecutionContextV1,
    operation_receipt_model,
)
from judgmentllm.execution._gemini_study_release import RELEASE
from judgmentllm.gemini_batch_models import (
    GeminiBatchCreateReceiptV1,
    GeminiStudyBatchJobV1,
)
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import IntegrityError
from judgmentllm.persistence.native_batch import (
    latest,
    read_registered_metadata,
    stopped,
)
from judgmentllm.persistence.repository import Repository


@dataclass(frozen=True)
class RetryPartitionDisposition:
    state: Literal["registered", "uncertain", "accepted", "settled", "failed", "fenced"]
    members: int

    @property
    def closed(self) -> bool:
        return self.state in ("settled", "failed", "fenced")


def partition_disposition(
    repository: Repository, shard: BatchShardV1
) -> RetryPartitionDisposition:
    """Distinguish a possible send from a checked terminal disposition."""
    run, shard_id, members = shard.run_id, shard.shard_id, shard.member_count
    connection = repository.connection
    receipts: dict[str, BatchOperationReceiptV1] = {}
    for kind in ("upload", "create"):
        operation = connection.execute(
            "SELECT record_json,intent_sha256 FROM batch_operations "
            "WHERE run_id=? AND shard_id=? AND kind=? ORDER BY sequence DESC LIMIT 1",
            (run, shard_id, kind),
        ).fetchone()
        if operation is None:
            continue
        intent = BatchOperationIntentV1.model_validate_json(operation[0])
        intent_bytes = canonical_bytes(intent)
        if (
            bytes_digest(intent_bytes) != operation[1]
            or read_registered_metadata(repository, run, operation[1]) != intent_bytes
        ):
            raise IntegrityError("Retry disposition differs from its checked intent.")
        receipt = latest(
            repository,
            run,
            "operation",
            intent.instance_id,
            operation_receipt_model(shard.context, kind),
            require_retained=True,
        )
        if receipt is None or receipt.outcome == "unresolved":
            return RetryPartitionDisposition("uncertain", members)
        if (
            receipt.intent_sha256 != operation[1]
            or receipt.instance_id != intent.instance_id
        ):
            raise IntegrityError(
                "Retry disposition differs from its operation receipt."
            )
        if receipt.outcome == "not_accepted":
            fence = receipt.fence
            if fence is None or (
                fence.instance_id,
                fence.intent_sha256,
                fence.sender_token,
                fence.service_id,
            ) != (
                intent.instance_id,
                operation[1],
                intent.owner_token,
                intent.service_id,
            ):
                raise IntegrityError(
                    "Retry nonacceptance lacks its checked sender fence."
                )
        receipts[kind] = receipt

    create = receipts.get("create")
    if create is None or create.outcome != "accepted":
        from judgmentllm.execution.gemini_cache import gemini_cache_usage

        cache = (
            gemini_cache_usage(repository, run, retry_partitions=(shard_id,))
            if isinstance(shard.context, GeminiStudyExecutionContextV1)
            else None
        )
        if cache is not None and cache.unresolved_creates:
            return RetryPartitionDisposition("uncertain", members)
        last = create or receipts.get("upload")
        if (
            (last is not None and last.outcome == "not_accepted")
            or stopped(repository, run)
            or original_conflict(repository, shard)
        ):
            return RetryPartitionDisposition("fenced", members)
        return RetryPartitionDisposition("registered", members)

    job = create.instance_id
    projected = connection.execute(
        "SELECT 1 FROM submissions WHERE run_id=? AND batch_uid=? AND submission_id=? "
        "AND certainty='accepted' AND remote_id=?",
        (run, shard_id, job, create.remote_id),
    ).fetchone()
    if projected is None:
        return RetryPartitionDisposition("uncertain", members)
    # A contradictory job or member fact leaves an accepted operation held.
    if (
        connection.execute(
            "SELECT 1 FROM batch_facts f WHERE f.run_id=? AND f.kind='conflict' "
            "AND (f.entity_id=? OR f.entity_id IN (SELECT m.member_key FROM batch_prepared_members m "
            "WHERE m.run_id=? AND m.shard_id=?)) LIMIT 1",
            (run, job, run, shard_id),
        ).fetchone()
        or connection.execute(
            "SELECT 1 FROM authority_reservations WHERE run_id=? AND operation_id=? AND remaining>0",
            (run, job),
        ).fetchone()
    ):
        return RetryPartitionDisposition("accepted", members)
    if isinstance(create, GeminiBatchCreateReceiptV1):
        release = latest(
            repository,
            run,
            "cursor",
            RELEASE + job,
            BatchCursorV1,
            require_retained=True,
        )
        if release is not None:
            if (
                release.run_id,
                release.submission_id,
                release.position,
                release.exhausted,
            ) != (run, job, members, True):
                raise IntegrityError(
                    "Gemini retry release differs from its accepted job."
                )
            return RetryPartitionDisposition("settled", members)
        status = latest(
            repository, run, "status", job, GeminiStudyBatchJobV1, require_retained=True
        )
        if (
            status is not None
            and status.state in ("failed", "cancelled")
            and status.output_file is None
        ):
            if (
                status.submission_id,
                status.remote_id,
                status.model,
                status.input_file,
                status.member_count,
            ) != (job, create.remote_id, create.model, create.input.file, members):
                raise IntegrityError(
                    "Gemini retry terminal status differs from its accepted job."
                )
            if connection.execute(
                "SELECT 1 FROM authority_reservation_charges WHERE run_id=? AND operation_id=? AND fact_sha256=?",
                (
                    run,
                    job,
                    semantic_digest("managed-gemini-terminal-no-source-v1", status),
                ),
            ).fetchone():
                return RetryPartitionDisposition("failed", members)
    elif (
        connection.execute(
            "SELECT count(*) FROM batch_member_receipts WHERE run_id=? AND submission_id=? AND shard_id=?",
            (run, job, shard_id),
        ).fetchone()[0]
        == members
    ):
        return RetryPartitionDisposition("settled", members)
    return RetryPartitionDisposition("accepted", members)


def original_conflict(repository: Repository, shard: BatchShardV1) -> bool:
    """Read a verified conflict on the original request or accepted original job."""
    run = shard.run_id
    for (entity,) in repository.connection.execute(
        "SELECT DISTINCT f.entity_id FROM batch_prepared_members child "
        "JOIN attempts ca ON ca.run_id=child.run_id AND ca.attempt_id=child.attempt_id "
        "JOIN attempts oa ON oa.run_id=ca.run_id AND oa.request_uid=ca.request_uid AND oa.attempt_number=1 "
        "JOIN batch_member_receipts original ON original.run_id=oa.run_id AND original.attempt_id=oa.attempt_id "
        "JOIN batch_facts f ON f.run_id=original.run_id AND f.kind='conflict' "
        "AND f.entity_id IN (original.member_key,original.submission_id) "
        "WHERE child.run_id=? AND child.shard_id=?",
        (run, shard.shard_id),
    ):
        conflict = latest(
            repository,
            run,
            "conflict",
            entity,
            BatchDiagnosticV1,
            require_retained=True,
        )
        if conflict is not None and conflict.code in (
            "conflicting_terminal",
            "conflicting_member",
        ):
            return True
    return False
