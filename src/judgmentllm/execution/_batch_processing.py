"""Account for managed Batch creates whose exact credential scope is known."""

from __future__ import annotations

import hmac
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Literal

from pydantic import Field

from judgmentllm.batch_models import (
    AnthropicBatchStatusV1,
    BatchOperationIntentV1,
    BatchOperationReceiptV1,
    BatchOriginalProgressV1,
    BatchProcessingCapacityStatusV1,
    BatchProviderPressureV1,
    OpenAIBatchStatusV1,
    OpenAIOrdinaryPartitionV1,
)
from judgmentllm.config import BatchProcessingCapacity
from judgmentllm.evidence._base import EvidenceModel
from judgmentllm.gemini_batch_models import GeminiStudyBatchJobV1
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.persistence.hashing import bytes_digest, canonical_bytes
from judgmentllm.persistence.models import SHA256, IntegrityError
from judgmentllm.persistence.native_batch import checked_local_no_forward, fact, latest

if TYPE_CHECKING:
    from judgmentllm.persistence.authority_execution import ManagedExecutor
    from judgmentllm.persistence.authority_repository import AuthorityRepository
    from judgmentllm.persistence.repository import Repository


PROCESSING = "batch-processing:"
PRESSURE = "batch-provider-pressure:"
DEFERRAL = "batch-capacity-deferral:"
FILE_SPACE = "gemini-batch-file-space:"
OPENAI_CREATES_PER_HOUR = 2000
GEMINI_FILE_STORAGE_BYTES = 20_000_000_000
Provider = Literal["openai", "anthropic", "gemini"]
_STATUS = {
    "openai": OpenAIBatchStatusV1,
    "anthropic": AnthropicBatchStatusV1,
    "gemini": GeminiStudyBatchJobV1,
}


class ProcessingCapacityBusy(Exception):
    """A local capacity check deferred this create before provider contact."""


class ProviderProcessingPressure(Exception):
    """The original remote operation returned checked capacity pressure."""


class BatchCapacityDeferralV1(EvidenceModel):
    record_type: Literal["batch_capacity_deferral_v1"] = "batch_capacity_deferral_v1"
    shard_id: str


def record_capacity_deferral(owner: ManagedExecutor, shard_id: str) -> None:
    """Retain the local decision to defer a shard without a remote create."""
    with owner.repository() as repository:
        fact(
            repository,
            owner.run_id,
            owner.owner.token,
            "cursor",
            DEFERRAL + shard_id,
            BatchCapacityDeferralV1(shard_id=shard_id),
        )


def was_capacity_deferred(repository: Repository, run_id: str, shard_id: str) -> bool:
    deferral = latest(
        repository,
        run_id,
        "cursor",
        DEFERRAL + shard_id,
        BatchCapacityDeferralV1,
        require_retained=True,
    )
    if deferral is not None and deferral.shard_id != shard_id:
        raise IntegrityError("Batch capacity deferral differs from its prepared job")
    return deferral is not None


def openai_processing_capacity(
    configured: BatchProcessingCapacity | None, partition: OpenAIOrdinaryPartitionV1
) -> BatchProcessingCapacity | None:
    if (
        configured is None
        and partition.original_admission is not None
        and partition.queue_source == "caller"
        and partition.queue_budget
    ):
        return BatchProcessingCapacity(basis="total", amount=partition.queue_budget)
    return configured


class BatchProcessingReservationV1(EvidenceModel):
    record_type: Literal["batch_processing_reservation_v1"] = (
        "batch_processing_reservation_v1"
    )
    scope_sha256: SHA256
    model: str
    intent_id: SHA256
    demand: int = Field(gt=0)


class GeminiUploadReservationV1(EvidenceModel):
    record_type: Literal["gemini_upload_reservation_v1"] = (
        "gemini_upload_reservation_v1"
    )
    scope_sha256: SHA256
    upload_id: SHA256
    input_bytes: int = Field(gt=0)


def _credential_scope(
    repository: AuthorityRepository, provider: Provider, key: str
) -> str:
    return hmac.digest(
        key.encode(),
        canonical_bytes(
            ["batch-processing-v1", provider, repository.original_generation.hex()]
        ),
        "sha256",
    ).hex()


def reserve_gemini_upload(
    repository: AuthorityRepository, intent: BatchOperationIntentV1, key: str, size: int
) -> None:
    if intent.kind != "upload":
        raise IntegrityError("Only a Gemini Batch upload can reserve File storage")
    scope = _credential_scope(repository, "gemini", key)
    used = 0
    before = datetime.now(UTC) - timedelta(hours=48)
    for sibling, entity in repository.connection.execute(
        "SELECT run_id,entity_id FROM batch_facts WHERE kind='cursor' AND entity_id LIKE ? "
        "AND json_extract(record_json,'$.scope_sha256')=?",
        (FILE_SPACE + "%", scope),
    ):
        reservation = latest(
            repository,
            sibling,
            "cursor",
            entity,
            GeminiUploadReservationV1,
            require_retained=True,
        )
        if reservation is None or (
            reservation.scope_sha256,
            FILE_SPACE + reservation.upload_id,
        ) != (scope, entity):
            raise IntegrityError(
                "Gemini File reservation differs from its original upload"
            )
        if checked_local_no_forward(repository, sibling, reservation.upload_id):
            continue
        receipt = latest(
            repository,
            sibling,
            "operation",
            reservation.upload_id,
            BatchOperationReceiptV1,
            require_retained=True,
        )
        if receipt is not None and receipt.outcome == "accepted":
            if receipt.instance_id != reservation.upload_id:
                raise IntegrityError(
                    "Gemini File evidence differs from its original upload"
                )
            acknowledged = repository.connection.execute(
                "SELECT occurred_at FROM events WHERE run_id=? AND kind='artifact_registered' "
                "AND entity_kind='artifact' AND entity_id=? ORDER BY event_seq LIMIT 1",
                (sibling, bytes_digest(canonical_bytes(receipt))),
            ).fetchone()
            if (
                acknowledged is not None
                and datetime.fromisoformat(acknowledged[0]) <= before
            ):
                continue
        used += reservation.input_bytes
    if used + size > GEMINI_FILE_STORAGE_BYTES:
        raise ProcessingCapacityBusy
    fact(
        repository,
        intent.run_id,
        intent.owner_token,
        "cursor",
        FILE_SPACE + intent.instance_id,
        GeminiUploadReservationV1(
            scope_sha256=scope, upload_id=intent.instance_id, input_bytes=size
        ),
    )


def retain_provider_pressure(
    repository: AuthorityRepository,
    run_id: str,
    owner_token: str,
    operation_id: str,
    operation: Literal["upload", "create"],
) -> None:
    """Record observed pressure without inferring that a job was not created."""
    if not repository.connection.execute(
        "SELECT 1 FROM batch_operations WHERE run_id=? AND instance_id=? AND kind=?",
        (run_id, operation_id, operation),
    ).fetchone():
        raise IntegrityError("Batch capacity response lacks its durable operation")
    fact(
        repository,
        run_id,
        owner_token,
        "cursor",
        PRESSURE + operation_id,
        BatchProviderPressureV1(operation_id=operation_id, operation=operation),
    )


def unresolved_provider_pressure(
    repository: Repository, run_id: str, *, shard_id: str | None = None
) -> tuple[BatchProviderPressureV1, ...]:
    """Report checked pressure attached to the still-unresolved operation."""
    notes: list[BatchProviderPressureV1] = []
    for instance, operation in repository.connection.execute(
        "SELECT o.instance_id,o.kind FROM batch_operations o JOIN batch_facts f "
        "ON f.run_id=o.run_id AND f.kind='cursor' AND f.entity_id=?||o.instance_id "
        "WHERE o.run_id=? AND (? IS NULL OR o.shard_id=?) "
        "AND NOT EXISTS(SELECT 1 FROM batch_facts r WHERE r.run_id=o.run_id "
        "AND r.kind='operation' AND r.entity_id=o.instance_id) "
        "GROUP BY o.instance_id,o.kind ORDER BY max(f.fact_seq) DESC LIMIT 16",
        (PRESSURE, run_id, shard_id, shard_id),
    ):
        note = latest(
            repository,
            run_id,
            "cursor",
            PRESSURE + instance,
            BatchProviderPressureV1,
            require_retained=True,
        )
        if note is None or (note.operation_id, note.operation) != (instance, operation):
            raise IntegrityError("Batch pressure differs from its original operation")
        notes.append(note)
    return tuple(notes)


def reserve_processing(
    repository: AuthorityRepository,
    intent: BatchOperationIntentV1,
    *,
    provider: Provider,
    key: str,
    model: str,
    demand: int,
    capacity: BatchProcessingCapacity | None,
    job_limit: int | None,
) -> None:
    """Check and record a create reservation in the original intent transaction."""
    if intent.kind != "create":
        raise IntegrityError("Only Batch creates can reserve processing capacity")
    scope = require_processing_room(
        repository,
        intent.run_id,
        provider=provider,
        key=key,
        model=model,
        demand=demand,
        capacity=capacity,
        job_limit=job_limit,
    )
    fact(
        repository,
        intent.run_id,
        intent.owner_token,
        "cursor",
        PROCESSING + intent.instance_id,
        BatchProcessingReservationV1(
            scope_sha256=scope, model=model, intent_id=intent.instance_id, demand=demand
        ),
    )


def require_processing_room(
    repository: AuthorityRepository,
    run_id: str,
    *,
    provider: Provider,
    key: str,
    model: str,
    demand: int,
    capacity: BatchProcessingCapacity | None,
    job_limit: int | None,
) -> str:
    """Check known queue and rate limits before starting provider work."""
    scope = _credential_scope(repository, provider, key)
    if capacity is not None and demand > capacity.amount:
        raise LifecycleError(
            "validation",
            f"This prepared job needs {demand} queue units. "
            f"The original run allows {capacity.amount} units.",
        )
    if provider == "openai":
        # Count committed creates, including uncertain forwards. The provider
        # also enforces this limit across other keys and clients in the scope.
        (creations,) = repository.connection.execute(
            "SELECT count(*) FROM batch_facts f JOIN events e "
            "ON e.run_id=f.run_id AND f.entity_id=?||e.entity_id "
            "WHERE f.kind='cursor' AND json_extract(f.record_json,'$.scope_sha256')=? "
            "AND e.entity_kind='submission' AND e.kind='transition' "
            "AND e.new_state='submitting' AND julianday(e.occurred_at)>=julianday(?)",
            (PROCESSING, scope, (datetime.now(UTC) - timedelta(hours=1)).isoformat()),
        ).fetchone()
        if creations >= OPENAI_CREATES_PER_HOUR:
            raise ProcessingCapacityBusy
    if capacity is not None or job_limit is not None or provider == "gemini":
        queued, own_jobs, project_jobs = _processing_usage(
            repository,
            run_id,
            provider=provider,
            scope=scope,
            model=model,
            capacity=capacity,
        )
        if (
            capacity is not None
            and queued + demand > capacity.amount
            or job_limit is not None
            and own_jobs >= job_limit
            or provider == "gemini"
            and project_jobs >= 100
        ):
            raise ProcessingCapacityBusy
    return scope


def _processing_usage(
    repository: Repository,
    run_id: str,
    *,
    provider: Provider,
    scope: str,
    model: str,
    capacity: BatchProcessingCapacity | None,
) -> tuple[int, int, int]:
    queued = own_jobs = project_jobs = 0
    baseline = 0
    if capacity is not None and capacity.basis == "available":
        opened = repository.connection.execute(
            "SELECT event_seq FROM events WHERE run_id=? "
            "AND entity_kind='run' AND kind='created' ORDER BY event_seq LIMIT 1",
            (run_id,),
        ).fetchone()
        if opened is None:
            raise IntegrityError(
                "Batch availability lacks an original preparation baseline"
            )
        baseline = opened[0]
    for sibling, entity, admitted in repository.connection.execute(
        "SELECT DISTINCT f.run_id,f.entity_id,e.event_seq FROM batch_facts f "
        "LEFT JOIN events e ON e.run_id=f.run_id AND f.entity_id=?||e.entity_id "
        "AND e.entity_kind='submission' AND e.kind='transition' AND e.new_state='submitting' "
        "WHERE f.kind='cursor' AND f.entity_id LIKE ? "
        "AND json_extract(f.record_json,'$.scope_sha256')=?",
        (PROCESSING, PROCESSING + "%", scope),
    ):
        reservation = latest(
            repository,
            sibling,
            "cursor",
            entity,
            BatchProcessingReservationV1,
            require_retained=True,
        )
        if (
            admitted is None
            or reservation is None
            or (
                reservation.scope_sha256,
                PROCESSING + reservation.intent_id,
            )
            != (scope, entity)
        ):
            raise IntegrityError("Batch processing reservation differs from its intent")
        if checked_local_no_forward(repository, sibling, reservation.intent_id):
            continue
        status = latest(
            repository,
            sibling,
            "status",
            reservation.intent_id,
            _STATUS[provider],
            require_retained=True,
        )
        demand_remaining = reservation.demand
        if status is not None:
            submission = repository.get_submission(sibling, reservation.intent_id)
            if (status.submission_id, status.remote_id, submission.certainty) != (
                reservation.intent_id,
                submission.remote_id,
                "accepted",
            ):
                raise IntegrityError(
                    "Batch processing status differs from its acceptance"
                )
            if status.state != "running":
                continue
            if isinstance(status, AnthropicBatchStatusV1):
                if status.counts.total != reservation.demand:
                    raise IntegrityError(
                        "Messages processing counts differ from the original job"
                    )
                demand_remaining = status.counts.processing
        own_jobs += sibling == run_id
        project_jobs += 1
        if (
            capacity is not None
            and (sibling == run_id or admitted > baseline)
            and (provider == "anthropic" or reservation.model == model)
        ):
            queued += demand_remaining
    return queued, own_jobs, project_jobs


def processing_capacity_report(
    repository: Repository,
    run_id: str,
    *,
    provider: Provider,
    model: str,
    capacity: BatchProcessingCapacity,
) -> BatchProcessingCapacityStatusV1:
    """Report the same locally known allowance used by the scheduler."""
    anchor = repository.connection.execute(
        "SELECT entity_id FROM batch_facts WHERE run_id=? AND kind='cursor' "
        "AND entity_id LIKE ? ORDER BY fact_seq LIMIT 1",
        (run_id, PROCESSING + "%"),
    ).fetchone()
    reserved: int | None = None
    if anchor is not None:
        original = latest(
            repository,
            run_id,
            "cursor",
            anchor[0],
            BatchProcessingReservationV1,
            require_retained=True,
        )
        if original is None or PROCESSING + original.intent_id != anchor[0]:
            raise IntegrityError("Batch processing scope lacks its original intent")
        reserved, _, _ = _processing_usage(
            repository,
            run_id,
            provider=provider,
            scope=original.scope_sha256,
            model=model,
            capacity=capacity,
        )
    return BatchProcessingCapacityStatusV1(
        basis=capacity.basis,
        amount=capacity.amount,
        unit="physical_requests"
        if provider == "anthropic"
        else "estimated_model_input_tokens",
        known_reserved=reserved,
        known_remaining=max(0, capacity.amount - reserved)
        if reserved is not None
        else None,
    )


def original_processing_progress(
    repository: Repository, run_id: str, provider: Provider, prepared: int
) -> BatchOriginalProgressV1:
    accepted = processing = terminal = 0
    for submission, remote in repository.connection.execute(
        "SELECT s.submission_id,s.remote_id FROM submissions s JOIN batch_preparations p "
        "ON p.run_id=s.run_id AND p.shard_id=s.batch_uid WHERE s.run_id=? "
        "AND p.ordinal<? AND s.certainty='accepted'",
        (run_id, prepared),
    ):
        accepted += 1
        status = latest(
            repository,
            run_id,
            "status",
            submission,
            _STATUS[provider],
            require_retained=True,
        )
        if status is not None:
            if (status.submission_id, status.remote_id) != (submission, remote):
                raise IntegrityError("Batch status differs from its accepted original")
            processing += status.state == "running"
            terminal += status.state != "running"
    (uncertain,) = repository.connection.execute(
        "SELECT count(DISTINCT p.shard_id) FROM batch_preparations p JOIN batch_operations o "
        "ON o.run_id=p.run_id AND o.shard_id=p.shard_id WHERE p.run_id=? AND p.ordinal<? "
        "AND o.kind IN ('upload','create') AND NOT EXISTS(SELECT 1 FROM batch_facts f "
        "WHERE f.run_id=o.run_id AND f.kind='operation' AND f.entity_id=o.instance_id) "
        "AND NOT EXISTS(SELECT 1 FROM events e WHERE e.run_id=o.run_id "
        "AND e.entity_kind='submission' AND e.entity_id=o.instance_id "
        "AND e.new_state='local_forward_not_started')",
        (run_id, prepared),
    ).fetchone()
    deferred = sum(
        was_capacity_deferred(repository, run_id, shard)
        for (shard,) in repository.connection.execute(
            "SELECT p.shard_id FROM batch_preparations p JOIN batch_facts f "
            "ON f.run_id=p.run_id AND f.entity_id=?||p.shard_id AND f.kind='cursor' "
            "WHERE p.run_id=? AND p.ordinal<? AND NOT EXISTS("
            "SELECT 1 FROM batch_operations o WHERE o.run_id=p.run_id "
            "AND o.shard_id=p.shard_id AND (o.kind='create' OR NOT EXISTS("
            "SELECT 1 FROM batch_facts r WHERE r.run_id=o.run_id "
            "AND r.kind='operation' AND r.entity_id=o.instance_id)))",
            (DEFERRAL, run_id, prepared),
        )
    )
    return BatchOriginalProgressV1(
        prepared=prepared,
        accepted=accepted,
        observed_processing=processing,
        observed_terminal=terminal,
        accepted_without_status=accepted - processing - terminal,
        unsubmitted=prepared - accepted - uncertain,
        uncertain=uncertain,
        previously_capacity_deferred=deferred,
    )
