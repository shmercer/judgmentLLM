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
from judgmentllm.persistence.native_batch import fact, latest

if TYPE_CHECKING:
    from judgmentllm.persistence.authority_repository import AuthorityRepository


PROCESSING = "batch-processing:"
PRESSURE = "batch-provider-pressure:"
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
                raise IntegrityError(
                    "Batch processing reservation differs from its intent"
                )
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
