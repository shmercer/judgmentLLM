"""Account for managed Batch creates whose exact credential scope is known."""

from __future__ import annotations

import hmac
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Literal

from pydantic import Field

from judgmentllm.batch_models import (
    AnthropicBatchStatusV1,
    BatchOperationIntentV1,
    OpenAIBatchStatusV1,
)
from judgmentllm.evidence._base import EvidenceModel
from judgmentllm.gemini_batch_models import GeminiStudyBatchJobV1
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.persistence.hashing import canonical_bytes
from judgmentllm.persistence.models import SHA256, IntegrityError
from judgmentllm.persistence.native_batch import fact, latest

if TYPE_CHECKING:
    from judgmentllm.config import BatchProcessingCapacity
    from judgmentllm.persistence.authority_repository import AuthorityRepository


PROCESSING = "batch-processing:"
OPENAI_CREATES_PER_HOUR = 2000
Provider = Literal["openai", "anthropic", "gemini"]
_STATUS = {
    "openai": OpenAIBatchStatusV1,
    "anthropic": AnthropicBatchStatusV1,
    "gemini": GeminiStudyBatchJobV1,
}


class ProcessingCapacityBusy(Exception):
    """A local capacity check deferred this create before provider contact."""


class BatchProcessingReservationV1(EvidenceModel):
    record_type: Literal["batch_processing_reservation_v1"] = (
        "batch_processing_reservation_v1"
    )
    scope_sha256: SHA256
    model: str
    intent_id: SHA256
    demand: int = Field(gt=0)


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
    scope = hmac.digest(
        key.encode(),
        canonical_bytes(
            ["batch-processing-v1", provider, repository.original_generation.hex()]
        ),
        "sha256",
    ).hex()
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
        for sibling, entity in repository.connection.execute(
            "SELECT DISTINCT run_id,entity_id FROM batch_facts "
            "WHERE kind='cursor' AND entity_id LIKE 'batch-processing:%' "
            "AND json_extract(record_json,'$.scope_sha256')=?",
            (scope,),
        ):
            reservation = latest(
                repository,
                sibling,
                "cursor",
                entity,
                BatchProcessingReservationV1,
                require_retained=True,
            )
            if reservation is None or (
                reservation.scope_sha256,
                PROCESSING + reservation.intent_id,
            ) != (scope, entity):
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
                and (sibling == run_id or capacity.basis == "total")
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
