"""Checked catalog bindings for existing provider Batch approvals."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Literal

from pydantic import AwareDatetime

from judgmentllm.batch_models import BatchOperationIntentV1
from judgmentllm.evidence._base import EvidenceModel
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.models import ID
from judgmentllm.persistence.hashing import bytes_digest, canonical_bytes
from judgmentllm.persistence.models import SHA256, IntegrityError
from judgmentllm.persistence.native_batch import (
    put,
    read_reference,
    read_registered_metadata,
    register,
    stopped,
)

if TYPE_CHECKING:
    from judgmentllm.persistence.authority_repository import AuthorityRepository


class ManagedBatchApprovalV1(EvidenceModel):
    """Wrap exact provider authorization evidence in its original managed scope."""

    managed_approval_version: Literal[1] = 1
    run_id: ID
    catalog_generation_sha256: SHA256
    manifest_sha256: SHA256
    provider: ID
    endpoint: ID
    model: ID
    service_id: ID
    provider_approval_sha256: SHA256
    expires_at: AwareDatetime | None = None


class ManagedBatchDispatchV1(EvidenceModel):
    """Audit the explicit control that admitted one immutable operation."""

    managed_dispatch_version: Literal[1] = 1
    approval: ManagedBatchApprovalV1
    action: Literal["submit", "advance", "cancel", "retry"]
    intent_sha256: SHA256


def require_current_batch_approval(approval: ManagedBatchApprovalV1) -> None:
    if approval.expires_at is not None and approval.expires_at <= datetime.now(UTC):
        raise LifecycleError(
            "validation",
            "Managed Batch approval has expired",
            reason="batch_approval_expired",
        )


def _approval_reference(approval: ManagedBatchApprovalV1) -> str:
    return f"batch/managed-approvals/{bytes_digest(canonical_bytes(approval))}.json"


def _dispatch_reference(instance_id: str) -> str:
    return f"batch/managed-dispatch/{instance_id}.json"


def verify_batch_approval(
    repository: AuthorityRepository, approval: ManagedBatchApprovalV1
) -> None:
    """Verify the scope and retained provider evidence without deciding liveness."""
    run_id = approval.run_id
    run = repository.get_run(run_id)
    if (
        approval.catalog_generation_sha256
        != bytes_digest(repository.original_generation)
        or approval.manifest_sha256 != run.manifest_sha256
        or (approval.provider, approval.endpoint, approval.model)
        != (run.provider, run.endpoint, run.model)
    ):
        raise IntegrityError(
            "Managed Batch approval differs from its original catalog or run seal."
        )
    evidence = read_registered_metadata(
        repository, run_id, approval.provider_approval_sha256
    )
    if bytes_digest(evidence) != approval.provider_approval_sha256:
        raise IntegrityError(
            "Managed Batch approval differs from its retained provider evidence."
        )


def register_batch_approval(
    repository: AuthorityRepository, approval: ManagedBatchApprovalV1
) -> None:
    """Register an explicitly verified approval under the owning checked write."""
    if not repository.connection.in_transaction:
        raise IntegrityError("Managed Batch approval requires a checked transaction.")
    verify_batch_approval(repository, approval)
    require_current_batch_approval(approval)
    artifact = put(
        repository, approval.run_id, approval, reference=_approval_reference(approval)
    )
    register(repository, approval.run_id, artifact)


def _verify_dispatch(
    repository: AuthorityRepository,
    intent: BatchOperationIntentV1,
    dispatch: ManagedBatchDispatchV1,
) -> None:
    approval = dispatch.approval
    if (
        (intent.run_id, intent.manifest_sha256, intent.service_id)
        != (approval.run_id, approval.manifest_sha256, approval.service_id)
        or dispatch.intent_sha256 != bytes_digest(canonical_bytes(intent))
        or (dispatch.action == "cancel") != (intent.kind == "cancel")
    ):
        raise IntegrityError(
            "Managed Batch dispatch differs from its approved operation."
        )
    require_registered_batch_approval(repository, approval)


def require_registered_batch_approval(
    repository: AuthorityRepository, approval: ManagedBatchApprovalV1
) -> None:
    verify_batch_approval(repository, approval)
    if (
        read_reference(
            repository,
            approval.run_id,
            _approval_reference(approval),
            ManagedBatchApprovalV1,
            registered=True,
        )
        != approval
    ):
        raise IntegrityError(
            "Managed Batch dispatch requires its original registered approval."
        )


def register_batch_dispatch(
    repository: AuthorityRepository,
    intent: BatchOperationIntentV1,
    dispatch: ManagedBatchDispatchV1,
) -> None:
    """Bind the live action and the exact intent in the capacity transaction."""
    _verify_dispatch(repository, intent, dispatch)
    require_current_batch_approval(dispatch.approval)
    if dispatch.action == "cancel":
        if not stopped(repository, intent.run_id, "cancel_all"):
            raise IntegrityError(
                "Managed Batch cancel requires a checked remote cancellation request."
            )
    elif (
        stopped(repository, intent.run_id)
        or repository.get_run(intent.run_id).state == "cancelled"
    ):
        raise IntegrityError("Managed Batch scheduling was stopped.")
    artifact = put(
        repository,
        intent.run_id,
        dispatch,
        reference=_dispatch_reference(intent.instance_id),
    )
    register(repository, intent.run_id, artifact)


def read_batch_dispatch(
    repository: AuthorityRepository, intent: BatchOperationIntentV1
) -> ManagedBatchDispatchV1:
    """Read approval evidence for the original operation, including after expiry."""
    dispatch = read_reference(
        repository,
        intent.run_id,
        _dispatch_reference(intent.instance_id),
        ManagedBatchDispatchV1,
        registered=True,
    )
    if dispatch is None:
        raise IntegrityError("Managed Batch operation lacks checked dispatch approval.")
    _verify_dispatch(repository, intent, dispatch)
    return dispatch
