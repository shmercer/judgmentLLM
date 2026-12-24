"""Internal immutable capture grants, separate from RunSpec and manifests."""

from __future__ import annotations

from typing import TYPE_CHECKING

from judgmentllm.config import RunSpecification
from judgmentllm.evidence import (
    EvidenceIdentity,
    ReportedUsageInput,
    UsageContext,
    extract_provider_usage,
)
from judgmentllm.evidence.live_retry import LiveRejection, LiveTerminalFailure
from judgmentllm.evidence.reasoning import ReasoningAuthorization
from judgmentllm.evidence.usage import InvocationFailureCode
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.evidence import (
    AuthorizationCommitment,
    DecisionsEvidenceReceiptV3,
    EvidenceReceipt,
    publish_authorization,
)
from judgmentllm.persistence.hashing import bytes_digest, canonical_bytes
from judgmentllm.persistence.models import (
    ArtifactIdentity,
    ArtifactIntegrityError,
    IntegrityError,
)
from judgmentllm.persistence.receipt_store import ReceiptWriter
from judgmentllm.persistence.receipts import (
    AcknowledgmentReceipt,
    GeminiDecisionsRejectionEvidenceV1,
    ResponseReceipt,
    TypeSafeRejectionEvidenceV1,
)
from judgmentllm.planning import stable_id
from judgmentllm.providers import MockAdapter, ProviderAdapter, ProviderResponse
from judgmentllm.providers.evidence import PreparedEvidence

if TYPE_CHECKING:
    from judgmentllm.execution.session import ExecutionWork


def committed_authorization(
    store: ReceiptWriter[object],
    *,
    run_id: str,
    manifest_sha256: str,
    provider: str,
    capture: str,
    adapter: ProviderAdapter,
) -> tuple[ReasoningAuthorization, str]:
    """Publish before submission; reopening uses the immutable grant unchanged."""
    supplied = getattr(adapter, "evidence_authorization", None)
    if supplied is not None and not isinstance(supplied, ReasoningAuthorization):
        raise IntegrityError("invalid evidence authorization")
    policy = supplied or ReasoningAuthorization.model_validate({"capture": capture})
    if policy.capture != capture or (
        policy.retention != "none"
        and (provider != "mock" or not isinstance(adapter, MockAdapter))
    ):
        raise IntegrityError("evidence authorization is not permitted")
    try:
        encoded = store.read_reference("evidence-authorization.json", max_bytes=65_536)
    except FileNotFoundError:
        encoded = None
    except (ArtifactIntegrityError, OSError):
        raise IntegrityError("evidence authorization is unavailable") from None
    if encoded is not None:
        try:
            existing = AuthorizationCommitment.model_validate_json(encoded)
            if len(encoded) > 65536 or canonical_bytes(existing) != encoded:
                raise ValueError
            if (existing.run_id, existing.manifest_sha256, existing.provider) != (
                run_id,
                manifest_sha256,
                provider,
            ) or existing.authorization.capture != capture:
                raise ValueError
            if supplied is not None and supplied != existing.authorization:
                raise ValueError
            if existing.authorization.retention != "none" and (
                provider != "mock" or not isinstance(adapter, MockAdapter)
            ):
                raise ValueError
        except ValueError:
            raise IntegrityError("evidence authorization conflicts") from None
        digest = bytes_digest(encoded)
        store.verify(
            ArtifactIdentity(
                sha256=digest,
                byte_length=len(encoded),
                media_type="application/json",
                relative_path=f"objects/{digest[:2]}/{digest}",
            )
        )
        return existing.authorization, digest
    commitment = AuthorizationCommitment(
        run_id=run_id,
        manifest_sha256=manifest_sha256,
        provider=provider,
        authorization=policy,
        source="synthetic_fixture" if policy.retention != "none" else "ordinary",
    )
    artifact = publish_authorization(store, commitment)
    return policy, artifact.sha256


def received_evidence_receipt(
    receipt_type: type[EvidenceReceipt],
    identity: EvidenceIdentity,
    response: ProviderResponse,
    prepared: PreparedEvidence,
    receipt: ResponseReceipt,
    acknowledgment: AcknowledgmentReceipt,
    authorization_sha256: str,
    *,
    assessment_diagnostic: object = None,
    live_terminal_failure: LiveTerminalFailure | None = None,
) -> EvidenceReceipt:
    """Bind policy-checked evidence to its accepted physical observation."""
    production = issubclass(receipt_type, DecisionsEvidenceReceiptV3)
    validation = response.evidence.decisions_validation if response.evidence else None
    original = None
    if production and validation is not None:
        original = ArtifactStore.hash_only(
            validation.original_sha256,
            validation.original_byte_length,
            "application/json",
        )
    elif prepared.original_sha256:
        original = ArtifactStore.hash_only(
            prepared.original_sha256, len(response.raw), "application/json"
        )
    return receipt_type.model_validate(
        dict(
            **(
                {
                    "validation": validation,
                    "retained_kind": response.evidence.decisions_retained_kind,
                }
                if production and response.evidence is not None
                else {}
            ),
            identity=identity,
            correlation_id=receipt.correlation_id,
            payload_sha256=receipt.payload_sha256,
            acknowledgment_sha256=bytes_digest(canonical_bytes(acknowledgment)),
            response_receipt_sha256=bytes_digest(canonical_bytes(receipt)),
            response_receipt=receipt,
            observation_key=receipt.observation_key,
            remote_id=acknowledgment.remote_id,
            capture=receipt.capture,
            authorization=prepared.authorization,
            authorization_sha256=authorization_sha256,
            usage=prepared.usage,
            service_tier=prepared.service_tier,
            assessment_diagnostic=assessment_diagnostic,
            live_terminal_failure=live_terminal_failure,
            order=prepared.order,
            reasoning=prepared.reasoning,
            original=original,
            retained=receipt.raw,
            response_retention="omitted"
            if prepared.disposition == "withheld"
            else prepared.disposition,
        )
    )


def failed_invocation_receipt(
    receipt_type: type[EvidenceReceipt],
    work: ExecutionWork,
    spec: RunSpecification,
    run_id: str,
    authorization: ReasoningAuthorization,
    authorization_sha256: str,
    reported: ReportedUsageInput | None,
    *,
    transient: bool = False,
    retry_after: float | None = None,
    diagnostic_code: InvocationFailureCode | None = None,
    rejection: TypeSafeRejectionEvidenceV1
    | GeminiDecisionsRejectionEvidenceV1
    | None = None,
    live_rejection: LiveRejection | None = None,
    managed_generative: bool = False,
) -> EvidenceReceipt:
    """Record only definitive invocation evidence, without inventing an observation."""
    identity = EvidenceIdentity(
        run_id=run_id,
        request_uid=work.prepared.request_uid,
        attempt_id=work.attempt_id,
        submission_id=work.submission_id,
    )
    usage = extract_provider_usage(
        identity,
        UsageContext.model_validate(
            {
                "provider": spec.provider,
                "endpoint": spec.endpoint,
                "requested_model": spec.model,
                "observation_kind": "invocation",
                "definitive_failure_id": stable_id("failure", work.submission_id),
                "invocation_failure_code": diagnostic_code,
                "invocation_kind": "managed_bulk_live"
                if spec.execution.mode == "bulk_live"
                else "live"
                if managed_generative
                else "unknown",
            }
        ),
        reported,
    )
    return receipt_type.model_validate(
        dict(
            **({"rejection": rejection} if rejection is not None else {}),
            identity=identity,
            correlation_id=work.correlation_id,
            payload_sha256=work.prepared.payload_sha256,
            capture=spec.capture,
            authorization=authorization,
            authorization_sha256=authorization_sha256,
            usage=usage,
            response_retention="omitted",
            failure_transient=transient,
            failure_retry_after=retry_after,
            live_rejection=live_rejection,
        )
    )
