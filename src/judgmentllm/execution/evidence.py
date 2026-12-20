"""Internal immutable capture grants, separate from RunSpec and manifests."""

from __future__ import annotations

from judgmentllm.evidence import EvidenceIdentity
from judgmentllm.evidence.reasoning import ReasoningAuthorization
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
from judgmentllm.persistence.receipts import AcknowledgmentReceipt, ResponseReceipt
from judgmentllm.providers import MockAdapter, ProviderAdapter, ProviderResponse
from judgmentllm.providers.evidence import PreparedEvidence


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
            order=prepared.order,
            reasoning=prepared.reasoning,
            original=original,
            retained=receipt.raw,
            response_retention="omitted"
            if prepared.disposition == "withheld"
            else prepared.disposition,
        )
    )
