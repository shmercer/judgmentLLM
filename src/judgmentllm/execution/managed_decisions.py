"""Checked local receipt admission for managed Decisions execution."""

from __future__ import annotations

from judgmentllm.config import RunSpecV4
from judgmentllm.decisions.transport import PreparedDecisionsRequestV1
from judgmentllm.evidence import EvidenceIdentity, UsageContext
from judgmentllm.execution.evidence import received_evidence_receipt
from judgmentllm.execution.session import ExecutionWork
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.authority_execution import ManagedExecutor
from judgmentllm.persistence.evidence import (
    DecisionsEvidenceReceiptV2,
    DecisionsEvidenceReceiptV3,
    DecisionsEvidenceReceiptV4,
    DecisionsEvidenceReceiptV5,
    read_authorization,
)
from judgmentllm.persistence.hashing import bytes_digest, canonical_bytes
from judgmentllm.persistence.models import ArtifactIdentity, IntegrityError, utc_now
from judgmentllm.persistence.receipts import (
    AcknowledgmentReceiptV2,
    AcknowledgmentReceiptV3,
    AcknowledgmentReceiptV4,
    AcknowledgmentReceiptV5,
    ResponseReceipt,
    read_acknowledgment,
)
from judgmentllm.persistence.transport_receipts import read_transport_commitment
from judgmentllm.planning import stable_id
from judgmentllm.preparation import _load_manifest  # pyright: ignore[reportPrivateUsage]
from judgmentllm.preparation.manifest import (
    ExecutableRunManifestV8,
    configuration_digest,
)
from judgmentllm.providers import ProviderResponse
from judgmentllm.providers.evidence import prepare_evidence

_RECEIPTS = {
    AcknowledgmentReceiptV2: DecisionsEvidenceReceiptV2,
    AcknowledgmentReceiptV3: DecisionsEvidenceReceiptV3,
    AcknowledgmentReceiptV4: DecisionsEvidenceReceiptV4,
    AcknowledgmentReceiptV5: DecisionsEvidenceReceiptV5,
}


def retain_decisions_response(
    executor: ManagedExecutor,
    spec: RunSpecV4,
    work: ExecutionWork,
    response: ProviderResponse,
) -> DecisionsEvidenceReceiptV2:
    """Record an accepted response from approved bytes with no transport under a fence."""
    wire = work.prepared
    if (
        not isinstance(wire, PreparedDecisionsRequestV1)
        or response.decisions_replay is not None
    ):
        raise IntegrityError(
            "Managed Decisions capture requires the accepted original response."
        )
    physical = wire.transport_commitment.identity
    run_id, submission_id = executor.run_id, work.submission_id
    if (
        physical.run_id,
        physical.attempt_id,
        physical.submission_id,
        physical.correlation_id,
    ) != (run_id, work.attempt_id, submission_id, work.correlation_id):
        raise IntegrityError(
            "Managed Decisions capture belongs to another physical operation."
        )
    original_sha256 = bytes_digest(response.raw)
    with executor.repository(read_only=True) as repository:
        store = repository.receipt_store(run_id)
        manifest = _load_manifest(repository, run_id, unsealed=False)
        authorization = read_authorization(store)
        acknowledgment = read_acknowledgment(store, submission_id)
        prior = repository.get_evidence_for_submission(run_id, submission_id)
        if (
            not isinstance(manifest, ExecutableRunManifestV8)
            or manifest.configuration_sha256 != configuration_digest(spec)
            or authorization is None
            or authorization.manifest_sha256
            != repository.get_manifest(run_id).artifact.sha256
            or authorization.authorization.capture != spec.capture
            or not isinstance(acknowledgment, AcknowledgmentReceiptV2)
            or read_transport_commitment(store, work.attempt_id)
            != wire.transport_commitment
            or acknowledgment.observation_key != response.observation_key
            or acknowledgment.response_evidence.request_uid != wire.request_uid
            or acknowledgment.response_evidence.response_sha256 != original_sha256
            or acknowledgment.response_evidence.response_byte_length
            != len(response.raw)
        ):
            raise IntegrityError(
                "Managed Decisions capture differs from accepted evidence."
            )
        acknowledgment.verify_submission(
            repository.get_submission(run_id, submission_id)
        )
    receipt_type = _RECEIPTS.get(type(acknowledgment))
    if receipt_type is None:
        raise IntegrityError(
            "Managed Decisions capture has an unsupported acknowledgment."
        )
    observation_id = stable_id("observation", submission_id, response.observation_key)
    identity = EvidenceIdentity(
        run_id=run_id,
        request_uid=wire.request_uid,
        attempt_id=work.attempt_id,
        submission_id=submission_id,
        observation_id=observation_id,
    )
    safe = prepare_evidence(
        identity=identity,
        context=UsageContext.model_validate(
            {
                "provider": spec.provider,
                "endpoint": spec.endpoint,
                "requested_model": spec.model,
                "observation_kind": response.kind,
                "invocation_kind": "managed_bulk_live"
                if spec.execution.mode == "bulk_live"
                else "unknown",
            }
        ),
        commitment=None,
        response=response,
        capture=spec.capture,
        authorization=authorization.authorization,
    )
    if safe.reasoning or safe.reasoning_artifacts or safe.service_tier is not None:
        raise IntegrityError(
            "Managed Decisions capture contains unrelated provider evidence."
        )
    retained = safe.retained_response or b""
    digest = bytes_digest(retained)
    raw = (
        ArtifactIdentity(
            sha256=digest,
            byte_length=len(retained),
            media_type="application/json",
            relative_path=f"objects/{digest[:2]}/{digest}",
        )
        if spec.capture == "full"
        else ArtifactStore.hash_only(digest, len(retained), "application/json")
    )
    observed = ResponseReceipt(
        run_id=run_id,
        attempt_id=work.attempt_id,
        submission_id=submission_id,
        correlation_id=work.correlation_id,
        payload_sha256=wire.payload_sha256,
        observation_id=observation_id,
        observation_key=response.observation_key,
        kind=response.kind,
        raw=raw,
        capture=spec.capture,
        received_at=prior.response_receipt.received_at
        if prior is not None and prior.response_receipt is not None
        else utc_now(),
    )
    evidence = received_evidence_receipt(
        receipt_type,
        identity,
        response,
        safe,
        observed,
        acknowledgment,
        bytes_digest(canonical_bytes(authorization)),
    )
    assert isinstance(evidence, DecisionsEvidenceReceiptV2)
    if prior is not None:
        if prior != evidence:
            raise IntegrityError(
                "Reopened Decisions capture differs from committed evidence."
            )
        return evidence
    if raw.relative_path is not None:
        executor.stage_retained_evidence(submission_id, "response", raw, (retained,))
    with executor.repository() as repository:
        repository.commit_received_evidence(
            evidence,
            owner_token=executor.owner.token,
            capacity_charge=64 * 1024 + 4 * len(canonical_bytes(evidence)),
        )
    return evidence
