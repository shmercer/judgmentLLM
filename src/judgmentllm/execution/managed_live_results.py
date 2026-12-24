"""Retain one managed generative exchange and its complete scientific group."""

from __future__ import annotations

from judgmentllm.anthropic_transport import PreparedRequestV5
from judgmentllm.config import RunSpecV3
from judgmentllm.evidence import EvidenceIdentity, UsageContext
from judgmentllm.execution.evidence import (
    failed_invocation_receipt,
    received_evidence_receipt,
)
from judgmentllm.execution.processing import interpret, member_dependency, unsuccessful
from judgmentllm.execution.session import (
    ExecutionWork,
    acknowledgment_receipt,
    result_provenance,
)
from judgmentllm.gemini_types import PreparedRequestV6
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.authority import ReservedEvidence
from judgmentllm.persistence.authority_content import CONTENT_CHUNK_BYTES
from judgmentllm.persistence.authority_execution import ManagedExecutor
from judgmentllm.persistence.authority_repository import AuthorityRepository
from judgmentllm.persistence.evidence import (
    AuthorizationCommitment,
    EvidenceReceipt,
    evidence_digest,
    publish_evidence_receipt,
    read_authorization,
)
from judgmentllm.persistence.hashing import bytes_digest, canonical_bytes
from judgmentllm.persistence.models import (
    ArtifactIdentity,
    FailureEvidence,
    IntegrityError,
    SubmissionRecord,
    utc_now,
)
from judgmentllm.persistence.receipts import ResponseReceipt
from judgmentllm.persistence.transport_receipts import read_transport_commitment
from judgmentllm.planning import stable_id
from judgmentllm.preparation import _load_manifest  # pyright: ignore[reportPrivateUsage]
from judgmentllm.preparation.manifest import configuration_digest
from judgmentllm.production_transport import PreparedRequestV4
from judgmentllm.providers import ProviderAdapter, ProviderResponse
from judgmentllm.providers.anthropic import AnthropicRequestRejected
from judgmentllm.providers.evidence import prepare_evidence
from judgmentllm.providers.gemini import GeminiRequestRejected
from judgmentllm.providers.openai import OpenAIRequestRejected
from judgmentllm.providers.protocol import ProviderAcknowledgment

LiveWire = PreparedRequestV4 | PreparedRequestV5 | PreparedRequestV6
LiveRejected = OpenAIRequestRejected | AnthropicRequestRejected | GeminiRequestRejected


def _check_work(
    repository: AuthorityRepository,
    run_id: str,
    spec: RunSpecV3,
    work: ExecutionWork,
) -> tuple[LiveWire, AuthorizationCommitment, SubmissionRecord]:
    """Check the current catalog, frozen wire, and admitted physical intent."""
    wire = work.prepared
    if not isinstance(wire, LiveWire):
        raise IntegrityError("Managed generative results need a sealed live request.")
    manifest = _load_manifest(repository, run_id, unsealed=False)
    store = repository.receipt_store(run_id)
    authorization = read_authorization(store)
    submission = repository.get_submission(run_id, work.submission_id)
    if (
        manifest.managed_live_retry is None
        or manifest.configuration_sha256 != configuration_digest(spec)
        or authorization is None
        or authorization.manifest_sha256
        != repository.get_manifest(run_id).artifact.sha256
        or authorization.authorization.capture != spec.capture
        or submission.attempt_id != work.attempt_id
        or submission.correlation_id != work.correlation_id
        or submission.payload_sha256 != wire.payload_sha256
        or wire.transport_commitment.identity.run_id != run_id
        or wire.task_ids != repository.attempt_task_ids(run_id, work.attempt_id)
        or read_transport_commitment(store, work.attempt_id)
        != wire.transport_commitment
        or submission.state
        not in {
            "submitting",
            "uncertain",
            "acknowledged",
            "resolved",
            "confirmed_not_submitted",
        }
    ):
        raise IntegrityError(
            "Managed live evidence differs from the original operation."
        )
    return wire, authorization, submission


def retain_live_rejection(
    executor: ManagedExecutor, spec: RunSpecV3, work: ExecutionWork, error: LiveRejected
) -> EvidenceReceipt:
    """Durably settle provider nonacceptance without inventing an observation."""
    run_id, operation = executor.run_id, work.submission_id
    with executor.repository() as repository:
        wire, authorization, _ = _check_work(repository, run_id, spec, work)
        if not (
            isinstance(error, OpenAIRequestRejected)
            and isinstance(wire, PreparedRequestV4)
            or isinstance(error, AnthropicRequestRejected)
            and isinstance(wire, PreparedRequestV5)
            or isinstance(error, GeminiRequestRejected)
            and isinstance(wire, PreparedRequestV6)
        ):
            raise IntegrityError("Live rejection does not match the original provider.")
        evidence = failed_invocation_receipt(
            EvidenceReceipt,
            work,
            spec,
            run_id,
            authorization.authorization,
            bytes_digest(canonical_bytes(authorization)),
            error.usage,
            diagnostic_code=error.diagnostic_code,
            live_rejection=error.live_rejection,
            managed_generative=True,
        )
        prior = repository.get_evidence_for_submission(run_id, operation)
        if prior is not None:
            if prior != evidence:
                raise IntegrityError("Live rejection conflicts with prior evidence.")
            return prior
        prompt = repository.get_registered_artifact(run_id, wire.prompt_sha256)
        results = tuple(
            result_provenance(
                unsuccessful(
                    spec,
                    member_dependency(work.dependency, index),
                    run_id,
                    work.attempt_id,
                    "errored",
                    "transport_not_submitted",
                ),
                spec,
                manifest_sha256=authorization.manifest_sha256,
                prompt_path=prompt.relative_path,
                raw_path=None,
            )
            for index in range(len(wire.task_ids))
        )
        fact = ReservedEvidence(
            run_id,
            operation,
            evidence_digest(evidence),
            64 * 1024
            + 32 * 1024 * len(results)
            + 4
            * (
                len(canonical_bytes(evidence))
                + sum(len(canonical_bytes(row)) for row in results)
            ),
        )

        def admit() -> None:
            publish_evidence_receipt(repository.receipt_store(run_id), evidence)
            repository.transition(
                "submission", run_id, operation, "confirmed_not_submitted"
            )
            repository.transition("attempt", run_id, work.attempt_id, "not_submitted")
            repository.record_failure(
                FailureEvidence(
                    run_id=run_id,
                    attempt_id=work.attempt_id,
                    submission_id=operation,
                    kind="transport_not_submitted",
                )
            )
            repository.record_evidence(evidence, owner_token=executor.owner.token)
            repository.commit_results(
                run_id, work.attempt_id, results, failure_submission_id=operation
            )

        repository.record_reserved_fact(fact, executor.owner.token, admit)
    return evidence


def retain_live_response(
    executor: ManagedExecutor,
    adapter: ProviderAdapter,
    spec: RunSpecV3,
    work: ExecutionWork,
    acknowledgment: ProviderAcknowledgment,
    response: ProviderResponse,
) -> EvidenceReceipt:
    """Publish screened usage, evidence and scientific outcomes as one group."""
    run_id, operation = executor.run_id, work.submission_id
    with executor.repository(read_only=True) as repository:
        wire, authorization, submission = _check_work(repository, run_id, spec, work)
        prompt = repository.get_registered_artifact(run_id, wire.prompt_sha256)
        prior = repository.get_evidence_for_submission(run_id, operation)
    accepted = acknowledgment_receipt(run_id, work, acknowledgment)
    accepted.verify_submission(submission)
    if accepted.observation_key != response.observation_key:
        raise IntegrityError("Live response differs from the accepted observation.")
    observation_id = stable_id("observation", operation, response.observation_key)
    identity = EvidenceIdentity(
        run_id=run_id,
        request_uid=wire.request_uid,
        attempt_id=work.attempt_id,
        submission_id=operation,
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
        commitment=wire.output_commitment,
        response=response,
        capture=spec.capture,
        authorization=authorization.authorization,
    )
    if safe.reasoning_artifacts:
        raise IntegrityError(
            "Managed live response includes unsupported reasoning retention."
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
    receipt = ResponseReceipt(
        run_id=run_id,
        attempt_id=work.attempt_id,
        submission_id=operation,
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
        EvidenceReceipt,
        identity,
        response,
        safe,
        receipt,
        accepted,
        bytes_digest(canonical_bytes(authorization)),
        live_terminal_failure=response.live_terminal_failure,
    )
    if prior is not None:
        if prior != evidence:
            raise IntegrityError(
                "Live response conflicts with earlier committed evidence."
            )
        return prior

    try:
        parsed = adapter.parse(response, strict_output=True)
    except ValueError:
        if response.kind != "response":
            raise IntegrityError(
                "Live terminal response could not be interpreted."
            ) from None
        parsed = None
    interpreted = interpret(
        parsed,
        spec,
        work.dependency,
        run_id,
        work.attempt_id,
        contract=wire.output_commitment.contract,
    )
    results = tuple(
        result_provenance(
            row,
            spec,
            manifest_sha256=authorization.manifest_sha256,
            prompt_path=prompt.relative_path,
            raw_path=raw.relative_path
            if raw.byte_length and safe.disposition != "withheld"
            else None,
        )
        for row in interpreted.results
    )

    inline = None
    if raw.relative_path is not None and len(retained) <= CONTENT_CHUNK_BYTES:
        inline = retained
    elif raw.relative_path is not None:
        executor.stage_retained_evidence(operation, "response", raw, (retained,))
    with executor.repository() as repository:
        repository.commit_received_evidence(
            evidence,
            owner_token=executor.owner.token,
            capacity_charge=64 * 1024 + 4 * len(canonical_bytes(evidence)),
            retained_bytes=inline,
            acknowledgment=accepted,
            generative=(
                results,
                interpreted.unexpected_members,
                interpreted.unattributable_members,
            ),
        )
    return evidence
