"""Bounded execution and evidence-based recovery; internal Subphase 3 services.

All preparation/repository/receipt operations live on one dedicated I/O thread.
The event loop holds only bounded queues and a fixed set of provider workers.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import cast

from judgmentllm import gemini_types, vertex_types
from judgmentllm._auth import _resolve_credentials  # pyright: ignore[reportPrivateUsage]
from judgmentllm._bulk_dispatch import (
    BulkDispatch,
    BulkPermit,
    BulkTokenBoundError,
)
from judgmentllm.config import RunSpecification, RunSpecV3
from judgmentllm.decisions.transport import (
    PreparedDecisionsRequestV1,
    PreparedDecisionsRequestV2,
    PreparedDecisionsRequestV3,
    PreparedDecisionsRequestV4,
)
from judgmentllm.evidence import ReportedUsageInput
from judgmentllm.evidence.usage import InvocationFailureCode
from judgmentllm.execution.durable_evidence import DurableEvidence
from judgmentllm.execution.gemini_cache import (
    GeminiCacheCohort,
    GeminiCacheIntent,
    GeminiCachePlan,
    GeminiCacheReceipt,
    RunOwnedGeminiCache,
    seal_gemini_cache_plan,
)
from judgmentllm.execution.processing import Result, interpret, unsuccessful
from judgmentllm.execution.retry import (
    DEFAULT_RETRY_POLICY,
    allows_additional_attempts,
    authorize_automatic_retry,
    automatic_retry_id,
    explicit_retry_account_unverified,
    pending_attempt_counts,
    prepare_subset_retry,
    require_additional_attempts,
    require_explicit_retry_account,
    unsent_explicit_retry,
)
from judgmentllm.output_commitments import validate_output_commitment
from judgmentllm.persistence.bulk import (
    BulkReservation,
    committed_reservations,
    event_high_water,
    publish_reservation,
)
from judgmentllm.persistence.decisions_account import (
    OpenAIDecisionsAccountProofV1,
    read_account_proof,
    register_account_proof,
)
from judgmentllm.persistence.decisions_invocations import read_invocation
from judgmentllm.persistence.evidence import (
    DecisionsEvidenceReceiptV3,
    DecisionsEvidenceReceiptV4,
    commit_received_observation,
    read_evidence_receipt,
)
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import (
    AttemptRecord,
    ExecutionSummary,
    FailureEvidence,
    IntegrityError,
    RequestRecord,
    SubmissionRecord,
    TaskRecord,
    utc_now,
)
from judgmentllm.persistence.original_live_account import (
    verify_original_live_credential,
)
from judgmentllm.persistence.ownership import ExecutorOwnership
from judgmentllm.persistence.receipts import (
    AcknowledgmentReceipt,
    AcknowledgmentReceiptV2,
    AcknowledgmentReceiptV3,
    AcknowledgmentReceiptV4,
    AcknowledgmentReceiptV5,
    GeminiDecisionsRejectionEvidenceV1,
    ResponseReceipt,
    TypeSafeRejectionEvidenceV1,
    apply_acknowledgment,
    publish_acknowledgment,
    read_acknowledgment,
    read_receipt,
)
from judgmentllm.persistence.repository import ReadOnlyRepository, Repository
from judgmentllm.planning import stable_id
from judgmentllm.preparation import (
    PreparationError,
    PreparedRun,
    RequestDependency,
    _load_manifest,  # pyright: ignore[reportPrivateUsage]
    open_prepared_run,
    preflight_run_write,  # pyright: ignore[reportPrivateUsage]
)
from judgmentllm.preparation.manifest import (
    ExecutableRunManifestV4,
    ExecutableRunManifestV8,
)
from judgmentllm.prompts import RenderedPrompt, RenderedPromptV2
from judgmentllm.providers import (
    PreparedRequest,
    PreparedRequestV2,
    ProviderAcknowledgment,
    ProviderAdapter,
    ProviderError,
    ProviderResponse,
)
from judgmentllm.providers.openai import OpenAIAdapter
from judgmentllm.providers.protocol import (
    ProviderAcknowledgmentV2,
    ProviderAcknowledgmentV3,
    ProviderAcknowledgmentV4,
    ProviderAcknowledgmentV5,
)

Fault = Callable[[str, str], None]

_DECISIONS_ACKNOWLEDGMENTS: dict[
    type[PreparedRequest],
    tuple[type[ProviderAcknowledgmentV2], type[AcknowledgmentReceiptV2]],
] = {
    PreparedDecisionsRequestV1: (ProviderAcknowledgmentV2, AcknowledgmentReceiptV2),
    PreparedDecisionsRequestV2: (ProviderAcknowledgmentV3, AcknowledgmentReceiptV3),
    PreparedDecisionsRequestV3: (ProviderAcknowledgmentV4, AcknowledgmentReceiptV4),
    PreparedDecisionsRequestV4: (ProviderAcknowledgmentV5, AcknowledgmentReceiptV5),
}


@dataclass(frozen=True)
class ExecutionWork:
    dependency: RequestDependency
    prepared: PreparedRequest
    attempt_id: str
    submission_id: str
    correlation_id: str


def acknowledgment_receipt(
    run_id: str, work: ExecutionWork, acknowledgment: ProviderAcknowledgment
) -> AcknowledgmentReceipt:
    """Keep the same route-specific invocation binding across storage formats."""
    types = _DECISIONS_ACKNOWLEDGMENTS.get(type(work.prepared))
    if isinstance(work.prepared, PreparedDecisionsRequestV1):
        if (
            types is None
            or not isinstance(acknowledgment, ProviderAcknowledgmentV2)
            or type(acknowledgment) is not types[0]
            or acknowledgment.response_evidence.request_uid != work.prepared.request_uid
        ):
            raise IntegrityError(
                "Decisions acceptance lacks invocation-bound complete response evidence"
            )
    elif isinstance(acknowledgment, ProviderAcknowledgmentV2):
        raise IntegrityError("historical attempts cannot acquire Decisions acceptance")
    values = {
        "run_id": run_id,
        "attempt_id": work.attempt_id,
        "submission_id": work.submission_id,
        "correlation_id": work.correlation_id,
        "payload_sha256": work.prepared.payload_sha256,
        "remote_id": acknowledgment.remote_id,
        "observation_key": acknowledgment.observation_key,
    }
    if types is not None and isinstance(acknowledgment, ProviderAcknowledgmentV2):
        return types[1].model_validate(
            {**values, "response_evidence": acknowledgment.response_evidence}
        )
    return AcknowledgmentReceipt.model_validate(values)


def result_provenance(
    result: Result,
    spec: RunSpecification,
    *,
    manifest_sha256: str,
    prompt_path: str | None,
    raw_path: str | None,
) -> Result:
    """Apply the public normalized provenance fields for either storage format."""
    data = result.model_dump()
    data.update(
        manifest_sha256=manifest_sha256,
        mode=spec.execution.mode,
        tier=spec.execution.tier,
        prompt_path=prompt_path,
        raw_response_path=raw_path,
    )
    return type(result).model_validate(data)


class ExecutionSession:
    def __init__(
        self,
        run_id: str,
        store: str | Path,
        adapter: ProviderAdapter,
        spec: RunSpecification | None,
        use_frozen_snapshot: bool,
        fault: Fault | None,
        *,
        preparation_seal: str | None = None,
        expected_manifest_sha256: str | None = None,
        selected_retry_ids: frozenset[str] | None = None,
    ) -> None:
        self.run_id = run_id
        self.adapter = adapter
        self.fault = fault
        self.retry_policy = DEFAULT_RETRY_POLICY
        self.selected_retry_ids = selected_retry_ids
        self.original_credential_binding: str | None = None
        with ReadOnlyRepository(store) as inspection:
            preflight_run_write(inspection, run_id)
        self.bootstrap = Repository(store)
        self.ownership = ExecutorOwnership(self.bootstrap, run_id)
        self.prepared: PreparedRun | None = None
        try:
            owner = self.ownership.acquire()
            self.token = owner.token
            run = self.bootstrap.get_run(run_id)
            if (
                expected_manifest_sha256 is not None
                and expected_manifest_sha256 != run.manifest_sha256
            ):
                raise PreparationError("saved run seal differs")
            if preparation_seal is not None and (
                preparation_seal != run.manifest_sha256
                or spec is not None
                or use_frozen_snapshot
            ):
                raise PreparationError(
                    "bound Decisions start requires the original preparation"
                )
            original_context_sha256 = None
            capability_resolver = adapter.capabilities
            if (
                isinstance(adapter, OpenAIAdapter)
                and expected_manifest_sha256 is not None
                and expected_manifest_sha256 == run.manifest_sha256
            ):
                original = _load_manifest(self.bootstrap, run_id, unsealed=False)
                if (
                    isinstance(original, ExecutableRunManifestV4)
                    and original.original_live_store_sha256 is not None
                ):
                    original_context_sha256 = original.transport_context_sha256
                    capability_resolver = partial(
                        adapter.capabilities,
                        original_context_sha256=original_context_sha256,
                    )
            self.prepared = open_prepared_run(
                run_id,
                store=store,
                spec=spec,
                capability_resolver=capability_resolver,
                use_frozen_snapshot=use_frozen_snapshot,
                owner_token=self.token,
                transport_context=getattr(adapter, "transport_context", None),
            )
            self.repository = self.prepared.repository
            self.spec = self.prepared.spec
            manifest = self.prepared.manifest
            if (
                manifest.original_live_store_sha256 is not None
                and expected_manifest_sha256 != self.prepared.manifest_sha256
            ):
                raise PreparationError(
                    "original live execution requires the saved seal"
                )
            self.bound_start = (
                isinstance(manifest, ExecutableRunManifestV8)
                and manifest.bound_start_identity_sha256 is not None
            )
            if self.bound_start and preparation_seal != self.prepared.manifest_sha256:
                raise PreparationError(
                    "bound Decisions start requires the original preparation seal"
                )
            self.bulk_live = self.spec.execution.mode == "bulk_live"
            self.prior_debits = False
            if self.bulk_live:
                self.repository.require_bulk_storage()
                for _ in committed_reservations(
                    self.repository,
                    self.run_id,
                    self.prepared.manifest_sha256,
                    self.spec.execution.bulk_limits,
                    event_cut=event_high_water(self.repository, self.run_id),
                ):
                    self.prior_debits = True
            self.evidence = DurableEvidence(self)
            policy = getattr(self.prepared.manifest, "service_policy", None)
            self.tier_review_required = False
            if policy is not None:
                for receipt in self.repository.iter_evidence(run_id):
                    tier = receipt.service_tier
                    if tier is not None:
                        if tier.outcome == "unexpected":
                            raise IntegrityError(
                                "served tier conflicts with the sealed service policy"
                            )
                        self.tier_review_required |= tier.requires_tier_review
            if (
                isinstance(adapter, OpenAIAdapter)
                and original_context_sha256 is not None
            ):
                adapter.validate_new_run(
                    self.spec, original_context_sha256=original_context_sha256
                )
            elif manifest.original_live_store_sha256 is not None:
                getattr(adapter, "validate_new_run", adapter.validate)(self.spec)
            else:
                adapter.validate(self.spec)
            self.ordinal = self.repository.get_execution_checkpoint(run_id)
            self.dependencies: Iterator[RequestDependency] = (
                self.prepared.iter_request_dependencies(start_ordinal=self.ordinal)
            )
            self.existing = self.repository.iter_attempts(run_id)
            context = getattr(adapter, "transport_context", None)
            if getattr(context, "kind", "").endswith("-study-candidate-v1"):
                from judgmentllm.study.execution import selected_attempts

                self.existing = selected_attempts(adapter, self.existing)
            self.cancelled = run.state == "cancelled"
            self.task_ordinal = int(
                self.repository.connection.execute(
                    "SELECT COALESCE(MAX(scheduling_ordinal)+1,0) FROM tasks WHERE run_id=?",
                    (run_id,),
                ).fetchone()[0]
            )
            self.concurrency = self.spec.execution.concurrency
            if self.cancelled:
                self.cancel()
            self.held_explicit_retries = 0
            with self.transaction():
                state = self.repository.get_run(run_id).state
                manifest = self.prepared.manifest
                if explicit_retry_account_unverified(manifest):
                    pending, self.held_explicit_retries = pending_attempt_counts(
                        self.repository, run_id
                    )
                    if (
                        state
                        in {"submitted", "running", "partial", "failed", "completed"}
                        and pending == self.held_explicit_retries > 0
                        and self.ordinal >= manifest.initial_transport_count
                    ):
                        require_explicit_retry_account(manifest)
                if state == "submitted":
                    self.repository.transition("run", run_id, run_id, "running")
                elif state in {"partial", "failed"}:
                    self.repository.transition("run", run_id, run_id, "running")
                elif state == "completed":
                    pending = self.repository.connection.execute(
                        "SELECT authorization_id FROM attempts WHERE run_id=? AND state='prepared' LIMIT 1",
                        (run_id,),
                    ).fetchone()
                    if pending is not None:
                        self.repository.transition(
                            "run",
                            run_id,
                            run_id,
                            "running",
                            authorization_id=pending[0],
                        )
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        try:
            if self.prepared is not None:
                self.prepared.close()
        finally:
            try:
                self.ownership.release()
            finally:
                self.bootstrap.close()

    def cancel(self) -> ExecutionSummary:
        from judgmentllm.execution.cancellation import cancel_owned

        self.cancelled = True
        return cancel_owned(self.repository, self.run_id, self.token)

    def transaction(self) -> AbstractContextManager[None]:
        return self.repository.execution_transaction(self.run_id, self.token)

    def checkpoint(self, stage: str, request_uid: str = "") -> None:
        if self.fault is not None:
            self.fault(stage, request_uid)

    def verify(self) -> None:
        """Recheck the durable seal and current restrictions before more work."""
        assert self.prepared is not None
        reference = self.repository.get_manifest(self.run_id)
        raw = self.prepared.store.read(reference.artifact)
        fixed = self.prepared.store.root / "manifest.json"
        try:
            valid = not fixed.is_symlink() and fixed.read_bytes() == raw
        except OSError:
            valid = False
        if not valid or bytes_digest(raw) != self.prepared.manifest_sha256:
            raise IntegrityError("sealed manifest changed during execution")
        if self.prepared.manifest.original_live_store_sha256 is not None:
            from judgmentllm.preparation.store_identity import (
                original_live_store_digest,
                require_original_live_store_path,
            )

            require_original_live_store_path(self.repository.root, self.run_id)
            if (
                self.prepared.manifest.original_live_store_sha256
                != original_live_store_digest(
                    self.repository.root,
                    self.run_id,
                    version=self.prepared.manifest.original_live_store_identity_version,
                )
            ):
                raise IntegrityError("original live store changed during execution")
        adapter = self.adapter
        manifest = self.prepared.manifest
        resolve_capabilities = adapter.capabilities
        validate = adapter.validate
        if (
            isinstance(adapter, OpenAIAdapter)
            and isinstance(manifest, ExecutableRunManifestV4)
            and manifest.original_live_store_sha256 is not None
        ):
            original_context_sha256 = manifest.transport_context_sha256
            resolve_capabilities = partial(
                adapter.capabilities, original_context_sha256=original_context_sha256
            )
            validate = partial(
                adapter.validate, original_context_sha256=original_context_sha256
            )
        current = resolve_capabilities(self.spec)
        self.prepared.verify_compatibility(capabilities=current)
        self.prepared.capabilities = current
        validate(self.spec)

    def prepare_attempt(
        self, dependency: RequestDependency, attempt_id: str, *, initial: bool = False
    ) -> PreparedRequest:
        """Reconstruct pinned V3 bytes; historical rendering keeps its old path."""
        assert self.prepared is not None
        if self.prepared.manifest.schema_version in (3, 4, 5, 6, 7, 8, 9, 10, 11):
            from judgmentllm.transport import physical_identity

            if self.prepared.manifest.schema_version in (8, 9, 10, 11):
                from judgmentllm.preparation.decisions import DecisionsPreparedRun

                assert isinstance(self.prepared, DecisionsPreparedRun)
                if (
                    getattr(self.adapter, "transport_context", None)
                    != self.prepared.context()
                ):
                    raise IntegrityError("Decisions runtime context changed")
                return self.prepared.prepare_transport_attempt(
                    dependency,
                    physical_identity(
                        self.run_id, dependency.request.request_uid, attempt_id
                    ),
                )
            if (
                getattr(self.adapter, "transport_context", None)
                != self.prepared.transport_context
            ):
                raise IntegrityError("transport runtime context changed")
            return self.prepared.prepare_transport_attempt(
                dependency,
                physical_identity(
                    self.run_id, dependency.request.request_uid, attempt_id
                ),
            )
        rendered = (
            self.prepared.render(dependency)
            if initial
            else self.prepared.render_attempt(dependency)
        )
        if type(rendered) not in (RenderedPrompt, RenderedPromptV2):
            raise IntegrityError("historical attempt acquired native rendering")
        return self.adapter.prepare(self.spec, dependency, rendered)

    def verify_native_attempt(self, attempt: AttemptRecord) -> PreparedRequest:
        """Check terminal and pending native attempts against their original seal."""
        assert self.prepared is not None
        from judgmentllm.execution.retry import subset_dependency

        dependency = subset_dependency(
            self.prepared.dependency_for_request(attempt.request_uid),
            self.repository.attempt_task_ids(self.run_id, attempt.attempt_id),
        )
        wire = self.prepare_attempt(dependency, attempt.attempt_id)
        if (
            wire.prompt_sha256 != attempt.prompt_sha256
            or wire.payload_sha256 != attempt.payload_sha256
            or wire.task_ids
            != self.repository.attempt_task_ids(self.run_id, attempt.attempt_id)
            or attempt.membership_sha256
            != semantic_digest("attempt-membership", list(wire.task_ids))
        ):
            raise IntegrityError("native attempt differs from its commitment")
        return wire

    def initial_submission(
        self, attempt: AttemptRecord, prepared: PreparedRequest
    ) -> None:
        """Create intent only for independently verified pre-seal initial work."""
        assert self.prepared is not None
        from judgmentllm.anthropic_transport import PreparedRequestV5
        from judgmentllm.production_transport import PreparedRequestV4
        from judgmentllm.transport import PreparedRequestV3, physical_identity

        if not isinstance(
            prepared,
            (
                PreparedDecisionsRequestV1,
                PreparedRequestV3,
                PreparedRequestV4,
                PreparedRequestV5,
                vertex_types.PreparedRequestV7,
                gemini_types.PreparedRequestV6,
            ),
        ):
            raise IntegrityError("initial native preparation is unavailable")
        receipt = self.prepared.transport_for_attempt(attempt.attempt_id)
        identity = physical_identity(
            self.run_id, attempt.request_uid, attempt.attempt_id
        )
        from judgmentllm.persistence.evidence import read_evidence_receipt

        if (
            attempt.attempt_number != 1
            or attempt.authorization_id is not None
            or attempt.state != "prepared"
            or receipt.parent_commitment_sha256 is not None
            or receipt != prepared.transport_commitment
            or self.repository.get_submission_for_attempt(
                self.run_id, attempt.attempt_id
            )
            is not None
            or self.repository.get_results_for_attempt(self.run_id, attempt.attempt_id)
            or read_acknowledgment(self.prepared.store, identity.submission_id)
            is not None
            or read_receipt(self.prepared.store, identity.submission_id) is not None
            or read_evidence_receipt(self.prepared.store, identity.submission_id)
            is not None
            or self.repository.connection.execute(
                "SELECT 1 FROM observations WHERE run_id=? AND attempt_id=? LIMIT 1",
                (self.run_id, attempt.attempt_id),
            ).fetchone()
            is not None
        ):
            raise IntegrityError(
                "missing submission does not describe initial native intent"
            )
        if isinstance(prepared, PreparedDecisionsRequestV3):
            from judgmentllm.providers.typesafe_decisions import (
                TypeSafeDecisionsAdapter,
            )

            if not isinstance(self.adapter, TypeSafeDecisionsAdapter):
                raise IntegrityError("TypeSafe request lacks its execution adapter")
            self.adapter.validate_credentials()
        elif isinstance(prepared, PreparedDecisionsRequestV4):
            from judgmentllm.providers.gemini_decisions import GeminiDecisionsAdapter

            if not isinstance(self.adapter, GeminiDecisionsAdapter):
                raise IntegrityError(
                    "Gemini Decisions request lacks its execution adapter"
                )
            self.adapter.validate_credentials()
        # No submission can exist before sealing; all receipt/attempt checks above
        # precede this short owned transaction. This never repairs retry intent.
        with self.transaction():
            current = self.repository.get_attempt(self.run_id, attempt.attempt_id)
            if current != attempt:
                raise IntegrityError("initial native attempt changed")
            self.repository.create_submission(
                SubmissionRecord(
                    run_id=self.run_id,
                    attempt_id=attempt.attempt_id,
                    submission_id=identity.submission_id,
                    correlation_id=identity.correlation_id,
                    payload_sha256=prepared.payload_sha256,
                )
            )
        self.checkpoint("after_initial_submission", attempt.request_uid)

    def next_work(self) -> ExecutionWork | None:
        from judgmentllm.execution.retry import DECISIONS_SELECTION_ATTEMPT_PREFIX

        assert self.prepared is not None
        while True:
            existing = next(self.existing, None)
            if existing is not None:
                if existing.attempt_number > 1 and not allows_additional_attempts(
                    self.prepared.manifest
                ):
                    continue
                authorization = existing.authorization_id or ""
                if self.selected_retry_ids is not None:
                    if authorization not in self.selected_retry_ids:
                        continue
                elif authorization.startswith(DECISIONS_SELECTION_ATTEMPT_PREFIX):
                    # An original continuation never starts an explicitly
                    # selected follow-up operation.
                    continue
                if self.prepared.manifest.schema_version in (
                    3,
                    4,
                    5,
                    6,
                    7,
                    8,
                    9,
                    10,
                    11,
                ):
                    self.verify_native_attempt(existing)
                results = self.repository.get_results_for_attempt(
                    self.run_id, existing.attempt_id
                )
                if results:
                    self.repair_committed(existing, results[0].status)
                    continue
                if existing.state in {
                    "not_submitted",
                    "cancelled",
                    "errored",
                    "normalized",
                }:
                    continue
                if self.cancelled and existing.state in {"prepared", "claimed"}:
                    continue
                if (
                    existing.next_eligible_at is not None
                    and existing.next_eligible_at > utc_now()
                ):
                    continue
                dependency = self.prepared.dependency_for_request(existing.request_uid)
                task_ids = self.repository.attempt_task_ids(
                    self.run_id, existing.attempt_id
                )
                from judgmentllm.execution.retry import subset_dependency

                dependency = subset_dependency(dependency, task_ids)
                ordinal = self.repository.get_request(
                    self.run_id, existing.request_uid
                ).scheduling_ordinal
                attempt_id = existing.attempt_id
            else:
                if self.cancelled or self.selected_retry_ids is not None:
                    return None
                dependency = next(self.dependencies, None)
                if dependency is None:
                    return None
                if self.prepared.manifest.schema_version in (
                    3,
                    4,
                    5,
                    6,
                    7,
                    8,
                    9,
                    10,
                    11,
                ):
                    raise IntegrityError("sealed native request was scheduled twice")
                ordinal = self.ordinal
                self.ordinal += 1
                attempt_id = stable_id(
                    "attempt", self.run_id, dependency.request.request_uid, 1
                )
            request = dependency.request
            self.checkpoint("before_request_creation", request.request_uid)
            self.verify()
            prepared = self.prepare_attempt(
                dependency, attempt_id, initial=existing is None
            )
            if (
                prepared.task_ids != tuple(t.task_id for t in request.tasks)
                or prepared.request_uid != request.request_uid
                or prepared.dependency_sha256 != dependency.dependency_sha256
                or (prepared.provider, prepared.endpoint, prepared.model)
                != (self.spec.provider, self.spec.endpoint, self.spec.model)
                or prepared.generation != self.spec.generation
                or prepared.bulk_live != self.bulk_live
            ):
                raise IntegrityError(
                    "prepared request differs from the frozen dependency"
                )
            submission_id = stable_id("submission", self.run_id, attempt_id)
            correlation_id = stable_id("correlation", self.run_id, submission_id)
            work = ExecutionWork(
                dependency, prepared, attempt_id, submission_id, correlation_id
            )
            if existing is None:
                prompt = self.prepared.render(dependency).text.encode("utf-8")
                if (
                    bytes_digest(prompt) != prepared.prompt_sha256
                    or bytes_digest(prepared.payload) != prepared.payload_sha256
                ):
                    raise IntegrityError("adapter byte commitments do not match")
                store = self.prepared.store
                prompt_artifact = (
                    store.put(prompt, "text/plain")
                    if self.spec.capture == "full"
                    else store.hash_only(
                        prepared.prompt_sha256, len(prompt), "text/plain"
                    )
                )
                payload_artifact = (
                    store.put(prepared.payload, "application/json")
                    if self.spec.capture == "full"
                    else store.hash_only(
                        prepared.payload_sha256,
                        len(prepared.payload),
                        "application/json",
                    )
                )
                self.checkpoint("after_preparation_artifacts", request.request_uid)
                with self.transaction():
                    self.repository._register_artifact(self.run_id, prompt_artifact)  # pyright: ignore[reportPrivateUsage]
                    self.repository._register_artifact(self.run_id, payload_artifact)  # pyright: ignore[reportPrivateUsage]
                    for task in request.tasks:
                        self.repository.create_task(
                            TaskRecord(
                                run_id=self.run_id,
                                scheduling_ordinal=self.task_ordinal,
                                **task.model_dump(exclude={"schema_version"}),
                            )
                        )
                        self.task_ordinal += 1
                    self.repository.create_request(
                        RequestRecord(
                            run_id=self.run_id,
                            request_uid=request.request_uid,
                            scheduling_ordinal=ordinal,
                            dependency_sha256=dependency.dependency_sha256,
                        ),
                        prepared.task_ids,
                    )
                    self.repository.create_attempt(
                        AttemptRecord(
                            run_id=self.run_id,
                            attempt_id=attempt_id,
                            request_uid=request.request_uid,
                            attempt_number=1,
                            prompt_sha256=prepared.prompt_sha256,
                            payload_sha256=prepared.payload_sha256,
                            membership_sha256=semantic_digest(
                                "attempt-membership", list(prepared.task_ids)
                            ),
                        ),
                        prepared.task_ids,
                    )
                    self.repository.create_submission(
                        SubmissionRecord(
                            run_id=self.run_id,
                            submission_id=submission_id,
                            correlation_id=correlation_id,
                            payload_sha256=prepared.payload_sha256,
                            attempt_id=attempt_id,
                        )
                    )
                    self.repository.transition(
                        "request", self.run_id, request.request_uid, "prepared"
                    )
                    self.repository.advance_execution_checkpoint(
                        self.run_id, ordinal + 1, owner_token=self.token
                    )
                self.checkpoint("after_preparation", request.request_uid)
            else:
                submission = self.repository.get_submission_for_attempt(
                    self.run_id, attempt_id
                )
                if submission is None and self.prepared.manifest.schema_version in (
                    3,
                    4,
                    5,
                    6,
                    7,
                    8,
                    9,
                    10,
                    11,
                ):
                    self.initial_submission(existing, prepared)
                    submission = self.repository.get_submission_for_attempt(
                        self.run_id, attempt_id
                    )
                if (
                    existing.prompt_sha256 != prepared.prompt_sha256
                    or existing.payload_sha256 != prepared.payload_sha256
                    or self.repository.get_request(
                        self.run_id, request.request_uid
                    ).dependency_sha256
                    != dependency.dependency_sha256
                    or self.repository.attempt_task_ids(self.run_id, attempt_id)
                    != prepared.task_ids
                    or submission is None
                    or submission.submission_id != submission_id
                    or submission.correlation_id != correlation_id
                    or submission.payload_sha256 != prepared.payload_sha256
                ):
                    raise IntegrityError("existing preparation commitments differ")
                for digest in (existing.prompt_sha256, existing.payload_sha256):
                    self.prepared.store.verify(
                        self.repository.get_artifact(self.run_id, digest)
                    )
                if self.held_explicit_retries and unsent_explicit_retry(existing):
                    if (submission.state, submission.certainty) != (
                        "prepared",
                        "not_started",
                    ):
                        raise IntegrityError("held retry has conflicting send state")
                    continue
            return work

    def repair_committed(self, attempt: AttemptRecord, status: str) -> None:
        """Committed records are authoritative, including a lost final report."""
        assert self.prepared is not None
        if self.prepared.manifest.schema_version in (3, 4, 5, 6, 7, 8, 9, 10, 11):
            self.verify_native_attempt(attempt)
        for digest in (attempt.prompt_sha256, attempt.payload_sha256):
            self.prepared.store.verify(
                self.repository.get_artifact(self.run_id, digest)
            )
        submission = self.repository.get_submission_for_attempt(
            self.run_id, attempt.attempt_id
        )
        if submission is None:
            raise IntegrityError("committed result has no submission")
        observation = self.repository.get_observation_for_submission(
            self.run_id, submission.submission_id
        )
        if observation is not None:
            acknowledgment = read_acknowledgment(
                self.prepared.store, submission.submission_id
            )
            receipt = read_receipt(self.prepared.store, submission.submission_id)
            if acknowledgment is None or receipt is None:
                raise IntegrityError(
                    "committed provider result is missing receipt evidence"
                )
            acknowledgment.verify_submission(submission)
            receipt.verify_submission(submission)
            if self.repository.evidence_supported:
                evidence = self.repository.get_evidence_for_submission(
                    self.run_id, submission.submission_id
                )
                if (
                    evidence is None
                    or evidence.authorization != self.evidence.authorization
                    or evidence.authorization_sha256
                    != self.evidence.authorization_sha256
                ):
                    raise IntegrityError(
                        "committed observation lacks matching evidence"
                    )
            if (
                receipt.observation() != observation
                or acknowledgment.observation_key != observation.observation_key
            ):
                raise IntegrityError(
                    "committed observation conflicts with receipt evidence"
                )
        if observation is None and self.repository.evidence_supported:
            evidence = self.repository.get_evidence_for_submission(
                self.run_id, submission.submission_id
            )
            if evidence is None or evidence.identity.observation_id is not None:
                raise IntegrityError("committed failure lacks evidence")
        results = self.repository.get_results_for_attempt(
            self.run_id, attempt.attempt_id
        )
        if tuple(r.task_id for r in results) != self.repository.attempt_task_ids(
            self.run_id, attempt.attempt_id
        ):
            raise IntegrityError("committed group membership differs from attempt")

    def _require_original_credential(self) -> str:
        assert self.prepared is not None
        if self.original_credential_binding is None:
            credentials = getattr(self.adapter, "original_live_credential", None)
            if credentials is None:
                raise IntegrityError(
                    "original live provider cannot bind the execution credential"
                )
            key = _resolve_credentials(self.spec.provider)._api_key()  # pyright: ignore[reportPrivateUsage]
            self.original_credential_binding = verify_original_live_credential(
                self.repository,
                self.prepared.store,
                self.run_id,
                self.token,
                self.spec.provider,
                self.prepared.manifest_sha256,
                key,
            )
            credentials.bind_original(key)
        return self.original_credential_binding

    @contextmanager
    def _gemini_cache_repository(self) -> Generator[tuple[Repository, str]]:
        yield self.repository, self.token

    def gemini_cache(self) -> RunOwnedGeminiCache:
        return RunOwnedGeminiCache(self._gemini_cache_repository, self.verify)

    def gemini_cache_dispatch_unsent(self, work: ExecutionWork) -> bool:
        attempt = self.repository.get_attempt(self.run_id, work.attempt_id)
        submission = self.repository.get_submission(self.run_id, work.submission_id)
        if submission.attempt_id != attempt.attempt_id:
            raise IntegrityError("Gemini dispatch differs from its original attempt.")
        if attempt.state in {"prepared", "claimed"} and (
            submission.state,
            submission.certainty,
        ) == ("prepared", "not_started"):
            return not self.has_retained_forwarding(work)
        return (
            attempt.state == "submitting"
            and self.repository.has_local_interruption(self.run_id, work.submission_id)
            and not self.has_retained_forwarding(work)
        )

    def require_gemini_cache_dispatch_unsent(self, work: ExecutionWork) -> None:
        if not self.gemini_cache_dispatch_unsent(work):
            raise IntegrityError(
                "Gemini cache dispatch lacks durable proof it was unsent."
            )

    def reserve_gemini_cache(
        self, work: ExecutionWork
    ) -> (
        tuple[GeminiCachePlan, GeminiCacheIntent, GeminiCacheReceipt | None, int] | None
    ):
        prepared = work.prepared
        if (
            self.cancelled
            or not isinstance(prepared, gemini_types.PreparedRequestV6)
            or prepared.named_cache_prefix is None
        ):
            return None
        assert self.prepared is not None
        attempt = self.repository.get_attempt(self.run_id, work.attempt_id)
        if not self.gemini_cache_dispatch_unsent(work):
            return None
        if (
            self.prepared.manifest.original_live_store_sha256 is None
            or self.tier_review_required
            or prepared.output_commitment.named_cache_ttl_seconds is None
        ):
            raise IntegrityError(
                "Gemini named caching requires the ordinary original live run."
            )
        if attempt.attempt_number > 1:
            require_additional_attempts(
                allows_additional_attempts(self.prepared.manifest)
            )
        if unsent_explicit_retry(attempt):
            require_explicit_retry_account(self.prepared.manifest)
        readiness = getattr(self.adapter, "validate_credentials", None)
        if readiness is not None:
            readiness()
        credential = self._require_original_credential()
        cohort = GeminiCacheCohort(
            run_id=self.run_id,
            manifest_sha256=self.prepared.manifest_sha256,
            credential_binding_sha256=credential,
            model=prepared.model,
            prefix_sha256=prepared.named_cache_prefix.prefix_sha256,
            representation_sha256=semantic_digest(
                "gemini-named-user-text-prefix-v1",
                [
                    prepared.output_commitment.context_sha256,
                    prepared.output_commitment.selection.mechanism,
                ],
            ),
        )
        plan = seal_gemini_cache_plan(
            cohort,
            prepared.rendered_text,
            prepared.named_cache_prefix,
            prepared.payload,
        )
        required = prepared.output_commitment.request_policy.operation_deadline_seconds
        assert isinstance(self.spec, RunSpecV3)
        intent, receipt = self.gemini_cache().reserve(
            plan,
            ttl_seconds=prepared.output_commitment.named_cache_ttl_seconds,
            required_seconds=required,
            authorize_create=lambda _: None,
            max_creates=self.spec.prompt.gemini_cache_max_creates,
        )
        return plan, intent, receipt, required

    def boundary(
        self,
        work: ExecutionWork,
        bulk: BulkDispatch | None = None,
        *,
        admit_original: bool = True,
    ) -> bool | BulkPermit | None:
        """Admit untouched work and reconcile everything else."""
        assert self.prepared is not None
        attempt = self.repository.get_attempt(self.run_id, work.attempt_id)
        if self.cancelled:
            return False
        rearm = (
            attempt.state == "submitting"
            and self.repository.has_local_interruption(self.run_id, work.submission_id)
        )
        if not rearm and attempt.state not in {"prepared", "claimed"}:
            return False
        if not admit_original:
            # Reconciliation may continue. Unsent work keeps its original intent.
            return None
        if attempt.attempt_number > 1:
            require_additional_attempts(
                allows_additional_attempts(self.prepared.manifest)
            )
        # Older releases could prepare a retry that was never sent. Apply the
        # account gate on plain recovery as well, before checking credentials.
        if unsent_explicit_retry(attempt):
            require_explicit_retry_account(self.prepared.manifest)
        if (
            self.bulk_live != (bulk is not None)
            or work.prepared.bulk_live != self.bulk_live
        ):
            raise IntegrityError("submission mode differs from the sealed run")
        if self.tier_review_required:
            raise ProviderError(
                "served tier is unknown; further submission requires review"
            )
        reservation = None
        if bulk is not None:
            if bulk.owner_token != self.token:
                raise IntegrityError("bulk-live admission belongs to another owner")
            tokens = None
            if bulk.tpm is not None:
                counter = getattr(self.adapter, "synthetic_token_bound", None)
                if (self.spec.provider, self.spec.endpoint) != (
                    "mock",
                    "synthetic",
                ) or counter is None:
                    raise BulkTokenBoundError("bulk-live token bound is unavailable")
                tokens = counter(work.prepared, work.submission_id, work.correlation_id)
                if type(tokens) is not int or not 0 < tokens <= bulk.tpm:
                    raise BulkTokenBoundError(
                        "bulk-live token bound exceeds the per-minute cap"
                    )
            bulk.require_capacity(tokens or 0)
            reservation = BulkReservation(
                run_id=self.run_id,
                request_uid=work.prepared.request_uid,
                attempt_id=work.attempt_id,
                submission_id=work.submission_id,
                manifest_sha256=self.prepared.manifest_sha256,
                payload_sha256=work.prepared.payload_sha256,
                limits=self.spec.execution.bulk_limits,
                method="request_v1" if tokens is None else "synthetic_utf8_v1",
                tokens=tokens,
            )
        readiness = getattr(self.adapter, "validate_credentials", None)
        original_live = self.prepared.manifest.original_live_store_sha256 is not None
        check_before_claim = original_live or isinstance(
            work.prepared, (PreparedDecisionsRequestV3, PreparedDecisionsRequestV4)
        )
        if check_before_claim and readiness is not None:
            readiness()
        if original_live:
            self._require_original_credential()
        if not rearm:
            self.claim(work, attempt)
            self.checkpoint("after_claim", work.prepared.request_uid)
        self.verify()
        current = self.prepare_attempt(work.dependency, work.attempt_id)
        if current != work.prepared:
            raise IntegrityError("payload changed before submission")
        if self.bound_start:
            manifest = self.prepared.manifest
            assert isinstance(manifest, ExecutableRunManifestV8)
            run = self.repository.get_run(self.run_id)
            manifest.verify_bound_start_identity(self.repository.root, run.created_at)
        if readiness is not None and not check_before_claim:
            readiness()
        if rearm:
            if self.has_retained_forwarding(work):
                raise IntegrityError(
                    "local interruption conflicts with provider evidence"
                )
            if isinstance(work.prepared, PreparedDecisionsRequestV2):
                original = read_account_proof(
                    self.repository,
                    self.prepared.store,
                    self.run_id,
                    work.submission_id,
                )
                if original is not None:
                    validate_account = getattr(
                        self.adapter, "validate_original_account", None
                    )
                    if validate_account is None:
                        raise IntegrityError(
                            "original Decisions account cannot be verified"
                        )
                    validate_account(original)
            if reservation is not None:
                self.prepared.store.verify(
                    self.repository.get_registered_artifact(
                        self.run_id, bytes_digest(canonical_bytes(reservation))
                    )
                )
            with self.transaction():
                if bulk is not None:
                    assert reservation is not None
                    bulk.require_capacity(reservation.tokens or 0)
                # Consume the proof before releasing a permit to the worker.
                if not self.repository.record_local_forwarding(
                    self.run_id, work.submission_id, rearm=True
                ):
                    raise IntegrityError("local interruption cannot be rearmed")
        else:
            self.commit_submission(work, bulk, reservation)
        permit = (
            bulk.committed(reservation)
            if bulk is not None and reservation is not None
            else None
        )
        self.checkpoint("after_submitting", work.prepared.request_uid)
        return permit if permit is not None else True

    def claim(self, work: ExecutionWork, attempt: AttemptRecord) -> None:
        with self.transaction():
            if attempt.state == "claimed":
                self.repository.transition(
                    "attempt", self.run_id, work.attempt_id, "prepared"
                )
            self.repository.transition(
                "attempt", self.run_id, work.attempt_id, "claimed"
            )
            request = self.repository.get_request(
                self.run_id, work.prepared.request_uid
            )
            if request.state in {
                "prepared",
                "partial",
                "failed",
                "blocked",
                "completed",
                "cancelled",
            }:
                self.repository.transition(
                    "request",
                    self.run_id,
                    request.request_uid,
                    "active",
                    authorization_id=attempt.authorization_id,
                )
            for task_id in work.prepared.task_ids:
                if self.repository.get_task(self.run_id, task_id).state != "active":
                    self.repository.transition(
                        "task",
                        self.run_id,
                        task_id,
                        "active",
                        authorization_id=attempt.authorization_id,
                    )

    def commit_submission(
        self,
        work: ExecutionWork,
        bulk: BulkDispatch | None,
        reservation: BulkReservation | None,
    ) -> None:
        assert self.prepared is not None
        artifact = None
        if reservation is not None:
            artifact = publish_reservation(self.prepared.store, reservation)
            self.checkpoint("after_bulk_reservation", work.prepared.request_uid)
        with self.transaction():
            if bulk is not None:
                assert reservation is not None and artifact is not None
                bulk.require_capacity(reservation.tokens or 0)
                submission = self.repository.get_submission(
                    self.run_id, work.submission_id
                )
                if (
                    submission.attempt_id != work.attempt_id
                    or submission.correlation_id != work.correlation_id
                    or submission.payload_sha256 != reservation.payload_sha256
                    or submission.state != "prepared"
                    or self.repository.connection.execute(
                        "SELECT 1 FROM artifacts WHERE run_id=? AND sha256=?",
                        (self.run_id, artifact.sha256),
                    ).fetchone()
                    is not None
                ):
                    raise IntegrityError(
                        "bulk reservation conflicts with prepared submission"
                    )
                self.repository._register_artifact(self.run_id, artifact)  # pyright: ignore[reportPrivateUsage]
            self.repository.transition(
                "attempt", self.run_id, work.attempt_id, "submitting"
            )
            self.repository.transition(
                "submission", self.run_id, work.submission_id, "submitting"
            )
            if bulk is not None:
                self.checkpoint("during_bulk_debit", work.prepared.request_uid)

    def has_retained_forwarding(self, work: ExecutionWork) -> bool:
        assert self.prepared is not None
        return (
            read_acknowledgment(self.prepared.store, work.submission_id) is not None
            or read_receipt(self.prepared.store, work.submission_id) is not None
            or read_evidence_receipt(self.prepared.store, work.submission_id)
            is not None
            or read_invocation(self.prepared.store, work.submission_id) is not None
            or self.repository.get_evidence_for_submission(
                self.run_id, work.submission_id
            )
            is not None
            or self.repository.get_observation_for_submission(
                self.run_id, work.submission_id
            )
            is not None
        )

    def retain_local_interruption(self, work: ExecutionWork) -> None:
        submission = self.repository.get_submission(self.run_id, work.submission_id)
        if submission.state != "submitting" or self.has_retained_forwarding(work):
            return
        with self.transaction():
            self.repository.record_local_forwarding(
                self.run_id, work.submission_id, rearm=False
            )

    def bind_openai_decisions_account(
        self, work: ExecutionWork, proof: OpenAIDecisionsAccountProofV1
    ) -> OpenAIDecisionsAccountProofV1:
        assert self.prepared is not None
        wire = work.prepared
        if (
            not isinstance(wire, PreparedDecisionsRequestV2)
            or self.prepared.manifest.schema_version != 9
            or proof.manifest_sha256 != self.prepared.manifest_sha256
            or proof.identity != wire.transport_commitment.identity
            or proof.payload_sha256 != wire.payload_sha256
        ):
            raise IntegrityError(
                "OpenAI Decisions credential proof differs from prepared work"
            )
        boundary = self.repository.submission_boundary(self.run_id, work.submission_id)
        if boundary is not None and boundary.new_state == "local_forward_armed":
            original = read_account_proof(
                self.repository, self.prepared.store, self.run_id, work.submission_id
            )
            if original is not None:
                return original
        register_account_proof(
            self.repository, self.prepared.store, proof, owner_token=self.token
        )
        committed = read_account_proof(
            self.repository, self.prepared.store, self.run_id, work.submission_id
        )
        if committed is None or committed != proof:
            raise IntegrityError("OpenAI Decisions credential proof did not commit")
        self.checkpoint("after_decisions_account_commit", wire.request_uid)
        return committed

    def acknowledge(
        self, work: ExecutionWork, acknowledgment: ProviderAcknowledgment
    ) -> None:
        assert self.prepared is not None
        receipt = acknowledgment_receipt(self.run_id, work, acknowledgment)
        receipt.verify_submission(
            self.repository.get_submission(self.run_id, work.submission_id)
        )
        publish_acknowledgment(self.prepared.store, receipt)
        self.checkpoint("after_acknowledgment_receipt", work.prepared.request_uid)
        apply_acknowledgment(self.repository, receipt, owner_token=self.token)
        self.checkpoint("after_acknowledgment", work.prepared.request_uid)

    def cancelled_invocation(
        self,
        work: ExecutionWork,
        *,
        acknowledgment: ProviderAcknowledgment | None,
        response: ProviderResponse | None,
        known_invoked: bool,
    ) -> None:
        """Drain received OpenAI evidence without submitting or retrieving work."""
        if self.repository.get_results_for_attempt(self.run_id, work.attempt_id):
            return
        previous = self.evidence.restore(work)
        if previous is not None and previous.identity.observation_id is None:
            # A definitive failure or unresolved invocation is already durable;
            # cancellation never upgrades or overwrites those immutable facts.
            if previous.invocation_acceptance == "unresolved":
                self.uncertain(work)
            return
        if acknowledgment is not None and response is not None:
            self.acknowledge(work, acknowledgment)
            self.process(work, response)
        elif previous is None and known_invoked:
            self.uncertain(work, invoked=True)

    def uncertain(
        self,
        work: ExecutionWork,
        *,
        invoked: bool = False,
        usage: ReportedUsageInput | None = None,
    ) -> None:
        evidence = self.evidence.uncertain(work, usage, known_invoked=invoked)
        verified = (
            self.repository.prepare_evidence_commit(evidence)
            if evidence is not None
            else None
        )
        with self.transaction():
            attempt = self.repository.get_attempt(self.run_id, work.attempt_id)
            submission = self.repository.get_submission(self.run_id, work.submission_id)
            if submission.state in {"submitting", "acknowledged"}:
                self.repository.transition(
                    "submission", self.run_id, work.submission_id, "uncertain"
                )
            if attempt.state in {"submitting", "acknowledged"}:
                self.repository.transition(
                    "attempt", self.run_id, work.attempt_id, "uncertain"
                )
            self.block(work)
            if evidence is not None:
                self.repository.record_evidence(
                    evidence, owner_token=self.token, prepared=verified
                )

    def block(self, work: ExecutionWork) -> None:
        request_uid = work.prepared.request_uid
        for task_id in work.prepared.task_ids:
            if self.repository.get_task(self.run_id, task_id).state == "active":
                self.repository.transition("task", self.run_id, task_id, "blocked")
        if self.repository.get_request(self.run_id, request_uid).state == "active":
            self.repository.transition("request", self.run_id, request_uid, "blocked")

    def not_submitted(
        self,
        work: ExecutionWork,
        *,
        invoked: bool,
        transient: bool = False,
        retry_after: float | None = None,
        usage: ReportedUsageInput | None = None,
        diagnostic_code: InvocationFailureCode | None = None,
        rejection: TypeSafeRejectionEvidenceV1
        | GeminiDecisionsRejectionEvidenceV1
        | None = None,
    ) -> None:
        evidence = (
            self.evidence.failure(
                work,
                usage,
                transient=transient,
                retry_after=retry_after,
                diagnostic_code=diagnostic_code,
                rejection=rejection,
            )
            if invoked
            else None
        )
        if evidence is not None:
            transient, retry_after = (
                evidence.failure_transient,
                evidence.failure_retry_after,
            )
        verified = (
            self.repository.prepare_evidence_commit(evidence)
            if evidence is not None
            else None
        )
        with self.transaction():
            self.repository.transition(
                "submission", self.run_id, work.submission_id, "confirmed_not_submitted"
            )
            self.repository.transition(
                "attempt", self.run_id, work.attempt_id, "not_submitted"
            )
            if invoked:
                self.repository.record_failure(
                    FailureEvidence(
                        run_id=self.run_id,
                        attempt_id=work.attempt_id,
                        submission_id=work.submission_id,
                        kind="transport_not_submitted",
                    )
                )
                if evidence is not None:
                    self.repository.record_evidence(
                        evidence, owner_token=self.token, prepared=verified
                    )
                results: list[Result] = []
                from judgmentllm.execution.retry import subset_dependency

                for task_id in work.prepared.task_ids:
                    result = unsuccessful(
                        self.spec,
                        subset_dependency(work.dependency, (task_id,)),
                        self.run_id,
                        work.attempt_id,
                        "errored",
                        "transport_not_submitted",
                    )
                    results.append(self.provenance(result, work, None))
                self.repository.commit_results(
                    self.run_id,
                    work.attempt_id,
                    results,
                    failure_submission_id=work.submission_id,
                )
                if transient and not self.cancelled and self.selected_retry_ids is None:
                    authorize_automatic_retry(
                        self.repository,
                        self.repository.get_attempt(self.run_id, work.attempt_id),
                        owner_token=self.token,
                        policy=self.retry_policy,
                        retry_after=retry_after,
                    )
                    self.checkpoint(
                        "after_automatic_authorization", work.prepared.request_uid
                    )
            else:
                self.block(work)

    def retry_delay(self) -> float | None:
        """Prepare durable authorizations, then expose the nearest eligibility.

        Called after workers drain, never while holding a worker or transaction.
        Each iteration holds only one original group and its exact subset.
        """
        assert self.prepared is not None
        if (
            self.cancelled
            or self.selected_retry_ids is not None
            or not allows_additional_attempts(self.prepared.manifest)
        ):
            return None
        for prior in self.repository.iter_attempts(self.run_id):
            if prior.state != "not_submitted" or prior.next_eligible_at is None:
                continue
            operation_id = automatic_retry_id(prior)
            authorized = self.repository.connection.execute(
                "SELECT 1 FROM retry_operations WHERE run_id=? AND operation_id=?",
                (self.run_id, operation_id),
            ).fetchone()
            exists = self.repository.connection.execute(
                "SELECT 1 FROM attempts WHERE run_id=? AND authorization_id=?",
                (self.run_id, operation_id),
            ).fetchone()
            if authorized is not None and exists is None:
                prepare_subset_retry(
                    self.prepared,
                    self.adapter,
                    dependency=self.prepared.dependency_for_request(prior.request_uid),
                    task_ids=self.repository.attempt_task_ids(
                        self.run_id, prior.attempt_id
                    ),
                    operation_id=operation_id,
                    owner_token=self.token,
                    policy=self.retry_policy,
                    next_eligible_at=prior.next_eligible_at,
                    fault=self.fault,
                )
        row = self.repository.connection.execute(
            "SELECT MIN(next_eligible_at) FROM attempts WHERE run_id=? AND state='prepared' AND next_eligible_at IS NOT NULL",
            (self.run_id,),
        ).fetchone()
        if row is None or row[0] is None:
            return None
        instant = datetime.fromisoformat(cast(str, row[0]))
        return max(0.0, (instant - datetime.now(UTC)).total_seconds())

    def restart_retry_wave(self) -> None:
        self.existing = (
            attempt
            for attempt in self.repository.iter_attempts(self.run_id)
            if attempt.state == "prepared"
        )

    def saved_acknowledgment(
        self, work: ExecutionWork
    ) -> ProviderAcknowledgment | None:
        assert self.prepared is not None
        receipt = read_acknowledgment(self.prepared.store, work.submission_id)
        if receipt is None:
            return None
        receipt.verify_submission(
            self.repository.get_submission(self.run_id, work.submission_id)
        )
        types = _DECISIONS_ACKNOWLEDGMENTS.get(type(work.prepared))
        if types is not None:
            if (
                not isinstance(receipt, AcknowledgmentReceiptV2)
                or type(receipt) is not types[1]
            ):
                raise IntegrityError("Decisions acknowledgment protocol differs")
            return types[0].model_validate(
                dict(
                    remote_id=receipt.remote_id,
                    observation_key=receipt.observation_key,
                    response_evidence=receipt.response_evidence,
                )
            )
        if isinstance(receipt, AcknowledgmentReceiptV2):
            raise IntegrityError(
                "historical attempt cannot acquire Decisions acceptance"
            )
        return ProviderAcknowledgment(
            remote_id=receipt.remote_id, observation_key=receipt.observation_key
        )

    def saved_response(self, work: ExecutionWork) -> ProviderResponse | None:
        assert self.prepared is not None
        evidence = self.evidence.restore(work)
        if evidence is not None and evidence.identity.observation_id is None:
            if evidence.invocation_acceptance == "unresolved":
                self.uncertain(work)
                return None
            self.not_submitted(work, invoked=True)
            return None
        if (
            isinstance(evidence, DecisionsEvidenceReceiptV4)
            and evidence.capture == "minimal"
            and evidence.validation is not None
        ):
            from judgmentllm.providers.typesafe_decisions_response import (
                verify_reported_model,
            )

            verify_reported_model(evidence.validation)
        receipt = read_receipt(self.prepared.store, work.submission_id)
        if evidence is not None and evidence.response_retention == "omitted":
            return None
        if receipt is None:
            return None
        self.verify_receipt(work, receipt)
        self.verify_observation_key(work, receipt.observation_key)
        if receipt.capture == "minimal":
            return None
        from judgmentllm.decisions.replay import (
            GeminiDecisionsReplayV1,
            OpenAIDecisionsReplayV1,
            TypeSafeDecisionsReplayV1,
        )

        raw = self.prepared.store.read(receipt.raw)
        replay = None
        if (
            isinstance(evidence, DecisionsEvidenceReceiptV3)
            and evidence.retained_kind == "filtered_replay"
        ):
            replay_type = (
                GeminiDecisionsReplayV1
                if isinstance(work.prepared, PreparedDecisionsRequestV4)
                else TypeSafeDecisionsReplayV1
                if isinstance(work.prepared, PreparedDecisionsRequestV3)
                else OpenAIDecisionsReplayV1
            )
            replay = replay_type.model_validate_json(raw)
            if canonical_bytes(replay) != raw or replay.metadata != evidence.validation:
                raise IntegrityError("retained replay differs from verified evidence")
        return ProviderResponse(
            observation_key=receipt.observation_key,
            kind=receipt.kind,
            raw=raw,
            decisions_replay=replay,
        )

    def has_results(self, work: ExecutionWork) -> bool:
        return bool(
            self.repository.get_results_for_attempt(self.run_id, work.attempt_id)
        )

    def verify_receipt(self, work: ExecutionWork, receipt: ResponseReceipt) -> None:
        if (
            receipt.run_id,
            receipt.attempt_id,
            receipt.submission_id,
            receipt.correlation_id,
            receipt.payload_sha256,
            receipt.capture,
        ) != (
            self.run_id,
            work.attempt_id,
            work.submission_id,
            work.correlation_id,
            work.prepared.payload_sha256,
            self.spec.capture,
        ):
            raise IntegrityError("response receipt identity differs from submission")
        if receipt.observation_id != stable_id(
            "observation", work.submission_id, receipt.observation_key
        ):
            raise IntegrityError("response receipt observation identity conflicts")

    def verify_observation_key(self, work: ExecutionWork, key: str) -> None:
        assert self.prepared is not None
        acknowledgment = read_acknowledgment(self.prepared.store, work.submission_id)
        if acknowledgment is None:
            raise IntegrityError("accepted observation lacks acknowledgment identity")
        acknowledgment.verify_submission(
            self.repository.get_submission(self.run_id, work.submission_id)
        )
        if acknowledgment.observation_key != key:
            raise IntegrityError("observation differs from durable acknowledgment")

    def process(
        self, work: ExecutionWork, response: ProviderResponse
    ) -> tuple[Result, ...]:
        """Process a response and return only newly committed results."""
        assert self.prepared is not None
        self.verify_observation_key(work, response.observation_key)
        if isinstance(work.prepared, PreparedDecisionsRequestV1):
            acknowledgment = read_acknowledgment(
                self.prepared.store, work.submission_id
            )
            replay = response.decisions_replay
            if replay is not None:
                from judgmentllm.persistence.evidence import (
                    DecisionsEvidenceReceiptV3,
                    read_evidence_receipt,
                )

                previous = read_evidence_receipt(
                    self.prepared.store, work.submission_id
                )
                if (
                    not isinstance(previous, DecisionsEvidenceReceiptV3)
                    or previous.validation != replay.metadata
                    or previous.retained is None
                    or (previous.retained.sha256, previous.retained.byte_length)
                    != (bytes_digest(response.raw), len(response.raw))
                ):
                    raise IntegrityError("replay has no matching immutable evidence")
                self.evidence.verify(previous, work)
            expected_response = (
                (replay.metadata.original_sha256, replay.metadata.original_byte_length)
                if replay is not None
                else (bytes_digest(response.raw), len(response.raw))
            )
            acknowledgment_types = _DECISIONS_ACKNOWLEDGMENTS[type(work.prepared)]
            if (
                not isinstance(acknowledgment, AcknowledgmentReceiptV2)
                or type(acknowledgment) is not acknowledgment_types[1]
                or (
                    acknowledgment.response_evidence.request_uid,
                    acknowledgment.response_evidence.response_sha256,
                    acknowledgment.response_evidence.response_byte_length,
                )
                != (
                    work.prepared.request_uid,
                    *expected_response,
                )
            ):
                raise IntegrityError(
                    "Decisions complete response differs from acceptance evidence"
                )
        self.checkpoint("after_response", work.prepared.request_uid)
        raw, receipt, evidence = self.evidence.prepare(work, response)
        verified = (
            self.repository.prepare_evidence_commit(evidence)
            if evidence is not None
            else None
        )
        observation = receipt.observation()
        commit_received_observation(
            self.repository,
            receipt,
            owner_token=self.token,
            evidence=evidence,
            verified=verified,
            during_evidence=lambda: self.checkpoint(
                "during_evidence_transaction", work.prepared.request_uid
            ),
        )
        self.checkpoint("after_evidence_commit", work.prepared.request_uid)
        needs_tier_review = False
        if evidence is not None and evidence.service_tier is not None:
            tier = evidence.service_tier
            if tier.outcome == "unexpected":
                raise IntegrityError(
                    "served tier conflicts with the sealed service policy"
                )
            needs_tier_review = tier.requires_tier_review
            self.tier_review_required |= needs_tier_review
        self.checkpoint("after_observation", work.prepared.request_uid)
        self.checkpoint("before_parsing", work.prepared.request_uid)
        if isinstance(work.prepared, PreparedDecisionsRequestV1):
            from judgmentllm.config import RunSpecV4
            from judgmentllm.decisions.interpretation import interpret_decisions
            from judgmentllm.decisions.transport import DecisionsDependencyV1

            assert isinstance(self.spec, RunSpecV4) and isinstance(
                work.dependency, DecisionsDependencyV1
            )
            current = self.prepare_attempt(work.dependency, work.attempt_id)
            if current != work.prepared:
                raise IntegrityError(
                    "Decisions commitment changed before interpretation"
                )
            from judgmentllm.decisions.responses import ParsedDecisionsResponseV1

            parser = getattr(self.adapter, "parse_decisions", None)
            if not callable(parser):
                raise IntegrityError(
                    "Decisions adapter lacks its typed response boundary"
                )
            parsed_decisions = parser(response, work.prepared)
            if not isinstance(
                parsed_decisions, ParsedDecisionsResponseV1
            ) or parsed_decisions.response_sha256 != (
                response.decisions_replay.metadata.original_sha256
                if response.decisions_replay
                else bytes_digest(response.raw)
            ):
                raise IntegrityError(
                    "Decisions parser lost its original response binding"
                )
            score_index_fallback = None
            if isinstance(work.prepared, PreparedDecisionsRequestV3):
                from judgmentllm.providers.typesafe_decisions_response import (
                    matches_rounded_score,
                )

                score_index_fallback = matches_rounded_score
            interpreted = interpret_decisions(
                parsed_decisions,
                self.spec,
                work.dependency,
                work.prepared,
                member_checkpoint=lambda: self.checkpoint(
                    "during_member_validation", work.prepared.request_uid
                ),
                score_index_fallback=score_index_fallback,
            )
        else:
            try:
                parsed = (
                    self.adapter.parse(response, strict_output=True)
                    if self.spec.schema_version in (2, 3)
                    or isinstance(work.prepared, PreparedRequestV2)
                    else self.adapter.parse(response)
                )
            except ValueError:
                if response.kind != "response":
                    raise IntegrityError(
                        "terminal provider evidence could not be parsed"
                    ) from None
                parsed = None
            self.checkpoint("before_validation", work.prepared.request_uid)
            contract = None
            if self.prepared.manifest.schema_version in (3, 4, 5, 6, 7):
                from judgmentllm.anthropic_transport import PreparedRequestV5
                from judgmentllm.production_transport import PreparedRequestV4
                from judgmentllm.transport import PreparedRequestV3

                if not isinstance(
                    work.prepared,
                    (
                        PreparedRequestV3,
                        PreparedRequestV4,
                        PreparedRequestV5,
                        vertex_types.PreparedRequestV7,
                        gemini_types.PreparedRequestV6,
                    ),
                ):
                    raise IntegrityError(
                        "native execution requires its committed output"
                    )
                current = self.prepare_attempt(work.dependency, work.attempt_id)
                if current != work.prepared:
                    raise IntegrityError(
                        "native commitment changed before interpretation"
                    )
                contract = work.prepared.output_commitment.contract
            if self.spec.schema_version == 2 or isinstance(
                work.prepared, PreparedRequestV2
            ):
                if not isinstance(work.prepared, PreparedRequestV2):
                    raise IntegrityError(
                        "v2 execution requires a committed output contract"
                    )
                commitment = validate_output_commitment(
                    work.prepared.output_commitment, self.spec, work.dependency.request
                )
                # Verify the same detached representation still produces the committed bytes.
                current = self.prepare_attempt(work.dependency, work.attempt_id)
                if current != work.prepared:
                    raise IntegrityError(
                        "output commitment changed before interpretation"
                    )
                contract = commitment.contract
            interpreted = interpret(
                parsed,
                self.spec,
                work.dependency,
                self.run_id,
                work.attempt_id,
                contract=contract,
                member_checkpoint=lambda: self.checkpoint(
                    "during_member_validation", work.prepared.request_uid
                ),
            )
        results = tuple(
            self.provenance(
                result,
                work,
                None
                if raw.byte_length == 0
                or (evidence is not None and evidence.response_retention == "omitted")
                or getattr(evidence, "retained_kind", None) == "filtered_replay"
                else raw.relative_path,
            )
            for result in interpreted.results
        )
        vector_artifact = None
        if isinstance(work.prepared, PreparedDecisionsRequestV1):
            from judgmentllm.decisions.interpretation import (
                InterpretedDecisionsResponse,
                outcome_vector,
            )
            from judgmentllm.decisions.outcomes import publish_outcomes

            assert isinstance(interpreted, InterpretedDecisionsResponse)
            vector = outcome_vector(
                interpreted,
                results,
                work.prepared,
                observation_id=observation.observation_id,
                response_sha256=response.decisions_replay.metadata.original_sha256
                if response.decisions_replay is not None
                else bytes_digest(response.raw),
            )
            vector_artifact = publish_outcomes(self.prepared.store, vector)
            self.checkpoint(
                "after_decisions_outcome_artifact", work.prepared.request_uid
            )
        self.checkpoint("after_normalization", work.prepared.request_uid)
        with self.transaction():
            if vector_artifact is not None:
                self.repository._register_artifact(self.run_id, vector_artifact)  # pyright: ignore[reportPrivateUsage]
            committed = self.repository.commit_results(
                self.run_id,
                work.attempt_id,
                results,
                observation_id=observation.observation_id,
                unexpected_members=interpreted.unexpected_members,
                unattributable_members=interpreted.unattributable_members,
                checkpoint=lambda: self.checkpoint(
                    "during_result_transaction", work.prepared.request_uid
                ),
            )
        self.checkpoint("after_result", work.prepared.request_uid)
        if needs_tier_review:
            raise ProviderError(
                "served tier is unknown; further submission requires review"
            )
        return results if committed else ()

    def provenance(
        self, result: Result, work: ExecutionWork, raw_path: str | None
    ) -> Result:
        assert self.prepared is not None
        prompt = self.repository.get_artifact(self.run_id, work.prepared.prompt_sha256)
        return result_provenance(
            result,
            self.spec,
            manifest_sha256=self.prepared.manifest_sha256,
            prompt_path=prompt.relative_path,
            raw_path=raw_path,
        )

    def finish(self) -> ExecutionSummary:
        self.checkpoint("before_final_status")
        with self.transaction():
            summary = self.repository.summary(self.run_id)
            if summary.state == "running":
                state = (
                    "completed"
                    if summary.logical_completed_tasks == summary.tasks
                    and not summary.unresolved_submissions
                    and not self.held_explicit_retries
                    else (
                        "partial"
                        if summary.results
                        or summary.unresolved_submissions
                        or self.held_explicit_retries
                        else "failed"
                    )
                )
                self.repository.transition("run", self.run_id, self.run_id, state)
        return self.repository.summary(self.run_id)
