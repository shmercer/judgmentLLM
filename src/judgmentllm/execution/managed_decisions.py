"""Checked local receipt admission for managed Decisions execution."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Coroutine, Iterable
from contextlib import ExitStack, nullcontext
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryFile
from typing import Literal

from judgmentllm._bulk_dispatch import (
    BulkDispatch,
    BulkQuotaDeferred,
    presenting,
    presenting_managed_scoring,
)
from judgmentllm.config import RunSpecification, RunSpecV4
from judgmentllm.decisions.interpretation import interpret_decisions, outcome_vector
from judgmentllm.decisions.managed_cuts import (
    bind_decisions_operation_cut,
    decisions_operation_cut,
    freeze_decisions_cut,
)
from judgmentllm.decisions.records import (
    DECISIONS_RESPONSE_MAX_BYTES,
    GeminiDecisionsContextV1,
    OpenAIDecisionsContextV1,
    TypeSafeDecisionsContextV1,
)
from judgmentllm.decisions.transport import (
    DecisionsDependencyV1,
    PreparedDecisionsRequestV1,
    PreparedDecisionsRequestV2,
    PreparedDecisionsRequestV3,
    PreparedDecisionsRequestV4,
)
from judgmentllm.evidence import EvidenceIdentity, UsageContext
from judgmentllm.execution.cancellation import cancel_owned
from judgmentllm.execution.decisions_retry_basis import decisions_retry_basis
from judgmentllm.execution.evidence import (
    committed_authorization,
    failed_invocation_receipt,
    received_evidence_receipt,
)
from judgmentllm.execution.live_retry_selection import (
    LiveResearchID,
    LiveRetryMember,
    LiveRetryOperation,
    latest_live_operation,
    live_operation_open,
    register_live_retry,
)
from judgmentllm.execution.processing import unsuccessful
from judgmentllm.execution.retry import (
    require_explicit_retry_account,
    subset_dependency,
)
from judgmentllm.execution.session import (
    ExecutionWork,
    Fault,
    acknowledgment_receipt,
    result_provenance,
)
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.authority import ManagedCatalog, ReservedEvidence
from judgmentllm.persistence.authority_content import CONTENT_CHUNK_BYTES
from judgmentllm.persistence.authority_execution import (
    ManagedExecutor,
    managed_executor,
)
from judgmentllm.persistence.authority_repository import AuthorityRepository
from judgmentllm.persistence.bulk import (
    BulkReservation,
    committed_reservations,
    event_high_water,
)
from judgmentllm.persistence.decisions_account import (
    NativeDecisionsAccountProofV1,
    OpenAIDecisionsAccountProofV1,
    recording_decisions_account,
    recording_native_decisions_account,
    register_account_proof,
)
from judgmentllm.persistence.decisions_retry_authority import (
    has_decisions_retry_authority,
)
from judgmentllm.persistence.evidence import (
    AuthorizationCommitment,
    DecisionsEvidenceReceiptV2,
    DecisionsEvidenceReceiptV3,
    DecisionsEvidenceReceiptV4,
    DecisionsEvidenceReceiptV5,
    evidence_digest,
    publish_evidence_receipt,
    read_authorization,
)
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import (
    ArtifactIdentity,
    AttemptRecord,
    FailureEvidence,
    IntegrityError,
    RunRecord,
    SubmissionRecord,
    utc_now,
)
from judgmentllm.persistence.receipts import (
    AcknowledgmentReceipt,
    AcknowledgmentReceiptV2,
    AcknowledgmentReceiptV3,
    AcknowledgmentReceiptV4,
    AcknowledgmentReceiptV5,
    ResponseReceipt,
    read_acknowledgment,
)
from judgmentllm.persistence.transport_receipts import (
    publish_transport_commitment,
    read_transport_commitment,
)
from judgmentllm.planning import stable_id
from judgmentllm.preparation import (
    _load_manifest,  # pyright: ignore[reportPrivateUsage]
    _reopen_prepared_run,  # pyright: ignore[reportPrivateUsage]
)
from judgmentllm.preparation.decisions import DecisionsPreparedRun
from judgmentllm.preparation.manifest import (
    ExecutableManifest,
    ExecutableRunManifestV8,
    ExecutableRunManifestV9,
    ExecutableRunManifestV10,
    ExecutableRunManifestV11,
    configuration_digest,
)
from judgmentllm.providers import ProviderAdapter, ProviderResponse
from judgmentllm.providers.decisions_mock import MockDecisionsAdapter
from judgmentllm.providers.evidence import prepare_evidence
from judgmentllm.providers.gemini_decisions import GeminiDecisionsAdapter
from judgmentllm.providers.openai_decisions import OpenAIDecisionsAdapter
from judgmentllm.providers.protocol import (
    DecisionsReconciliationEvidenceV1,
    GeminiDecisionsRejectionCancelled,
    GeminiDecisionsRequestRejected,
    ProviderAcknowledgmentV2,
    ProviderInvocationCancelled,
    SubmissionUncertain,
    TypeSafeRejectionCancelled,
    TypeSafeRequestRejected,
)
from judgmentllm.providers.typesafe_decisions import TypeSafeDecisionsAdapter
from judgmentllm.providers.typesafe_decisions_response import matches_rounded_score
from judgmentllm.storage import storage_write
from judgmentllm.transport import physical_identity

_LiveDecisions = (
    OpenAIDecisionsAdapter | TypeSafeDecisionsAdapter | GeminiDecisionsAdapter
)

_UNTOUCHED = (
    "SELECT a.attempt_id, r.scheduling_ordinal FROM attempts a "
    "JOIN requests r ON r.run_id=a.run_id AND r.request_uid=a.request_uid "
    "LEFT JOIN submissions s ON s.run_id=a.run_id AND s.attempt_id=a.attempt_id "
    "WHERE a.run_id=? AND a.attempt_number=1 AND a.state IN ('prepared','claimed') "
    "AND (s.state IS NULL OR s.state='prepared') "
    "AND r.scheduling_ordinal>? ORDER BY r.scheduling_ordinal LIMIT ?"
)

_MOCK_OUTSTANDING = (
    "SELECT a.attempt_id, r.scheduling_ordinal FROM attempts a "
    "JOIN requests r ON r.run_id=a.run_id AND r.request_uid=a.request_uid "
    "JOIN submissions s ON s.run_id=a.run_id AND s.attempt_id=a.attempt_id "
    "WHERE a.run_id=? AND a.attempt_number=1 "
    "AND s.state IN ('submitting','uncertain','acknowledged','resolved') "
    "AND a.state IN ('submitting','uncertain','acknowledged','response_saved') "
    "AND r.scheduling_ordinal>? ORDER BY r.scheduling_ordinal LIMIT ?"
)


_RECEIPTS = {
    AcknowledgmentReceiptV2: DecisionsEvidenceReceiptV2,
    AcknowledgmentReceiptV3: DecisionsEvidenceReceiptV3,
    AcknowledgmentReceiptV4: DecisionsEvidenceReceiptV4,
    AcknowledgmentReceiptV5: DecisionsEvidenceReceiptV5,
}


def settle_managed_decisions(
    root: str | Path,
    run_id: str,
    *,
    spec: RunSpecification | None,
    expected_manifest_sha256: str | None,
    preparation_seal: str | None,
    start_prepared: bool,
) -> tuple[ExecutableRunManifestV8, RunRecord] | None:
    """Finish admitted work locally or identify original live work waiting to start."""
    with (
        managed_executor(ManagedCatalog(root, wait_for_scope=True), run_id) as executor,
        executor.repository() as repository,
    ):
        run = repository.get_run(run_id)
        if run.manifest_sha256 is None:
            raise LifecycleError(
                "validation", "Managed recovery requires a committed seal"
            )
        manifest = _load_manifest(repository, run_id, unsealed=False)
        if not isinstance(manifest, ExecutableRunManifestV8):
            raise LifecycleError(
                "unsupported_capability", "Use the native Batch controls for this run"
            )
        if (
            expected_manifest_sha256 is not None
            and expected_manifest_sha256 != run.manifest_sha256
        ) or (preparation_seal is not None and preparation_seal != run.manifest_sha256):
            raise LifecycleError("validation", "Saved Decisions run seal differs")
        if start_prepared and manifest.bound_start_identity_sha256 is None:
            raise LifecycleError(
                "validation", "Bound start requires its original preparation"
            )
        if manifest.requires_bound_seal and preparation_seal is None:
            raise LifecycleError(
                "validation", "Use runs start with the original preparation seal"
            )
        if spec is not None and (
            not isinstance(spec, RunSpecV4)
            or configuration_digest(spec) != manifest.configuration_sha256
        ):
            raise LifecycleError(
                "validation", "Configuration differs from the original run"
            )
        manifest.verify_bound_start_identity(repository.root, run.created_at)
        outstanding_mock = type(manifest) is ExecutableRunManifestV8 and (
            repository.connection.execute(_MOCK_OUTSTANDING, (run_id, -1, 1)).fetchone()
            is not None
        )
        if run.state == "cancelled":
            if not outstanding_mock:
                return None
            if (
                manifest.bound_start_identity_sha256 is not None
                and not manifest.public_bound_rubric_start
                and preparation_seal is None
            ):
                raise LifecycleError(
                    "validation",
                    "Use runs start with the original preparation seal",
                )
            return manifest, run
        summary = repository.summary(run_id)
        pending = repository.connection.execute(
            "SELECT 1 FROM attempts WHERE run_id=? AND state IN "
            "('prepared','claimed','submitting','uncertain','acknowledged','response_saved') "
            "LIMIT 1",
            (run_id,),
        ).fetchone()
        missing = repository.connection.execute(
            "SELECT 1 FROM tasks AS task WHERE run_id=? AND NOT EXISTS "
            "(SELECT 1 FROM results AS result "
            "WHERE result.run_id=task.run_id AND result.task_id=task.task_id) LIMIT 1",
            (run_id,),
        ).fetchone()
        if (
            pending is not None
            or missing is not None
            or summary.unresolved_submissions
            or summary.tasks != manifest.logical_task_count
        ):
            if (
                outstanding_mock
                or repository.connection.execute(_UNTOUCHED, (run_id, -1, 1)).fetchone()
                is not None
            ):
                if run.state == "submitted" and not start_prepared:
                    raise LifecycleError(
                        "validation",
                        "Managed Decisions scheduling has no committed start",
                    )
                if (
                    manifest.bound_start_identity_sha256 is not None
                    and not manifest.public_bound_rubric_start
                    and preparation_seal is None
                ):
                    raise LifecycleError(
                        "validation",
                        "Use runs start with the original preparation seal",
                    )
                return manifest, run
            if (
                isinstance(manifest, ExecutableRunManifestV9)
                and summary.unresolved_submissions
            ):
                if summary.state == "running":
                    with repository.execution_transaction(run_id, executor.owner.token):
                        repository.transition("run", run_id, run_id, "partial")
                return None
            raise LifecycleError(
                "unsupported_capability",
                "Managed provider continuation is unavailable for outstanding work. "
                "Keep the original store for reconciliation.",
            )
        target = (
            "completed"
            if summary.logical_completed_tasks == summary.tasks
            else "partial"
        )
        if summary.state != target:
            with repository.execution_transaction(run_id, executor.owner.token):
                if summary.state != "running":
                    repository.transition("run", run_id, run_id, "running")
                repository.transition("run", run_id, run_id, target)
    return None


async def execute_managed_decisions(
    root: Path,
    run_id: str,
    adapter: ProviderAdapter,
    *,
    expected_seal: str,
    spec: RunSpecification | None,
    retry_action: Literal["retry", "new", "resume"] | None = None,
    retry_selection: Iterable[LiveResearchID] | None = None,
    original_cut_id: str | None = None,
    check_budget: Callable[[], None] | None = None,
) -> LiveRetryOperation | None:
    """Schedule originals or advance one saved synthetic Decisions selection."""
    if not isinstance(adapter, _LiveDecisions | MockDecisionsAdapter):
        raise IntegrityError(
            "Managed live scheduling requires a qualified Decisions route."
        )
    if retry_action is not None and not isinstance(adapter, MockDecisionsAdapter):
        raise LifecycleError(
            "unsupported_capability", "Production Decisions retry is closed."
        )
    with (
        managed_executor(ManagedCatalog(root, wait_for_scope=True), run_id) as executor,
        ExitStack() as opened,
    ):
        with executor.repository() as repository:
            run = repository.get_run(run_id)
            if run.manifest_sha256 != expected_seal:
                raise IntegrityError(
                    "Managed Decisions run seal changed before scheduling."
                )
            cancelled = run.state == "cancelled"
            if cancelled and not isinstance(adapter, MockDecisionsAdapter):
                return
            prepared = opened.enter_context(
                _reopen_prepared_run(
                    repository,
                    run_id,
                    scope=None,
                    spec=spec,
                    capability_resolver=adapter.capabilities,
                    owner_token=executor.owner.token,
                )
            )
            if (
                not isinstance(prepared, DecisionsPreparedRun)
                or not isinstance(prepared.spec, RunSpecV4)
                or not isinstance(prepared.manifest, ExecutableRunManifestV8)
            ):
                raise IntegrityError(
                    "Managed Decisions execution differs from its sealed route."
                )
            execution_spec = prepared.spec
            context = (
                prepared.manifest.production_context
                if isinstance(prepared.manifest, ExecutableRunManifestV9)
                else None
            )
            if isinstance(context, OpenAIDecisionsContextV1) and isinstance(
                adapter, OpenAIDecisionsAdapter
            ):
                adapter.transport_context = context
            elif isinstance(context, TypeSafeDecisionsContextV1) and isinstance(
                adapter, TypeSafeDecisionsAdapter
            ):
                adapter.transport_context = context
            elif isinstance(context, GeminiDecisionsContextV1) and isinstance(
                adapter, GeminiDecisionsAdapter
            ):
                adapter.transport_context = context
            elif not (
                type(prepared.manifest) is ExecutableRunManifestV8
                and isinstance(adapter, MockDecisionsAdapter)
                and adapter.transport_context.service_identity
                == prepared.manifest.service_identity
            ):
                raise IntegrityError(
                    "Managed Decisions adapter differs from its sealed route."
                )
            prepared.manifest.verify_bound_start_identity(
                repository.root, run.created_at
            )
            adapter.validate(execution_spec)
            if isinstance(adapter, _LiveDecisions):
                adapter.validate_credentials()
            bulk = None
            if execution_spec.execution.mode == "bulk_live":
                prior_debits = False
                for _ in committed_reservations(
                    repository,
                    run_id,
                    expected_seal,
                    execution_spec.execution.bulk_limits,
                    event_cut=event_high_water(repository, run_id),
                ):
                    prior_debits = True
                bulk = BulkDispatch(
                    executor.owner.token,
                    execution_spec.execution.bulk_limits,
                    prior_debits=prior_debits,
                )
        # If a process stopped after committing its last response, close that
        # outcome before a later original or disjoint operation can add rows.
        _finish_decisions_retry_cut(executor, check_budget)
        operation = None
        if retry_action is not None:
            if retry_action == "resume":
                with executor.repository(read_only=True) as repository:
                    operation = latest_live_operation(repository, run_id)
            else:
                operation = register_live_retry(
                    executor,
                    retry_selection,
                    action=retry_action,
                    verify_credential=lambda _: None,
                    decisions=True,
                    decisions_original_cut=original_cut_id,
                    check_budget=check_budget,
                )
            if operation is None:
                return None
            if check_budget is not None:
                check_budget()
            with executor.repository(read_only=True) as repository:
                if not live_operation_open(repository, run_id, operation):
                    return operation
                if latest_live_operation(repository, run_id) != operation:
                    raise IntegrityError("Another Decisions retry selection is active.")
        with executor.repository() as repository:
            with repository.execution_transaction(run_id, executor.owner.token):
                if not cancelled and run.state != "running":
                    repository.transition(
                        "run",
                        run_id,
                        run_id,
                        "running",
                        authorization_id=operation.operation_id if operation else None,
                    )

        async def forward(
            work: ExecutionWork, member: LiveRetryMember | None = None
        ) -> None:
            retry = (
                (operation, member)
                if operation is not None and member is not None
                else None
            )
            if check_budget is not None:
                check_budget()
            interrupted = None
            if retry is not None:
                with executor.repository(read_only=True) as repository:
                    current = repository.get_submission_for_attempt(
                        run_id, work.attempt_id
                    )
                    if (
                        current is not None
                        and repository.has_local_interruption(
                            run_id, current.submission_id, state=current.state
                        )
                        and current.state == "submitting"
                    ):
                        interrupted = current
            submission = interrupted or claim_managed_decisions_work(
                executor,
                adapter,
                execution_spec,
                work,
                preparation_seal=expected_seal,
                retry=retry,
            )
            while True:
                changed = bulk.changed if bulk is not None else None
                try:
                    await forward_managed_decisions(
                        executor,
                        adapter,
                        execution_spec,
                        work,
                        submission,
                        evidence_bytes=(16 if execution_spec.capture == "full" else 12)
                        * DECISIONS_RESPONSE_MAX_BYTES
                        + 8 * len(work.prepared.payload)
                        + 128 * 1024 * (len(work.prepared.task_ids) + 1),
                        admission_limit=2**63 - 1,
                        preparation_seal=expected_seal,
                        bulk=bulk,
                        retry=retry,
                        check_budget=check_budget,
                    )
                    if isinstance(adapter, MockDecisionsAdapter):
                        response = await recover_managed_decisions_response(
                            executor, adapter, work
                        )
                        if response is not None:
                            retain_decisions_response(
                                executor,
                                execution_spec,
                                work,
                                response,
                                synthetic_adapter=adapter,
                            )
                except BulkQuotaDeferred as deferred:
                    assert bulk is not None and changed is not None
                    await bulk.wait(deferred.wait, changed)
                except (TypeSafeRequestRejected, GeminiDecisionsRequestRejected):
                    # The typed rejection and its normalized group already committed.
                    return
                except SubmissionUncertain:
                    # Preserve the checked intent. Production adapters cannot
                    # establish later acceptance by replaying this invocation.
                    return
                else:
                    return

        async def process_pages(
            query: str,
            action: Callable[[ExecutionWork], Coroutine[object, object, None]],
        ) -> None:
            after = -1
            while True:
                with (
                    executor.repository(read_only=True) as repository,
                    prepared.use_managed_repository(repository),
                ):
                    rows = repository.connection.execute(
                        query, (run_id, after, execution_spec.execution.concurrency)
                    ).fetchall()
                    if not rows:
                        break
                    work_page: list[ExecutionWork] = []
                    for row in rows:
                        attempt = repository.get_attempt(run_id, row["attempt_id"])
                        physical = physical_identity(
                            run_id, attempt.request_uid, attempt.attempt_id
                        )
                        dependency = prepared.dependency_for_request(
                            attempt.request_uid
                        )
                        wire = prepared.prepare_transport_attempt(dependency, physical)
                        work_page.append(
                            ExecutionWork(
                                dependency,
                                wire,
                                attempt.attempt_id,
                                physical.submission_id,
                                physical.correlation_id,
                            )
                        )
                    after = rows[-1]["scheduling_ordinal"]
                async with asyncio.TaskGroup() as group:
                    for work in work_page:
                        group.create_task(action(work))

        if isinstance(adapter, MockDecisionsAdapter) and operation is None:
            original_service = adapter

            async def reconcile(work: ExecutionWork) -> None:
                if type(work.prepared) is not PreparedDecisionsRequestV1:
                    raise IntegrityError(
                        "Synthetic reconciliation differs from its original wire."
                    )
                with executor.repository(read_only=True) as repository:
                    _require_live_route(
                        repository,
                        prepared.manifest,
                        original_service,
                        work.prepared,
                        expected_seal,
                    )
                response = await recover_managed_decisions_response(
                    executor, original_service, work
                )
                if response is not None:
                    retain_decisions_response(
                        executor,
                        execution_spec,
                        work,
                        response,
                        synthetic_adapter=original_service,
                    )

            await process_pages(_MOCK_OUTSTANDING, reconcile)
        if cancelled:
            return operation
        if operation is None:
            await process_pages(_UNTOUCHED, forward)
        else:
            assert isinstance(adapter, MockDecisionsAdapter)
            await _advance_decisions_selection(
                executor,
                prepared,
                execution_spec,
                adapter,
                operation,
                forward,
                check_budget,
            )

        with executor.repository() as repository:
            summary = repository.summary(run_id)
            state = (
                "completed"
                if summary.logical_completed_tasks
                == prepared.manifest.logical_task_count
                and not summary.unresolved_submissions
                else "partial"
            )
            with repository.execution_transaction(run_id, executor.owner.token):
                repository.transition("run", run_id, run_id, state)
        if operation is not None:
            _finish_decisions_retry_cut(executor, check_budget)
        return operation


def _finish_decisions_retry_cut(
    executor: ManagedExecutor, check_budget: Callable[[], None] | None
) -> None:
    run_id = executor.run_id
    with executor.repository(read_only=True) as repository:
        operation = latest_live_operation(repository, run_id)
        if (
            operation is None
            or not operation.physical_count
            or live_operation_open(repository, run_id, operation)
            or decisions_operation_cut(
                repository, run_id, operation.operation_id, operation.selector_sha256
            )
            is not None
        ):
            return
    if check_budget is not None:
        check_budget()
    frozen = freeze_decisions_cut(
        ManagedCatalog(executor.root, wait_for_scope=True), run_id
    )
    with (
        executor.repository() as repository,
        repository.execution_transaction(run_id, executor.owner.token),
    ):
        bind_decisions_operation_cut(
            repository,
            run_id,
            operation.operation_id,
            operation.selector_sha256,
            frozen,
        )


async def _advance_decisions_selection(
    executor: ManagedExecutor,
    prepared: DecisionsPreparedRun,
    spec: RunSpecV4,
    adapter: MockDecisionsAdapter,
    operation: LiveRetryOperation,
    forward: Callable[
        [ExecutionWork, LiveRetryMember], Coroutine[object, object, None]
    ],
    check_budget: Callable[[], None] | None,
) -> None:
    run_id = executor.run_id

    async def recover(work: ExecutionWork) -> None:
        response = await recover_managed_decisions_response(executor, adapter, work)
        if response is not None:
            retain_decisions_response(
                executor, spec, work, response, synthetic_adapter=adapter
            )

    with TemporaryFile("w+b", dir=executor.root) as spool:
        with executor.repository(read_only=True) as repository:
            with repository.open_retained_artifact(
                run_id, operation.members, max_bytes=operation.members.byte_length
            ) as saved:
                copyfileobj(saved, spool, length=256 * 1024)
        spool.seek(0)
        last = -1
        remaining = operation.physical_count
        while remaining:
            if check_budget is not None:
                check_budget()
            page: list[tuple[LiveRetryMember, ExecutionWork, bool]] = []
            with (
                executor.repository() as repository,
                prepared.use_managed_repository(repository),
            ):
                for _ in range(min(spec.execution.concurrency, remaining)):
                    line = spool.readline(65537)
                    member = LiveRetryMember.model_validate_json(line)
                    if (
                        len(line) > 65536
                        or canonical_bytes(member) + b"\n" != line
                        or member.ordinal <= last
                    ):
                        raise IntegrityError(
                            "Registered Decisions selection is invalid."
                        )
                    last = member.ordinal
                    remaining -= 1
                    current = repository.get_attempt_for_request(
                        run_id, member.request_uid, attempt_number=2
                    )
                    if current is not None and current.state in {
                        "normalized",
                        "not_submitted",
                        "errored",
                        "cancelled",
                    }:
                        continue
                    work = _prepare_decisions_retry(
                        repository, executor, prepared, operation, member
                    )
                    can_send = current is None or current.state in {
                        "prepared",
                        "claimed",
                    }
                    if current is not None and current.state == "submitting":
                        can_send = repository.has_local_interruption(
                            run_id, work.submission_id
                        )
                    page.append((member, work, can_send))
            expired = False
            try:
                async with asyncio.TaskGroup() as group:
                    for member, work, unsent in page:
                        group.create_task(
                            forward(work, member) if unsent else recover(work)
                        )
            except* TimeoutError:
                expired = True
            if expired:
                raise TimeoutError("Decisions retry deadline elapsed.")
        if spool.read(1):
            raise IntegrityError(
                "Registered Decisions selection contains trailing data."
            )


def _prepare_decisions_retry(
    repository: AuthorityRepository,
    executor: ManagedExecutor,
    prepared: DecisionsPreparedRun,
    operation: LiveRetryOperation,
    member: LiveRetryMember,
) -> ExecutionWork:
    run_id = executor.run_id
    request_uid = member.request_uid
    attempt_id = stable_id("attempt", run_id, request_uid, 2)
    original_id = member.basis.original_attempt_id
    assert original_id is not None
    identity = physical_identity(run_id, request_uid, attempt_id)
    parent = prepared.transport_for_attempt(original_id)
    dependency = prepared.dependency_for_request(request_uid)
    wire = prepared.prepare_transport_attempt(dependency, identity, parent=parent)
    if (
        wire.transport_commitment.model_copy(
            update={"identity": parent.identity, "parent_commitment_sha256": None}
        )
        != parent
    ):
        raise IntegrityError(
            "Decisions retry differs from the original physical request."
        )
    prior = repository.get_attempt_for_request(run_id, request_uid, attempt_number=2)
    if prior is None:
        if decisions_retry_basis(repository, run_id, request_uid) != member.basis:
            raise IntegrityError("Decisions retry lost its original failure evidence.")
        with repository.execution_transaction(run_id, executor.owner.token):
            receipt = publish_transport_commitment(
                repository.receipt_store(run_id), wire.transport_commitment
            )
            repository.register_artifact(run_id, receipt)
            repository.create_attempt(
                AttemptRecord(
                    run_id=run_id,
                    attempt_id=attempt_id,
                    request_uid=request_uid,
                    attempt_number=2,
                    authorization_id=operation.operation_id,
                    prompt_sha256=wire.prompt_sha256,
                    payload_sha256=wire.payload_sha256,
                    membership_sha256=wire.transport_commitment.membership_sha256,
                ),
                wire.task_ids,
            )
    elif (
        prior.attempt_id != attempt_id
        or prior.authorization_id != operation.operation_id
    ):
        raise IntegrityError("Registered Decisions attempt differs from its selection.")
    return ExecutionWork(
        dependency, wire, attempt_id, identity.submission_id, identity.correlation_id
    )


def cancel_managed_decisions(root: Path, run_id: str) -> None:
    """Stop an idle managed Decisions run under its original executor fence."""
    with (
        managed_executor(ManagedCatalog(root, wait_for_scope=True), run_id) as executor,
        executor.repository() as repository,
    ):
        manifest = _load_manifest(repository, run_id, unsealed=False)
        if not isinstance(manifest, ExecutableRunManifestV8):
            raise LifecycleError(
                "unsupported_capability", "Use the native Batch controls for this run"
            )
        run = repository.get_run(run_id)
        manifest.verify_bound_start_identity(repository.root, run.created_at)
        cancel_owned(repository, run_id, executor.owner.token)


def _require_live_route(
    repository: AuthorityRepository,
    manifest: ExecutableManifest,
    adapter: ProviderAdapter,
    wire: PreparedDecisionsRequestV1,
    preparation_seal: str | None,
    retry: tuple[LiveRetryOperation, LiveRetryMember] | None = None,
) -> None:
    if not (
        type(manifest) is ExecutableRunManifestV8
        and type(wire) is PreparedDecisionsRequestV1
        and isinstance(adapter, MockDecisionsAdapter)
        and manifest.service_identity == adapter.transport_context.service_identity
        or type(manifest) is ExecutableRunManifestV9
        and type(wire) is PreparedDecisionsRequestV2
        and isinstance(adapter, OpenAIDecisionsAdapter)
        and manifest.production_context == adapter.transport_context
        or type(manifest) is ExecutableRunManifestV10
        and type(wire) is PreparedDecisionsRequestV3
        and isinstance(adapter, TypeSafeDecisionsAdapter)
        and manifest.production_context == adapter.transport_context
        or type(manifest) is ExecutableRunManifestV11
        and type(wire) is PreparedDecisionsRequestV4
        and isinstance(adapter, GeminiDecisionsAdapter)
        and manifest.production_context == adapter.transport_context
    ) or wire.bulk_live != (manifest.execution.mode == "bulk_live"):
        raise IntegrityError(
            "Managed Decisions work requires its supported live route."
        )
    run = repository.get_run(manifest.run_id)
    if (
        manifest.bound_start_identity_sha256 is not None
        and preparation_seal != run.manifest_sha256
    ):
        raise IntegrityError(
            "Managed Decisions work requires its original preparation seal."
        )
    manifest.verify_bound_start_identity(repository.root, run.created_at)
    attempt = repository.get_attempt(
        run.run_id, wire.transport_commitment.identity.attempt_id
    )
    if attempt.attempt_number > 1:
        require_explicit_retry_account(manifest)
        if retry is None:
            raise IntegrityError(
                "Managed Decisions retry requires a checked operation."
            )
        operation, member = retry
        if (
            not isinstance(adapter, MockDecisionsAdapter)
            or not has_decisions_retry_authority(
                repository,
                run.run_id,
                embedded_version=manifest.managed_decisions_retry_version,
            )
            or attempt.attempt_number != 2
            or attempt.authorization_id != operation.operation_id
            or member.request_uid != attempt.request_uid
            or latest_live_operation(repository, run.run_id) != operation
            or decisions_retry_basis(
                repository,
                run.run_id,
                attempt.request_uid,
                registered_attempt_id=attempt.attempt_id,
            )
            != member.basis
        ):
            raise IntegrityError(
                "Managed Decisions retry lost its checked authorization."
            )
    elif retry is not None:
        raise IntegrityError("The retry operation cannot forward original work.")


def claim_managed_decisions_work(
    executor: ManagedExecutor,
    adapter: ProviderAdapter,
    spec: RunSpecV4,
    work: ExecutionWork,
    *,
    preparation_seal: str | None = None,
    retry: tuple[LiveRetryOperation, LiveRetryMember] | None = None,
) -> SubmissionRecord:
    """Claim exact authorized work and bind its capture policy before dispatch."""
    executor.require_dispatch_scope()
    wire = work.prepared
    run_id = executor.run_id
    if not isinstance(wire, PreparedDecisionsRequestV1):
        raise IntegrityError("Managed Decisions claim requires its sealed transport.")
    physical = wire.transport_commitment.identity
    if (
        physical.run_id,
        physical.attempt_id,
        physical.submission_id,
        physical.correlation_id,
    ) != (run_id, work.attempt_id, work.submission_id, work.correlation_id):
        raise IntegrityError(
            "Managed Decisions claim differs from its physical identity."
        )
    submission = SubmissionRecord(
        run_id=run_id,
        attempt_id=work.attempt_id,
        submission_id=work.submission_id,
        correlation_id=work.correlation_id,
        payload_sha256=wire.payload_sha256,
    )
    adapter.validate(spec)
    owner_token = executor.owner.token
    with executor.repository() as repository:
        manifest = _load_manifest(repository, run_id, unsealed=False)
        _require_live_route(
            repository, manifest, adapter, wire, preparation_seal, retry
        )
        attempt = repository.get_attempt(run_id, work.attempt_id)
        store = repository.receipt_store(run_id)
        if (
            manifest.configuration_sha256 != configuration_digest(spec)
            or repository.get_run(run_id).state == "cancelled"
            or attempt.state not in {"prepared", "claimed"}
            or attempt.payload_sha256 != wire.payload_sha256
            or repository.attempt_task_ids(run_id, work.attempt_id) != wire.task_ids
            or read_transport_commitment(store, work.attempt_id)
            != wire.transport_commitment
        ):
            raise IntegrityError(
                "Managed Decisions claim lacks its original preparation."
            )
        existing = repository.get_submission_for_attempt(run_id, work.attempt_id)
        if existing is not None and existing != submission:
            raise IntegrityError(
                "Managed Decisions claim conflicts with earlier dispatch."
            )
        if (
            read_authorization(store) is None
            and repository.connection.execute(
                "SELECT 1 FROM submissions WHERE run_id=? AND state!='prepared' LIMIT 1",
                (run_id,),
            ).fetchone()
            is not None
        ):
            raise IntegrityError(
                "Managed Decisions claim lacks prior capture authorization."
            )
        with repository.execution_transaction(run_id, owner_token):
            if existing is None:
                if retry is None and (
                    attempt.attempt_number != 1 or attempt.authorization_id is not None
                ):
                    raise IntegrityError(
                        "Managed Decisions retry lacks its checked authorization."
                    )
                repository.create_submission(submission)
            committed_authorization(
                store,
                run_id=run_id,
                manifest_sha256=repository.get_manifest(run_id).artifact.sha256,
                provider=spec.provider,
                capture=spec.capture,
                adapter=adapter,
            )
            if attempt.state == "prepared":
                repository.transition("attempt", run_id, work.attempt_id, "claimed")
            request = repository.get_request(run_id, wire.request_uid)
            if request.state != "active":
                repository.transition(
                    "request",
                    run_id,
                    wire.request_uid,
                    "active",
                    authorization_id=attempt.authorization_id,
                )
            for task_id in wire.task_ids:
                if repository.get_task(run_id, task_id).state != "active":
                    repository.transition(
                        "task",
                        run_id,
                        task_id,
                        "active",
                        authorization_id=attempt.authorization_id,
                    )
    return submission


async def forward_managed_decisions(
    executor: ManagedExecutor,
    adapter: ProviderAdapter,
    spec: RunSpecV4,
    work: ExecutionWork,
    submission: SubmissionRecord,
    *,
    evidence_bytes: int,
    admission_limit: int,
    fault: Fault | None = None,
    preparation_seal: str | None = None,
    bulk: BulkDispatch | None = None,
    retry: tuple[LiveRetryOperation, LiveRetryMember] | None = None,
    check_budget: Callable[[], None] | None = None,
) -> None:
    """Forward a route-admitted live Decisions request after its checked intent."""
    wire = work.prepared
    if not isinstance(wire, PreparedDecisionsRequestV1):
        raise IntegrityError(
            "Managed Decisions dispatch requires its original sealed transport."
        )
    if wire.bulk_live != (bulk is not None):
        raise IntegrityError("Managed Decisions dispatch differs from its sealed mode.")
    physical = wire.transport_commitment.identity
    if (
        physical.run_id,
        physical.attempt_id,
        physical.submission_id,
        physical.correlation_id,
    ) != (
        executor.run_id,
        submission.attempt_id,
        submission.submission_id,
        submission.correlation_id,
    ) or submission.payload_sha256 != wire.payload_sha256:
        raise IntegrityError(
            "Managed Decisions dispatch differs from its sealed submission."
        )
    with executor.repository(read_only=True) as repository:
        run_id = executor.run_id
        manifest = _load_manifest(repository, run_id, unsealed=False)
        _require_live_route(
            repository, manifest, adapter, wire, preparation_seal, retry
        )
        store = repository.receipt_store(run_id)
        authorization = read_authorization(store)
        manifest_sha256 = repository.get_manifest(run_id).artifact.sha256
        bind_production_account = (
            isinstance(adapter, (GeminiDecisionsAdapter, TypeSafeDecisionsAdapter))
            and isinstance(manifest, ExecutableRunManifestV8)
            and has_decisions_retry_authority(
                repository,
                run_id,
                embedded_version=manifest.managed_decisions_retry_version,
            )
        )
        if (
            authorization is None
            or authorization.manifest_sha256 != manifest_sha256
            or manifest.configuration_sha256 != configuration_digest(spec)
            or read_transport_commitment(store, work.attempt_id)
            != wire.transport_commitment
        ):
            raise IntegrityError(
                "Managed Decisions dispatch lacks its original approval."
            )
    if isinstance(adapter, _LiveDecisions):
        adapter.validate_credentials()
    reservation = None
    if bulk is not None:
        if bulk.owner_token != executor.owner.token or bulk.tpm is not None:
            raise IntegrityError("Managed Decisions bulk quota is incompatible.")
        bulk.require_capacity(0)
        reservation = BulkReservation(
            run_id=run_id,
            request_uid=wire.request_uid,
            attempt_id=work.attempt_id,
            submission_id=work.submission_id,
            manifest_sha256=manifest_sha256,
            payload_sha256=wire.payload_sha256,
            limits=spec.execution.bulk_limits,
            method="request_v1",
        )

    def require_budget() -> None:
        if check_budget is not None:
            check_budget()

    if retry is None:
        permit = executor.commit_scoring_intent(
            submission,
            reservation,
            evidence_bytes=evidence_bytes,
            admission_limit=admission_limit,
        )
        permit.consume(work.submission_id)

    def consume_retry(submission_id: str) -> None:
        # Run in the adapter's guarded physical forwarding context. No await
        # occurs between these checks and the adapter crossing that boundary.
        require_budget()
        if submission_id != work.submission_id:
            raise IntegrityError("Decisions retry permit differs from its submission.")
        if submission.state == "submitting":
            guarded = executor.rearm_interrupted_scoring(submission, require_budget)
        else:
            guarded = executor.commit_scoring_intent(
                submission,
                reservation,
                require_budget,
                evidence_bytes=evidence_bytes,
                admission_limit=admission_limit,
            )
        try:
            require_budget()
            guarded.consume(submission_id)
            require_budget()
        except TimeoutError:
            with executor.repository() as repository:
                with repository.execution_transaction(run_id, executor.owner.token):
                    if not repository.record_local_forwarding(
                        run_id, submission_id, rearm=False
                    ):
                        raise IntegrityError(
                            "Could not retain the unspent Decisions send boundary."
                        ) from None
            raise

    async def submit() -> ProviderAcknowledgmentV2:
        try:
            accepted = await adapter.submit(
                wire,
                submission_id=work.submission_id,
                correlation_id=work.correlation_id,
            )
        except (TypeSafeRequestRejected, GeminiDecisionsRequestRejected) as rejection:
            _retain_rejection(executor, spec, work, authorization, rejection)
            raise
        except (
            TypeSafeRejectionCancelled,
            GeminiDecisionsRejectionCancelled,
        ) as cancelled:
            _retain_rejection(executor, spec, work, authorization, cancelled.rejection)
            raise
        except ProviderInvocationCancelled:
            if isinstance(adapter, _LiveDecisions):
                accepted = adapter._received_acknowledgment_for_cancellation(  # pyright: ignore[reportPrivateUsage]
                    wire,
                    submission_id=work.submission_id,
                    correlation_id=work.correlation_id,
                )
                response = adapter._received_response_for_cancellation(  # pyright: ignore[reportPrivateUsage]
                    wire,
                    submission_id=work.submission_id,
                    correlation_id=work.correlation_id,
                )
                if accepted is not None and response is not None:
                    retain_decisions_response(
                        executor, spec, work, response, acceptance=(adapter, accepted)
                    )
            raise
        if not isinstance(accepted, ProviderAcknowledgmentV2):
            raise IntegrityError(
                "Managed Decisions work lacks an invocation acknowledgment."
            )
        return accepted

    async def submit_checked() -> ProviderAcknowledgmentV2:
        if bind_production_account:

            def bind_native(proof: NativeDecisionsAccountProofV1) -> None:
                if (
                    proof.manifest_sha256 != manifest_sha256
                    or proof.identity != physical
                    or proof.payload_sha256 != wire.payload_sha256
                ):
                    raise IntegrityError(
                        "Managed credential proof differs from the sealed invocation."
                    )
                with executor.repository() as repository:
                    register_account_proof(
                        repository, None, proof, owner_token=executor.owner.token
                    )

            with recording_native_decisions_account(manifest_sha256, bind_native):
                return await submit()
        if not isinstance(adapter, OpenAIDecisionsAdapter):
            return await submit()

        async def bind(
            proof: OpenAIDecisionsAccountProofV1,
        ) -> OpenAIDecisionsAccountProofV1:
            if (
                proof.manifest_sha256 != manifest_sha256
                or proof.identity != physical
                or proof.payload_sha256 != wire.payload_sha256
            ):
                raise IntegrityError(
                    "Managed credential proof differs from the sealed invocation."
                )
            with executor.repository() as repository:
                register_account_proof(
                    repository, None, proof, owner_token=executor.owner.token
                )
            return proof

        with recording_decisions_account(manifest_sha256, bind):
            return await submit()

    bulk_scope = (
        presenting(bulk.committed(reservation))
        if bulk is not None and reservation is not None
        else nullcontext()
    )
    with (
        bulk_scope,
        presenting_managed_scoring(consume_retry, at_send=True)
        if retry is not None
        else nullcontext(),
    ):
        accepted = await submit_checked()
    if fault is not None:
        fault("after_submit", wire.request_uid)
    if isinstance(adapter, _LiveDecisions):
        response = await adapter.retrieve(
            wire, submission_id=work.submission_id, correlation_id=work.correlation_id
        )
        retain_decisions_response(
            executor,
            spec,
            work,
            response,
            acceptance=(adapter, accepted),
        )
        if fault is not None:
            fault("after_result", wire.request_uid)
    else:
        _commit_acknowledgment(executor, work, accepted)


def _retain_rejection(
    executor: ManagedExecutor,
    spec: RunSpecV4,
    work: ExecutionWork,
    authorization: AuthorizationCommitment,
    error: TypeSafeRequestRejected | GeminiDecisionsRequestRejected,
) -> None:
    """Admit documented nonacceptance, matching result membership and usage."""
    wire = work.prepared
    if (
        isinstance(error, TypeSafeRequestRejected)
        and type(wire) is PreparedDecisionsRequestV3
    ):
        receipt_type = DecisionsEvidenceReceiptV4
    elif (
        isinstance(error, GeminiDecisionsRequestRejected)
        and type(wire) is PreparedDecisionsRequestV4
    ):
        receipt_type = DecisionsEvidenceReceiptV5
    else:
        raise IntegrityError("Managed rejection differs from its sealed provider.")
    run_id, operation_id = executor.run_id, work.submission_id
    evidence = failed_invocation_receipt(
        receipt_type,
        work,
        spec,
        run_id,
        authorization.authorization,
        bytes_digest(canonical_bytes(authorization)),
        error.usage,
        diagnostic_code=error.diagnostic_code,
        rejection=error.rejection,
    )
    with executor.repository() as repository:
        prompt = repository.get_registered_artifact(run_id, wire.prompt_sha256)
        results = tuple(
            result_provenance(
                unsuccessful(
                    spec,
                    subset_dependency(work.dependency, (task_id,)),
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
            for task_id in wire.task_ids
        )
        reserved = ReservedEvidence(
            run_id,
            operation_id,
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
                "submission", run_id, operation_id, "confirmed_not_submitted"
            )
            repository.transition("attempt", run_id, work.attempt_id, "not_submitted")
            repository.record_failure(
                FailureEvidence(
                    run_id=run_id,
                    attempt_id=work.attempt_id,
                    submission_id=operation_id,
                    kind="transport_not_submitted",
                )
            )
            repository.record_evidence(evidence, owner_token=executor.owner.token)
            repository.commit_results(
                run_id, work.attempt_id, results, failure_submission_id=operation_id
            )

        repository.record_reserved_fact(reserved, executor.owner.token, admit)


async def recover_managed_decisions_response(
    executor: ManagedExecutor,
    adapter: MockDecisionsAdapter,
    work: ExecutionWork,
) -> ProviderResponse | None:
    """Reconcile accepted synthetic work using its original service, without forwarding."""
    with executor.repository(read_only=True) as repository:
        store = repository.receipt_store(executor.run_id)
        accepted = read_acknowledgment(store, work.submission_id)
        current = repository.get_submission(executor.run_id, work.submission_id)
        if current.state not in {"submitting", "uncertain", "acknowledged", "resolved"}:
            raise IntegrityError(
                "Managed Decisions recovery lacks an earlier dispatch."
            )
        if accepted is not None:
            accepted.verify_submission(current)
    if accepted is None:
        reconciliation = await adapter.reconcile(
            work.prepared,
            submission_id=work.submission_id,
            correlation_id=work.correlation_id,
        )
        if reconciliation.outcome == "not_submitted":
            _retain_confirmed_nonacceptance(executor, adapter, work, reconciliation)
        if reconciliation.acknowledgment is None:
            return None
        accepted = _commit_acknowledgment(executor, work, reconciliation.acknowledgment)
    response = await adapter.retrieve(
        work.prepared,
        submission_id=work.submission_id,
        correlation_id=work.correlation_id,
    )
    if response.observation_key != accepted.observation_key:
        raise IntegrityError(
            "Managed Decisions retrieval differs from accepted evidence."
        )
    return response


def _retain_confirmed_nonacceptance(
    executor: ManagedExecutor,
    adapter: MockDecisionsAdapter,
    work: ExecutionWork,
    reconciliation: DecisionsReconciliationEvidenceV1,
) -> None:
    """Hold the original physical operation with its exact service disposition."""
    run_id = executor.run_id
    operation = work.submission_id
    encoded = canonical_bytes(
        {
            "run_id": run_id,
            "attempt_id": work.attempt_id,
            "submission_id": operation,
            "correlation_id": work.correlation_id,
            "payload_sha256": work.prepared.payload_sha256,
            "service_identity": adapter.transport_context.service_identity,
            "reconciliation": reconciliation,
        }
    )
    charge = ReservedEvidence(run_id, operation, bytes_digest(encoded), 64 * 1024)
    with executor.repository() as repository:

        def admit() -> None:
            store = repository.receipt_store(run_id)
            artifact = store.put(encoded, "application/json")
            name = semantic_digest("managed-decisions-nonacceptance-v1", operation)
            store.publish_reference(artifact, f"decisions-nonacceptance/{name}.json")
            repository.register_artifact(run_id, artifact)
            repository.transition(
                "submission", run_id, operation, "confirmed_not_submitted"
            )
            repository.transition("attempt", run_id, work.attempt_id, "not_submitted")
            for task_id in work.prepared.task_ids:
                if repository.get_task(run_id, task_id).state == "active":
                    repository.transition("task", run_id, task_id, "blocked")
            request = repository.get_request(run_id, work.prepared.request_uid)
            if request.state == "active":
                repository.transition("request", run_id, request.request_uid, "blocked")
            repository.release_operation_capacity(run_id, operation)

        repository.record_reserved_fact(charge, executor.owner.token, admit)


def _commit_acknowledgment(
    executor: ManagedExecutor,
    work: ExecutionWork,
    accepted: ProviderAcknowledgmentV2,
) -> AcknowledgmentReceipt:
    acknowledgment = acknowledgment_receipt(executor.run_id, work, accepted)
    with (
        storage_write("recording a live provider acknowledgment", executor.root),
        executor.repository() as repository,
    ):
        repository.commit_accepted_acknowledgment(
            acknowledgment,
            owner_token=executor.owner.token,
            capacity_charge=64 * 1024 + 4 * len(canonical_bytes(acknowledgment)),
        )
    return acknowledgment


def retain_decisions_response(
    executor: ManagedExecutor,
    spec: RunSpecV4,
    work: ExecutionWork,
    response: ProviderResponse,
    *,
    acceptance: tuple[_LiveDecisions, ProviderAcknowledgmentV2] | None = None,
    synthetic_adapter: MockDecisionsAdapter | None = None,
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
    new_acknowledgment = (
        acknowledgment_receipt(run_id, work, acceptance[1])
        if acceptance is not None
        else None
    )
    with executor.repository(read_only=True) as repository:
        store = repository.receipt_store(run_id)
        manifest = _load_manifest(repository, run_id, unsealed=False)
        authorization = read_authorization(store)
        saved_acknowledgment = read_acknowledgment(store, submission_id)
        acknowledgment = new_acknowledgment or saved_acknowledgment
        manifest_sha256 = repository.get_manifest(run_id).artifact.sha256
        prior = repository.get_evidence_for_submission(run_id, submission_id)
        if (
            not isinstance(manifest, ExecutableRunManifestV8)
            or manifest.configuration_sha256 != configuration_digest(spec)
            or authorization is None
            or authorization.manifest_sha256 != manifest_sha256
            or authorization.authorization.capture != spec.capture
            or not isinstance(acknowledgment, AcknowledgmentReceiptV2)
            or read_transport_commitment(store, work.attempt_id)
            != wire.transport_commitment
            or acknowledgment.observation_key != response.observation_key
            or acknowledgment.response_evidence.request_uid != wire.request_uid
            or acknowledgment.response_evidence.response_sha256 != original_sha256
            or acknowledgment.response_evidence.response_byte_length
            != len(response.raw)
            or (
                saved_acknowledgment is not None
                and saved_acknowledgment != acknowledgment
            )
        ):
            raise IntegrityError(
                "Managed Decisions capture differs from accepted evidence."
            )
        acknowledgment.verify_submission(
            repository.get_submission(run_id, submission_id)
        )
        prompt = (
            repository.get_registered_artifact(run_id, wire.prompt_sha256)
            if acceptance is not None or synthetic_adapter is not None
            else None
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
    group = None
    if acceptance is not None or synthetic_adapter is not None:
        if not isinstance(work.dependency, DecisionsDependencyV1) or prompt is None:
            raise IntegrityError("Managed results require their exact preparation.")
        fallback = None
        if (
            synthetic_adapter is not None
            and acceptance is None
            and type(wire) is PreparedDecisionsRequestV1
        ):
            parsed = synthetic_adapter.parse_decisions(response, wire)
        elif (
            acceptance is None
            or not isinstance(wire, PreparedDecisionsRequestV2)
            or not isinstance(evidence, DecisionsEvidenceReceiptV3)
        ):
            raise IntegrityError("Managed results require their exact preparation.")
        else:
            adapter = acceptance[0]
            if isinstance(adapter, TypeSafeDecisionsAdapter) and isinstance(
                wire, PreparedDecisionsRequestV3
            ):
                parsed = adapter.parse_decisions(response, wire)
                fallback = matches_rounded_score
            elif isinstance(adapter, GeminiDecisionsAdapter) and isinstance(
                wire, PreparedDecisionsRequestV4
            ):
                parsed = adapter.parse_decisions(response, wire)
            elif (
                isinstance(adapter, OpenAIDecisionsAdapter)
                and type(wire) is PreparedDecisionsRequestV2
            ):
                parsed = adapter.parse_decisions(response, wire)
            else:
                raise IntegrityError(
                    "Managed result parser differs from its sealed route."
                )
        if parsed.response_sha256 != original_sha256:
            raise IntegrityError("Managed parser lost its original response binding.")
        interpreted = interpret_decisions(
            parsed, spec, work.dependency, wire, score_index_fallback=fallback
        )
        results = tuple(
            result_provenance(
                result,
                spec,
                manifest_sha256=manifest_sha256,
                prompt_path=prompt.relative_path,
                raw_path=raw.relative_path
                if (
                    not isinstance(evidence, DecisionsEvidenceReceiptV3)
                    or evidence.retained_kind != "filtered_replay"
                )
                and evidence.response_retention != "omitted"
                and raw.byte_length
                else None,
            )
            for result in interpreted.results
        )
        group = (
            outcome_vector(
                interpreted,
                results,
                wire,
                observation_id=observation_id,
                response_sha256=original_sha256,
            ),
            results,
        )
    inline = None
    if raw.relative_path is not None and len(retained) <= CONTENT_CHUNK_BYTES:
        inline = retained
    elif raw.relative_path is not None:
        executor.stage_retained_evidence(submission_id, "response", raw, (retained,))
    with (
        storage_write("persisting a received live response", executor.root),
        executor.repository() as repository,
    ):
        repository.commit_received_evidence(
            evidence,
            owner_token=executor.owner.token,
            capacity_charge=64 * 1024 + 4 * len(canonical_bytes(evidence)),
            retained_bytes=inline,
            acknowledgment=new_acknowledgment,
            decisions=group,
        )
    return evidence
