"""Checked managed generative dispatch using the existing live SDK adapters."""

from __future__ import annotations

import asyncio
from collections.abc import Generator, Iterable
from contextlib import ExitStack, contextmanager, nullcontext
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryFile
from typing import Literal

from judgmentllm._auth import _resolve_credentials  # pyright: ignore[reportPrivateUsage]
from judgmentllm._bulk_dispatch import (
    BulkDispatch,
    BulkQuotaDeferred,
    presenting,
    presenting_managed_scoring,
)
from judgmentllm._live_progress import LiveProgressReporter
from judgmentllm.config import RunSpecV3
from judgmentllm.execution.cancellation import cancel_owned
from judgmentllm.execution.evidence import committed_authorization
from judgmentllm.execution.gemini_cache import (
    GeminiCacheCohort,
    GeminiCacheLifetime,
    GeminiCacheUnresolved,
    RunOwnedGeminiCache,
    seal_gemini_cache_plan,
)
from judgmentllm.execution.live_retry_basis import live_retry_basis
from judgmentllm.execution.live_retry_selection import (
    LiveResearchID,
    LiveRetryMember,
    LiveRetryOperation,
    latest_live_operation,
    live_operation_open,
    read_live_operation,
    register_live_retry,
)
from judgmentllm.execution.managed_live_results import (
    LiveWire,
    retain_live_rejection,
    retain_live_response,
)
from judgmentllm.execution.session import ExecutionWork
from judgmentllm.gemini_types import PreparedRequestV6
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.persistence.authority import ManagedCatalog, ReservedEvidence
from judgmentllm.persistence.authority_execution import (
    ManagedExecutor,
    managed_executor,
)
from judgmentllm.persistence.authority_repository import AuthorityRepository
from judgmentllm.persistence.bulk import BulkReservation, committed_reservations
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import (
    AttemptRecord,
    IntegrityError,
    ManagedSchedulingStopped,
    SubmissionRecord,
)
from judgmentllm.persistence.native_batch import stopped
from judgmentllm.persistence.original_live_account import (
    verify_original_live_credential,
)
from judgmentllm.persistence.repository import Repository
from judgmentllm.persistence.transport_receipts import publish_transport_commitment
from judgmentllm.planning import stable_id
from judgmentllm.preparation import (
    _load_manifest,  # pyright: ignore[reportPrivateUsage]
    _reopen_prepared_run,  # pyright: ignore[reportPrivateUsage]
)
from judgmentllm.preparation.freezing import SealedRequestReconstructionError
from judgmentllm.preparation.manifest import ExecutableRunManifestV4
from judgmentllm.preparation.native import retain_transport_content
from judgmentllm.preparation.session import PreparedRun
from judgmentllm.providers.anthropic import AnthropicAdapter, AnthropicRequestRejected
from judgmentllm.providers.gemini import (
    GeminiAdapter,
    GeminiNamedDispatch,
    GeminiRequestRejected,
    presenting_gemini_cache,
)
from judgmentllm.providers.openai import OpenAIAdapter, OpenAIRequestRejected
from judgmentllm.providers.protocol import (
    ProviderInvocationCancelled,
    RetrievalUnavailable,
    SubmissionUncertain,
)
from judgmentllm.transport import physical_identity

LiveAdapter = OpenAIAdapter | AnthropicAdapter | GeminiAdapter

_SENDABLE = (
    "SELECT a.attempt_id,r.scheduling_ordinal FROM attempts AS a "
    "JOIN requests AS r ON r.run_id=a.run_id AND r.request_uid=a.request_uid "
    "LEFT JOIN submissions AS s ON s.run_id=a.run_id AND s.attempt_id=a.attempt_id "
    "WHERE a.run_id=? AND a.attempt_number=1 AND a.state IN ('prepared','claimed') "
    "AND (s.state IS NULL OR s.state='prepared') AND r.scheduling_ordinal>? "
    "ORDER BY r.scheduling_ordinal LIMIT ?"
)


def _bind_credential(
    repository: Repository,
    executor: ManagedExecutor,
    adapter: LiveAdapter,
    spec: RunSpecV3,
    seal: str,
) -> str:
    adapter.validate_credentials()
    key = _resolve_credentials(spec.provider)._api_key()  # pyright: ignore[reportPrivateUsage]
    binding = verify_original_live_credential(
        repository,
        repository.receipt_store(executor.run_id),
        executor.run_id,
        executor.owner.token,
        spec.provider,
        seal,
        key,
    )
    adapter.original_live_credential.bind_original(key)
    return binding


def _claim(
    executor: ManagedExecutor,
    adapter: LiveAdapter,
    spec: RunSpecV3,
    seal: str,
    work: ExecutionWork,
    retry: tuple[LiveRetryOperation, LiveRetryMember] | None = None,
) -> tuple[SubmissionRecord, str]:
    executor.require_dispatch_scope()
    run_id, wire = executor.run_id, work.prepared
    with executor.repository() as repository:
        repository.require_scheduling(run_id)
        attempt = repository.get_attempt(run_id, work.attempt_id)
        if (
            not isinstance(wire, LiveWire)
            or repository.get_manifest(run_id).artifact.sha256 != seal
            or attempt.attempt_number != (1 if retry is None else 2)
            or attempt.authorization_id
            != (None if retry is None else retry[0].operation_id)
            or attempt.state not in {"prepared", "claimed"}
            or attempt.payload_sha256 != wire.payload_sha256
            or repository.attempt_task_ids(run_id, attempt.attempt_id) != wire.task_ids
        ):
            raise IntegrityError(
                "Managed live dispatch differs from its original request."
            )
        if retry is not None:
            operation, member = retry
            if (
                read_live_operation(repository, run_id, operation.operation_id)
                != operation
                or member.request_uid != wire.request_uid
                or live_retry_basis(
                    repository,
                    run_id,
                    wire.request_uid,
                    automatic=operation.origin == "automatic",
                    registered_attempt_id=attempt.attempt_id,
                )
                != member.basis
            ):
                raise IntegrityError(
                    "Managed live retry evidence changed before forwarding."
                )
        binding = _bind_credential(repository, executor, adapter, spec, seal)
        submission = SubmissionRecord(
            run_id=run_id,
            attempt_id=work.attempt_id,
            submission_id=work.submission_id,
            correlation_id=work.correlation_id,
            payload_sha256=wire.payload_sha256,
        )
        with repository.execution_transaction(run_id, executor.owner.token):
            committed_authorization(
                repository.receipt_store(run_id),
                run_id=run_id,
                manifest_sha256=seal,
                provider=spec.provider,
                capture=spec.capture,
                adapter=adapter,
            )
            existing = repository.get_submission_for_attempt(run_id, work.attempt_id)
            if existing is None:
                repository.create_submission(submission)
            elif existing != submission:
                raise IntegrityError(
                    "Managed live dispatch conflicts with a prior intent."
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
        return submission, binding


async def _gemini_cache(
    executor: ManagedExecutor,
    adapter: GeminiAdapter,
    spec: RunSpecV3,
    seal: str,
    binding: str,
    work: ExecutionWork,
) -> GeminiNamedDispatch | None:
    wire = work.prepared
    if not isinstance(wire, PreparedRequestV6) or wire.named_cache_prefix is None:
        return None
    run_id = executor.run_id
    cohort = GeminiCacheCohort(
        run_id=run_id,
        manifest_sha256=seal,
        credential_binding_sha256=binding,
        model=wire.model,
        prefix_sha256=wire.named_cache_prefix.prefix_sha256,
        representation_sha256=semantic_digest(
            "gemini-named-user-text-prefix-v1",
            [
                wire.output_commitment.context_sha256,
                wire.output_commitment.selection.mechanism,
            ],
        ),
    )
    plan = seal_gemini_cache_plan(
        cohort, wire.rendered_text, wire.named_cache_prefix, wire.payload
    )
    ttl = wire.output_commitment.named_cache_ttl_seconds
    required = wire.output_commitment.request_policy.operation_deadline_seconds
    if ttl is None:
        raise IntegrityError("Managed Gemini named cache lacks its sealed lifetime.")

    @contextmanager
    def borrow() -> Generator[tuple[Repository, str]]:
        with executor.repository() as repository:
            yield repository, executor.owner.token

    cache = RunOwnedGeminiCache(borrow, executor.require_live)
    dispatch_digest = bytes_digest(work.submission_id.encode("utf-8"))
    intent, receipt = cache.reserve(
        plan,
        ttl_seconds=ttl,
        required_seconds=required,
        authorize_create=lambda _: executor.require_dispatch_scope(),
        max_creates=spec.prompt.gemini_cache_max_creates,
        live_dispatch_sha256=dispatch_digest,
    )
    if receipt is None:

        async def arm() -> None:
            executor.require_dispatch_scope()
            cache.arm_create(intent)

        try:
            ack = await adapter.create_named_cache(plan, intent, authorize_forward=arm)
        except GeminiRequestRejected:
            cache.record_rejection(intent)
            raise
        except SubmissionUncertain:
            raise GeminiCacheUnresolved(
                "The original cache create remains unresolved."
            ) from None
        receipt = cache.record_acceptance(intent, ack, required_seconds=required)
    payload, sealed = cache.seal_dispatch(
        plan,
        wire.payload,
        intent,
        receipt,
        dispatch_sha256=dispatch_digest,
        max_request_bytes=20_000_000,
    )
    return GeminiNamedDispatch(sealed, receipt, plan.suffix, payload)


def _hold(executor: ManagedExecutor, work: ExecutionWork) -> None:
    run_id = executor.run_id
    with executor.repository() as repository:
        fact = ReservedEvidence(
            run_id,
            work.submission_id,
            semantic_digest("managed-live-uncertainty-v1", work.submission_id),
            128 * 1024,
        )

        def record() -> None:
            repository.transition("submission", run_id, work.submission_id, "uncertain")
            repository.transition("attempt", run_id, work.attempt_id, "uncertain")

        repository.record_reserved_fact(fact, executor.owner.token, record)


async def _send(
    executor: ManagedExecutor,
    adapter: LiveAdapter,
    spec: RunSpecV3,
    seal: str,
    work: ExecutionWork,
    bulk: BulkDispatch | None,
    cache_gate: asyncio.Lock,
    retry: tuple[LiveRetryOperation, LiveRetryMember] | None = None,
) -> bool:
    try:
        return await _send_original_or_retry(
            executor, adapter, spec, seal, work, bulk, cache_gate, retry
        )
    except ManagedSchedulingStopped:
        return True


async def _send_original_or_retry(
    executor: ManagedExecutor,
    adapter: LiveAdapter,
    spec: RunSpecV3,
    seal: str,
    work: ExecutionWork,
    bulk: BulkDispatch | None,
    cache_gate: asyncio.Lock,
    retry: tuple[LiveRetryOperation, LiveRetryMember] | None,
) -> bool:
    while bulk is not None:
        with executor.snapshot_repository() as repository:
            repository.require_scheduling(executor.run_id)
        changed = bulk.changed
        try:
            bulk.require_capacity(0)
            break
        except BulkQuotaDeferred as deferred:
            try:
                await asyncio.wait_for(bulk.wait(deferred.wait, changed), timeout=1)
            except TimeoutError:
                pass
    if retry is not None and retry[1].basis.next_eligible_at is not None:
        instant = datetime.fromisoformat(retry[1].basis.next_eligible_at)
        while (remaining := (instant - datetime.now(UTC)).total_seconds()) > 0:
            with executor.snapshot_repository() as repository:
                repository.require_scheduling(executor.run_id)
            await asyncio.sleep(min(remaining, 1.0))
    submission, binding = _claim(executor, adapter, spec, seal, work, retry)
    cached = None
    if isinstance(adapter, GeminiAdapter):
        async with cache_gate:
            cached = await _gemini_cache(executor, adapter, spec, seal, binding, work)
    reservation = None
    if bulk is not None:
        reservation = BulkReservation(
            run_id=executor.run_id,
            request_uid=work.prepared.request_uid,
            attempt_id=work.attempt_id,
            submission_id=work.submission_id,
            manifest_sha256=seal,
            payload_sha256=work.prepared.payload_sha256,
            limits=spec.execution.bulk_limits,
            method="request_v1",
        )
        while True:
            with executor.snapshot_repository() as repository:
                repository.require_scheduling(executor.run_id)
            changed = bulk.changed
            try:
                bulk.require_capacity(0)
                break
            except BulkQuotaDeferred as deferred:
                try:
                    await asyncio.wait_for(bulk.wait(deferred.wait, changed), timeout=1)
                except TimeoutError:
                    pass
    if cached is not None:
        wire = work.prepared
        assert isinstance(wire, PreparedRequestV6)
        if (
            cached.receipt.expires_at
            <= datetime.now(UTC).timestamp()
            + wire.output_commitment.request_policy.operation_deadline_seconds
        ):
            raise GeminiCacheLifetime(
                "The bound Gemini cache expires inside the dispatch window."
            )
    permit = executor.commit_generative_intent(
        submission,
        reservation,
        evidence_bytes=16 * 8_388_608 + 128 * 1024 * (len(work.prepared.task_ids) + 1),
        admission_limit=2**63 - 1,
    )
    scope = (
        presenting(bulk.committed(reservation))
        if bulk is not None and reservation is not None
        else nullcontext()
    )
    invocation = {
        "submission_id": work.submission_id,
        "correlation_id": work.correlation_id,
    }
    forwarded = False

    def consume(submission_id: str) -> None:
        nonlocal forwarded
        permit.consume(submission_id)
        forwarded = True

    async def exchange() -> bool:
        try:
            with (
                presenting_gemini_cache(cached),
                scope,
                presenting_managed_scoring(consume),
            ):
                ack = await adapter.submit(work.prepared, **invocation)
            response = await adapter.retrieve(work.prepared, **invocation)
        except (
            OpenAIRequestRejected,
            AnthropicRequestRejected,
            GeminiRequestRejected,
        ) as rejection:
            if not forwarded:
                raise IntegrityError(
                    "Managed live rejection did not cross its checked send."
                ) from None
            retain_live_rejection(executor, spec, work, rejection)
            return False
        except (SubmissionUncertain, RetrievalUnavailable):
            if forwarded:
                _hold(executor, work)
            return True
        except (ProviderInvocationCancelled, asyncio.CancelledError):
            if forwarded:
                _hold(executor, work)
            raise
        if not forwarded:
            raise IntegrityError(
                "Managed live response did not cross its checked send."
            )
        fact = retain_live_response(executor, adapter, spec, work, ack, response)
        return fact.service_tier is not None and fact.service_tier.requires_tier_review

    flight = asyncio.create_task(exchange())
    try:
        return await asyncio.shield(flight)
    except asyncio.CancelledError:
        if not forwarded and not flight.done():
            flight.cancel()
        while not flight.done():
            try:
                await asyncio.shield(flight)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        if not flight.cancelled():
            flight.exception()
        raise


def cancel_managed_live(root: Path, run_id: str) -> None:
    """Stop local scheduling under the original managed generative run fence."""
    with (
        managed_executor(ManagedCatalog(root, wait_for_scope=True), run_id) as executor,
        executor.repository() as repository,
    ):
        manifest = _load_manifest(repository, run_id, unsealed=False)
        if manifest.managed_live_retry is None:
            raise IntegrityError("This saved run has no managed live authority.")
        cancel_owned(repository, run_id, executor.owner.token)


def _reopen_owned_live(
    repository: AuthorityRepository, run_id: str, adapter: LiveAdapter, owner_token: str
) -> tuple[PreparedRun, str | None]:
    original_context_sha256 = None
    capability_resolver = adapter.capabilities
    if isinstance(adapter, OpenAIAdapter):
        manifest = _load_manifest(repository, run_id, unsealed=False)
        if isinstance(manifest, ExecutableRunManifestV4):
            original_context_sha256 = manifest.transport_context_sha256
            capability_resolver = partial(
                adapter.capabilities, original_context_sha256=original_context_sha256
            )
    prepared = _reopen_prepared_run(
        repository,
        run_id,
        scope=None,
        capability_resolver=capability_resolver,
        owner_token=owner_token,
        transport_context=adapter.transport_context,
    )
    return prepared, original_context_sha256


async def advance_managed_live_originals(
    root: Path,
    run_id: str,
    adapter: LiveAdapter,
    *,
    seal: str,
    max_new_requests: int | None = None,
    progress: LiveProgressReporter | None = None,
) -> None:
    """Advance only unforwarded originals of a checked managed preparation."""
    with (
        managed_executor(ManagedCatalog(root, wait_for_scope=True), run_id) as executor,
        ExitStack() as opened,
    ):
        with executor.repository() as repository:
            run = repository.get_run(run_id)
            if run.manifest_sha256 != seal:
                raise IntegrityError(
                    "Managed live run differs from its saved preparation."
                )
            try:
                prepared, original_context_sha256 = _reopen_owned_live(
                    repository, run_id, adapter, executor.owner.token
                )
                opened.enter_context(prepared)
            except SealedRequestReconstructionError:
                raise LifecycleError(
                    "execution",
                    "The saved requests could not be reconstructed. Keep the original.",
                    run_id=run_id,
                    store=str(root),
                    reason="saved_request_reconstruction_failed",
                ) from None
            spec = prepared.spec
            if (
                not isinstance(spec, RunSpecV3)
                or prepared.manifest.managed_live_retry is None
            ):
                raise IntegrityError(
                    "This run has no managed generative live authority."
                )
            active = latest_live_operation(repository, run_id)
            if run.state in {"cancelled", "completed"} or (
                active is not None and live_operation_open(repository, run_id, active)
            ):
                return
            if isinstance(adapter, OpenAIAdapter):
                adapter.validate_new_run(
                    spec, original_context_sha256=original_context_sha256
                )
            else:
                adapter.validate_new_run(spec)
            bulk = None
            if spec.execution.mode == "bulk_live":
                if (
                    spec.execution.bulk_limits is not None
                    and spec.execution.bulk_limits.tokens_per_minute is not None
                ):
                    raise IntegrityError(
                        "Managed production token pacing requires an approved token bound."
                    )
                event_cut = int(
                    repository.connection.execute(
                        "SELECT COALESCE(MAX(event_seq),0) FROM events WHERE run_id=?",
                        (run_id,),
                    ).fetchone()[0]
                )
                prior_debits = False
                for _ in committed_reservations(
                    repository,
                    run_id,
                    seal,
                    spec.execution.bulk_limits,
                    event_cut=event_cut,
                ):
                    prior_debits = True
                bulk = BulkDispatch(
                    executor.owner.token,
                    spec.execution.bulk_limits,
                    prior_debits=prior_debits,
                    transport_progress=progress.transport_activity
                    if progress
                    else None,
                )
            tier_held = any(
                item.service_tier is not None and item.service_tier.requires_tier_review
                for item in repository.iter_evidence(run_id)
            )
            with repository.execution_transaction(run_id, executor.owner.token):
                if run.state != "running":
                    repository.transition("run", run_id, run_id, "running")
        after, admitted = -1, 0
        cache_gate = asyncio.Lock()
        while not tier_held:
            limit = spec.execution.concurrency
            if max_new_requests is not None:
                limit = min(limit, max_new_requests - admitted)
                if limit <= 0:
                    break
            page: list[ExecutionWork] = []
            with (
                executor.repository(read_only=True) as repository,
                prepared.use_managed_repository(repository),
            ):
                rows = repository.connection.execute(
                    _SENDABLE, (run_id, after, limit)
                ).fetchall()
                for row in rows:
                    attempt = repository.get_attempt(run_id, str(row["attempt_id"]))
                    identity = physical_identity(
                        run_id, attempt.request_uid, attempt.attempt_id
                    )
                    dependency = prepared.dependency_for_request(attempt.request_uid)
                    wire = prepared.prepare_transport_attempt(dependency, identity)
                    page.append(
                        ExecutionWork(
                            dependency,
                            wire,
                            attempt.attempt_id,
                            identity.submission_id,
                            identity.correlation_id,
                        )
                    )
                    after = int(row["scheduling_ordinal"])
            if not page:
                break
            async with asyncio.TaskGroup() as group:
                tasks = [
                    group.create_task(
                        _send(executor, adapter, spec, seal, work, bulk, cache_gate)
                    )
                    for work in page
                ]
            tier_held = any(task.result() for task in tasks)
            admitted += len(page)
        with executor.repository() as repository:
            summary = repository.summary(run_id)
            target = (
                "completed"
                if summary.logical_completed_tasks == summary.tasks
                and not summary.unresolved_submissions
                else "partial"
            )
            with repository.execution_transaction(run_id, executor.owner.token):
                if summary.state == "running":
                    repository.transition("run", run_id, run_id, target)


def _prepare_retry_member(
    repository: AuthorityRepository,
    executor: ManagedExecutor,
    prepared: PreparedRun,
    operation: LiveRetryOperation,
    member: LiveRetryMember,
) -> ExecutionWork | None:
    run_id = executor.run_id
    prior = repository.get_attempt_for_request(
        run_id, member.request_uid, attempt_number=2
    )
    if prior is not None and prior.state not in {"prepared", "claimed"}:
        return None
    latest = live_retry_basis(
        repository,
        run_id,
        member.request_uid,
        automatic=operation.origin == "automatic",
        registered_attempt_id=prior.attempt_id if prior else None,
    )
    if latest != member.basis:
        raise IntegrityError("Managed live retry lost its original evidence.")
    original_id = member.basis.original_attempt_id
    assert original_id is not None
    initial = prepared.transport_for_attempt(original_id)
    dependency = prepared.dependency_for_request(member.request_uid)
    attempt_id = stable_id("attempt", run_id, member.request_uid, 2)
    identity = physical_identity(run_id, member.request_uid, attempt_id)
    wire = prepared.prepare_transport_attempt(dependency, identity, parent=initial)
    if not isinstance(wire, LiveWire):
        raise IntegrityError("Managed live retry differs from its original transport.")
    if prior is None:
        artifacts = retain_transport_content(
            repository,
            None,
            wire,
            prepared.spec.capture,
            retry_owner=executor.owner.token,
        )
        with repository.execution_transaction(run_id, executor.owner.token):
            receipt = publish_transport_commitment(
                repository.receipt_store(run_id), wire.transport_commitment
            )
            for artifact in (*artifacts, receipt):
                repository.register_artifact(run_id, artifact)
            repository.create_attempt(
                AttemptRecord(
                    run_id=run_id,
                    attempt_id=attempt_id,
                    request_uid=member.request_uid,
                    attempt_number=2,
                    authorization_id=operation.operation_id,
                    prompt_sha256=wire.prompt_sha256,
                    payload_sha256=wire.payload_sha256,
                    membership_sha256=semantic_digest(
                        "attempt-membership", list(wire.task_ids)
                    ),
                ),
                wire.task_ids,
            )
    elif (
        prior.attempt_id != attempt_id
        or prior.authorization_id != operation.operation_id
        or prepared.transport_for_attempt(attempt_id) != wire.transport_commitment
    ):
        raise IntegrityError("Registered live retry wire differs after recovery.")
    return ExecutionWork(
        dependency, wire, attempt_id, identity.submission_id, identity.correlation_id
    )


async def advance_managed_live_retry(
    root: Path,
    run_id: str,
    adapter: LiveAdapter,
    *,
    seal: str,
    action: Literal["retry", "new", "resume"] = "retry",
    selection: Iterable[LiveResearchID] | None = None,
    automatic: bool = False,
) -> LiveRetryOperation | None:
    """Register or resume one checked operation using the same live send boundary."""
    with (
        managed_executor(ManagedCatalog(root, wait_for_scope=True), run_id) as executor,
        ExitStack() as opened,
        TemporaryFile("w+b", dir=root) as spool,
    ):
        with executor.repository() as repository:
            run = repository.get_run(run_id)
            if run.manifest_sha256 != seal:
                raise IntegrityError(
                    "Managed live retry differs from its saved preparation."
                )
            prepared, original_context_sha256 = _reopen_owned_live(
                repository, run_id, adapter, executor.owner.token
            )
            opened.enter_context(prepared)
            spec = prepared.spec
            if (
                not isinstance(spec, RunSpecV3)
                or prepared.manifest.managed_live_retry is None
            ):
                raise IntegrityError(
                    "This saved run has no managed live retry authority."
                )
            if (run.state == "cancelled" or stopped(repository, run_id)) and (
                automatic or action == "resume"
            ):
                return latest_live_operation(repository, run_id)
            if isinstance(adapter, OpenAIAdapter):
                adapter.validate_new_run(
                    spec, original_context_sha256=original_context_sha256
                )
            else:
                adapter.validate_new_run(spec)
        if action == "resume":
            if selection is not None:
                raise IntegrityError("Resume uses the registered live retry selection.")
            with executor.repository(read_only=True) as repository:
                operation = latest_live_operation(repository, run_id)
        else:

            def verify_credential(repository: AuthorityRepository) -> None:
                _bind_credential(repository, executor, adapter, spec, seal)

            operation = register_live_retry(
                executor,
                selection,
                action=action,
                automatic=automatic,
                verify_credential=verify_credential,
            )
        if operation is None:
            return None
        bulk = None
        with executor.repository() as repository:
            active = latest_live_operation(repository, run_id)
            if not live_operation_open(repository, run_id, operation):
                return operation
            if active != operation:
                raise IntegrityError(
                    "Managed live retry is held by another registered selection."
                )
            if repository.get_run(run_id).state == "cancelled" or stopped(
                repository, run_id
            ):
                return operation
            if any(
                item.service_tier is not None and item.service_tier.requires_tier_review
                for item in repository.iter_evidence(run_id)
            ):
                return operation
            if spec.execution.mode == "bulk_live":
                if (
                    spec.execution.bulk_limits is not None
                    and spec.execution.bulk_limits.tokens_per_minute is not None
                ):
                    raise IntegrityError(
                        "Managed production token pacing requires an approved token bound."
                    )
                event_cut = int(
                    repository.connection.execute(
                        "SELECT COALESCE(MAX(event_seq),0) FROM events WHERE run_id=?",
                        (run_id,),
                    ).fetchone()[0]
                )
                prior_debits = False
                for _ in committed_reservations(
                    repository,
                    run_id,
                    seal,
                    spec.execution.bulk_limits,
                    event_cut=event_cut,
                ):
                    prior_debits = True
                bulk = BulkDispatch(
                    executor.owner.token,
                    spec.execution.bulk_limits,
                    prior_debits=prior_debits,
                )
            with repository.open_retained_artifact(
                run_id, operation.members, max_bytes=operation.members.byte_length
            ) as saved:
                copyfileobj(saved, spool, length=256 * 1024)
            with repository.execution_transaction(run_id, executor.owner.token):
                if run.state != "running":
                    repository.transition(
                        "run",
                        run_id,
                        run_id,
                        "running",
                        authorization_id=operation.operation_id,
                    )
        spool.seek(0)
        checked = 0
        last = -1
        cache_gate = asyncio.Lock()
        while checked < operation.physical_count:
            page: list[tuple[LiveRetryMember, ExecutionWork]] = []
            with (
                executor.repository() as repository,
                prepared.use_managed_repository(repository),
            ):
                for _ in range(
                    min(spec.execution.concurrency, operation.physical_count - checked)
                ):
                    line = spool.readline(65537)
                    if not line.endswith(b"\n") or len(line) > 65536:
                        raise IntegrityError(
                            "Managed live retry selection is truncated or invalid."
                        )
                    member = LiveRetryMember.model_validate_json(line)
                    if (
                        canonical_bytes(member) + b"\n" != line
                        or member.ordinal <= last
                    ):
                        raise IntegrityError(
                            "Managed live retry selection order is invalid."
                        )
                    last = member.ordinal
                    checked += 1
                    work = _prepare_retry_member(
                        repository, executor, prepared, operation, member
                    )
                    if work is not None:
                        page.append((member, work))
            async with asyncio.TaskGroup() as group:
                tasks = [
                    group.create_task(
                        _send(
                            executor,
                            adapter,
                            spec,
                            seal,
                            work,
                            bulk,
                            cache_gate,
                            retry=(operation, member),
                        )
                    )
                    for member, work in page
                ]
            if any(task.result() for task in tasks):
                break
        else:
            if spool.read(1):
                raise IntegrityError(
                    "Managed live retry selection has unexpected trailing data."
                )
        with executor.repository() as repository:
            summary = repository.summary(run_id)
            target = (
                "completed"
                if summary.logical_completed_tasks == summary.tasks
                and not summary.unresolved_submissions
                else "partial"
            )
            with repository.execution_transaction(run_id, executor.owner.token):
                if summary.state == "running":
                    repository.transition("run", run_id, run_id, target)
        return operation
