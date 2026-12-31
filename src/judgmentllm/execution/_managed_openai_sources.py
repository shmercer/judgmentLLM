"""Checked status and streaming result-file collection for managed OpenAI jobs."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from functools import partial

from judgmentllm.batch_models import (
    OPENAI_BATCH_ROLES,
    BatchCursorV1,
    BatchMemberReceiptV1,
    BatchMemberV1,
    BatchOperationIntentV1,
    BatchOperationReceiptV1,
    BatchResultExpiryV1,
    OpenAIBatchReadyV1,
    OpenAIBatchRole,
    OpenAIBatchShardV1,
    OpenAIBatchSourceBindingV1,
    OpenAIBatchStatusV1,
)
from judgmentllm.config import RunSpecification
from judgmentllm.execution import _openai_batch_failure
from judgmentllm.execution.managed_batch_results import (
    BatchResultScope,
    commit_managed_batch_row,
)
from judgmentllm.execution.native_batch import (
    BudgetExhausted,
    InvocationBudget,
    project_batch_finish,
)
from judgmentllm.execution.openai_batch import (
    _IndexedCollectionMembers,  # pyright: ignore[reportPrivateUsage]
    collector_eof_event,
    extend_result_prefix,
    merge_terminal,
    project_openai_status,
    result_prefix,
    source_done,
    source_id,
    verify_ready_role,
)
from judgmentllm.lifecycle_errors import BatchCollectionInterrupted, LifecycleError
from judgmentllm.openai_batch_transport import PreparedOpenAIBatchRequest
from judgmentllm.persistence.authority import ReservedEvidence
from judgmentllm.persistence.authority_execution import ManagedExecutor
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import (
    IntegrityError,
    PersistenceError,
    SubmissionRecord,
)
from judgmentllm.persistence.native_batch import (
    fact,
    latest,
    put,
    read_reference,
    read_registered_metadata,
)
from judgmentllm.preparation.manifest import ExecutableRunManifestV13
from judgmentllm.preparation.session import PreparedRun, RequestDependency
from judgmentllm.providers.batch_protocol import (
    BatchEvidenceWithheld,
    BatchSourceOverrun,
)
from judgmentllm.providers.openai_batch import OpenAIBatchAdapter
from judgmentllm.providers.openai_batch_response import OpenAIBatchResponse
from judgmentllm.providers.protocol import ProviderIntegrityError
from judgmentllm.storage import StorageWriteError

StudyMember = tuple[BatchMemberV1, RequestDependency, PreparedOpenAIBatchRequest]
StudyMembers = Mapping[str, StudyMember]


async def collect_openai_sources(
    owner: ManagedExecutor,
    adapter: OpenAIBatchAdapter,
    budget: InvocationBudget,
    manifest: ExecutableRunManifestV13,
    spec: RunSpecification,
    shard: OpenAIBatchShardV1,
    receipt: BatchOperationReceiptV1,
    status: OpenAIBatchStatusV1,
    members: StudyMembers | PreparedRun,
) -> None:
    """Read only terminal roles pinned by the original accepted job."""
    if status.state == "running":
        return
    run_id, job_id = owner.run_id, receipt.instance_id
    seal = bytes_digest(canonical_bytes(manifest))
    with owner.repository(read_only=True) as repository:
        submission = repository.get_submission(run_id, job_id)
        if (submission.certainty, submission.batch_uid, submission.remote_id) != (
            "accepted",
            shard.shard_id,
            status.remote_id,
        ):
            raise IntegrityError(
                "Managed OpenAI result source lacks its original acceptance."
            )
        pending: list[tuple[OpenAIBatchReadyV1, OpenAIBatchStatusV1]] = []
        for role in OPENAI_BATCH_ROLES:
            key = source_id(seal, shard.shard_id, job_id, role)
            ready = latest(
                repository,
                run_id,
                "cursor",
                "openai-ready:" + key,
                OpenAIBatchReadyV1,
                require_retained=True,
            )
            if ready is None or source_done(repository, run_id, ready):
                continue
            raw = read_registered_metadata(repository, run_id, ready.status_sha256)
            pinned = OpenAIBatchStatusV1.model_validate_json(raw)
            if canonical_bytes(pinned) != raw:
                raise IntegrityError(
                    "Managed OpenAI Batch retained a noncanonical result binding."
                )
            verify_ready_role(ready, pinned, status, run_id, seal, shard.shard_id, role)
            pending.append((ready, pinned))
    indexed = (
        _IndexedCollectionMembers(members, adapter, shard)
        if isinstance(members, PreparedRun)
        else None
    )
    if indexed is not None and isinstance(members, PreparedRun):
        with (
            owner.snapshot_repository() as repository,
            members.use_managed_repository(repository),
        ):
            indexed.verify_roster(budget.read_ready)
    for ready, pinned in pending:
        try:
            collected = await _collect_file(
                owner,
                adapter,
                budget,
                manifest,
                spec,
                submission,
                ready,
                pinned,
                receipt,
                members,
                indexed,
            )
        except StorageWriteError:
            raise
        except PersistenceError:
            raise LifecycleError(
                "execution",
                "The original Batch result could not be verified or committed in local storage.",
                reason="batch_collection_storage",
            ) from None
        if not collected:
            return

    with owner.repository() as repository:
        for role in OPENAI_BATCH_ROLES:
            key = source_id(seal, shard.shard_id, job_id, role)
            ready = latest(
                repository,
                run_id,
                "cursor",
                "openai-ready:" + key,
                OpenAIBatchReadyV1,
                require_retained=True,
            )
            if ready is None or not source_done(repository, run_id, ready):
                return
        # The result's foreign key binds it to an attempt task. Start there so
        # both lookups use the existing keys, including for grouped attempts.
        missing = repository.connection.execute(
            "SELECT 1 FROM batch_members AS m WHERE m.run_id=? AND m.batch_uid=? AND "
            "NOT EXISTS (SELECT 1 FROM attempt_tasks AS a CROSS JOIN results AS r "
            "WHERE a.run_id=m.run_id AND a.attempt_id=m.attempt_id "
            "AND r.run_id=a.run_id AND r.task_id=a.task_id AND r.attempt_id=a.attempt_id) LIMIT 1",
            (run_id, shard.shard_id),
        ).fetchone()
        if missing is None:

            def finish() -> None:
                project_batch_finish(repository, run_id, owner.owner.token)
                repository.release_operation_capacity(run_id, job_id)

            repository.record_reserved_fact(
                ReservedEvidence(
                    run_id,
                    job_id,
                    semantic_digest("managed-openai-job-settled-v1", receipt),
                    64 * 1024,
                ),
                owner.owner.token,
                finish,
            )


async def _result_metadata(
    adapter: OpenAIBatchAdapter,
    budget: InvocationBudget,
    file_id: str,
    source: str,
    *,
    final: bool,
) -> tuple[tuple[str, str, int], int | None]:
    operation = "file_metadata_final" if final else "file_metadata_initial"
    try:
        with adapter.diagnose(operation, source):
            if final:
                return await budget.call(partial(adapter.file_metadata, file_id)), None
            return await budget.call(partial(adapter.result_file_metadata, file_id))
    except (BatchEvidenceWithheld, ProviderIntegrityError):
        raise LifecycleError(
            "execution",
            "The original Batch result-file metadata failed verification.",
            reason="batch_source_eof" if final else "batch_source_binding",
        ) from None
    except OSError:
        raise BatchCollectionInterrupted from None


async def _collect_file(
    owner: ManagedExecutor,
    adapter: OpenAIBatchAdapter,
    budget: InvocationBudget,
    manifest: ExecutableRunManifestV13,
    spec: RunSpecification,
    submission: SubmissionRecord,
    ready: OpenAIBatchReadyV1,
    status: OpenAIBatchStatusV1,
    receipt: BatchOperationReceiptV1,
    members: StudyMembers | PreparedRun,
    indexed: _IndexedCollectionMembers | None,
) -> bool:
    run_id, key = owner.run_id, ready.source_id
    job = submission.submission_id
    file_id = status.file_for(ready.role)
    if file_id is None:
        raise LifecycleError(
            "execution",
            "The original Batch result-file identity is unavailable.",
            reason="batch_source_binding",
        )
    meta, expiry = await _result_metadata(adapter, budget, file_id, key, final=False)
    binding = OpenAIBatchSourceBindingV1(
        ready=ready,
        create_receipt_sha256=bytes_digest(canonical_bytes(receipt)),
        job=status,
        file_id=meta[0],
        purpose="batch_output",
        byte_size=meta[2],
    )
    record_limit = manifest.batch_context.limits.max_record_bytes
    if binding.byte_size > manifest.batch_context.max_source_bytes:
        raise LifecycleError(
            "execution",
            "The original Batch result file exceeds its sealed byte limit.",
            reason="batch_source_binding",
        )
    initial = BatchCursorV1(
        run_id=run_id,
        submission_id=job,
        source_id=key,
        position=0,
        prefix_sha256=result_prefix(key),
    )
    with owner.repository() as repository:
        previous = latest(
            repository,
            run_id,
            "cursor",
            "openai-binding:" + key,
            OpenAIBatchSourceBindingV1,
            require_retained=True,
        )
        current = latest(
            repository, run_id, "cursor", key, BatchCursorV1, require_retained=True
        )
        if previous is None and current is None:

            def begin() -> None:
                fact(
                    repository,
                    run_id,
                    owner.owner.token,
                    "cursor",
                    "openai-binding:" + key,
                    binding,
                )
                fact(repository, run_id, owner.owner.token, "cursor", key, initial)
                if expiry is not None:
                    fact(
                        repository,
                        run_id,
                        owner.owner.token,
                        "cursor",
                        "result-expiry:" + key,
                        BatchResultExpiryV1(
                            remote_job_id=status.remote_id,
                            file_id=file_id,
                            expires_at=datetime.fromtimestamp(expiry, tz=UTC),
                            basis="provider_file_metadata",
                        ),
                    )

            repository.record_reserved_fact(
                ReservedEvidence(
                    run_id,
                    job,
                    semantic_digest("managed-openai-source-v1", binding),
                    64 * 1024,
                ),
                owner.owner.token,
                begin,
            )
            current = initial
        elif (
            previous != binding
            or current is None
            or current.submission_id != job
            or current.source_id != key
        ):
            raise LifecycleError(
                "execution",
                "The original Batch result-file binding changed.",
                reason="batch_source_binding",
            )
    if current.exhausted:
        return True

    stream = adapter.content(file_id, binding.byte_size)
    buffered = bytearray()
    cursor = initial
    received = 0
    expected_wires = (
        {}
        if isinstance(members, PreparedRun)
        else {name: row[2] for name, row in members.items()}
    )
    scope = BatchResultScope(owner, budget)
    if scope.progress is not None:
        scope.progress.begin_source(job, binding.byte_size)
    try:
        eof = False
        while not eof or buffered:
            budget.read_ready()
            if eof or scope.source_rows_ready(buffered, record_limit):
                if cursor.position >= current.position and scope.at_limit:
                    scope.close()
                    return False
                line, separator, tail = buffered.partition(b"\n")
                if not line.strip() or len(line) + len(separator) > record_limit:
                    raise LifecycleError(
                        "execution",
                        "The original Batch result file contains invalid record framing.",
                        reason="batch_source_framing",
                    )
                raw = bytes(line)
                scope.start_row(len(raw))
                if isinstance(members, PreparedRun):
                    assert indexed is not None
                    with members.use_managed_repository(scope.repository):
                        screened = adapter.screen_result(raw, indexed)
                        if screened is None:
                            raise LifecycleError(
                                "execution",
                                "An original Batch result row failed evidence screening.",
                                reason="batch_row_rejected",
                            )
                        name = screened[0]
                        member = indexed.member(name)
                        dependency, wire = indexed.compiled(name)
                else:
                    screened = adapter.screen_result(raw, expected_wires)
                    if screened is None:
                        raise LifecycleError(
                            "execution",
                            "An original Batch result row failed evidence screening.",
                            reason="batch_row_rejected",
                        )
                    name = screened[0]
                    member, dependency, wire = members[name]
                prefix = extend_result_prefix(
                    cursor.prefix_sha256, cursor.position, bytes_digest(screened[3])
                )
                following = cursor.model_copy(
                    update={"position": cursor.position + 1, "prefix_sha256": prefix}
                )
                if (
                    following.position == current.position
                    and following.prefix_sha256 != current.prefix_sha256
                ):
                    raise LifecycleError(
                        "execution",
                        "The original Batch result prefix no longer matches its saved cursor.",
                        reason="batch_source_prefix",
                    )
                if cursor.position >= current.position:
                    commit_managed_batch_row(
                        owner,
                        manifest,
                        spec,
                        adapter,
                        member,
                        dependency,
                        wire,
                        submission,
                        cursor,
                        prefix,
                        raw,
                        screened,
                        scope=scope,
                    )
                elif (
                    isinstance(screened[1], OpenAIBatchResponse)
                    and screened[1].kind == "provider_error"
                ):
                    scope.close()
                    _compare_failure_replay(owner, job, member, screened[1])
                cursor = following
                buffered = bytearray(tail)
                continue
            if len(buffered) >= record_limit:
                raise LifecycleError(
                    "execution",
                    "An original Batch result record exceeds its sealed byte limit.",
                    reason="batch_source_framing",
                )
            scope.before_source_read()
            try:
                read_chunk = partial(anext, stream)
                with adapter.diagnose("file_content", key):
                    chunk = await budget.call(read_chunk)
            except StopAsyncIteration:
                eof = True
            except (BatchEvidenceWithheld, BatchSourceOverrun, ProviderIntegrityError):
                raise LifecycleError(
                    "execution",
                    "The original Batch result stream failed transport verification.",
                    reason="batch_source_framing",
                ) from None
            except OSError:
                raise BatchCollectionInterrupted from None
            else:
                received += len(chunk)
                if received > binding.byte_size:
                    raise LifecycleError(
                        "execution",
                        "The original Batch result stream exceeded its advertised length.",
                        reason="batch_source_eof",
                    )
                buffered.extend(chunk)
                if scope.progress is not None:
                    scope.progress.receive(len(chunk))
        scope.close()
    except (BudgetExhausted, LifecycleError, PersistenceError, OSError):
        scope.flush()
        raise
    finally:
        scope.discard()
        await budget.close_reader(stream)

    final, _ = await _result_metadata(adapter, budget, file_id, key, final=True)
    if (
        received != binding.byte_size
        or cursor.position < current.position
        or final != meta
    ):
        raise LifecycleError(
            "execution",
            "The original Batch result file changed before verified EOF.",
            reason="batch_source_eof",
        )
    with owner.repository() as repository:

        def finish_source() -> None:
            if (
                latest(
                    repository,
                    run_id,
                    "cursor",
                    key,
                    BatchCursorV1,
                    require_retained=True,
                )
                != cursor
            ):
                raise IntegrityError(
                    "Managed OpenAI Batch cursor changed before EOF commit."
                )
            exhausted = cursor.model_copy(update={"exhausted": True})
            artifact = put(repository, run_id, exhausted)
            repository._register_artifact(  # pyright: ignore[reportPrivateUsage]
                run_id, artifact, event_state=collector_eof_event(binding)
            )
            fact(repository, run_id, owner.owner.token, "cursor", key, exhausted)

        repository.record_reserved_fact(
            ReservedEvidence(
                run_id,
                job,
                semantic_digest("managed-openai-source-eof-v1", [binding, cursor]),
                64 * 1024,
            ),
            owner.owner.token,
            finish_source,
        )
    return True


def _compare_failure_replay(
    owner: ManagedExecutor,
    job: str,
    member: BatchMemberV1,
    response: OpenAIBatchResponse,
) -> None:
    """Retain disputes over category evidence deliberately excluded from screened bytes."""
    run_id = owner.run_id
    with owner.repository() as repository:
        prior = read_reference(
            repository,
            run_id,
            f"batch/members/{member.member_key}.json",
            BatchMemberReceiptV1,
            registered=True,
        )
        if prior is None or prior.identity.submission_id != job:
            raise IntegrityError("Managed OpenAI replay lacks its original receipt.")

        def compare() -> None:
            _openai_batch_failure.compare_replay(
                repository, owner.owner.token, prior, response.failure_category
            )

        repository.record_reserved_fact(
            ReservedEvidence(
                run_id,
                job,
                semantic_digest(
                    "managed-openai-failure-replay-v1",
                    [prior, response.failure_category],
                ),
                16 * 1024,
            ),
            owner.owner.token,
            compare,
        )


async def poll_accepted_openai_job(
    owner: ManagedExecutor,
    adapter: OpenAIBatchAdapter,
    budget: InvocationBudget,
    intent: BatchOperationIntentV1,
    receipt: BatchOperationReceiptV1,
) -> OpenAIBatchStatusV1:
    run_id, job_id = owner.run_id, intent.instance_id
    with adapter.diagnose("job_get", job_id):
        status = await budget.call(
            partial(adapter.status, job_id, receipt.remote_id, intent=intent)
        )
    if (
        status.submission_id != job_id
        or status.remote_id != receipt.remote_id
        or status.input_file_id != intent.remote_id
        or status.endpoint != "/v1/responses"
    ):
        raise IntegrityError(
            "Managed OpenAI Batch status differs from its accepted job."
        )
    with owner.repository() as repository:
        submission = repository.get_submission(run_id, job_id)
        if (submission.certainty, submission.batch_uid, submission.remote_id) != (
            "accepted",
            intent.shard_id,
            receipt.remote_id,
        ):
            raise IntegrityError(
                "Managed OpenAI Batch status lacks its accepted projection."
            )
        previous = latest(
            repository,
            run_id,
            "status",
            job_id,
            OpenAIBatchStatusV1,
            require_retained=True,
        )
        first_terminal = previous is None or previous.state == "running"
        if not first_terminal:
            assert previous is not None
            merged = merge_terminal(previous, status)
            if merged is None:
                raise IntegrityError(
                    "Managed OpenAI Batch changed its terminal job or file binding."
                )
            status = merged
        if status == previous:
            return status

        def projected_role(
            shard_id: str, current: OpenAIBatchStatusV1, role: OpenAIBatchRole
        ) -> tuple[OpenAIBatchReadyV1, OpenAIBatchStatusV1] | None:
            source = source_id(intent.manifest_sha256, shard_id, job_id, role)
            ready = latest(
                repository,
                run_id,
                "cursor",
                "openai-ready:" + source,
                OpenAIBatchReadyV1,
                require_retained=True,
            )
            if ready is None:
                return None
            raw = read_registered_metadata(repository, run_id, ready.status_sha256)
            pinned = OpenAIBatchStatusV1.model_validate_json(raw)
            if canonical_bytes(pinned) != raw:
                raise IntegrityError(
                    "Managed OpenAI Batch retained a noncanonical terminal status."
                )
            verify_ready_role(
                ready, pinned, current, run_id, intent.manifest_sha256, shard_id, role
            )
            return ready, pinned

        def project() -> None:
            if first_terminal and status.state != "running":
                put(
                    repository,
                    run_id,
                    status,
                    reference=f"batch/openai-status/{job_id}.json",
                )
            project_openai_status(
                repository,
                run_id,
                owner.owner.token,
                intent.manifest_sha256,
                intent.shard_id,
                status,
                projected_role,
            )

        repository.record_reserved_fact(
            ReservedEvidence(
                run_id,
                job_id,
                semantic_digest("managed-openai-batch-status-v1", status),
                64 * 1024,
            ),
            owner.owner.token,
            project,
        )
    return status
