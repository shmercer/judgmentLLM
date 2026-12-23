"""Checked Messages Batch HTTP evidence and keyed scientific collection."""

from __future__ import annotations

from functools import partial
from typing import cast

from judgmentllm.anthropic_batch_transport import (
    batch_source_id,
)
from judgmentllm.batch_models import (
    AnthropicBatchCreateReceiptV1,
    AnthropicBatchHTTPDiagnosticV1,
    AnthropicBatchMemberReceiptV1,
    AnthropicBatchReadyV1,
    AnthropicBatchShardV1,
    AnthropicBatchStatusV1,
    BatchCursorV1,
    BatchMemberV1,
)
from judgmentllm.execution import _anthropic_batch_failure
from judgmentllm.execution._batch_processing import retain_provider_pressure
from judgmentllm.execution.anthropic_batch import (
    _READY,
    _terminal,
    _verify_ready_identity,
    collector_eof_event,
)
from judgmentllm.execution.managed_batch_results import (
    BatchResultScope,
    commit_managed_batch_row,
)
from judgmentllm.execution.native_batch import (
    BudgetExhausted,
    InvocationBudget,
    project_batch_finish,
)
from judgmentllm.output_contracts import decode_assessment_output
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.authority import ReservedEvidence
from judgmentllm.persistence.authority_execution import (
    ManagedExecutor,
)
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import IntegrityError
from judgmentllm.persistence.native_batch import (
    fact,
    latest,
    put,
    read_reference,
    read_registered_metadata,
    register,
)
from judgmentllm.preparation.batch import (
    reconstruct,
)
from judgmentllm.preparation.manifest import ExecutableRunManifestV14
from judgmentllm.preparation.session import PreparedRun
from judgmentllm.providers.anthropic_batch import (
    AcceptedJob,
    AnthropicBatchAdapter,
    SourceError,
)
from judgmentllm.providers.anthropic_batch_response import AnthropicBatchResponse

# pyright: reportPrivateUsage=false


def publish_anthropic_diagnostic(
    owner: ManagedExecutor,
    manifest: ExecutableRunManifestV14,
    fields: dict[str, object],
    retained: bytes | None,
) -> str:
    operation = fields.get("intent_id") or fields.get("submission_id")
    if not isinstance(operation, str):
        raise IntegrityError("Managed Anthropic HTTP diagnostic lacks an operation.")
    with owner.repository() as repository:
        body = (
            None
            if retained is None
            else ArtifactStore.hash_only(
                bytes_digest(retained), len(retained), "application/json"
            )
        )
        if body is not None and manifest.capture == "full":
            body = body.model_copy(
                update={"relative_path": f"objects/{body.sha256[:2]}/{body.sha256}"}
            )
        diagnostic = AnthropicBatchHTTPDiagnosticV1.model_validate(
            {**fields, "body": body}
        )
        digest = bytes_digest(canonical_bytes(diagnostic))

        def publish() -> None:
            if body is not None:
                if body.relative_path is not None and retained is not None:
                    if (
                        repository.receipt_store(owner.run_id).put(
                            retained, body.media_type
                        )
                        != body
                    ):
                        raise IntegrityError(
                            "Managed Anthropic HTTP diagnostic bytes differ."
                        )
                register(repository, owner.run_id, body)
            fact(
                repository,
                owner.run_id,
                owner.owner.token,
                "status",
                "anthropic-http:" + diagnostic.call_id,
                diagnostic,
            )
            partition = manifest.ordinary_partition
            if (
                partition is not None
                and partition.original_admission is not None
                and diagnostic.stage == "create"
                and diagnostic.phase == "completion"
                and diagnostic.intent_id is not None
                and diagnostic.http_status == 429
            ):
                retain_provider_pressure(
                    repository,
                    owner.run_id,
                    owner.owner.token,
                    diagnostic.intent_id,
                    "create",
                )

        repository.record_reserved_fact(
            ReservedEvidence(
                owner.run_id, operation, digest, 32 * 1024 + 3 * len(retained or b"")
            ),
            owner.owner.token,
            publish,
        )
    return digest


async def collect_anthropic_original(
    owner: ManagedExecutor,
    budget: InvocationBudget,
    prepared: PreparedRun,
    manifest: ExecutableRunManifestV14,
    adapter: AnthropicBatchAdapter,
    shard: AnthropicBatchShardV1,
    receipt: AnthropicBatchCreateReceiptV1,
    *,
    collect: bool,
    bind_responses: bool,
    reuse_status: bool = False,
) -> None:
    run_id, job_id, seal = owner.run_id, receipt.instance_id, prepared.manifest_sha256
    job = AcceptedJob(
        job_id,
        receipt.remote_id,
        shard.member_count,
        (receipt.created_at, receipt.expires_at),
    )
    name = batch_source_id(seal, shard.shard_id, job_id)
    with owner.repository(read_only=True) as repository:
        submission = repository.get_submission(run_id, job_id)
        if (submission.certainty, submission.batch_uid, submission.remote_id) != (
            "accepted",
            shard.shard_id,
            receipt.remote_id,
        ):
            raise IntegrityError(
                "Managed Anthropic Batch result lacks its original acceptance."
            )
        cursor = latest(
            repository, run_id, "cursor", name, BatchCursorV1, require_retained=True
        )
        if cursor is not None and cursor.exhausted:
            return
        status = (
            latest(
                repository,
                run_id,
                "status",
                job_id,
                AnthropicBatchStatusV1,
                require_retained=True,
            )
            if reuse_status
            else None
        )
    if status is None:
        status = await budget.call(partial(adapter.retrieve, job))
    with owner.repository() as repository:
        previous = latest(
            repository,
            run_id,
            "status",
            job_id,
            AnthropicBatchStatusV1,
            require_retained=True,
        )
        ready = latest(
            repository,
            run_id,
            "cursor",
            _READY + job_id,
            AnthropicBatchReadyV1,
            require_retained=True,
        )
        if previous is not None and previous.provider_state == "ended":
            if status.provider_state != "ended":
                return
            if _terminal(previous) != _terminal(status):
                raise IntegrityError(
                    "Managed Anthropic Batch changed its terminal status."
                )
        if (
            ready is None
            and status.provider_state == "ended"
            and status.archived_at is None
            and status.results_url is not None
        ):
            ready = AnthropicBatchReadyV1(
                shard_id=shard.shard_id,
                source_id=name,
                manifest_sha256=seal,
                receipt_sha256=bytes_digest(canonical_bytes(receipt)),
                status=status,
            )
        if ready is not None:
            _verify_ready_identity(
                ready, seal, shard.shard_id, job, bytes_digest(canonical_bytes(receipt))
            )
            if (
                status.results_url is not None
                and ready.status.results_url != status.results_url
            ):
                raise IntegrityError(
                    "Managed Anthropic Batch changed its terminal source."
                )

        def project() -> None:
            fact(repository, run_id, owner.owner.token, "status", job_id, status)
            if ready is not None:
                fact(
                    repository,
                    run_id,
                    owner.owner.token,
                    "cursor",
                    _READY + job_id,
                    ready,
                    reference=f"batch/anthropic-terminal/{job_id}.json",
                )

        repository.record_reserved_fact(
            ReservedEvidence(
                run_id,
                job_id,
                semantic_digest("managed-anthropic-status-v1", status),
                64 * 1024,
            ),
            owner.owner.token,
            project,
        )
    if (
        not collect
        or ready is None
        or status.results_url is None
        or status.archived_at is not None
    ):
        return

    initial = BatchCursorV1(
        run_id=run_id,
        submission_id=job_id,
        source_id=name,
        position=0,
        prefix_sha256=semantic_digest("anthropic-batch-prefix-v1", [name]),
    )
    if cursor is None:
        with owner.repository() as repository:

            def begin() -> None:
                fact(repository, run_id, owner.owner.token, "cursor", name, initial)

            repository.record_reserved_fact(
                ReservedEvidence(
                    run_id,
                    job_id,
                    semantic_digest("managed-anthropic-source-v1", ready),
                    64 * 1024,
                ),
                owner.owner.token,
                begin,
            )
        cursor = initial
    if (cursor.run_id, cursor.submission_id, cursor.source_id) != (
        run_id,
        job_id,
        name,
    ):
        raise IntegrityError("Managed Anthropic Batch cursor differs from its source.")

    pinned = ready

    def check_status(observed: AnthropicBatchStatusV1) -> None:
        if observed.provider_state != "ended" or _terminal(observed) != _terminal(
            pinned.status
        ):
            raise SourceError("source_conflict")
        if observed.archived_at is not None:
            raise SourceError("source_unavailable")
        if observed.results_url != pinned.status.results_url:
            raise SourceError("source_conflict")

    stream = adapter.content(job, name, check_status, budget.read_ready, lambda: None)
    current = initial
    received = 0
    buffer = bytearray()
    done = False
    scope = BatchResultScope(owner, budget)
    if scope.progress is not None:
        scope.progress.begin_source(job_id, None)
    try:
        if bind_responses:
            scope.load_response_ids()
        while not done or buffer:
            budget.read_ready()
            if done or scope.source_rows_ready(buffer, adapter.max_record_bytes):
                if current.position >= cursor.position and scope.at_limit:
                    scope.close()
                    return
                line, separator, tail = buffer.partition(b"\n")
                if (
                    not line.strip()
                    or len(line) + len(separator) > adapter.max_record_bytes
                ):
                    raise SourceError("source_framing")
                raw = bytes(line)
                decoded = decode_assessment_output(raw)
                key = (
                    cast(dict[str, object], decoded).get("custom_id")
                    if isinstance(decoded, dict)
                    else None
                )
                if not isinstance(key, str):
                    raise SourceError("source_framing")
                scope.start_row(len(raw))
                repository = scope.repository
                with prepared.use_managed_repository(repository):
                    indexed = repository.connection.execute(
                        "SELECT receipt_sha256,record_json FROM batch_prepared_members "
                        "WHERE run_id=? AND shard_id=? AND member_key=?",
                        (run_id, shard.shard_id, key),
                    ).fetchone()
                    if indexed is None:
                        raise SourceError("source_framing")
                    evidence = read_registered_metadata(repository, run_id, indexed[0])
                    member = BatchMemberV1.model_validate_json(evidence)
                    if (
                        indexed[1].encode() != evidence
                        or canonical_bytes(member) != evidence
                    ):
                        raise IntegrityError(
                            "Managed Anthropic Batch changed its member index."
                        )
                    dependency, wire = reconstruct(prepared, adapter, member)
                    screened = adapter.screen_result(raw, {key: member})
                    if screened is None:
                        raise SourceError("source_framing")
                after = semantic_digest(
                    "batch-result-prefix-step-v1",
                    [
                        current.prefix_sha256,
                        current.position,
                        bytes_digest(screened[3]),
                    ],
                )
                if (
                    current.position + 1 == cursor.position
                    and after != cursor.prefix_sha256
                ):
                    raise SourceError("source_conflict")
                if current.position >= cursor.position:
                    commit_managed_batch_row(
                        owner,
                        manifest,
                        prepared.spec,
                        adapter,
                        member,
                        dependency,
                        wire,
                        submission,
                        current,
                        after,
                        raw,
                        screened,
                        anthropic_bind_responses=bind_responses,
                        scope=scope,
                    )
                elif screened[1].kind == "provider_error":
                    scope.close()
                    _compare_failure_replay(owner, job_id, key, screened[1])
                current = current.model_copy(
                    update={"position": current.position + 1, "prefix_sha256": after}
                )
                buffer = bytearray(tail)
            else:
                if len(buffer) >= adapter.max_record_bytes:
                    raise SourceError("source_limit")
                scope.before_source_read()
                try:
                    chunk = await budget.call(partial(anext, stream))
                except StopAsyncIteration:
                    done = True
                else:
                    received += len(chunk)
                    if received > adapter.max_source_bytes:
                        raise SourceError("source_limit")
                    buffer.extend(chunk)
                    if scope.progress is not None:
                        scope.progress.receive(len(chunk))
        scope.close()
    except (BudgetExhausted, IntegrityError, OSError):
        scope.flush()
        raise
    finally:
        scope.discard()
        await budget.close_reader(stream)
    if current.position < cursor.position:
        raise SourceError("source_conflict")
    await budget.call(partial(adapter.retrieve, job, check=check_status))

    with owner.repository() as repository:
        counts = dict(
            repository.connection.execute(
                "SELECT json_extract(record_json,'$.provider_result'),count(*) FROM batch_member_receipts "
                "WHERE run_id=? AND submission_id=? GROUP BY 1",
                (run_id, job_id),
            )
        )
        if any(
            counts.get(kind, 0) != amount
            for kind, amount in pinned.status.counts.model_dump(
                exclude={"schema_version"}
            ).items()
        ):
            return

        def finish() -> None:
            if (
                latest(
                    repository,
                    run_id,
                    "cursor",
                    name,
                    BatchCursorV1,
                    require_retained=True,
                )
                != current
            ):
                raise IntegrityError(
                    "Managed Anthropic Batch changed its checked source cursor."
                )
            end = current.model_copy(update={"exhausted": True})
            repository._register_artifact(
                run_id,
                put(repository, run_id, end),
                event_state=collector_eof_event(pinned),
            )
            fact(repository, run_id, owner.owner.token, "cursor", name, end)
            project_batch_finish(repository, run_id, owner.owner.token)
            repository.release_operation_capacity(run_id, job_id)

        repository.record_reserved_fact(
            ReservedEvidence(
                run_id,
                job_id,
                semantic_digest("managed-anthropic-eof-v1", [pinned, current]),
                64 * 1024,
            ),
            owner.owner.token,
            finish,
        )


def _compare_failure_replay(
    owner: ManagedExecutor, job: str, key: str, response: AnthropicBatchResponse
) -> None:
    run_id = owner.run_id
    with owner.repository() as repository:
        member = read_reference(
            repository,
            run_id,
            f"batch/members/{key}.json",
            AnthropicBatchMemberReceiptV1,
            registered=True,
        )
        if member is None or member.identity.submission_id != job:
            raise IntegrityError(
                "Managed Anthropic failure replay lacks its original member."
            )
        binding = _anthropic_batch_failure.read_binding(repository, member)
        if binding is None or binding.category == response.failure_category:
            return

        def dispute() -> None:
            _anthropic_batch_failure.dispute(repository, owner.owner.token, binding)

        repository.record_reserved_fact(
            ReservedEvidence(
                run_id,
                job,
                semantic_digest(
                    "managed-anthropic-failure-replay-v1",
                    [member, response.failure_category],
                ),
                16 * 1024,
            ),
            owner.owner.token,
            dispute,
        )
