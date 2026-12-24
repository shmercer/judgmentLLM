"""Managed continuation of the existing selected Messages Batch retry slot."""

from __future__ import annotations

from dataclasses import replace

from judgmentllm.anthropic_batch_transport import (
    ORDINARY_RETRY_MAX_REQUESTS,
    batch_source_id,
)
from judgmentllm.batch_models import (
    AnthropicBatchCreateReceiptV1,
    AnthropicBatchReadyV1,
    AnthropicBatchShardV1,
    BatchCredentialSenderV1,
    BatchCursorV1,
    BatchOperationIntentV1,
)
from judgmentllm.execution._anthropic_original_waves import _LEGACY_WAVE_INPUT_BYTES
from judgmentllm.execution._managed_anthropic_sources import collect_anthropic_original
from judgmentllm.execution.anthropic_batch import (
    _READY,
    OrdinaryBatchScope,
    _read_retry_creates,
    collector_eof_event,
)
from judgmentllm.execution.anthropic_batch_retry import (
    ManagedRetryPreparation,
    RetryAuthorizationPlan,
    RetryCommand,
    inspect,
    prepare,
    read_plan,
    read_plans,
    retry_references,
    verify_retry_members,
)
from judgmentllm.execution.native_batch import (
    Fault,
    InvocationBudget,
    members_for_manifest,
)
from judgmentllm.execution.native_retry_disposition import partition_disposition
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.persistence.authority_batch import (
    ManagedBatchApprovalV1,
    read_batch_dispatch,
)
from judgmentllm.persistence.authority_execution import ManagedExecutor
from judgmentllm.persistence.authority_repository import AuthorityRepository
from judgmentllm.persistence.hashing import bytes_digest, canonical_bytes
from judgmentllm.persistence.models import IntegrityError
from judgmentllm.persistence.native_batch import latest, put, register, stopped
from judgmentllm.preparation.manifest import ExecutableRunManifestV14
from judgmentllm.preparation.session import PreparedRun
from judgmentllm.providers.anthropic_batch import AnthropicBatchAdapter

# pyright: reportPrivateUsage=false


async def drive_managed_anthropic_retry(
    action: str,
    owner: ManagedExecutor,
    budget: InvocationBudget,
    prepared: PreparedRun,
    manifest: ExecutableRunManifestV14,
    adapter: AnthropicBatchAdapter,
    scope: OrdinaryBatchScope,
    account: BatchCredentialSenderV1,
    approval: ManagedBatchApprovalV1,
    command: RetryCommand | None,
    fault: Fault | None,
) -> AnthropicBatchCreateReceiptV1 | None:
    from judgmentllm.execution._batch_processing import (
        ProcessingCapacityBusy,
        reserve_processing,
    )
    from judgmentllm.execution._managed_anthropic_ordinary import _send

    run, seal = owner.run_id, prepared.manifest_sha256
    partition = manifest.ordinary_partition
    concurrent = (
        command is not None
        and (command.concurrent_partitions or command.automatic)
        and partition is not None
        and partition.original_admission == "provider_capacity"
    )
    with owner.repository(read_only=True) as repository:
        disjoint = partition is not None and partition.envelope_version == 2
        if (
            command is not None
            and command.automatic
            and (
                not manifest.execution.automatic_retry
                or not disjoint
                or partition is None
                or partition.original_admission != "provider_capacity"
                or command.request_uids is None
            )
        ):
            raise IntegrityError(
                "Anthropic automatic retry lacks its sealed expiry policy."
            )
        plans = read_plans(repository, run)
        plan = (
            next(
                (
                    saved
                    for saved in plans
                    if saved.command.retry_id == command.retry_id
                ),
                None,
            )
            if command is not None and disjoint
            else plans[-1]
            if plans
            else None
        )
        if command is not None and disjoint and plan is None:
            from judgmentllm.execution.native_retry_public import (
                require_new_for_later_selection,
            )

            require_new_for_later_selection(
                repository,
                run,
                has_explicit=any(not saved.command.automatic for saved in plans),
            )
            for saved in plans:
                if any(
                    not partition_disposition(repository, shard).closed
                    for shard in saved.shards
                ):
                    raise LifecycleError(
                        "validation",
                        "Resume the active Anthropic Batch retry selection first.",
                    )
        if plan is None and command is None:
            return None
        if plan is not None and command is not None and plan.command != command:
            raise LifecycleError(
                "validation",
                "Anthropic Batch retry slot already belongs to a different retry command",
            )
        if (
            partition is not None
            and partition.envelope_version == 1
            and command is not None
        ):
            if (
                repository.connection.execute(
                    "SELECT 1 FROM batch_preparations WHERE run_id=? AND ordinal<? "
                    "AND json_extract(record_json,'$.member_count')>? LIMIT 1",
                    (run, manifest.batch_shard_count, ORDINARY_RETRY_MAX_REQUESTS),
                ).fetchone()
                is not None
            ):
                raise LifecycleError(
                    "validation",
                    f"Anthropic Batch retry requires at most {ORDINARY_RETRY_MAX_REQUESTS} requests in each original job",
                )
            if budget.advances_retry_jobs and (
                plan is None
                or len(plan.shards) == 1
                and (
                    plan.command.request_uids is None
                    or partition.max_input_bytes <= _LEGACY_WAVE_INPUT_BYTES
                )
            ):
                raise LifecycleError(
                    "validation",
                    "Retry wait requires a registered eligible expanded Anthropic wave selection",
                )
        creates = (
            _read_retry_creates(repository, plan, account, scope, adapter, seal)
            if plan is not None
            else ()
        )
        for create in creates:
            if create is not None:
                dispatch = read_batch_dispatch(repository, create.intent)
                if dispatch.action != "retry" or dispatch.approval != approval:
                    raise IntegrityError(
                        "Managed Anthropic retry differs from its original checked dispatch"
                    )
    index = 0
    previous = None
    if plan is not None:
        for shard, create in zip(plan.shards, creates, strict=True):
            if disjoint:
                with owner.repository(read_only=True) as repository:
                    disposition = partition_disposition(repository, shard)
                if disposition.state == "fenced":
                    index += 1
                    continue
            if create is None:
                break
            if create.receipt is None:
                return previous
            previous = create.receipt
            with owner.repository(read_only=True) as repository:
                verify_retry_members(
                    repository,
                    manifest,
                    shard,
                    tuple(members_for_manifest(repository, run, shard.shard_id)),
                )
            if (
                action in ("poll", "collect", "resume", "wait")
                or budget.advances_retry_jobs
                or budget.resume_existing_retry
            ):
                await collect_anthropic_original(
                    owner,
                    budget,
                    prepared,
                    manifest,
                    adapter,
                    shard,
                    previous,
                    collect=action != "poll",
                    bind_responses=scope.bind_responses or manifest.native_comparative,
                )
            index += 1
        else:
            return previous
        if command is None:
            return previous
        if index and not concurrent:
            with owner.repository(read_only=True) as repository:
                predecessor = plan.shards[index - 1]
                settled = (
                    partition_disposition(repository, predecessor).closed
                    if disjoint
                    else (
                        previous is not None
                        and _predecessor_settled(
                            repository, seal, predecessor, previous
                        )
                    )
                )
                if not settled:
                    return previous
    assert command is not None

    def verify_selection(
        repository: AuthorityRepository, saved: RetryAuthorizationPlan | None
    ):
        if stopped(repository, run):
            raise LifecycleError("validation", "Anthropic Batch retry is stopped")
        selection, original = inspect(
            repository,
            manifest,
            root=owner.root,
            scratch=None,
            bundle_id=command.bundle_id,
            expected_create_proof_sha256=command.create_proof_sha256,
            retry_id=command.retry_id,
        )
        if command.automatic:
            wanted_auto = set(command.request_uids or ())
            if any(
                row.request_uid in wanted_auto and row.reason != "verified_expiration"
                for row in selection.requests
            ):
                raise IntegrityError(
                    "Anthropic automatic retry requires verified member expiry."
                )
        if saved is not None:
            wanted = set(saved.request_uids)
            eligible = tuple(
                row.request_uid for row in selection.requests if row.eligible
            )
            if (
                original != saved.original
                or selection.audit_manifest_sha256 != saved.audit_manifest_sha256
                or len(eligible) != saved.eligible_requests
                or tuple(uid for uid in eligible if uid in wanted) != saved.request_uids
            ):
                raise LifecycleError(
                    "validation",
                    "Anthropic Batch retry authorization no longer matches saved evidence",
                )
        return selection, original

    def checkpoint(stage: str, identifier: str) -> None:
        if fault is not None:
            fault(stage, identifier)

    if plan is None:
        with (
            owner.repository() as repository,
            prepared.use_managed_repository(repository),
        ):
            from judgmentllm.execution.native_retry_public import (
                recheck_new_essay_selection,
            )

            recheck_new_essay_selection(
                repository,
                owner.root,
                manifest,
                command.retry_id,
                command.bundle_id,
                command.request_uids,
            )
            selection, original = verify_selection(repository, None)
            plan = prepare(
                ManagedRetryPreparation(
                    repository,
                    run,
                    owner.owner.token,
                    manifest,
                    prepared,
                    adapter,
                    budget,
                    checkpoint,
                ),
                command,
                selection,
                original,
            )
    registered = plan
    shard = registered.shards[index]
    sender_ref, create_ref = retry_references(shard, len(registered.originals))
    sender = BatchCredentialSenderV1(
        owner_token=owner.owner.token, nonce=account.nonce, key_mac=account.key_mac
    )

    def bind(repository: AuthorityRepository, intent: BatchOperationIntentV1) -> None:
        if (
            intent.shard_id != shard.shard_id
            or read_plan(repository, run, registered.command.retry_id) != registered
        ):
            raise IntegrityError(
                "Managed Anthropic retry authority changed before create"
            )
        verify_selection(repository, registered)
        verify_retry_members(
            repository,
            manifest,
            shard,
            tuple(members_for_manifest(repository, run, shard.shard_id)),
        )
        if (
            index
            and not concurrent
            and (
                previous is None
                or not _predecessor_settled(
                    repository, seal, registered.shards[index - 1], previous
                )
            )
        ):
            raise IntegrityError("Managed Anthropic retry predecessor release changed")
        artifact = put(repository, run, sender, reference=sender_ref)
        register(repository, run, artifact)
        if partition is not None and partition.original_admission is not None:
            reserve_processing(
                repository,
                intent,
                provider="anthropic",
                key=adapter._key,
                model=shard.context.model,
                demand=shard.member_count,
                capacity=manifest.execution.batch_capacity,
                job_limit=partition.processing_job_limit,
            )

    if (
        budget.options.max_io_steps - budget.steps
        < budget.payload_steps(shard.input.byte_length) + 5
    ):
        return previous
    try:
        receipt = await _send(
            owner,
            budget,
            prepared,
            adapter,
            shard,
            replace(scope, create_binding=create_ref),
            approval,
            sender,
            bind,
            fault,
            retry=True,
        )
    except ProcessingCapacityBusy:
        return previous
    if budget.scheduled is not None and receipt is not None:
        budget.scheduled.local_progress = True
    if receipt is not None and not isinstance(receipt, AnthropicBatchCreateReceiptV1):
        raise IntegrityError(
            "Managed Anthropic retry returned an incompatible create receipt"
        )
    return receipt


def _predecessor_settled(
    repository: AuthorityRepository,
    seal: str,
    shard: AnthropicBatchShardV1,
    receipt: AnthropicBatchCreateReceiptV1,
) -> bool:
    run, job = shard.run_id, receipt.instance_id
    source = batch_source_id(seal, shard.shard_id, job)
    ready = latest(
        repository,
        run,
        "cursor",
        _READY + job,
        AnthropicBatchReadyV1,
        require_retained=True,
    )
    cursor = latest(
        repository, run, "cursor", source, BatchCursorV1, require_retained=True
    )
    if (
        ready is None
        or cursor is None
        or not cursor.exhausted
        or cursor.position != shard.member_count
        or (cursor.run_id, cursor.source_id, cursor.submission_id) != (run, source, job)
        or ready.status.state != "completed"
        or ready.status.cancel_initiated_at is not None
        or ready.status.counts.canceled != 0
    ):
        return False
    return (
        repository.connection.execute(
            "SELECT 1 FROM events WHERE run_id=? AND entity_id=? AND new_state=? "
            "AND kind='artifact_registered' AND owner_token IS NOT NULL AND NOT EXISTS ("
            "SELECT 1 FROM batch_facts f WHERE f.run_id=? AND f.kind='conflict' AND "
            "(f.entity_id=? OR f.entity_id IN (SELECT m.member_key FROM batch_prepared_members m "
            "WHERE m.run_id=? AND m.shard_id=?)))",
            (
                run,
                bytes_digest(canonical_bytes(cursor)),
                collector_eof_event(ready),
                run,
                job,
                run,
                shard.shard_id,
            ),
        ).fetchone()
        is not None
    )
