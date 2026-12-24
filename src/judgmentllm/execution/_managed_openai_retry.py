"""Dispatch and reconcile the selected Responses Batch retry under managed ownership."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from judgmentllm.batch_models import (
    BatchOperationIntentV1,
    BatchOperationReceiptV1,
    OpenAIBatchShardV1,
)
from judgmentllm.execution._managed_openai_operations import (
    dispatch_openai_original,
    managed_openai_input,
    read_openai_original_receipt,
)
from judgmentllm.execution._openai_batch_retry_dispatch import (
    ManagedRetryPreparation,
    OpenAIBatchRetryCommand,
    RegisteredRetryPreparation,
    RetryAuthorizationPlan,
    RetryPlan,
    matches_retry_command,
    prepare_managed_retry,
    read_plan,
    retry_jobs,
    retry_journal,
    verify_retry_members,
)
from judgmentllm.execution.native_batch import (
    BatchSession,
    Fault,
    InvocationBudget,
    commit_managed_operation_receipt,
    members_for_manifest,
)
from judgmentllm.execution.native_retry_disposition import partition_disposition
from judgmentllm.execution.openai_batch_retry import (
    OpenAIBatchRetryRequest,
    OpenAIBatchRetrySelection,
    select_managed_openai_batch_retry,
)
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.persistence.authority_batch import (
    ManagedBatchApprovalV1,
    read_batch_dispatch,
)
from judgmentllm.persistence.hashing import bytes_digest, canonical_bytes
from judgmentllm.persistence.models import IntegrityError
from judgmentllm.persistence.native_batch import read_reference, stopped
from judgmentllm.preparation.manifest import ExecutableRunManifestV13

if TYPE_CHECKING:
    from judgmentllm.persistence.authority_execution import ManagedExecutor
    from judgmentllm.persistence.authority_repository import AuthorityRepository
    from judgmentllm.preparation.session import PreparedRun
    from judgmentllm.providers.openai_batch import OpenAIBatchAdapter


def _read_plans(
    repository: AuthorityRepository, run: str
) -> list[RetryAuthorizationPlan]:
    plans: list[RetryAuthorizationPlan] = []
    for (retry_id,) in repository.connection.execute(
        "SELECT operation_id FROM retry_operations WHERE run_id=? ORDER BY rowid",
        (run,),
    ):
        plan = read_plan(repository, run, retry_id)
        if plan is None:
            raise IntegrityError("Managed OpenAI Batch retry lacks its registered plan")
        plans.append(plan)
    return plans


def _verify_selection(
    repository: AuthorityRepository,
    run: str,
    command: OpenAIBatchRetryCommand,
    job: RetryPlan | None,
    *,
    require_settled_sources: bool = False,
) -> tuple[OpenAIBatchRetrySelection, tuple[OpenAIBatchRetryRequest, ...]]:
    if stopped(repository, run):
        raise LifecycleError("validation", "OpenAI Batch retry is stopped")
    selection = select_managed_openai_batch_retry(
        repository,
        run,
        bundle_id=command.bundle_id,
        request_uids=job.request_uids if job is not None else None,
        operation_id=command.retry_id,
        require_settled_sources=require_settled_sources,
    )
    requested = job.request_uids if job is not None else command.request_uids
    wanted = set(requested or ())
    candidates = tuple(
        row
        for row in selection.candidates
        if requested is None or row.request_uid in wanted
    )
    if (
        not candidates
        or requested is not None
        and len(candidates) != len(requested)
        or job is not None
        and (
            (selection.source_manifest_sha256, selection.audit_manifest_sha256)
            != (job.source_manifest_sha256, job.audit_manifest_sha256)
            or bytes_digest(canonical_bytes(list(candidates))) != job.eligibility_sha256
        )
    ):
        raise LifecycleError(
            "validation",
            "OpenAI Batch retry requires verified expiration for every selected request",
        )
    return selection, candidates


def _verify_job(
    repository: AuthorityRepository,
    manifest: ExecutableRunManifestV13,
    job: RetryPlan,
    approval: ManagedBatchApprovalV1,
) -> list[BatchOperationIntentV1]:
    members = tuple(members_for_manifest(repository, job.run_id, job.shard.shard_id))
    if verify_retry_members(repository, manifest, job.shard, members) != job:
        raise IntegrityError(
            "Managed OpenAI retry differs from its exact selected members"
        )
    intents = retry_journal(repository, job)
    for intent in intents:
        dispatch = read_batch_dispatch(repository, intent)
        if dispatch.action != "retry" or dispatch.approval != approval:
            raise IntegrityError(
                "Managed OpenAI retry differs from its checked dispatch authority"
            )
    return intents


async def _recover_retry_receipt(
    owner: ManagedExecutor,
    adapter: OpenAIBatchAdapter,
    budget: InvocationBudget,
    intent: BatchOperationIntentV1,
    approval: ManagedBatchApprovalV1,
) -> BatchOperationReceiptV1 | None:
    receipt = read_openai_original_receipt(owner, adapter, intent, approval)
    if receipt is not None:
        return receipt
    with owner.repository(read_only=True) as repository:
        kept = read_reference(
            repository,
            owner.run_id,
            BatchSession.receipt_reference(intent.instance_id),
            BatchOperationReceiptV1,
            registered=True,
        )
    if kept is None:
        raw = await budget.call(partial(adapter.reconcile_operation, intent))
        if raw is None:
            return None
        kept = adapter.decode_receipt(raw, intent)
    if kept.outcome != "unresolved":
        commit_managed_operation_receipt(owner, adapter, intent, kept)
    return kept if kept.outcome == "accepted" else None


async def drive_managed_openai_retry(
    action: str,
    owner: ManagedExecutor,
    budget: InvocationBudget,
    adapter: OpenAIBatchAdapter,
    prepared: PreparedRun,
    manifest: ExecutableRunManifestV13,
    approval: ManagedBatchApprovalV1,
    originals: tuple[tuple[OpenAIBatchShardV1, BatchOperationReceiptV1], ...],
    command: OpenAIBatchRetryCommand | None,
    fault: Fault | None,
) -> BatchOperationReceiptV1 | None:
    from judgmentllm.execution._managed_openai_ordinary import collect_original
    from judgmentllm.execution._managed_openai_waves import verified_openai_wave_release

    run, seal = owner.run_id, prepared.manifest_sha256
    partition = manifest.ordinary_partition
    if (
        command is not None
        and command.automatic
        and (
            not manifest.execution.automatic_retry
            or partition is None
            or partition.original_admission != "provider_capacity"
            or command.request_uids is not None
        )
    ):
        raise IntegrityError(
            "OpenAI automatic retry lacks its sealed policy and eligible selector."
        )
    with owner.repository(read_only=True) as repository:
        plans = _read_plans(repository, run)
        selected = (
            read_plan(repository, run, command.retry_id)
            if command is not None
            else None
        )
        if command is not None and selected is None:
            from judgmentllm.execution.native_retry_public import (
                require_new_for_later_selection,
            )

            require_new_for_later_selection(
                repository,
                run,
                has_explicit=any(not plan.command.automatic for plan in plans),
            )
        if (
            command is not None
            and selected is not None
            and not matches_retry_command(selected, command)
        ):
            raise LifecycleError(
                "validation", "OpenAI Batch retry ID is bound to a different selection"
            )
        if (
            budget.advances_retry_jobs
            and partition is not None
            and partition.envelope_version < 3
            and (selected is None or len(retry_jobs(selected)) < 2)
        ):
            raise LifecycleError(
                "validation",
                "Retry wait requires a registered multi-job retry selection",
            )

    previous: tuple[OpenAIBatchShardV1, BatchOperationReceiptV1 | None, str] | None = (
        None
    )
    others: list[tuple[OpenAIBatchShardV1, BatchOperationReceiptV1 | None]] = []
    staging_elsewhere = False
    candidate: RetryPlan | None = None
    uploaded: BatchOperationReceiptV1 | None = None
    last = None
    for plan in plans:
        chosen = selected == plan and command is not None
        if (
            not chosen
            and isinstance(plan, RegisteredRetryPreparation)
            and not plan.complete
        ):
            staging_elsewhere = True
        for job in retry_jobs(plan):
            with owner.repository(read_only=True) as repository:
                intents = _verify_job(repository, manifest, job, approval)
                if partition is not None and partition.envelope_version == 3:
                    state = partition_disposition(repository, job.shard)
                    if state.state == "fenced" or (state.closed and not chosen):
                        continue
            if len(intents) == 2:
                upload, create = intents
                accepted_upload = read_openai_original_receipt(
                    owner, adapter, upload, approval
                )
                if (
                    accepted_upload is None
                    or accepted_upload.outcome != "accepted"
                    or create.remote_id != accepted_upload.remote_id
                    or bytes_digest(
                        adapter.create_payload(seal, job.shard, accepted_upload)
                    )
                    != create.payload_sha256
                ):
                    raise IntegrityError(
                        "Managed OpenAI retry create differs from its original upload"
                    )
                acceptance = await _recover_retry_receipt(
                    owner, adapter, budget, create, approval
                )
                if acceptance is None:
                    if chosen:
                        return last
                    previous = (job.shard, None, plan.retry_id)
                    others.append((job.shard, None))
                    continue
                if (
                    action in ("poll", "collect", "resume", "wait")
                    or budget.advances_retry_jobs
                    or budget.resume_existing_retry
                ):
                    await collect_original(
                        "wait" if action == "retry" else action,
                        owner,
                        budget,
                        adapter,
                        prepared,
                        manifest,
                        job.shard,
                        approval,
                        intents,
                    )
                previous = job.shard, acceptance, plan.retry_id
                if chosen:
                    last = acceptance
                else:
                    others.append((job.shard, acceptance))
                continue
            if not chosen:
                previous = (job.shard, None, plan.retry_id)
                others.append((job.shard, None))
                continue
            if intents:
                uploaded = await _recover_retry_receipt(
                    owner, adapter, budget, intents[0], approval
                )
                if uploaded is None:
                    return last
            candidate = job
            break
        if chosen and candidate is not None:
            break
    if command is None:
        return None
    if (
        selected is not None
        and candidate is None
        and not (
            isinstance(selected, RegisteredRetryPreparation) and not selected.complete
        )
    ):
        return last

    def require_capacity(repository: AuthorityRepository) -> bool:
        if partition is None:
            return True
        original_checks = originals if budget.advances_retry_jobs else originals[-1:]
        if len(originals) != manifest.batch_shard_count or any(
            verified_openai_wave_release(
                repository, manifest, seal, shard, receipt, budget
            )
            is None
            for shard, receipt in original_checks
        ):
            raise LifecycleError(
                "validation",
                "Collect and verify all original OpenAI Batch waves before retrying",
            )
        if partition.original_admission == "provider_capacity":
            if staging_elsewhere or any(
                accepted is None
                or verified_openai_wave_release(
                    repository, manifest, seal, shard, accepted, budget
                )
                is None
                for shard, accepted in others
            ):
                return False
        if previous is None:
            return True
        prior, accepted, prior_operation = previous
        if (
            partition.original_admission == "provider_capacity"
            and prior_operation == command.retry_id
            and (command.concurrent_partitions or command.automatic)
        ):
            return accepted is not None
        return (
            accepted is not None
            and verified_openai_wave_release(
                repository,
                manifest,
                seal,
                prior,
                accepted,
                budget,
            )
            is not None
        )

    with owner.repository() as repository, prepared.use_managed_repository(repository):
        if not require_capacity(repository):
            if selected is None:
                raise LifecycleError(
                    "validation", "Resume the active OpenAI Batch retry selection."
                )
            return last
        if (
            selected is None
            or isinstance(selected, RegisteredRetryPreparation)
            and not selected.complete
        ):
            if selected is None:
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
            eligibility, candidates = _verify_selection(
                repository,
                run,
                command,
                None,
                require_settled_sources=selected is None
                and command.request_uids is None,
            )

            def checkpoint(stage: str, identifier: str) -> None:
                if fault is not None:
                    fault(stage, identifier)

            updating = ManagedRetryPreparation(
                repository,
                run,
                owner.owner.token,
                manifest,
                prepared,
                adapter,
                budget,
                checkpoint,
            )
            selected = prepare_managed_retry(
                updating, command, eligibility, candidates, selected
            )
            if budget.advances_retry_jobs:
                return last
            candidate = retry_jobs(selected)[0] if candidate is None else candidate
    assert candidate is not None and selected is not None
    job = candidate
    plan = selected
    partition = manifest.ordinary_partition

    def bind(repository: AuthorityRepository, intent: BatchOperationIntentV1) -> None:
        if (
            intent.shard_id != job.shard.shard_id
            or read_plan(repository, run, command.retry_id) != plan
            or not require_capacity(repository)
        ):
            raise IntegrityError(
                "Managed OpenAI retry lost its checked selection or wave release"
            )
        _verify_selection(repository, run, command, job)
        if (
            intent.kind == "create"
            and partition is not None
            and partition.original_admission is not None
        ):
            from judgmentllm.batch_models import padded_input_tokens
            from judgmentllm.execution._batch_processing import (
                openai_processing_capacity,
                reserve_processing,
            )

            key = adapter._key  # pyright: ignore[reportPrivateUsage]
            if key is None:
                raise IntegrityError(
                    "Managed OpenAI retry lacks its original credential"
                )
            reserve_processing(
                repository,
                intent,
                provider="openai",
                key=key,
                model=job.shard.context.model,
                demand=sum(
                    padded_input_tokens(member.row_bytes)
                    for member in members_for_manifest(
                        repository, run, job.shard.shard_id
                    )
                ),
                capacity=openai_processing_capacity(
                    manifest.execution.batch_capacity, partition
                ),
                job_limit=None,
            )

    minimum = budget.payload_steps(job.shard.input.byte_length) + 8
    if budget.options.max_io_steps - budget.steps < minimum:
        return last
    if uploaded is None:
        with managed_openai_input(
            owner, adapter, budget, prepared, job.shard
        ) as payload:
            uploaded = await dispatch_openai_original(
                owner,
                adapter,
                budget,
                job.shard,
                approval,
                payload,
                bind=bind,
                fault=fault,
                retry=True,
            )
    if uploaded is None or uploaded.outcome != "accepted":
        return last
    from judgmentllm.execution._batch_processing import ProcessingCapacityBusy

    try:
        receipt = await dispatch_openai_original(
            owner,
            adapter,
            budget,
            job.shard,
            approval,
            uploaded,
            bind=bind,
            fault=fault,
            retry=True,
        )
    except ProcessingCapacityBusy:
        return last
    if receipt is not None and budget.scheduled is not None:
        budget.scheduled.local_progress = True
    return receipt or last
