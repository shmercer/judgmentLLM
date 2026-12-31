"""Checked ordinary direct Messages Batch dispatch and keyed collection."""

from __future__ import annotations

import secrets
from collections.abc import Callable, Generator, Sequence
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import replace
from functools import partial
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryFile

from judgmentllm._batch_progress import start_managed_collection
from judgmentllm.anthropic_batch_transport import (
    batch_capabilities,
    batch_source_id,
    is_native_comparative,
    ordinary_result_limits,
    require_anthropic_batch,
)
from judgmentllm.batch_models import (
    AnthropicBatchCreateReceiptV1,
    AnthropicBatchReadyV1,
    AnthropicBatchShardV1,
    AnthropicBatchStatusV1,
    BatchCredentialSenderV1,
    BatchCursorV1,
    BatchOperationIntentV1,
    BatchOperationReceiptV1,
)
from judgmentllm.config import RunSpecification
from judgmentllm.execution._anthropic_original_waves import (
    _ACCOUNT,
    _CLAIM,
    _SENDER,
    OriginalJob,
    OriginalWaveClaim,
    ReleasedJob,
    WaveAccount,
    _account,
    _owned_fact,
    _read_jobs,
)
from judgmentllm.execution._batch_processing import (
    ProcessingCapacityBusy,
    record_capacity_deferral,
    reserve_processing,
    unresolved_provider_pressure,
)
from judgmentllm.execution._managed_anthropic_retry import (
    _predecessor_settled,
    drive_managed_anthropic_retry,
)
from judgmentllm.execution._managed_anthropic_sources import (
    collect_anthropic_original,
    publish_anthropic_diagnostic,
)
from judgmentllm.execution._openai_batch_admission import _direct_store_identity
from judgmentllm.execution.anthropic_batch import (
    _HAIKU,
    _READY,
    OrdinaryBatchScope,
    _authenticate_ordinary_batch,
    _bound_ordinary_receipt,
    _CreateBinding,
    _fixture_create,
    _ordinary_sender,
    _read_retry_creates,
    collector_eof_event,
    ordinary_batch_scope,
)
from judgmentllm.execution.anthropic_batch_retry import (
    RetryCommand,
    inspect,
    read_plan,
    read_plans,
)
from judgmentllm.execution.managed_batch_exports import export_managed_batch_audit
from judgmentllm.execution.native_batch import (
    Fault,
    InvocationBudget,
    invoke_managed_batch_operation,
)
from judgmentllm.execution.native_retry_public import read_active_selection
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.persistence.authority import ManagedCatalog
from judgmentllm.persistence.authority_batch import (
    ManagedBatchApprovalV1,
    ManagedBatchDispatchV1,
    read_batch_dispatch,
    register_batch_approval,
    require_registered_batch_approval,
)
from judgmentllm.persistence.authority_execution import (
    ManagedExecutor,
    managed_executor,
)
from judgmentllm.persistence.authority_repository import AuthorityRepository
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
    register,
    stopped,
)
from judgmentllm.planning import stable_id
from judgmentllm.preparation import _load_manifest, _reopen_prepared_run
from judgmentllm.preparation.batch import (
    encode_row,
    iter_verified_batch_shards,
    members_for,
    reconstruct,
    shard_framing,
)
from judgmentllm.preparation.manifest import ExecutableRunManifestV14
from judgmentllm.preparation.session import PreparedRun
from judgmentllm.providers.anthropic_batch import (
    AnthropicBatchAdapter,
)
from judgmentllm.providers.batch_protocol import BatchCreateBody, BatchEvidenceWithheld
from judgmentllm.storage import storage_write

# pyright: reportPrivateUsage=false

_STUDY_SUBMIT_DEADLINE_SECONDS = 1800


async def run_managed_anthropic_ordinary(
    action: str,
    root: Path,
    run_id: str,
    budget: InvocationBudget,
    *,
    spec: RunSpecification | None,
    fault: Fault | None,
    retry_command: RetryCommand | None = None,
    executor: ManagedExecutor | None = None,
) -> BatchOperationReceiptV1 | None:
    if action not in ("submit", "poll", "collect", "resume", "wait", "retry") or (
        (retry_command is not None) != (action == "retry")
    ):
        raise LifecycleError(
            "unsupported_capability",
            "Managed Anthropic remote Batch control is unavailable",
        )
    with (
        (
            managed_executor(ManagedCatalog(root, wait_for_scope=True), run_id)
            if executor is None
            else nullcontext(executor)
        ) as owner,
        ExitStack() as cleanup,
    ):
        with owner.snapshot_repository() as repository:
            manifest = _load_manifest(repository, run_id, unsealed=False)
            if not isinstance(manifest, ExecutableRunManifestV14):
                raise LifecycleError(
                    "unsupported_capability",
                    "Managed ordinary Anthropic Batch requires its original direct scope",
                )
            scope = ordinary_batch_scope(manifest)
            if scope is None:
                raise LifecycleError(
                    "unsupported_capability",
                    "Managed ordinary Anthropic Batch requires its original direct scope",
                )
            options = budget.options
            max_steps, max_rows = 1024, 128
            partition = manifest.ordinary_partition
            deadline_limit = 30
            if partition is not None and partition.envelope_version == 2:
                source_steps = (partition.max_result_source_bytes or 0) // 65_536
                max_steps = max(max_steps, 128 + 4 * source_steps)
                max_rows = max(max_rows, partition.max_requests)
                if budget.scheduled is not None:
                    deadline_limit = 86_400
                elif action == "submit":
                    deadline_limit = _STUDY_SUBMIT_DEADLINE_SECONDS
                if action in ("submit", "wait", "collect", "resume"):
                    max_steps = max(
                        max_steps, 128 + budget.payload_steps(partition.max_input_bytes)
                    )
                    defaults = {
                        key: value
                        for key, value in (
                            ("max_io_steps", max_steps),
                            ("max_result_rows", max_rows),
                        )
                        if key not in options.model_fields_set
                    }
                    if (
                        action == "submit"
                        or (action == "wait" and budget.scheduled is not None)
                    ) and "deadline_seconds" not in options.model_fields_set:
                        budget.deadline += (
                            _STUDY_SUBMIT_DEADLINE_SECONDS - options.deadline_seconds
                        )
                        if budget.scheduled is not None:
                            budget.deadline = min(
                                budget.deadline, budget.scheduled.deadline
                            )
                        defaults["deadline_seconds"] = _STUDY_SUBMIT_DEADLINE_SECONDS
                    options = budget.options = options.model_copy(update=defaults)
            if (
                options.deadline_seconds > deadline_limit
                or options.max_polls > 30
                or options.max_io_steps > max_steps
                or options.max_result_rows > max_rows
            ):
                raise LifecycleError(
                    "validation",
                    "Ordinary Anthropic Batch exceeds its invocation bounds",
                )
            start_managed_collection(repository, run_id)
            readonly = AnthropicBatchAdapter(manifest.batch_context)
            prepared = cleanup.enter_context(
                _reopen_prepared_run(
                    repository,
                    run_id,
                    scope=None,
                    spec=spec,
                    capability_resolver=batch_capabilities,
                    owner_token=owner.owner.token,
                )
            )
            frozen = require_anthropic_batch(
                prepared.spec,
                for_dispatch=(
                    (partition is None or partition.original_admission is None)
                    and not manifest.native_comparative
                    and (
                        scope == _HAIKU
                        or partition is not None
                        and manifest.batch_context.model == "claude-haiku-5-5"
                    )
                ),
            )
            if (
                frozen.prompt.structured_output != "native"
                or frozen.prompt.native_mechanism
                != "anthropic.messages.output_config.format"
                or is_native_comparative(frozen) != manifest.native_comparative
            ):
                raise LifecycleError(
                    "unsupported_capability",
                    "Managed ordinary Anthropic Batch requires its sealed native output settings",
                )
            prepared.detach_managed_sources()
        readonly.validate(prepared.spec)
        if manifest.ordinary_partition is not None:
            return await _drive_waves(
                action,
                owner,
                budget,
                prepared,
                manifest,
                scope,
                readonly,
                fault,
                retry_command,
            )
        return await _drive_direct(
            action,
            owner,
            budget,
            prepared,
            manifest,
            scope,
            readonly,
            fault,
            retry_command,
        )


def _approval(
    repository: AuthorityRepository,
    manifest: ExecutableRunManifestV14,
    seal: str,
    account: BatchCredentialSenderV1,
) -> ManagedBatchApprovalV1:
    return ManagedBatchApprovalV1(
        run_id=manifest.run_id,
        catalog_generation_sha256=bytes_digest(repository.original_generation),
        manifest_sha256=seal,
        provider="anthropic",
        endpoint=manifest.batch_context.endpoint,
        model=manifest.batch_context.model,
        service_id=manifest.batch_context.service_id,
        provider_approval_sha256=bytes_digest(canonical_bytes(account)),
    )


async def _drive_direct(
    action: str,
    owner: ManagedExecutor,
    budget: InvocationBudget,
    prepared: PreparedRun,
    manifest: ExecutableRunManifestV14,
    scope: OrdinaryBatchScope,
    readonly: AnthropicBatchAdapter,
    fault: Fault | None,
    retry_command: RetryCommand | None,
) -> BatchOperationReceiptV1 | None:
    run_id, seal = owner.run_id, prepared.manifest_sha256
    with owner.repository(read_only=True) as repository:
        ((shard, _),) = tuple(
            iter_verified_batch_shards(
                repository, manifest, through=0, bounded_reads=True
            )
        )
        if not isinstance(shard, AnthropicBatchShardV1):
            raise IntegrityError(
                "Managed Anthropic Batch differs from its sealed input."
            )
        sender = _ordinary_sender(repository, run_id, scope)
        remote = repository.connection.execute(
            "SELECT remote_id FROM batches WHERE run_id=? AND batch_uid=?",
            (run_id, shard.shard_id),
        ).fetchone()
        if remote is None:
            raise IntegrityError("Managed Anthropic Batch lacks its original shard.")
        create = _fixture_create(
            repository,
            seal,
            shard,
            remote[0],
            readonly,
            waiting=sender is not None,
            bound=sender is not None,
            scoped=read_plan(repository, run_id) is not None,
        )
        receipt = _bound_ordinary_receipt(
            repository, run_id, sender, create, readonly, scope
        )
        if retry_command is not None and receipt is None:
            raise LifecycleError(
                "validation", "Anthropic Batch retry requires its original accepted job"
            )
        if (sender is None and (action != "submit" or stopped(repository, run_id))) or (
            sender is not None and receipt is None
        ):
            return None
    nonce = sender.nonce if sender is not None else secrets.token_hex(32)
    adapter, mac = _authenticate_ordinary_batch(
        scope,
        budget,
        seal,
        shard,
        nonce,
        sender,
        create,
        receipt,
        native_comparative=manifest.native_comparative,
    )
    try:
        account = sender or BatchCredentialSenderV1(
            owner_token=owner.owner.token, nonce=nonce, key_mac=mac
        )
        with owner.repository(read_only=True) as repository:
            approval = _approval(repository, manifest, seal, account)
            if (
                create is not None
                and read_batch_dispatch(repository, create.intent).approval != approval
            ):
                raise IntegrityError(
                    "Managed Anthropic Batch changed its original approval."
                )
        adapter.budget = budget
        adapter.publish_diagnostic = partial(
            publish_anthropic_diagnostic, owner, manifest
        )
        if receipt is not None:
            if action not in ("submit", "retry"):
                await collect_anthropic_original(
                    owner,
                    budget,
                    prepared,
                    manifest,
                    adapter,
                    shard,
                    receipt,
                    collect=action in ("collect", "resume", "wait"),
                    bind_responses=scope.bind_responses or manifest.native_comparative,
                )
            if action != "submit":
                retry = await drive_managed_anthropic_retry(
                    action,
                    owner,
                    budget,
                    prepared,
                    manifest,
                    adapter,
                    scope,
                    account,
                    approval,
                    retry_command,
                    fault,
                )
                if retry_command is not None:
                    return retry
            return receipt

        def bind(
            repository: AuthorityRepository, _intent: BatchOperationIntentV1
        ) -> None:
            if _ordinary_sender(repository, run_id, scope) is not None:
                raise IntegrityError(
                    "Managed Anthropic Batch already has an original sender."
                )
            fact(
                repository,
                run_id,
                owner.owner.token,
                "cursor",
                scope.sender_entity,
                account,
            )
            register_batch_approval(repository, approval)

        return await _send(
            owner,
            budget,
            prepared,
            adapter,
            shard,
            scope,
            approval,
            account,
            bind,
            fault,
        )
    finally:
        await budget.close_reader(adapter)


async def _send(
    owner: ManagedExecutor,
    budget: InvocationBudget,
    prepared: PreparedRun,
    adapter: AnthropicBatchAdapter,
    shard: AnthropicBatchShardV1,
    scope: OrdinaryBatchScope,
    approval: ManagedBatchApprovalV1,
    sender: BatchCredentialSenderV1,
    bind: Callable[[AuthorityRepository, BatchOperationIntentV1], None],
    fault: Fault | None,
    *,
    retry: bool = False,
) -> BatchOperationReceiptV1 | None:
    minimum = budget.payload_steps(shard.input.byte_length) + 5
    if budget.options.max_io_steps - budget.steps < minimum:
        raise LifecycleError(
            "validation", "Anthropic Batch I/O budget cannot fit the original create"
        )
    run_id = owner.run_id
    logical = semantic_digest(
        "batch-logical-operation-v1", [run_id, shard.shard_id, "create", None]
    )
    instance = semantic_digest("batch-operation-instance-v1", [logical, 1])
    intent = BatchOperationIntentV1(
        run_id=run_id,
        shard_id=shard.shard_id,
        logical_id=logical,
        instance_id=instance,
        sequence=1,
        kind="create",
        service_id=adapter.identity,
        manifest_sha256=prepared.manifest_sha256,
        owner_token=owner.owner.token,
        payload_sha256=shard.input.sha256,
    )

    def bind_receipt(
        repository: AuthorityRepository, received: BatchOperationReceiptV1
    ) -> None:
        if not isinstance(received, AnthropicBatchCreateReceiptV1):
            raise IntegrityError(
                "Managed Messages Batch requires its typed create acknowledgment."
            )
        proof = _CreateBinding.for_create(
            bytes_digest(canonical_bytes(sender)), intent, received
        )
        artifact = put(repository, run_id, proof, reference=scope.create_binding)
        register(repository, run_id, artifact)

    with _sealed_create_body(owner, adapter, budget, prepared, shard) as payload:
        response = await invoke_managed_batch_operation(
            owner,
            adapter,
            budget,
            intent,
            shard.input,
            payload,
            bind=bind,
            fault=fault,
            bind_receipt=bind_receipt,
            evidence_bytes=16 * 1024**2
            + shard.member_count * (16 * adapter.max_record_bytes + 128 * 1024),
            admission_limit=2**63 - 1,
            dispatch=ManagedBatchDispatchV1(
                approval=approval,
                action=(
                    "retry"
                    if retry
                    else "advance"
                    if budget.advances_original_waves
                    else "submit"
                ),
                intent_sha256=bytes_digest(canonical_bytes(intent)),
            ),
        )
    if response is not None:
        adapter._finish_create_diagnostic(instance)
    return response


async def _drive_waves(
    action: str,
    owner: ManagedExecutor,
    budget: InvocationBudget,
    prepared: PreparedRun,
    manifest: ExecutableRunManifestV14,
    scope: OrdinaryBatchScope,
    readonly: AnthropicBatchAdapter,
    fault: Fault | None,
    retry_command: RetryCommand | None,
) -> BatchOperationReceiptV1 | None:
    run_id, seal = owner.run_id, prepared.manifest_sha256
    partition = manifest.ordinary_partition
    assert partition is not None
    slots = partition.original_job_limit
    capacity = manifest.execution.batch_capacity
    job_limit = partition.processing_job_limit
    processing_limited = capacity is not None or job_limit is not None
    with owner.repository(read_only=True) as repository:
        account = _account(repository, run_id)
        jobs = _read_jobs(repository, manifest, seal, account, readonly)
        store = _direct_store_identity(repository)
        sends = (action == "submit" or budget.advances_original_waves) and not stopped(
            repository, run_id
        )
    if not jobs or account is None and not sends:
        if retry_command is not None:
            raise LifecycleError(
                "validation",
                "Anthropic Batch retry requires its original accepted waves",
            )
        return None
    nonce = account.nonce if account is not None else secrets.token_hex(32)
    adapter, mac = _authenticate_ordinary_batch(
        replace(scope, sender_entity=_ACCOUNT + ":" + store),
        budget,
        seal,
        jobs[0].shard,
        nonce,
        account,
        None,
        None,
        native_comparative=manifest.native_comparative,
        result_limits=ordinary_result_limits(
            native_comparative=manifest.native_comparative,
            partition=manifest.ordinary_partition,
        ),
    )
    try:
        introduced = account is None
        account = account or WaveAccount(
            owner_token=owner.owner.token, nonce=nonce, key_mac=mac, store_sha256=store
        )
        with owner.repository(read_only=True) as repository:
            approval = _approval(repository, manifest, seal, account)
            if not introduced:
                require_registered_batch_approval(repository, approval)
        adapter.budget = budget
        adapter.publish_diagnostic = partial(
            publish_anthropic_diagnostic, owner, manifest
        )
        ordinal = next(
            (index for index, job in enumerate(jobs) if job.receipt is None), len(jobs)
        )
        candidate = jobs[ordinal] if ordinal < len(jobs) else None
        prior = jobs[ordinal - 1] if ordinal else None
        can_advance = (
            budget.advances_original_waves
            and sends
            and candidate is not None
            and candidate.intent is None
        )
        collect_before_send = action not in ("submit", "retry") and not (
            can_advance and (slots is None or ordinal < slots)
        )
        accepted = jobs[:ordinal]
        predecessors: tuple[OriginalJob, ...] = ()
        if collect_before_send and can_advance:
            assert candidate is not None
            predecessors = _unreused_waves(accepted)
            with owner.repository(read_only=True) as repository:
                _, release = _available_wave_release(
                    repository, seal, predecessors, candidate.claim
                )
            collect_before_send = release is None
        eligible_shards = {job.shard.shard_id for job in predecessors}
        outstanding_requests = outstanding_jobs = 0
        for job in accepted:
            assert job.intent is not None and job.receipt is not None
            with owner.repository(read_only=True) as repository:
                if read_batch_dispatch(repository, job.intent).approval != approval:
                    raise IntegrityError(
                        "Managed Anthropic original wave approval changed."
                    )
            adapter.decode_receipt(canonical_bytes(job.receipt), job.intent)
            capacity_poll = processing_limited and can_advance
            if collect_before_send or capacity_poll:
                await collect_anthropic_original(
                    owner,
                    budget,
                    prepared,
                    manifest,
                    adapter,
                    job.shard,
                    job.receipt,
                    collect=not capacity_poll
                    and action in ("collect", "resume", "wait"),
                    bind_responses=job.scope.bind_responses
                    or manifest.native_comparative,
                )
                if job.shard.shard_id in eligible_shards:
                    with owner.repository(read_only=True) as repository:
                        collect_before_send = (
                            _wave_release(repository, seal, job) is None
                        )
            if processing_limited:
                with owner.repository(read_only=True) as repository:
                    status = latest(
                        repository,
                        run_id,
                        "status",
                        job.receipt.instance_id,
                        AnthropicBatchStatusV1,
                        require_retained=True,
                    )
                if status is None or status.provider_state != "ended":
                    outstanding_requests += (
                        job.shard.member_count
                        if status is None
                        else status.counts.processing
                    )
                    outstanding_jobs += 1
        if retry_command is not None and candidate is not None:
            raise LifecycleError(
                "validation",
                "Collect and verify all original Anthropic Batch jobs before retrying",
            )
        managed_retry = (
            partition.envelope_version == 2
            and partition.original_admission == "provider_capacity"
        )
        if (
            candidate is None
            and not budget.original_jobs_only
            and (action != "submit" or managed_retry)
        ):
            advancing_retry = managed_retry and (
                action in ("submit", "resume") or budget.advances_original_waves
            )
            saved = None
            if retry_command is None and advancing_retry:
                with owner.repository(read_only=True) as repository:
                    active = read_active_selection(repository, manifest)
                    if active is not None and not stopped(repository, run_id):
                        saved = RetryCommand(
                            retry_id=active.operation_id,
                            bundle_id=active.bundle_id,
                            request_uids=active.uids,
                            create_proof_sha256=active.create_proof_sha256,
                            automatic=active.automatic,
                            concurrent_partitions=active.concurrent_partitions,
                        )
                if saved is None and manifest.execution.automatic_retry:
                    saved = _automatic_retry_command(
                        owner, manifest, budget, seal, jobs, scope, account, adapter
                    )
            if action != "submit" or saved is not None:
                child = await drive_managed_anthropic_retry(
                    "resume" if saved is not None and action == "submit" else action,
                    owner,
                    budget,
                    prepared,
                    manifest,
                    adapter,
                    scope,
                    account,
                    approval,
                    retry_command or saved,
                    fault,
                )
            else:
                child = None
            if retry_command is not None:
                return child
        if budget.scheduled is not None:
            budget.scheduled.pending = candidate is not None
        if (
            not sends
            or candidate is None
            or candidate.intent is not None
            or (action == "submit" and slots is not None and ordinal != 0)
        ):
            return prior.receipt if prior is not None else None

        async def submit_next(
            candidate: OriginalJob, introduced: bool
        ) -> BatchOperationReceiptV1 | None:
            with (
                owner.repository() as repository,
                repository.execution_transaction(run_id, owner.owner.token),
            ):
                predecessor = None
                release = None
                if slots is not None and candidate.shard.ordinal >= slots:
                    predecessor, release = _available_wave_release(
                        repository, seal, predecessors, candidate.claim
                    )
                    if release is None:
                        return prior.receipt if prior is not None else None
                if (
                    stopped(repository, run_id)
                    or _direct_store_identity(repository) != store
                ):
                    raise IntegrityError(
                        "Managed Anthropic wave lost its original authority."
                    )
                if introduced:
                    if _account(repository, run_id) is not None:
                        raise IntegrityError(
                            "Managed Anthropic wave already has an original account."
                        )
                    fact(
                        repository,
                        run_id,
                        owner.owner.token,
                        "cursor",
                        _ACCOUNT,
                        account,
                    )
                    register_batch_approval(repository, approval)
                elif _account(repository, run_id) != account:
                    raise IntegrityError("Managed Anthropic wave account changed.")
                claim = OriginalWaveClaim(
                    source_manifest_sha256=seal,
                    shard_id=candidate.shard.shard_id,
                    account_sha256=bytes_digest(canonical_bytes(account)),
                    requests=candidate.shard.member_count,
                    previous_release=release,
                )
                entity = _CLAIM + candidate.shard.shard_id
                if candidate.claim is None:
                    fact(repository, run_id, owner.owner.token, "cursor", entity, claim)
                elif candidate.claim != claim:
                    raise IntegrityError("Managed Anthropic wave claim changed.")
            sender = BatchCredentialSenderV1(
                owner_token=owner.owner.token,
                nonce=nonce,
                key_mac=mac,
                shard_id=candidate.shard.shard_id if slots is None else None,
            )

            def bind(
                repository: AuthorityRepository, intent: BatchOperationIntentV1
            ) -> None:
                if (
                    _account(repository, run_id) != account
                    or _owned_fact(repository, run_id, entity, OriginalWaveClaim)
                    != claim
                    or (
                        predecessor is not None
                        and _wave_release(repository, seal, predecessor) != release
                    )
                ):
                    raise IntegrityError(
                        "Managed Anthropic wave release changed before dispatch."
                    )
                fact(
                    repository,
                    run_id,
                    owner.owner.token,
                    "cursor",
                    _SENDER + intent.shard_id,
                    sender,
                )
                if slots is None:
                    reserve_processing(
                        repository,
                        intent,
                        provider="anthropic",
                        key=adapter._key,
                        model=candidate.shard.context.model,
                        demand=candidate.shard.member_count,
                        capacity=capacity,
                        job_limit=partition.processing_job_limit,
                    )

            result = await _send(
                owner,
                budget,
                prepared,
                adapter,
                candidate.shard,
                candidate.scope,
                approval,
                sender,
                bind,
                fault,
            )
            if result is not None and budget.scheduled is not None:
                budget.scheduled.local_progress = True
            return result

        if slots is not None:
            return await submit_next(candidate, introduced)

        # Local calls stay serial while the provider processes accepted jobs
        # concurrently. Do not register a successor once this pass is full.
        result = prior.receipt if prior is not None else None
        for job in jobs[ordinal:]:
            if (
                capacity is not None
                and outstanding_requests + job.shard.member_count > capacity.amount
                or job_limit is not None
                and outstanding_jobs >= job_limit
            ):
                record_capacity_deferral(owner, job.shard.shard_id)
                break
            minimum = budget.payload_steps(job.shard.input.byte_length) + 5
            if (
                budget.options.max_io_steps - budget.steps < minimum
                and result is not None
            ):
                break
            try:
                receipt = await submit_next(job, introduced)
            except ProcessingCapacityBusy:
                record_capacity_deferral(owner, job.shard.shard_id)
                break
            except BatchEvidenceWithheld:
                with owner.repository(read_only=True) as repository:
                    if not unresolved_provider_pressure(
                        repository, run_id, shard_id=job.shard.shard_id
                    ):
                        raise
                break
            if receipt is None or receipt.outcome != "accepted":
                break
            introduced = False
            result = receipt
            outstanding_requests += job.shard.member_count
            outstanding_jobs += 1
        else:
            if budget.scheduled is not None:
                budget.scheduled.pending = False
        if can_advance:
            for job in accepted:
                assert job.receipt is not None
                await collect_anthropic_original(
                    owner,
                    budget,
                    prepared,
                    manifest,
                    adapter,
                    job.shard,
                    job.receipt,
                    collect=True,
                    bind_responses=job.scope.bind_responses
                    or manifest.native_comparative,
                    reuse_status=processing_limited,
                )
        return result
    finally:
        await budget.close_reader(adapter)


def _unreused_waves(accepted: tuple[OriginalJob, ...]) -> tuple[OriginalJob, ...]:
    used = {
        job.claim.previous_release.create_sha256
        for job in accepted
        if job.claim is not None and job.claim.previous_release is not None
    }
    eligible: list[OriginalJob] = []
    for job in accepted:
        assert job.receipt is not None
        if bytes_digest(canonical_bytes(job.receipt)) not in used:
            eligible.append(job)
    return tuple(eligible)


def _available_wave_release(
    repository: AuthorityRepository,
    seal: str,
    eligible: tuple[OriginalJob, ...],
    claim: OriginalWaveClaim | None,
) -> tuple[OriginalJob | None, ReleasedJob | None]:
    expected = claim.previous_release if claim is not None else None
    for job in eligible:
        assert job.receipt is not None
        if expected is not None and expected.create_sha256 != bytes_digest(
            canonical_bytes(job.receipt)
        ):
            continue
        release = _wave_release(repository, seal, job)
        if release is not None and (expected is None or release == expected):
            return job, release
    if claim is not None:
        raise IntegrityError("Managed Anthropic wave lost its claimed release.")
    return None, None


def _automatic_retry_command(
    owner: ManagedExecutor,
    manifest: ExecutableRunManifestV14,
    budget: InvocationBudget,
    seal: str,
    originals: Sequence[OriginalJob],
    scope: OrdinaryBatchScope,
    account: BatchCredentialSenderV1,
    adapter: AnthropicBatchAdapter,
) -> RetryCommand | None:
    run = owner.run_id
    retry_id = stable_id("anthropic-batch-automatic-retry-v1", run)
    bundle_id = None
    with owner.repository(read_only=True) as repository:
        if stopped(repository, run) or any(
            _wave_release(repository, seal, job) is None for job in originals
        ):
            return None
        plans = read_plans(repository, run)
        for plan in plans:
            if plan.command.retry_id == retry_id:
                if not plan.command.automatic:
                    raise IntegrityError(
                        "Anthropic automatic retry identity conflicts with an explicit selection."
                    )
                return plan.command
        for plan in plans:
            previous = _read_retry_creates(
                repository, plan, account, scope, adapter, seal
            )
            if any(
                create is None
                or create.receipt is None
                or not _predecessor_settled(repository, seal, shard, create.receipt)
                for shard, create in zip(plan.shards, previous, strict=True)
            ):
                return None
            bundle_id = plan.command.bundle_id
    budget.remaining()
    if bundle_id is None:
        bundle_id = export_managed_batch_audit(
            run, owner.root, bundle_id=None
        ).manifest.bundle_id
    with owner.repository(read_only=True) as repository:
        selection, _ = inspect(
            repository, manifest, root=owner.root, scratch=None, bundle_id=bundle_id
        )
        selected = tuple(
            sorted(
                row.request_uid
                for row in selection.requests
                if row.reason == "verified_expiration"
            )
        )
        if not selected:
            return None
    return RetryCommand(
        retry_id=retry_id,
        bundle_id=bundle_id,
        request_uids=selected,
        create_proof_sha256=selection.create_proof_sha256,
        automatic=True,
    )


def _wave_release(
    repository: AuthorityRepository, seal: str, prior: OriginalJob
) -> ReleasedJob | None:
    if prior.receipt is None or not prior.projected:
        return None
    run_id, job = prior.shard.run_id, prior.receipt.instance_id
    source = batch_source_id(seal, prior.shard.shard_id, job)
    ready = latest(
        repository,
        run_id,
        "cursor",
        _READY + job,
        AnthropicBatchReadyV1,
        require_retained=True,
    )
    cursor = latest(
        repository, run_id, "cursor", source, BatchCursorV1, require_retained=True
    )
    if ready is None or cursor is None or not cursor.exhausted:
        return None
    digest = bytes_digest(canonical_bytes(cursor))
    if not repository.connection.execute(
        "SELECT 1 FROM events WHERE run_id=? AND entity_id=? AND new_state=? "
        "AND kind='artifact_registered' AND owner_token IS NOT NULL",
        (run_id, digest, collector_eof_event(ready)),
    ).fetchone():
        raise IntegrityError(
            "Managed Anthropic wave release lacks its collector-owned EOF."
        )
    return ReleasedJob(
        create_sha256=bytes_digest(canonical_bytes(prior.receipt)),
        ready_sha256=bytes_digest(canonical_bytes(ready)),
        cursor_sha256=digest,
    )


@contextmanager
def _sealed_create_body(
    owner: ManagedExecutor,
    adapter: AnthropicBatchAdapter,
    budget: InvocationBudget,
    prepared: PreparedRun,
    shard: AnthropicBatchShardV1,
) -> Generator[BatchCreateBody]:
    prefix, separator, suffix, media = shard_framing(shard.context)
    signature = sha256()
    with (
        storage_write(
            "staging the Anthropic Batch create body",
            owner.root,
            required_bytes=shard.input.byte_length,
        ),
        TemporaryFile("w+b", buffering=0, dir=owner.root) as spool,
    ):

        def append(data: bytes) -> None:
            if spool.write(data) != len(data):
                raise OSError(
                    "Managed Anthropic Batch create body write was incomplete."
                )
            signature.update(data)

        with (
            owner.repository(read_only=True) as repository,
            prepared.use_managed_repository(repository),
        ):
            append(prefix)
            count = 0
            for member in members_for(prepared, shard.shard_id):
                budget.read_ready()
                row = encode_row(
                    member.member_key, reconstruct(prepared, adapter, member)[1]
                )
                adapter._screen_control_evidence(row)
                if count:
                    append(separator)
                append(row)
                count += 1
            append(suffix)
            if (signature.hexdigest(), spool.tell(), media, count) != (
                shard.input.sha256,
                shard.input.byte_length,
                shard.input.media_type,
                shard.member_count,
            ):
                raise IntegrityError(
                    "Managed Anthropic Batch body differs from its sealed input."
                )
        spool.seek(0)
        yield BatchCreateBody(shard.input, spool, count)
