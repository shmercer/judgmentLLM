"""Original Responses waves advanced only by an explicit managed control."""

from __future__ import annotations

import hmac
import secrets
from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING

from judgmentllm._auth import _resolve_credentials
from judgmentllm.batch_models import (
    OPENAI_BATCH_ROLES,
    BatchCursorV1,
    BatchMemberReceiptV1,
    BatchOperationIntentV1,
    BatchOperationReceiptV1,
    BatchSubmitLimitsV1,
    OpenAIBatchReadyV1,
    OpenAIBatchShardV1,
    OpenAIBatchStatusV1,
)
from judgmentllm.execution._batch_processing import (
    ProcessingCapacityBusy,
    openai_processing_capacity,
    record_capacity_deferral,
    require_processing_room,
    reserve_processing,
    unresolved_provider_pressure,
)
from judgmentllm.execution._managed_openai_operations import (
    dispatch_openai_original,
    managed_openai_input,
    record_openai_pressure,
)
from judgmentllm.execution._managed_openai_ordinary import (
    collect_original,
    ordinary_approval,
    require_submit_limits,
)
from judgmentllm.execution._managed_openai_retry import drive_managed_openai_retry
from judgmentllm.execution._openai_batch_admission import (
    DirectSender,
    _direct_store_identity,
)
from judgmentllm.execution._openai_batch_retry_dispatch import (
    OpenAIBatchRetryCommand,
    RegisteredRetryPreparation,
    read_plan,
    retry_jobs,
    retry_journal,
)
from judgmentllm.execution._openai_batch_wave import require_collector_eof
from judgmentllm.execution._openai_original_waves import (
    ACCOUNT,
    CLAIM,
    OriginalJob,
    OriginalWaveClaim,
    ReleasedJob,
    _account,
    _digest,
    _key_mac,
    _owned_fact,
    _read_jobs,
)
from judgmentllm.execution.managed_batch_exports import export_managed_batch_audit
from judgmentllm.execution.native_batch import Fault, InvocationBudget
from judgmentllm.execution.native_retry_public import read_active_selection
from judgmentllm.execution.openai_batch import (
    extend_result_prefix,
    result_prefix,
    source_done,
    source_id,
    verify_ready_role,
)
from judgmentllm.execution.openai_batch_retry import select_managed_openai_batch_retry
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.persistence.authority_batch import (
    register_batch_approval,
    require_registered_batch_approval,
)
from judgmentllm.persistence.hashing import canonical_bytes
from judgmentllm.persistence.models import IntegrityError
from judgmentllm.persistence.native_batch import (
    fact,
    latest,
    read_registered_metadata,
    stopped,
)
from judgmentllm.planning import stable_id
from judgmentllm.providers.batch_protocol import BatchEvidenceWithheld

if TYPE_CHECKING:
    from collections.abc import Awaitable

    from judgmentllm.config import BatchProcessingCapacity
    from judgmentllm.persistence.authority_batch import ManagedBatchApprovalV1
    from judgmentllm.persistence.authority_execution import ManagedExecutor
    from judgmentllm.persistence.authority_repository import AuthorityRepository
    from judgmentllm.preparation.manifest import ExecutableRunManifestV13
    from judgmentllm.preparation.session import PreparedRun
    from judgmentllm.providers.openai_batch import OpenAIBatchAdapter

# pyright: reportPrivateUsage=false


async def run_managed_openai_waves(
    action: str,
    owner: ManagedExecutor,
    budget: InvocationBudget,
    adapter: OpenAIBatchAdapter,
    prepared: PreparedRun,
    manifest: ExecutableRunManifestV13,
    *,
    limits: BatchSubmitLimitsV1 | None,
    fault: Fault | None,
    retry_command: OpenAIBatchRetryCommand | None,
) -> BatchOperationReceiptV1 | None:
    run_id, seal = owner.run_id, prepared.manifest_sha256
    advancing = budget.advances_original_waves
    with owner.repository(read_only=True) as repository:
        account = _account(repository, run_id)
        store = _direct_store_identity(repository)
        sends = (action == "submit" or advancing) and not stopped(repository, run_id)
        jobs = tuple(_read_jobs(repository, manifest, seal, account, adapter))
        require_submit_limits(
            manifest, sum(job.shard.input.byte_length for job in jobs), limits
        )
    if not jobs or account is None and not sends:
        if retry_command is not None:
            raise LifecycleError(
                "validation", "OpenAI Batch retry requires its original accepted waves"
            )
        return None
    budget.remaining()
    key = _resolve_credentials("openai")._api_key()
    nonce = account.nonce if account is not None else secrets.token_hex(32)
    verifier = _key_mac(key, run_id, seal, store, nonce)
    if account is not None and not hmac.compare_digest(verifier, account.key_mac):
        raise LifecycleError(
            "validation", "OpenAI Batch waves require their original credential"
        )
    introduced = account is None
    account = account or DirectSender(
        owner_token=owner.owner.token, store_sha256=store, nonce=nonce, key_mac=verifier
    )
    with owner.repository(read_only=True) as repository:
        approval = ordinary_approval(repository, manifest, seal, account)
        if not introduced:
            require_registered_batch_approval(repository, approval)
    adapter.bind_key(key)
    # As in the historical wave controller, a missing upload ACK cannot be
    # promoted to a wave create by the Files listing.
    adapter.reconcile_uploads = False
    partition = manifest.ordinary_partition
    assert partition is not None
    capacity = openai_processing_capacity(manifest.execution.batch_capacity, partition)

    async def submit(
        candidate: OriginalJob, release: ReleasedJob | None
    ) -> BatchOperationReceiptV1 | None:
        nonlocal introduced
        result = await _submit_original_wave(
            owner,
            budget,
            adapter,
            prepared,
            candidate,
            approval,
            account,
            store,
            release,
            introduced=introduced,
            processing_key=key if partition.original_admission is not None else None,
            capacity=capacity,
            fault=fault,
        )
        introduced = False
        return result

    if partition.original_admission == "provider_capacity":
        adapter.publish_diagnostic = partial(record_openai_pressure, owner)
        return await _drive_provider_capacity(
            action,
            owner,
            budget,
            adapter,
            prepared,
            manifest,
            jobs,
            approval,
            sends=sends,
            queue_budget=capacity.amount
            if capacity is not None
            else partition.queue_budget,
            submit=submit,
            retry_command=retry_command,
            fault=fault,
        )

    accepted = None
    originals: list[tuple[OpenAIBatchShardV1, BatchOperationReceiptV1]] = []
    prior = None
    candidate = None
    for job in jobs:
        if job.create is not None:
            accepted = await collect_original(
                "submit" if action == "retry" else action,
                owner,
                budget,
                adapter,
                prepared,
                manifest,
                job.shard,
                approval,
                job.intents,
            )
            if accepted is not None:
                prior = (job, accepted)
                originals.append((job.shard, accepted))
                continue
        candidate = job
        break

    if budget.scheduled is not None:
        budget.scheduled.pending = candidate is not None
    if retry_command is not None and candidate is not None:
        raise LifecycleError(
            "validation",
            "Collect and verify all original OpenAI Batch waves before retrying",
        )
    if candidate is None and action != "submit" and not budget.original_jobs_only:
        result = await drive_managed_openai_retry(
            action,
            owner,
            budget,
            adapter,
            prepared,
            manifest,
            approval,
            tuple(originals),
            retry_command,
            fault,
        )
        if retry_command is not None:
            return result
    if (
        not sends
        or candidate is None
        or candidate.intents
        and (len(candidate.intents) != 1 or candidate.upload is None)
    ):
        return accepted
    release = None
    if prior is not None:
        with owner.repository(read_only=True) as repository:
            release = verified_openai_wave_release(
                repository, manifest, seal, prior[0].shard, prior[1], budget
            )
        if release is None:
            return accepted
    if candidate.shard.ordinal and release is None:
        raise IntegrityError("Managed OpenAI wave lacks its original predecessor.")
    return await submit(candidate, release)


async def _drive_provider_capacity(
    action: str,
    owner: ManagedExecutor,
    budget: InvocationBudget,
    adapter: OpenAIBatchAdapter,
    prepared: PreparedRun,
    manifest: ExecutableRunManifestV13,
    jobs: tuple[OriginalJob, ...],
    approval: ManagedBatchApprovalV1,
    *,
    sends: bool,
    queue_budget: int | None,
    submit: Callable[
        [OriginalJob, ReleasedJob | None], Awaitable[BatchOperationReceiptV1 | None]
    ],
    retry_command: OpenAIBatchRetryCommand | None,
    fault: Fault | None,
) -> BatchOperationReceiptV1 | None:
    accepted_jobs = [job for job in jobs if job.create is not None]
    pending = jobs[len(accepted_jobs) :]
    if retry_command is not None and pending:
        raise LifecycleError(
            "validation",
            "Collect and verify all original OpenAI Batch waves before retrying",
        )
    accepted = accepted_jobs[-1].create if accepted_jobs else None
    reserved = 0
    prefetched: dict[str, OpenAIBatchStatusV1] = {}
    if sends and queue_budget is not None and pending:
        for job in accepted_jobs:
            if action != "submit":
                await collect_original(
                    "poll",
                    owner,
                    budget,
                    adapter,
                    prepared,
                    manifest,
                    job.shard,
                    approval,
                    job.intents,
                )
            receipt = job.create
            assert receipt is not None and job.estimated_input_tokens is not None
            with owner.repository(read_only=True) as repository:
                status = latest(
                    repository,
                    owner.run_id,
                    "status",
                    receipt.instance_id,
                    OpenAIBatchStatusV1,
                    require_retained=True,
                )
            if status is not None and status.remote_id != receipt.remote_id:
                raise IntegrityError(
                    "OpenAI processing status differs from its original job"
                )
            if status is not None and action != "submit":
                prefetched[job.shard.shard_id] = status
            if status is None or status.state == "running":
                reserved += job.estimated_input_tokens
    if sends:
        for job in pending:
            estimate = job.estimated_input_tokens
            assert estimate is not None
            if job.intents and (len(job.intents) != 1 or job.upload is None):
                break
            if queue_budget is not None and reserved + estimate > queue_budget:
                record_capacity_deferral(owner, job.shard.shard_id)
                break
            minimum = budget.payload_steps(job.shard.input.byte_length) + 8
            if budget.options.max_io_steps - budget.steps < minimum:
                break
            with owner.repository(read_only=True) as repository:
                if stopped(repository, owner.run_id):
                    break
            try:
                result = await submit(job, None)
            except ProcessingCapacityBusy:
                record_capacity_deferral(owner, job.shard.shard_id)
                break
            except BatchEvidenceWithheld:
                with owner.repository(read_only=True) as repository:
                    if not unresolved_provider_pressure(
                        repository, owner.run_id, shard_id=job.shard.shard_id
                    ):
                        raise
                break
            if result is None or result.outcome != "accepted":
                break
            accepted = result
            reserved += estimate
            pending = pending[1:]
    if budget.scheduled is not None:
        budget.scheduled.pending = bool(pending)
    managed_retry = (
        manifest.ordinary_partition is not None
        and manifest.ordinary_partition.envelope_version == 3
    )
    if action != "submit" or managed_retry:
        originals: list[tuple[OpenAIBatchShardV1, BatchOperationReceiptV1]] = []
        for job in accepted_jobs:
            receipt = await collect_original(
                "submit" if action == "retry" else action,
                owner,
                budget,
                adapter,
                prepared,
                manifest,
                job.shard,
                approval,
                job.intents,
                prefetched=prefetched.get(job.shard.shard_id),
            )
            if receipt is not None:
                originals.append((job.shard, receipt))
        if len(originals) == len(jobs) and not budget.original_jobs_only:
            advancing_retry = managed_retry and (
                action in ("submit", "resume") or budget.advances_original_waves
            )
            saved = None
            if retry_command is None and advancing_retry:
                with owner.repository(read_only=True) as repository:
                    active = read_active_selection(repository, manifest)
                    if active is not None and not stopped(repository, owner.run_id):
                        saved = OpenAIBatchRetryCommand(
                            retry_id=active.operation_id,
                            bundle_id=active.bundle_id,
                            request_uids=active.uids,
                            automatic=active.automatic,
                            concurrent_partitions=active.concurrent_partitions,
                        )
                if saved is None and manifest.execution.automatic_retry:
                    saved = _automatic_retry_command(
                        owner, manifest, budget, tuple(originals)
                    )
            if action != "submit" or saved is not None:
                result = await drive_managed_openai_retry(
                    "resume" if saved is not None and action == "submit" else action,
                    owner,
                    budget,
                    adapter,
                    prepared,
                    manifest,
                    approval,
                    tuple(originals),
                    retry_command or saved,
                    fault,
                )
            else:
                result = None
            if retry_command is not None:
                return result
    return accepted


def _automatic_retry_command(
    owner: ManagedExecutor,
    manifest: ExecutableRunManifestV13,
    budget: InvocationBudget,
    originals: tuple[tuple[OpenAIBatchShardV1, BatchOperationReceiptV1], ...],
) -> OpenAIBatchRetryCommand | None:
    run = owner.run_id
    retry_id = stable_id("openai-batch-automatic-retry-v1", run)
    bundle_id = None
    with owner.repository(read_only=True) as repository:
        if stopped(repository, run):
            return None
        seal = repository.get_manifest(run).artifact.sha256
        if any(
            verified_openai_wave_release(
                repository, manifest, seal, shard, receipt, budget
            )
            is None
            for shard, receipt in originals
        ):
            return None
        prior = read_plan(repository, run, retry_id)
        if prior is not None:
            if not prior.command.automatic:
                raise IntegrityError(
                    "OpenAI automatic retry identity conflicts with an explicit selection."
                )
            return prior.command
        for (existing,) in repository.connection.execute(
            "SELECT operation_id FROM retry_operations WHERE run_id=? ORDER BY rowid",
            (run,),
        ):
            explicit = read_plan(repository, run, existing)
            if explicit is None:
                raise IntegrityError("OpenAI retry has no registered plan.")
            child_jobs = retry_jobs(explicit)
            if not child_jobs or (
                isinstance(explicit, RegisteredRetryPreparation)
                and not explicit.complete
            ):
                return None
            for child in child_jobs:
                intents = retry_journal(repository, child)
                if len(intents) != 2:
                    return None
                created = latest(
                    repository,
                    run,
                    "operation",
                    intents[-1].instance_id,
                    BatchOperationReceiptV1,
                    require_retained=True,
                )
                if (
                    created is None
                    or created.outcome != "accepted"
                    or (
                        verified_openai_wave_release(
                            repository, manifest, seal, child.shard, created, budget
                        )
                        is None
                    )
                ):
                    return None
            bundle_id = explicit.command.bundle_id
    budget.remaining()
    if bundle_id is None:
        bundle_id = export_managed_batch_audit(
            run, owner.root, bundle_id=None
        ).manifest.bundle_id
    with owner.repository(read_only=True) as repository:
        selection = select_managed_openai_batch_retry(
            repository, run, bundle_id=bundle_id, request_uids=None
        )
        if not selection.candidates:
            return None
    return OpenAIBatchRetryCommand(
        retry_id=retry_id, bundle_id=bundle_id, request_uids=None, automatic=True
    )


async def _submit_original_wave(
    owner: ManagedExecutor,
    budget: InvocationBudget,
    adapter: OpenAIBatchAdapter,
    prepared: PreparedRun,
    candidate: OriginalJob,
    approval: ManagedBatchApprovalV1,
    account: DirectSender,
    store: str,
    release: ReleasedJob | None,
    *,
    introduced: bool,
    processing_key: str | None,
    capacity: BatchProcessingCapacity | None,
    fault: Fault | None,
) -> BatchOperationReceiptV1 | None:
    run_id, seal = owner.run_id, prepared.manifest_sha256
    estimate = candidate.estimated_input_tokens
    if estimate is None:
        raise IntegrityError("Managed OpenAI wave lacks its sealed capacity estimate.")
    expected = OriginalWaveClaim(
        source_manifest_sha256=seal,
        shard_id=candidate.shard.shard_id,
        account_sha256=_digest(account),
        previous_release=release,
        estimated_input_tokens=estimate,
    )
    entity = CLAIM + candidate.shard.shard_id
    if candidate.claim is not None and candidate.claim != expected:
        raise IntegrityError("Managed OpenAI wave differs from its reserved plan.")
    minimum = budget.payload_steps(candidate.shard.input.byte_length) + 8
    if budget.options.max_io_steps - budget.steps < minimum:
        raise LifecycleError(
            "validation", "OpenAI Batch needs more I/O steps to dispatch its wave"
        )
    with (
        owner.repository() as repository,
        repository.execution_transaction(run_id, owner.owner.token),
    ):
        if stopped(repository, run_id) or _direct_store_identity(repository) != store:
            raise IntegrityError("Managed OpenAI wave lost its original authority.")
        if processing_key is not None:
            require_processing_room(
                repository,
                run_id,
                provider="openai",
                key=processing_key,
                model=candidate.shard.context.model,
                demand=estimate,
                capacity=capacity,
                job_limit=None,
            )
        if introduced:
            if _account(repository, run_id) is not None:
                raise IntegrityError("Managed OpenAI wave already has an account.")
            fact(repository, run_id, owner.owner.token, "cursor", ACCOUNT, account)
            register_batch_approval(repository, approval)
        elif _account(repository, run_id) != account:
            raise IntegrityError("Managed OpenAI wave changed its original account.")
        if candidate.claim is None:
            fact(repository, run_id, owner.owner.token, "cursor", entity, expected)

    def bind(repository: AuthorityRepository, intent: BatchOperationIntentV1) -> None:
        if (
            intent.shard_id != expected.shard_id
            or _account(repository, run_id) != account
            or _owned_fact(repository, run_id, entity, OriginalWaveClaim) != expected
        ):
            raise IntegrityError("Managed OpenAI wave changed before dispatch.")
        if intent.kind == "create" and processing_key is not None:
            reserve_processing(
                repository,
                intent,
                provider="openai",
                key=processing_key,
                model=candidate.shard.context.model,
                demand=estimate,
                capacity=capacity,
                job_limit=None,
            )

    uploaded = candidate.upload
    if uploaded is None:
        with managed_openai_input(
            owner, adapter, budget, prepared, candidate.shard
        ) as upload:
            uploaded = await dispatch_openai_original(
                owner,
                adapter,
                budget,
                candidate.shard,
                approval,
                upload,
                bind=bind,
                fault=fault,
                advancing=budget.advances_original_waves,
            )
    if uploaded is None or uploaded.outcome != "accepted":
        return None
    result = await dispatch_openai_original(
        owner,
        adapter,
        budget,
        candidate.shard,
        approval,
        uploaded,
        bind=bind,
        fault=fault,
        advancing=budget.advances_original_waves,
    )
    if result is not None and budget.scheduled is not None:
        budget.scheduled.local_progress = True
    return result


def verified_openai_wave_release(
    repository: AuthorityRepository,
    manifest: ExecutableRunManifestV13,
    seal: str,
    shard: OpenAIBatchShardV1,
    receipt: BatchOperationReceiptV1,
    budget: InvocationBudget,
) -> ReleasedJob | None:
    """Verify exact typed settlement before releasing capacity to a successor."""
    run_id, job_id = manifest.run_id, receipt.instance_id
    status = latest(
        repository, run_id, "status", job_id, OpenAIBatchStatusV1, require_retained=True
    )
    if (
        status is None
        or status.state == "running"
        or status.remote_id != receipt.remote_id
    ):
        return None
    if repository.connection.execute(
        "SELECT 1 FROM batch_facts WHERE run_id=? AND kind='conflict' LIMIT 1",
        (run_id,),
    ).fetchone():
        return None
    events, facts = repository.connection.execute(
        "SELECT (SELECT max(event_seq) FROM events WHERE run_id=?), "
        "(SELECT max(fact_seq) FROM batch_facts WHERE run_id=?)",
        (run_id, run_id),
    ).fetchone()
    cursors: list[str] = []
    count = 0
    for role in OPENAI_BATCH_ROLES:
        name = source_id(seal, shard.shard_id, job_id, role)
        ready = latest(
            repository,
            run_id,
            "cursor",
            "openai-ready:" + name,
            OpenAIBatchReadyV1,
            require_retained=True,
        )
        if ready is None or not source_done(repository, run_id, ready):
            return None
        pinned = OpenAIBatchStatusV1.model_validate_json(
            read_registered_metadata(repository, run_id, ready.status_sha256)
        )
        verify_ready_role(ready, pinned, status, run_id, seal, shard.shard_id, role)
        if status.file_for(role) is None:
            continue
        cursor = latest(
            repository, run_id, "cursor", name, BatchCursorV1, require_retained=True
        )
        if cursor is None or not cursor.exhausted:
            return None
        require_collector_eof(
            repository, cursor, fact_high_water_mark=facts, event_high_water_mark=events
        )
        prefix = result_prefix(name)
        position = 0
        for attempt, digest, encoded in repository.connection.execute(
            "SELECT attempt_id,receipt_sha256,record_json FROM batch_member_receipts "
            "WHERE run_id=? AND submission_id=? AND json_extract(record_json,'$.source_id')=? "
            "ORDER BY CAST(json_extract(record_json,'$.source_position') AS INTEGER)",
            (run_id, job_id, name),
        ):
            budget.read_ready()
            raw = read_registered_metadata(repository, run_id, digest)
            member = BatchMemberReceiptV1.model_validate_json(raw)
            if (
                raw != encoded.encode()
                or canonical_bytes(member) != raw
                or (
                    member.identity.run_id,
                    member.identity.submission_id,
                    member.identity.attempt_id,
                    member.source_id,
                    member.source_position,
                )
                != (run_id, job_id, attempt, name, position)
                or member.retained.relative_path is None
            ):
                raise IntegrityError(
                    "Managed OpenAI wave changed its original member receipt."
                )
            repository.receipt_store(run_id).verify(member.retained)
            tasks = repository.attempt_task_ids(run_id, attempt)
            results = repository.get_results_for_attempt(run_id, attempt)
            if not tasks or tuple(row.task_id for row in results) != tasks:
                return None
            if any(
                (
                    row.attempt_id,
                    row.request_uid,
                    row.manifest_sha256,
                    row.raw_response_path,
                )
                != (
                    attempt,
                    member.identity.request_uid,
                    seal,
                    member.retained.relative_path,
                )
                for row in results
            ):
                raise IntegrityError("Managed OpenAI wave changed its original result.")
            prefix = extend_result_prefix(prefix, position, member.retained.sha256)
            position += 1
        if (position, prefix) != (cursor.position, cursor.prefix_sha256):
            return None
        count += position
        cursors.append(_digest(cursor))
    if count != shard.member_count:
        return None
    return ReleasedJob(
        create_sha256=_digest(receipt),
        terminal_status_sha256=_digest(status),
        exhausted_cursor_sha256s=tuple(cursors),
    )
