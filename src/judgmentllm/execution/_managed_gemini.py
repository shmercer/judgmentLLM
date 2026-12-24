"""Public managed Gemini Developer Batch controls for sealed study partitions."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import Literal

from judgmentllm._batch_progress import start_managed_collection
from judgmentllm._gemini_batch_wire import BatchWireCleanupError, BatchWireError
from judgmentllm.batch_models import (
    GEMINI_BATCH_EXECUTION,
    BatchControlOptionsV1,
    BatchCursorV1,
    BatchShardV1,
    GeminiStudyExecutionShardV1,
    shard_model,
)
from judgmentllm.config import RunSpecification, RunSpecV3
from judgmentllm.execution._batch_processing import (
    ProcessingCapacityBusy,
    ProviderProcessingPressure,
    record_capacity_deferral,
)
from judgmentllm.execution._gemini_batch_retry_evidence import (
    inspect_terminal_candidates,
)
from judgmentllm.execution._gemini_study_release import RELEASE
from judgmentllm.execution._gemini_study_retry import (
    RETRY_PLAN,
    GeminiRetryPlanV1,
    dispatch_shards,
    managed_retry_plan,
    managed_retry_ready,
    managed_retry_selector,
    register_managed_retry,
    retry_shards,
)
from judgmentllm.execution._managed_gemini_operations import ManagedGeminiOperations
from judgmentllm.execution._managed_gemini_results import (
    collect_gemini_study_file,
    fail_gemini_source,
    poll_gemini_job,
    settle_gemini_terminal_job,
)
from judgmentllm.execution.gemini_batch import FAILURE
from judgmentllm.execution.gemini_cache import GeminiCacheCreateLimit
from judgmentllm.execution.managed_batch_exports import export_managed_batch_audit
from judgmentllm.execution.native_batch import (
    BudgetExhausted,
    CollectWaitPass,
    Fault,
    GeminiInvocationBudget,
)
from judgmentllm.execution.native_retry_disposition import (
    GeminiRetrySourceDisputed,
    fence_gemini_retry_cache_limit,
    partition_disposition,
)
from judgmentllm.gemini_batch_models import (
    GeminiBatchCreateReceiptV1,
    GeminiBatchFailureV1,
    GeminiBatchInputV1,
    GeminiBatchJobV1,
    GeminiStudyBatchJobV1,
)
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.persistence.authority import ManagedCatalog
from judgmentllm.persistence.authority_execution import managed_executor
from judgmentllm.persistence.models import IntegrityError
from judgmentllm.persistence.native_batch import latest, rows, stopped
from judgmentllm.planning import stable_id
from judgmentllm.preparation import _load_manifest, _reopen_prepared_run
from judgmentllm.preparation.batch import iter_verified_gemini_study_shards
from judgmentllm.preparation.manifest import ExecutableRunManifestV20
from judgmentllm.preparation.session import PreparedRun
from judgmentllm.providers.gemini_batch import GeminiBatchAdapter

# pyright: reportPrivateUsage=false


async def run_managed_gemini(
    action: str,
    root: Path,
    identifier: str,
    seal: str,
    entered: float,
    *,
    spec: RunSpecification | None,
    options: BatchControlOptionsV1 | None,
    scheduled: CollectWaitPass | None,
    fault: Fault | None,
    retry: tuple[str, str, Sequence[str] | None] | None = None,
    require_first: bool = False,
    essay_scope: bool = False,
) -> tuple[bool, bool]:
    with (
        managed_executor(
            ManagedCatalog(root, wait_for_scope=True), identifier
        ) as owner,
        ExitStack() as cleanup,
    ):
        with owner.snapshot_repository() as repository:
            manifest = _load_manifest(repository, identifier, unsealed=False)
            if not isinstance(manifest, ExecutableRunManifestV20):
                raise LifecycleError(
                    "unsupported_capability",
                    "Managed Gemini Batch requires a qualified provider controller and its configured study seal",
                )
            if retry is not None and manifest.native_batch_retry_version != 1:
                raise LifecycleError(
                    "unsupported_capability",
                    "Managed Gemini selected-member retry is unavailable on this saved seal",
                )
            if repository.get_run(identifier).manifest_sha256 != seal:
                raise LifecycleError(
                    "validation",
                    "Gemini Developer Batch requires its original configured seal",
                )
            start_managed_collection(repository, identifier)
            prepared = cleanup.enter_context(
                _reopen_prepared_run(
                    repository,
                    identifier,
                    scope=GEMINI_BATCH_EXECUTION,
                    spec=spec,
                    gemini_owner_token=owner.owner.token,
                )
            )
            if (
                not isinstance(prepared.spec, RunSpecV3)
                or prepared.spec.prompt.structured_output != "native"
            ):
                raise LifecycleError(
                    "unsupported_capability",
                    "Gemini Developer Batch requires the sealed native JSON Schema settings",
                )
            prepared.detach_managed_sources()
        settings = options or BatchControlOptionsV1()
        context = manifest.batch_context
        defaults = {
            "max_io_steps": 1024
            + context.max_source_bytes // 65_536
            + 4 * context.limits.max_members
        }
        if manifest.original_admission == "provider_capacity":
            defaults.update(
                max_result_rows=max(
                    settings.max_result_rows, context.limits.max_members
                ),
                deadline_seconds=1800 if action in ("submit", "wait") else 30,
            )
            settings = BatchControlOptionsV1.model_validate(
                defaults | settings.model_dump(exclude_unset=True)
            )
        elif "max_io_steps" not in settings.model_fields_set:
            settings = settings.model_copy(update=defaults)
        budget = GeminiInvocationBudget(
            settings, waiting=action == "wait", entered=entered
        )
        if scheduled is not None:
            budget.schedule_pass(scheduled)
        dispatch: Literal["submit", "advance", "retry"] | None = None
        if retry is not None:
            dispatch = "retry"
        elif action == "submit":
            dispatch = "submit"
        elif budget.advances_original_waves:
            dispatch = "advance"
        adapter = GeminiBatchAdapter._developer_live(
            manifest.batch_context, configured=True
        )
        try:
            ops = ManagedGeminiOperations(
                owner, adapter, budget, manifest, seal, fault, dispatch=dispatch
            )
            if retry is not None:
                return await _drive_retry(
                    action,
                    ops,
                    prepared,
                    manifest,
                    scheduled,
                    retry,
                    require_first=require_first,
                    essay_scope=essay_scope,
                )
            if manifest.original_admission == "provider_capacity":
                pending, failed = await _drive_provider_capacity(
                    action, ops, prepared, manifest, scheduled
                )
                if (
                    manifest.native_batch_retry_version == 1
                    and (
                        action in ("submit", "resume") or budget.advances_original_waves
                    )
                    and not pending
                    and not failed
                ):
                    advanced = await _advance_managed_retry(
                        action, ops, prepared, manifest, scheduled
                    )
                    if advanced is not None:
                        return advanced
                if action != "submit":
                    child_pending, child_failed = await _collect_retry_jobs(
                        action, ops, prepared, manifest
                    )
                    pending |= child_pending
                    failed |= child_failed
                    if scheduled is not None:
                        scheduled.local_progress |= budget.result_rows > 0
                return pending, failed
            for ordinal in range(manifest.batch_shard_count):
                budget.read_ready()
                with owner.repository(read_only=True) as repository:
                    shard = next(
                        rows(
                            repository,
                            "batch_preparations",
                            identifier,
                            shard_model(manifest.batch_context),
                            after=ordinal - 1,
                            through=ordinal,
                        )
                    )
                uploaded, receipt, uncertain = ops.original(shard)
                if uncertain:
                    return True, False
                if receipt is None:
                    if dispatch is None:
                        return False, False
                    with owner.repository(read_only=True) as repository:
                        if stopped(repository, identifier):
                            return False, False
                    await ops.submit(prepared, shard, uploaded)
                    if scheduled is not None:
                        scheduled.local_progress = True
                    return action == "wait", False
                job = receipt.instance_id
                with owner.repository(read_only=True) as repository:
                    if (
                        latest(
                            repository,
                            identifier,
                            "cursor",
                            RELEASE + job,
                            BatchCursorV1,
                            require_retained=True,
                        )
                        is not None
                    ):
                        continue
                    if (
                        latest(
                            repository,
                            identifier,
                            "cursor",
                            FAILURE + job,
                            GeminiBatchFailureV1,
                            require_retained=True,
                        )
                        is not None
                    ):
                        return False, True
                if action == "submit":
                    return False, False
                collected = await _collect_job(action, ops, prepared, shard, receipt)
                if scheduled is not None:
                    scheduled.local_progress |= budget.result_rows > 0
                if collected != "released" or dispatch is None:
                    return collected == "more", collected == "failed"
            return False, False
        except (BudgetExhausted, OSError):
            if scheduled is not None:
                scheduled.interrupted = True
            return True, False
        except BatchWireError as error:
            raise LifecycleError("execution", str(error)) from None
        finally:
            await budget.close_reader(adapter)


def _retry_released(
    ops: ManagedGeminiOperations, receipt: GeminiBatchCreateReceiptV1
) -> bool:
    owner, job = ops.owner, receipt.instance_id
    with owner.repository(read_only=True) as repository:
        release = latest(
            repository,
            owner.run_id,
            "cursor",
            RELEASE + job,
            BatchCursorV1,
            require_retained=True,
        )
        if release is not None:
            if (
                not release.exhausted
                or release.submission_id != job
                or release.position != receipt.member_count
            ):
                raise IntegrityError(
                    "Gemini retry settlement does not match the accepted job"
                )
            return True
        status = latest(
            repository,
            owner.run_id,
            "status",
            job,
            GeminiStudyBatchJobV1,
            require_retained=True,
        )
    return (
        status is not None
        and status.state in ("failed", "cancelled")
        and status.output_file is None
    )


async def _collect_retry_jobs(
    action: str,
    ops: ManagedGeminiOperations,
    prepared: PreparedRun,
    manifest: ExecutableRunManifestV20,
) -> tuple[bool, bool]:
    with ops.owner.repository(read_only=True) as repository:
        shards = tuple(retry_shards(repository, manifest))
    pending = failed = False
    for shard in shards:
        ops.budget.read_ready()
        _, receipt, uncertain = ops.original(shard)
        if uncertain:
            pending = True
        with ops.owner.repository(read_only=True) as repository:
            settled = partition_disposition(repository, shard).closed
        if receipt is not None and not settled:
            state = await _collect_job(
                action, ops, prepared, shard, receipt, repeat_polls=False
            )
            pending |= state in ("more", "withheld")
            if state == "failed":
                with ops.owner.repository(read_only=True) as repository:
                    failed |= not partition_disposition(repository, shard).closed
    return pending, failed


async def _drive_retry(
    action: str,
    ops: ManagedGeminiOperations,
    prepared: PreparedRun,
    manifest: ExecutableRunManifestV20,
    scheduled: CollectWaitPass | None,
    command: tuple[str, str, Sequence[str] | None],
    *,
    require_first: bool,
    automatic: bool = False,
    essay_scope: bool = False,
) -> tuple[bool, bool]:
    owner, budget = ops.owner, ops.budget
    run_id = owner.run_id
    retry_id, bundle_id, selected = command
    with owner.repository(read_only=True) as repository:
        is_stopped = stopped(repository, run_id)
        originals = tuple(iter_verified_gemini_study_shards(repository, manifest))
        plans = tuple(
            GeminiRetryPlanV1.model_validate_json(raw)
            for (raw,) in repository.connection.execute(
                "SELECT record_json FROM batch_facts WHERE run_id=? AND kind='cursor' AND entity_id LIKE ?",
                (run_id, RETRY_PLAN + "%"),
            )
        )
        existing = next((plan for plan in plans if plan.retry_id == retry_id), None)
        shards = (
            ()
            if existing is None
            else tuple(retry_shards(repository, manifest, retry_id=retry_id))
        )
        ready = existing is not None and managed_retry_ready(
            repository, existing, shards
        )
        if existing is not None:
            if essay_scope:
                selected = managed_retry_selector(repository, existing)
                essay_scope = False
            if (
                bundle_id,
                tuple(sorted(selected)) if selected is not None else None,
            ) != (existing.bundle_id, managed_retry_selector(repository, existing)):
                raise LifecycleError(
                    "validation", "Gemini retry ID already binds a different selection"
                )
            automatic = existing.automatic
        if is_stopped and not ready:
            raise LifecycleError("validation", "Gemini Batch retry is stopped")
    if (
        require_first
        and any(not plan.automatic for plan in plans)
        and all(plan.retry_id != retry_id for plan in plans)
    ):
        raise LifecycleError(
            "validation",
            "Use the new action to start a later disjoint retry selection.",
        )
    for original in originals:
        budget.read_ready()
        _, receipt, _ = ops.original(original)
        if receipt is None or not _retry_released(ops, receipt):
            raise LifecycleError(
                "validation", "Gemini Batch retry requires settled original jobs"
            )
    for plan in plans:
        if plan.retry_id == retry_id:
            continue
        with owner.repository(read_only=True) as repository:
            previous = tuple(retry_shards(repository, manifest, retry_id=plan.retry_id))
            if not managed_retry_ready(repository, plan, previous) or any(
                not partition_disposition(repository, shard).closed
                for shard in previous
            ):
                raise LifecycleError(
                    "validation", "Resume the active Gemini Batch retry selection"
                )

    if not ready:
        inspection = inspect_terminal_candidates(
            run_id,
            owner.root,
            bundle_id,
            selected,
            existing_retry=retry_id,
            essay_scope=essay_scope,
            require_all_sources=existing is None and selected is None,
        )
        if essay_scope:
            selected = (
                tuple(candidate.request_uid for candidate in inspection.candidates)
                or None
            )
        with (
            owner.repository() as repository,
            prepared.use_managed_repository(repository),
        ):
            register_managed_retry(
                repository,
                prepared,
                manifest,
                owner.owner.token,
                ops.approval,
                retry_id,
                inspection,
                check=budget.read_ready,
                checkpoint=ops.fault or (lambda _stage, _identity: None),
                requested=selected,
                automatic=automatic,
            )
            shards = tuple(dispatch_shards(repository, manifest, retry_id))
    states: list[
        tuple[
            BatchShardV1,
            GeminiBatchInputV1 | None,
            GeminiBatchCreateReceiptV1 | None,
            bool,
        ]
    ] = []
    active = 0
    pending = failed = False
    for shard in shards:
        budget.read_ready()
        with owner.repository(read_only=True) as repository:
            disposition = partition_disposition(repository, shard)
        if disposition.closed:
            continue
        uploaded, receipt, uncertain = ops.original(shard)
        uncertain |= disposition.state == "uncertain" and receipt is None
        released = receipt is not None and _retry_released(ops, receipt)
        if receipt is not None and not released and action in ("resume", "wait"):
            collected = await _collect_job(
                action, ops, prepared, shard, receipt, repeat_polls=scheduled is None
            )
            with owner.repository(read_only=True) as repository:
                released = partition_disposition(repository, shard).closed
            failed |= collected == "failed" and not released
        if uncertain or (receipt is not None and not released):
            active += 1
            pending = True
        states.append((shard, uploaded, receipt, uncertain))
    if scheduled is not None:
        scheduled.local_progress |= budget.result_rows > 0
    if any(uncertain for _, _, _, uncertain in states):
        return True, failed
    for shard, uploaded, receipt, _ in states:
        if receipt is not None:
            continue
        if active >= 100:
            pending = True
            break
        if budget.options.max_io_steps - budget.steps < (4 if uploaded is None else 2):
            pending = True
            break
        try:
            await ops.submit(prepared, shard, uploaded)
        except GeminiRetrySourceDisputed:
            with owner.repository(read_only=True) as repository:
                pending |= not partition_disposition(repository, shard).closed
            continue
        except GeminiCacheCreateLimit as error:
            if (
                not isinstance(prepared.spec, RunSpecV3)
                or prepared.spec.prompt.gemini_cache_max_creates != error.limit
            ):
                raise IntegrityError(
                    "Gemini retry cache closure differs from the sealed creation limit."
                ) from None
            with owner.repository() as repository:
                fenced = fence_gemini_retry_cache_limit(
                    repository, shard, owner.owner.token, error.limit
                )
            pending |= not fenced
            continue
        except ProcessingCapacityBusy:
            record_capacity_deferral(owner, shard.shard_id)
            pending = True
            break
        except ProviderProcessingPressure:
            pending = True
            break
        active += 1
        pending |= action == "wait"
        if scheduled is not None:
            scheduled.local_progress = True
    return pending, failed


async def _advance_managed_retry(
    action: str,
    ops: ManagedGeminiOperations,
    prepared: PreparedRun,
    manifest: ExecutableRunManifestV20,
    scheduled: CollectWaitPass | None,
) -> tuple[bool, bool] | None:
    owner, budget = ops.owner, ops.budget
    run = owner.run_id
    retry_id = stable_id("native-batch-automatic-retry-v1", run)
    with owner.repository(read_only=True) as repository:
        if stopped(repository, run):
            return None
        prior = managed_retry_plan(repository, run, retry_id)
        active = managed_retry_plan(repository, run)
        if active is not None:
            shards = tuple(retry_shards(repository, manifest, retry_id=active.retry_id))
            pending = not managed_retry_ready(repository, active, shards) or any(
                not partition_disposition(repository, shard).closed for shard in shards
            )
            selected = managed_retry_selector(repository, active) if pending else None
        else:
            pending = False
            selected = None
    if active is not None and pending:
        ops.dispatch = "retry"
        return await _drive_retry(
            "resume" if action == "submit" else action,
            ops,
            prepared,
            manifest,
            scheduled,
            (active.retry_id, active.bundle_id, selected),
            require_first=False,
            automatic=active.automatic,
        )
    if prior is not None or not manifest.execution.automatic_retry:
        return None
    budget.read_ready()
    with owner.repository(read_only=True) as repository:
        originals = tuple(iter_verified_gemini_study_shards(repository, manifest))
    for original in originals:
        _, receipt, _ = ops.original(original)
        if receipt is None or not _retry_released(ops, receipt):
            return None
    inspected = inspect_terminal_candidates(run, owner.root, None, None)
    selected = tuple(
        candidate.request_uid
        for candidate in inspected.candidates
        if candidate.code == 14
    )
    if not selected:
        return None
    bundle_id = export_managed_batch_audit(
        run, owner.root, bundle_id=None
    ).manifest.bundle_id
    ops.dispatch = "retry"
    return await _drive_retry(
        action,
        ops,
        prepared,
        manifest,
        scheduled,
        (retry_id, bundle_id, selected),
        require_first=False,
        automatic=True,
    )


async def _drive_provider_capacity(
    action: str,
    ops: ManagedGeminiOperations,
    prepared: PreparedRun,
    manifest: ExecutableRunManifestV20,
    scheduled: CollectWaitPass | None,
) -> tuple[bool, bool]:
    """Admit original jobs before opening any scientific result source."""
    owner, budget = ops.owner, ops.budget
    capacity = manifest.execution.batch_capacity
    with owner.repository(read_only=True) as repository:
        shards = tuple(iter_verified_gemini_study_shards(repository, manifest))
        sends = ops.dispatch is not None and not stopped(repository, owner.run_id)
    existing: list[
        tuple[BatchShardV1, GeminiBatchCreateReceiptV1, GeminiBatchJobV1 | None]
    ] = []
    pending = False
    active_jobs = active_tokens = 0
    for shard in shards:
        budget.read_ready()
        if not isinstance(shard, GeminiStudyExecutionShardV1):
            raise IntegrityError("Gemini original differs from its study partition")
        demand = shard.estimated_input_tokens
        if capacity is not None and (demand is None or demand > capacity.amount):
            raise IntegrityError("Gemini job exceeds its sealed processing allowance")
        uploaded, receipt, uncertain = ops.original(shard)
        if pending and receipt is not None:
            raise LifecycleError("execution", "Gemini original jobs are out of order")
        if receipt is not None:
            with owner.repository(read_only=True) as repository:
                status: GeminiBatchJobV1 | None = latest(
                    repository,
                    owner.run_id,
                    "status",
                    receipt.instance_id,
                    GeminiStudyBatchJobV1,
                    require_retained=True,
                )
            refreshed = (
                sends
                and action != "submit"
                and (status is None or status.state == "running")
            )
            if refreshed:
                status = await poll_gemini_job(ops, receipt)
            existing.append(
                (shard, receipt, status if refreshed or action == "collect" else None)
            )
            if status is None or status.state == "running":
                active_jobs += 1
                active_tokens += demand or 0
            continue
        if pending or uncertain or not sends:
            pending = True
            continue
        # The Developer Batch API permits at most 100 concurrent jobs per
        # project. Work in other stores and clients remains provider-controlled.
        if active_jobs >= 100 or (
            capacity is not None
            and demand is not None
            and active_tokens + demand > capacity.amount
        ):
            record_capacity_deferral(owner, shard.shard_id)
            pending = True
            continue
        # A new file needs start, finalize and metadata, followed by create.
        if budget.options.max_io_steps - budget.steps < (4 if uploaded is None else 2):
            pending = True
            continue
        with owner.repository(read_only=True) as repository:
            if stopped(repository, owner.run_id):
                pending = True
                continue
        try:
            receipt = await ops.submit(prepared, shard, uploaded)
        except ProcessingCapacityBusy:
            record_capacity_deferral(owner, shard.shard_id)
            pending = True
            continue
        except ProviderProcessingPressure:
            pending = True
            continue
        existing.append((shard, receipt, None))
        active_jobs += 1
        active_tokens += demand or 0
        if scheduled is not None:
            scheduled.local_progress = True

    failed = False
    if action != "submit":
        for shard, receipt, status in existing:
            with owner.repository(read_only=True) as repository:
                if (
                    latest(
                        repository,
                        owner.run_id,
                        "cursor",
                        RELEASE + receipt.instance_id,
                        BatchCursorV1,
                        require_retained=True,
                    )
                    is not None
                ):
                    continue
                if (
                    latest(
                        repository,
                        owner.run_id,
                        "cursor",
                        FAILURE + receipt.instance_id,
                        GeminiBatchFailureV1,
                        require_retained=True,
                    )
                    is not None
                ):
                    failed = True
                    continue
            collected = await _collect_job(
                action,
                ops,
                prepared,
                shard,
                receipt,
                repeat_polls=False,
                prefetched=status,
            )
            pending |= collected == "more"
            failed |= collected == "failed"
        if scheduled is not None:
            scheduled.local_progress |= budget.result_rows > 0
    return pending, failed


async def _collect_job(
    action: str,
    ops: ManagedGeminiOperations,
    prepared: PreparedRun,
    shard: BatchShardV1,
    receipt: GeminiBatchCreateReceiptV1,
    *,
    repeat_polls: bool = True,
    prefetched: GeminiBatchJobV1 | None = None,
) -> Literal["released", "more", "failed", "withheld"]:
    owner, budget, job = ops.owner, ops.budget, receipt.instance_id
    status = prefetched
    if status is None:
        if action == "collect":
            with owner.repository(read_only=True) as repository:
                status = latest(
                    repository,
                    owner.run_id,
                    "status",
                    job,
                    GeminiStudyBatchJobV1,
                    require_retained=True,
                )
            if status is None:
                return "more"
        else:
            status = await poll_gemini_job(ops, receipt)
            if action == "wait" and repeat_polls:
                for _ in range(1, budget.options.max_polls):
                    if status.state != "running":
                        break
                    await budget.uncharged(
                        lambda: asyncio.sleep(budget.options.poll_interval_seconds)
                    )
                    status = await poll_gemini_job(ops, receipt)
    if status.state in ("failed", "cancelled"):
        settle_gemini_terminal_job(ops, receipt, status)
        return "failed"
    if status.state == "running" or action == "poll":
        return "more"
    try:
        return await collect_gemini_study_file(ops, prepared, shard, receipt, status)
    except BatchWireCleanupError:
        raise
    except BatchWireError:
        fail_gemini_source(ops, job)
        return "failed"
