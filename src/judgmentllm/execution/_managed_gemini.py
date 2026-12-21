"""Public managed Gemini Developer Batch controls for sealed study partitions."""

from __future__ import annotations

import asyncio
from contextlib import ExitStack
from pathlib import Path
from typing import Literal

from judgmentllm._gemini_batch_wire import BatchWireCleanupError, BatchWireError
from judgmentllm.batch_models import (
    GEMINI_BATCH_EXECUTION,
    BatchControlOptionsV1,
    BatchCursorV1,
    shard_model,
)
from judgmentllm.config import RunSpecification, RunSpecV3
from judgmentllm.execution._gemini_study_release import RELEASE
from judgmentllm.execution._managed_gemini_operations import ManagedGeminiOperations
from judgmentllm.execution._managed_gemini_results import (
    collect_gemini_study_file,
    fail_gemini_source,
    poll_gemini_job,
    settle_gemini_terminal_job,
)
from judgmentllm.execution.gemini_batch import FAILURE
from judgmentllm.execution.native_batch import (
    BudgetExhausted,
    CollectWaitPass,
    Fault,
    GeminiInvocationBudget,
)
from judgmentllm.gemini_batch_models import (
    GeminiBatchFailureV1,
    GeminiStudyBatchJobV1,
)
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.persistence.authority import ManagedCatalog
from judgmentllm.persistence.authority_execution import managed_executor
from judgmentllm.persistence.native_batch import latest, rows, stopped
from judgmentllm.preparation import _load_manifest, _reopen_prepared_run
from judgmentllm.preparation.manifest import ExecutableRunManifestV20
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
) -> tuple[bool, bool]:
    with (
        managed_executor(
            ManagedCatalog(root, wait_for_scope=True), identifier
        ) as owner,
        ExitStack() as cleanup,
    ):
        with owner.repository(read_only=True) as repository:
            manifest = _load_manifest(repository, identifier, unsealed=False)
            if not isinstance(manifest, ExecutableRunManifestV20):
                raise LifecycleError(
                    "unsupported_capability",
                    "Managed Gemini Batch requires a qualified provider controller and its configured study seal",
                )
            if repository.get_run(identifier).manifest_sha256 != seal:
                raise LifecycleError(
                    "validation",
                    "Gemini Developer Batch requires its original configured seal",
                )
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
        if "max_io_steps" not in settings.model_fields_set:
            context = manifest.batch_context
            settings = settings.model_copy(
                update={
                    "max_io_steps": 1024
                    + context.max_source_bytes // 65_536
                    + 4 * context.limits.max_members
                }
            )
        budget = GeminiInvocationBudget(
            settings, waiting=action == "wait", entered=entered
        )
        if scheduled is not None:
            budget.schedule_pass(scheduled)
        dispatch: Literal["submit", "advance"] | None = None
        if action == "submit":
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
                try:
                    if action == "collect":
                        with owner.repository(read_only=True) as repository:
                            status = latest(
                                repository,
                                identifier,
                                "status",
                                job,
                                GeminiStudyBatchJobV1,
                                require_retained=True,
                            )
                        if status is None:
                            return True, False
                    else:
                        status = await poll_gemini_job(ops, receipt)
                        if action == "wait":
                            for _ in range(1, budget.options.max_polls):
                                if status.state != "running":
                                    break
                                await budget.uncharged(
                                    lambda: asyncio.sleep(
                                        budget.options.poll_interval_seconds
                                    )
                                )
                                status = await poll_gemini_job(ops, receipt)
                    if status.state in ("failed", "cancelled"):
                        settle_gemini_terminal_job(ops, receipt, status)
                        return False, True
                    if status.state == "running" or action == "poll":
                        return True, False
                    collection = await collect_gemini_study_file(
                        ops, prepared, shard, receipt, status
                    )
                    if scheduled is not None:
                        scheduled.local_progress |= budget.result_rows > 0
                    if collection != "released":
                        return collection == "more", False
                    if dispatch is None:
                        return False, False
                except BatchWireCleanupError:
                    raise
                except BatchWireError:
                    fail_gemini_source(ops, job)
                    return False, True
            return False, False
        except (BudgetExhausted, OSError):
            if scheduled is not None:
                scheduled.interrupted = True
            return True, False
        except BatchWireError as error:
            raise LifecycleError("execution", str(error)) from None
        finally:
            await budget.close_reader(adapter)
