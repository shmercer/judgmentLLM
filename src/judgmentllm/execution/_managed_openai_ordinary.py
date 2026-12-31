"""Ordinary native Responses controls backed by the original managed catalog."""

from __future__ import annotations

import asyncio
import hmac
import secrets
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING

from judgmentllm._auth import _resolve_credentials
from judgmentllm._batch_progress import start_managed_collection
from judgmentllm.batch_models import (
    BatchOperationIntentV1,
    BatchOperationReceiptV1,
    BatchSubmitLimitsV1,
    OpenAIBatchStatusV1,
)
from judgmentllm.config import RunSpecification
from judgmentllm.execution._managed_openai_operations import (
    dispatch_openai_original,
    managed_openai_input,
    read_openai_original_receipt,
)
from judgmentllm.execution._managed_openai_retry import drive_managed_openai_retry
from judgmentllm.execution._managed_openai_sources import (
    collect_openai_sources,
    poll_accepted_openai_job,
)
from judgmentllm.execution._openai_batch_admission import (
    COMPARATIVE_SENDER,
    DIRECT_SENDER,
    ComparativeSender,
    DirectSender,
    _direct_store_identity,
    _operation_rows,
    _ordinary_sender,
    _require_direct_generation,
    _sender_intents,
    _verified_direct_shard,
    has_study_approval,
    requires_study_approval,
)
from judgmentllm.execution._openai_batch_retry_dispatch import OpenAIBatchRetryCommand
from judgmentllm.execution.native_batch import Fault, InvocationBudget
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.openai_batch_transport import require_sdk
from judgmentllm.persistence.authority import ManagedCatalog
from judgmentllm.persistence.authority_batch import (
    ManagedBatchApprovalV1,
    register_batch_approval,
    require_registered_batch_approval,
)
from judgmentllm.persistence.authority_execution import managed_executor
from judgmentllm.persistence.hashing import bytes_digest, canonical_bytes
from judgmentllm.persistence.models import IntegrityError
from judgmentllm.persistence.native_batch import fact, stopped
from judgmentllm.preparation import _load_manifest, _reopen_prepared_run
from judgmentllm.preparation.manifest import ExecutableRunManifestV13
from judgmentllm.providers.openai_batch import OpenAIBatchAdapter

if TYPE_CHECKING:
    from judgmentllm.batch_models import OpenAIBatchShardV1
    from judgmentllm.persistence.authority_execution import ManagedExecutor
    from judgmentllm.persistence.authority_repository import AuthorityRepository
    from judgmentllm.preparation.session import PreparedRun

# pyright: reportPrivateUsage=false


def ordinary_approval(
    repository: AuthorityRepository,
    manifest: ExecutableRunManifestV13,
    seal: str,
    account: ComparativeSender,
) -> ManagedBatchApprovalV1:
    return ManagedBatchApprovalV1(
        run_id=manifest.run_id,
        catalog_generation_sha256=bytes_digest(repository.original_generation),
        manifest_sha256=seal,
        provider=manifest.generation.provider,
        endpoint=manifest.batch_context.endpoint,
        model=manifest.batch_context.model,
        service_id=manifest.batch_context.service_id,
        provider_approval_sha256=bytes_digest(canonical_bytes(account)),
    )


def require_submit_limits(
    manifest: ExecutableRunManifestV13,
    input_bytes: int,
    limits: BatchSubmitLimitsV1 | None,
) -> None:
    if limits is None:
        return
    settings = manifest.generation.settings
    cap = settings.max_output_tokens if settings is not None else None
    if (
        limits.max_members is not None
        and manifest.batch_member_count > limits.max_members
        or limits.max_input_bytes is not None
        and input_bytes > limits.max_input_bytes
        or limits.max_output_tokens is not None
        and (cap is None or cap > limits.max_output_tokens)
    ):
        raise LifecycleError(
            "validation", "OpenAI Responses Batch exceeds its submission limits"
        )


def _credential_mac(
    key: str,
    manifest: ExecutableRunManifestV13,
    seal: str,
    shard_id: str,
    nonce: str,
    store: str | None,
) -> str:
    return hmac.digest(
        key.encode("utf-8"),
        canonical_bytes(
            [
                DIRECT_SENDER if store is not None else COMPARATIVE_SENDER,
                manifest.run_id,
                seal,
                shard_id,
                nonce,
                *([store] if store is not None else []),
            ]
        ),
        "sha256",
    ).hex()


async def run_managed_openai_ordinary(
    action: str,
    root: Path,
    run_id: str,
    budget: InvocationBudget,
    *,
    spec: RunSpecification | None,
    limits: BatchSubmitLimitsV1 | None,
    fault: Fault | None,
    retry_command: OpenAIBatchRetryCommand | None = None,
) -> BatchOperationReceiptV1 | None:
    """Run the ordinary scope with the explicit submit as the existing approval."""
    if action not in ("submit", "poll", "collect", "resume", "wait", "retry") or (
        (retry_command is not None) != (action == "retry")
    ):
        raise LifecycleError(
            "unsupported_capability",
            "Managed OpenAI remote Batch control is unavailable",
        )
    if limits is not None and action != "submit":
        raise LifecycleError(
            "validation", "OpenAI Batch submission limits require submit"
        )
    with (
        managed_executor(ManagedCatalog(root, wait_for_scope=True), run_id) as owner,
        ExitStack() as sources,
    ):
        with owner.snapshot_repository() as repository:
            manifest = _load_manifest(repository, run_id, unsealed=False)
            if (
                not isinstance(manifest, ExecutableRunManifestV13)
                or manifest.batch_context.endpoint != "responses"
                or manifest.staged_partition
                or manifest.cache_policy_version == 3
                and (
                    manifest.ordinary_partition is None
                    or manifest.ordinary_partition.original_admission
                    != "provider_capacity"
                )
                or manifest.execution.cache_policy not in {"off", "explicit"}
                or has_study_approval(repository, run_id, bounded_reads=True)
            ):
                raise LifecycleError(
                    "unsupported_capability",
                    "Managed ordinary OpenAI Batch requires its original Responses scope",
                )

            from judgmentllm.execution._openai_original_waves import (
                _require_control_bounds,
            )

            _require_control_bounds(
                budget, manifest.ordinary_partition, submit=action == "submit"
            )
            if manifest.ordinary_partition is None and manifest.batch_shard_count != 1:
                raise IntegrityError(
                    "Managed ordinary OpenAI Batch lacks its sealed wave plan."
                )
            start_managed_collection(repository, run_id)
            adapter = OpenAIBatchAdapter(manifest.batch_context, budget=budget)
            prepared = sources.enter_context(
                _reopen_prepared_run(
                    repository,
                    run_id,
                    scope=None,
                    spec=spec,
                    owner_token=owner.owner.token,
                    capability_resolver=adapter.capabilities,
                    indexed_openai_batch=manifest.ordinary_partition is not None
                    and manifest.ordinary_partition.envelope_version == 3,
                )
            )
            if not requires_study_approval(manifest, prepared.spec):
                raise LifecycleError(
                    "unsupported_capability",
                    "Managed ordinary OpenAI Batch requires its sealed native Responses settings",
                )
            if not manifest.native_comparative:
                _require_direct_generation(manifest)
            prepared.detach_managed_sources()
        try:
            require_sdk()
            if manifest.ordinary_partition is not None:
                from judgmentllm.execution._managed_openai_waves import (
                    run_managed_openai_waves,
                )

                return await run_managed_openai_waves(
                    action,
                    owner,
                    budget,
                    adapter,
                    prepared,
                    manifest,
                    limits=limits,
                    fault=fault,
                    retry_command=retry_command,
                )
            return await _drive_direct(
                action,
                owner,
                budget,
                adapter,
                prepared,
                manifest,
                limits=limits,
                fault=fault,
                retry_command=retry_command,
            )
        finally:
            await budget.close_reader(adapter)


async def _drive_direct(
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
    with owner.repository(read_only=True) as repository:
        shard = _verified_direct_shard(repository, manifest, bounded_reads=True)
        require_submit_limits(manifest, shard.input.byte_length, limits)
        store = (
            None if manifest.native_comparative else _direct_store_identity(repository)
        )
        sender = _ordinary_sender(repository, run_id, store, bounded_reads=True)
        intents = _sender_intents(
            repository,
            seal,
            shard,
            sender.owner_token if sender else None,
            _operation_rows(repository, run_id, original_shard=shard.shard_id),
            bounded_reads=True,
        )
        if sender is None and (action != "submit" or stopped(repository, run_id)):
            if retry_command is not None:
                raise LifecycleError(
                    "validation",
                    "OpenAI Batch retry requires its original accepted create receipt",
                )
            return None
        if (
            sender is None
            and repository.connection.execute(
                "SELECT 1 FROM submissions WHERE run_id=? "
                "UNION ALL SELECT 1 FROM batches WHERE run_id=? AND remote_id IS NOT NULL LIMIT 1",
                (run_id, run_id),
            ).fetchone()
        ):
            raise IntegrityError("Managed OpenAI job lacks its original sender.")
        generation = bytes_digest(repository.original_generation)
        original = (
            ordinary_approval(repository, manifest, seal, sender)
            if sender is not None
            else None
        )
        if original is not None:
            require_registered_batch_approval(repository, original)
    known = None
    if original is not None:
        known = await collect_original(
            "submit",
            owner,
            budget,
            adapter,
            prepared,
            manifest,
            shard,
            original,
            intents,
        )
        if known is None or action == "submit":
            if retry_command is not None:
                raise LifecycleError(
                    "validation",
                    "OpenAI Batch retry requires its original accepted create receipt",
                )
            return known
    budget.remaining()
    key = _resolve_credentials("openai")._api_key()
    nonce = sender.nonce if sender is not None else secrets.token_hex(32)
    verifier = _credential_mac(key, manifest, seal, shard.shard_id, nonce, store)
    if sender is not None and not hmac.compare_digest(sender.key_mac, verifier):
        raise LifecycleError(
            "validation", "OpenAI Batch requires its original credential"
        )
    account = sender or (
        ComparativeSender(owner_token=owner.owner.token, nonce=nonce, key_mac=verifier)
        if store is None
        else DirectSender(
            owner_token=owner.owner.token,
            nonce=nonce,
            key_mac=verifier,
            store_sha256=store,
        )
    )
    with owner.repository(read_only=True) as repository:
        approval = ordinary_approval(repository, manifest, seal, account)
        if approval.catalog_generation_sha256 != generation:
            raise IntegrityError("Managed OpenAI Batch changed its original catalog.")
        if sender is not None:
            require_registered_batch_approval(repository, approval)
    adapter.bind_key(key)

    if sender is None:
        entity = DIRECT_SENDER if store is not None else COMPARATIVE_SENDER

        def bind(
            repository: AuthorityRepository, intent: BatchOperationIntentV1
        ) -> None:
            current = _ordinary_sender(repository, run_id, store, bounded_reads=True)
            if current is None and intent.kind == "upload":
                fact(repository, run_id, owner.owner.token, "cursor", entity, account)
                register_batch_approval(repository, approval)
            elif current != account:
                raise IntegrityError(
                    "Managed ordinary OpenAI Batch changed its original sender."
                )

        minimum = budget.payload_steps(shard.input.byte_length) + 8
        if budget.options.max_io_steps - budget.steps < minimum:
            raise LifecycleError(
                "validation",
                f"OpenAI Responses Batch submit needs at least {minimum} I/O steps",
            )
        with managed_openai_input(owner, adapter, budget, prepared, shard) as upload:
            accepted = await dispatch_openai_original(
                owner,
                adapter,
                budget,
                shard,
                approval,
                upload,
                bind=bind,
                fault=fault,
            )
        if accepted is None or accepted.outcome != "accepted":
            return None
        return await dispatch_openai_original(
            owner,
            adapter,
            budget,
            shard,
            approval,
            accepted,
            bind=bind,
            fault=fault,
        )

    assert original is not None and known is not None
    if action != "retry":
        await collect_original(
            action, owner, budget, adapter, prepared, manifest, shard, approval, intents
        )
    if budget.original_jobs_only:
        return known
    result = await drive_managed_openai_retry(
        action,
        owner,
        budget,
        adapter,
        prepared,
        manifest,
        approval,
        ((shard, known),),
        retry_command,
        fault,
    )
    return result if retry_command is not None else known


async def collect_original(
    action: str,
    owner: ManagedExecutor,
    budget: InvocationBudget,
    adapter: OpenAIBatchAdapter,
    prepared: PreparedRun,
    manifest: ExecutableRunManifestV13,
    shard: OpenAIBatchShardV1,
    approval: ManagedBatchApprovalV1,
    intents: list[BatchOperationIntentV1] | tuple[BatchOperationIntentV1, ...],
    *,
    prefetched: OpenAIBatchStatusV1 | None = None,
) -> BatchOperationReceiptV1 | None:
    accepted_upload = None
    for intent in intents:
        result = read_openai_original_receipt(owner, adapter, intent, approval)
        if result is None or result.outcome != "accepted":
            return None
        if intent.kind == "upload":
            accepted_upload = result
            continue
        if (
            accepted_upload is None
            or intent.remote_id != accepted_upload.remote_id
            or bytes_digest(
                adapter.create_payload(prepared.manifest_sha256, shard, accepted_upload)
            )
            != intent.payload_sha256
        ):
            raise IntegrityError(
                "Managed OpenAI Batch create differs from its original upload."
            )
        if action != "submit":
            polls = (
                budget.options.max_polls
                if action == "wait" and budget.scheduled is None
                else 1
            )
            status = prefetched or await poll_accepted_openai_job(
                owner, adapter, budget, intent, result
            )
            for _ in range(1, polls):
                if status.state != "running":
                    break
                await budget.call(
                    lambda: asyncio.sleep(budget.options.poll_interval_seconds)
                )
                status = await poll_accepted_openai_job(
                    owner, adapter, budget, intent, result
                )
            if action in ("collect", "resume", "wait"):
                await collect_openai_sources(
                    owner,
                    adapter,
                    budget,
                    manifest,
                    prepared.spec,
                    shard,
                    result,
                    status,
                    prepared,
                )
        return result
    return None
