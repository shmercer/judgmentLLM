"""Owned upload, create and reconciliation for a sealed OpenAI study job."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from judgmentllm._batch_progress import start_managed_collection
from judgmentllm.batch_models import (
    BatchOperationIntentV1,
    BatchOperationReceiptV1,
)
from judgmentllm.config import RunSpecification
from judgmentllm.execution._managed_openai_sources import (
    StudyMember,
    collect_openai_sources,
    poll_accepted_openai_job,
)
from judgmentllm.execution._openai_batch_admission import (
    SENDER,
    ManagedStudyAdmission,
    StudySender,
    _operation_rows,  # pyright: ignore[reportPrivateUsage]
    _sender_intents,  # pyright: ignore[reportPrivateUsage]
    _verified_direct_shard,  # pyright: ignore[reportPrivateUsage]
    admit_study,
)
from judgmentllm.execution.native_batch import (
    Fault,
    InvocationBudget,
    commit_managed_operation_receipt,
    invoke_managed_batch_operation,
)
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.openai_batch_transport import PreparedOpenAIBatchRequest, require_sdk
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.authority import ManagedCatalog
from judgmentllm.persistence.authority_batch import (
    ManagedBatchDispatchV1,
    read_batch_dispatch,
)
from judgmentllm.persistence.authority_execution import (
    managed_executor,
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
)
from judgmentllm.preparation import (
    _load_manifest,  # pyright: ignore[reportPrivateUsage]
    _reopen_prepared_run,  # pyright: ignore[reportPrivateUsage]
)
from judgmentllm.preparation.batch import members_for, reconstruct
from judgmentllm.preparation.manifest import ExecutableRunManifestV13
from judgmentllm.providers.openai_batch import OpenAIBatchAdapter

if TYPE_CHECKING:
    from judgmentllm.persistence.authority_repository import AuthorityRepository


async def run_managed_openai_study(
    root: Path,
    run_id: str,
    seal: str,
    budget: InvocationBudget,
    *,
    spec: RunSpecification | None = None,
    submitting: bool = False,
    keyring: bool = False,
    poll: bool = False,
    collect: bool = False,
    fault: Fault | None = None,
) -> BatchOperationReceiptV1 | None:
    """Admit an explicit first submit or reconcile only its original operations."""
    catalog = ManagedCatalog(root, wait_for_scope=True)
    with managed_executor(catalog, run_id) as owner:
        with owner.repository() as repository:
            manifest = _load_manifest(repository, run_id, unsealed=False)
            if (
                not isinstance(manifest, ExecutableRunManifestV13)
                or manifest.ordinary_partition is not None
                or manifest.staged_partition
                or manifest.batch_shard_count != 1
                or repository.get_manifest(run_id).artifact.sha256 != seal
            ):
                raise LifecycleError(
                    "validation", "OpenAI study Batch requires its exact V13 seal"
                )
            sender = latest(
                repository, run_id, "cursor", SENDER, StudySender, require_retained=True
            )
            if sender is None and not submitting:
                if _operation_rows(repository, run_id):
                    raise IntegrityError(
                        "Managed OpenAI Batch operation lacks its original sender."
                    )
                return None
            start_managed_collection(repository, run_id)
            require_sdk()
        adapter = OpenAIBatchAdapter(manifest.batch_context, budget=budget)
        try:
            with owner.repository(read_only=True) as repository:
                with _reopen_prepared_run(
                    repository,
                    run_id,
                    scope=None,
                    spec=spec,
                    capability_resolver=adapter.capabilities,
                    owner_token=owner.owner.token,
                ) as prepared:
                    admission = ManagedStudyAdmission(
                        repository,
                        run_id,
                        manifest,
                        seal,
                        prepared,
                        budget,
                        owner.owner.token,
                        adapter,
                    )
                    admit_study(admission, seal, submitting=submitting, keyring=keyring)
                    shard = _verified_direct_shard(
                        repository, manifest, bounded_reads=True
                    )
                    intents = _sender_intents(
                        repository,
                        seal,
                        shard,
                        sender.owner_token if sender else None,
                        _operation_rows(
                            repository, run_id, original_shard=shard.shard_id
                        ),
                        bounded_reads=True,
                    )
                    # This is the single bounded job admitted by the study approval.
                    # Its verified bytes survive the local read scope for transport.
                    upload = admission.shard_payload(shard)
                    original_spec = prepared.spec
                    members: dict[str, StudyMember] = {}
                    if collect:
                        for member in members_for(prepared, shard.shard_id):
                            dependency, wire = reconstruct(prepared, adapter, member)
                            if not isinstance(wire, PreparedOpenAIBatchRequest):
                                raise IntegrityError(
                                    "Managed OpenAI result request differs from its sealed route."
                                )
                            members[member.member_key] = (member, dependency, wire)
            approval = admission.checked_approval
            if approval is None:
                raise IntegrityError(
                    "Managed OpenAI Batch lacks a checked study approval."
                )
            if admission.sender_to_commit is not None:
                new_sender = admission.sender_to_commit
                if approval.expires_at is not None:
                    budget.deadline = min(
                        budget.deadline,
                        asyncio.get_running_loop().time()
                        + (approval.expires_at - datetime.now(UTC)).total_seconds(),
                    )

                def bind_sender(
                    repository: AuthorityRepository, intent: BatchOperationIntentV1
                ) -> None:
                    current = latest(
                        repository,
                        run_id,
                        "cursor",
                        SENDER,
                        StudySender,
                        require_retained=True,
                    )
                    if intent.kind == "upload" and current is None:
                        fact(
                            repository,
                            run_id,
                            owner.owner.token,
                            "cursor",
                            SENDER,
                            new_sender,
                        )
                    elif current != new_sender:
                        raise IntegrityError(
                            "Managed OpenAI Batch differs from its original sender."
                        )
                    if intent.kind == "create":
                        upload_id = semantic_digest(
                            "batch-operation-instance-v1",
                            [
                                semantic_digest(
                                    "batch-logical-operation-v1",
                                    [run_id, shard.shard_id, "upload", None],
                                ),
                                1,
                            ],
                        )
                        original = latest(
                            repository,
                            run_id,
                            "operation",
                            upload_id,
                            BatchOperationReceiptV1,
                            require_retained=True,
                        )
                        if (
                            original is None
                            or original.outcome != "accepted"
                            or original.remote_id != intent.remote_id
                            or bytes_digest(
                                adapter.create_payload(seal, shard, original)
                            )
                            != intent.payload_sha256
                        ):
                            raise IntegrityError(
                                "Managed OpenAI Batch create lacks its checked original upload."
                            )

                async def invoke(
                    kind: str, body: bytes, remote_id: str | None = None
                ) -> BatchOperationReceiptV1 | None:
                    logical = semantic_digest(
                        "batch-logical-operation-v1",
                        [run_id, shard.shard_id, kind, remote_id],
                    )
                    intent = BatchOperationIntentV1.model_validate(
                        dict(
                            run_id=run_id,
                            shard_id=shard.shard_id,
                            logical_id=logical,
                            instance_id=semantic_digest(
                                "batch-operation-instance-v1", [logical, 1]
                            ),
                            sequence=1,
                            kind=kind,
                            service_id=adapter.identity,
                            manifest_sha256=seal,
                            payload_sha256=bytes_digest(body),
                            owner_token=owner.owner.token,
                            remote_id=remote_id,
                        )
                    )
                    if kind == "upload":
                        artifact = shard.input
                        evidence_bytes = 256 * 1024
                    else:
                        artifact = ArtifactStore.hash_only(
                            intent.payload_sha256, len(body), "application/json"
                        )
                        if manifest.capture == "full":
                            with (
                                owner.repository() as repository,
                                repository.transaction(),
                            ):
                                artifact = repository.receipt_store(run_id).put(
                                    body, "application/json"
                                )
                        evidence_bytes = 256 * 1024 + shard.member_count * (
                            16 * shard.context.limits.max_record_bytes + 128 * 1024
                        )
                    return await invoke_managed_batch_operation(
                        owner,
                        adapter,
                        budget,
                        intent,
                        artifact,
                        body,
                        evidence_bytes=evidence_bytes,
                        admission_limit=2**63 - 1,
                        free_space_floor=64 * 1024**2,
                        bind=bind_sender,
                        fault=fault,
                        dispatch=ManagedBatchDispatchV1(
                            approval=approval,
                            action="submit",
                            intent_sha256=bytes_digest(canonical_bytes(intent)),
                        ),
                    )

                accepted = await invoke("upload", upload)
                if accepted is None or accepted.outcome != "accepted":
                    return None
                return await invoke(
                    "create",
                    adapter.create_payload(seal, shard, accepted),
                    accepted.remote_id,
                )

            # A reopened invocation never gets a send permit for the original
            # upload or create, including after positive upload reconciliation.
            adapter.upload_resolver = lambda intent: (
                upload if intent.payload_sha256 == shard.input.sha256 else None
            )
            result = None
            for intent in intents:
                with owner.repository(read_only=True) as repository:
                    dispatch = read_batch_dispatch(repository, intent)
                    if dispatch.approval != approval:
                        raise IntegrityError(
                            "Managed OpenAI Batch differs from its original approval."
                        )
                    receipt = latest(
                        repository,
                        run_id,
                        "operation",
                        intent.instance_id,
                        BatchOperationReceiptV1,
                        require_retained=True,
                    )
                if receipt is None:
                    raw = await budget.call(
                        partial(adapter.reconcile_operation, intent)
                    )
                    if raw is None:
                        return None
                    receipt = adapter.decode_receipt(raw, intent)
                    commit_managed_operation_receipt(owner, adapter, intent, receipt)
                else:
                    adapter.decode_receipt(canonical_bytes(receipt), intent)
                if intent.kind == "create":
                    result = receipt
                    if (poll or collect) and receipt.outcome == "accepted":
                        status = await poll_accepted_openai_job(
                            owner, adapter, budget, intent, receipt
                        )
                        if collect:
                            await collect_openai_sources(
                                owner,
                                adapter,
                                budget,
                                manifest,
                                original_spec,
                                shard,
                                receipt,
                                status,
                                members,
                            )
            return result
        finally:
            await budget.close_reader(adapter)
