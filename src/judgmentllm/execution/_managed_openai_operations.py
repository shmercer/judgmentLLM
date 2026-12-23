"""Checked OpenAI Batch operation streaming and receipt recovery."""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from hashlib import sha256
from shutil import copyfileobj
from tempfile import TemporaryFile

from judgmentllm.batch_models import (
    BatchOperationIntentV1,
    BatchOperationReceiptV1,
    OpenAIBatchShardV1,
)
from judgmentllm.execution._batch_processing import retain_provider_pressure
from judgmentllm.execution.native_batch import (
    Fault,
    InvocationBudget,
    invoke_managed_batch_operation,
    original_operation_id,
)
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.authority import ReservedEvidence
from judgmentllm.persistence.authority_batch import (
    ManagedBatchApprovalV1,
    ManagedBatchDispatchV1,
    read_batch_dispatch,
)
from judgmentllm.persistence.authority_execution import ManagedExecutor
from judgmentllm.persistence.authority_repository import AuthorityRepository
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
)
from judgmentllm.persistence.models import IntegrityError
from judgmentllm.persistence.native_batch import latest
from judgmentllm.preparation.batch import encode_row, members_for, reconstruct
from judgmentllm.preparation.session import PreparedRun
from judgmentllm.providers.batch_protocol import BatchUpload
from judgmentllm.providers.openai_batch import OpenAIBatchAdapter
from judgmentllm.providers.openai_batch_diagnostics import OpenAIBatchDiagnosticV1
from judgmentllm.storage import storage_write


def record_openai_pressure(
    owner: ManagedExecutor, diagnostic: OpenAIBatchDiagnosticV1
) -> None:
    if diagnostic.http_status != 429 or diagnostic.reason != "http_status":
        return
    if diagnostic.operation == "upload_post":
        operation = "upload"
    elif diagnostic.operation == "create_post":
        operation = "create"
    else:
        return
    with owner.repository() as repository:

        def publish() -> None:
            retain_provider_pressure(
                repository,
                owner.run_id,
                owner.owner.token,
                diagnostic.binding_id,
                operation,
            )

        repository.record_reserved_fact(
            ReservedEvidence(
                owner.run_id,
                diagnostic.binding_id,
                bytes_digest(canonical_bytes(diagnostic)),
                8192,
            ),
            owner.owner.token,
            publish,
        )


@contextmanager
def managed_openai_input(
    owner: ManagedExecutor,
    adapter: OpenAIBatchAdapter,
    budget: InvocationBudget,
    prepared: PreparedRun,
    shard: OpenAIBatchShardV1,
) -> Generator[BatchUpload]:
    """Stage authenticated bytes in a private stream independent of SQLite."""
    with (
        storage_write(
            "staging the OpenAI Batch upload",
            owner.root,
            required_bytes=shard.input.byte_length,
        ),
        TemporaryFile("w+b", buffering=0, dir=owner.root) as spool,
    ):
        with (
            owner.repository(read_only=True) as repository,
            prepared.use_managed_repository(repository),
        ):
            budget.read_ready()
            if shard.input.relative_path is not None:
                with repository.open_retained_artifact(
                    owner.run_id, shard.input, max_bytes=shard.input.byte_length
                ) as source:
                    copyfileobj(source, spool, length=64 * 1024)
            else:
                digest = sha256()
                for member in members_for(prepared, shard.shard_id):
                    budget.read_ready()
                    row = encode_row(
                        member.member_key, reconstruct(prepared, adapter, member)[1]
                    )
                    digest.update(row)
                    if spool.write(row) != len(row):
                        raise OSError(
                            "Managed OpenAI Batch upload write was incomplete."
                        )
                if digest.hexdigest() != shard.input.sha256:
                    raise IntegrityError(
                        "Managed OpenAI Batch rebuilt input differs from its seal."
                    )
            if spool.tell() != shard.input.byte_length:
                raise IntegrityError(
                    "Managed OpenAI Batch upload length differs from its seal."
                )
            budget.read_ready()
        spool.seek(0)
        yield BatchUpload(shard.input, spool)


async def dispatch_openai_original(
    owner: ManagedExecutor,
    adapter: OpenAIBatchAdapter,
    budget: InvocationBudget,
    shard: OpenAIBatchShardV1,
    approval: ManagedBatchApprovalV1,
    payload: BatchUpload | BatchOperationReceiptV1,
    *,
    bind: Callable[[AuthorityRepository, BatchOperationIntentV1], None],
    fault: Fault | None,
    advancing: bool = False,
    retry: bool = False,
) -> BatchOperationReceiptV1 | None:
    run_id, seal = owner.run_id, approval.manifest_sha256
    remote_id = None
    body: bytes | BatchUpload
    if isinstance(payload, BatchUpload):
        kind = "upload"
        body, artifact = payload, shard.input
        reserve = 256 * 1024
    else:
        kind = "create"
        remote_id = payload.remote_id
        create_body: bytes = adapter.create_payload(seal, shard, payload)
        body = create_body
        artifact = ArtifactStore.hash_only(
            bytes_digest(create_body), len(create_body), "application/json"
        )
        if shard.input.relative_path is not None:
            with owner.repository() as repository, repository.transaction():
                artifact = repository.receipt_store(run_id).put(
                    create_body, "application/json"
                )
        # The ceiling covers every member, grouped results and source facts.
        reserve = 256 * 1024 + shard.member_count * (
            16 * shard.context.limits.max_record_bytes + 128 * 1024
        )
    logical, instance = original_operation_id(run_id, shard.shard_id, kind, remote_id)
    intent = BatchOperationIntentV1(
        run_id=run_id,
        shard_id=shard.shard_id,
        logical_id=logical,
        instance_id=instance,
        sequence=1,
        kind=kind,
        service_id=adapter.identity,
        manifest_sha256=seal,
        payload_sha256=artifact.sha256,
        owner_token=owner.owner.token,
        remote_id=remote_id,
    )

    def bind_original(
        repository: AuthorityRepository, admitted: BatchOperationIntentV1
    ) -> None:
        if isinstance(payload, BatchOperationReceiptV1):
            original_upload = original_operation_id(
                run_id, shard.shard_id, "upload", None
            )[1]
            registered = latest(
                repository,
                run_id,
                "operation",
                original_upload,
                BatchOperationReceiptV1,
                require_retained=True,
            )
            if registered != payload or payload.outcome != "accepted":
                raise IntegrityError(
                    "Managed OpenAI Batch create lacks its original upload."
                )
        bind(repository, admitted)

    return await invoke_managed_batch_operation(
        owner,
        adapter,
        budget,
        intent,
        artifact,
        body,
        evidence_bytes=reserve,
        admission_limit=2**63 - 1,
        bind=bind_original,
        fault=fault,
        dispatch=ManagedBatchDispatchV1(
            approval=approval,
            action="retry" if retry else "advance" if advancing else "submit",
            intent_sha256=bytes_digest(canonical_bytes(intent)),
        ),
    )


def read_openai_original_receipt(
    owner: ManagedExecutor,
    adapter: OpenAIBatchAdapter,
    intent: BatchOperationIntentV1,
    approval: ManagedBatchApprovalV1,
) -> BatchOperationReceiptV1 | None:
    """Resolve only this exact known intent. This path has no dispatch permit."""
    with owner.repository(read_only=True) as repository:
        if read_batch_dispatch(repository, intent).approval != approval:
            raise IntegrityError(
                "Managed OpenAI Batch differs from its original approval."
            )
        receipt = latest(
            repository,
            intent.run_id,
            "operation",
            intent.instance_id,
            BatchOperationReceiptV1,
            require_retained=True,
        )
    if receipt is not None:
        return adapter.decode_receipt(canonical_bytes(receipt), intent)
    return None
