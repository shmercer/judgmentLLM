"""Explicit, receipt-bound cancellation of a finite managed Batch target set."""

from __future__ import annotations

import hmac
from collections import Counter
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import Field

from judgmentllm._auth import _resolve_credentials
from judgmentllm.batch_models import (
    AnthropicBatchCreateReceiptV1,
    AnthropicBatchShardV1,
    AnthropicBatchStatusV1,
    BatchOperationIntentV1,
    BatchOperationReceiptV1,
    ManagedBatchCancelPassV1,
    OpenAIBatchShardV1,
    OpenAIBatchStatusV1,
)
from judgmentllm.evidence._base import EvidenceModel
from judgmentllm.execution._anthropic_original_waves import (
    _ACCOUNT as ANTHROPIC_ACCOUNT,
)
from judgmentllm.execution._anthropic_original_waves import (
    _account as anthropic_account,
)
from judgmentllm.execution._managed_anthropic_ordinary import (
    _approval as anthropic_approval,
)
from judgmentllm.execution._managed_anthropic_sources import (
    publish_anthropic_diagnostic,
)
from judgmentllm.execution._managed_openai_ordinary import (
    _credential_mac,
    ordinary_approval,
)
from judgmentllm.execution._openai_batch_admission import (
    _direct_store_identity,
    _verified_direct_shard,
    has_study_approval,
)
from judgmentllm.execution._openai_batch_admission import (
    _ordinary_sender as openai_sender,
)
from judgmentllm.execution._openai_original_waves import _account as openai_account
from judgmentllm.execution._openai_original_waves import _key_mac
from judgmentllm.execution.anthropic_batch import (
    _authenticate_ordinary_batch,
    ordinary_batch_scope,
)
from judgmentllm.execution.anthropic_batch import (
    _ordinary_sender as anthropic_sender,
)
from judgmentllm.execution.native_batch import BudgetExhausted, InvocationBudget
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.persistence.authority import ManagedCatalog, ReservedEvidence
from judgmentllm.persistence.authority_batch import (
    ManagedBatchApprovalV1,
    read_batch_dispatch,
    require_registered_batch_approval,
)
from judgmentllm.persistence.authority_capacity import reserve_evidence_capacity
from judgmentllm.persistence.authority_execution import (
    managed_executor,
    managed_executor_is_active,
)
from judgmentllm.persistence.authority_repository import authority_repository
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import (
    ID,
    SHA256,
    IntegrityError,
    OwnershipError,
)
from judgmentllm.persistence.native_batch import (
    fact,
    latest,
    read_registered_metadata,
    record_stop,
)
from judgmentllm.preparation import _load_manifest
from judgmentllm.preparation.batch import iter_verified_batch_shards
from judgmentllm.preparation.manifest import (
    ExecutableRunManifestV13,
    ExecutableRunManifestV14,
)
from judgmentllm.providers.anthropic_batch import AcceptedJob, AnthropicBatchAdapter
from judgmentllm.providers.batch_protocol import BatchEvidenceWithheld
from judgmentllm.providers.openai_batch import OpenAIBatchAdapter

if TYPE_CHECKING:
    from judgmentllm.persistence.authority_execution import ManagedExecutor
    from judgmentllm.persistence.authority_repository import AuthorityRepository
    from judgmentllm.persistence.repository import Repository

# pyright: reportPrivateUsage=false

_INTENT = "managed-cancel-intent:"
_RECEIPT = "managed-cancel-receipt:"
_TERMINAL = "managed-cancel-terminal:"
_SNAPSHOT = "managed-cancel-snapshot:"
_READ_FAILED = "managed-cancel-read-failed:"
_TARGET_LIMIT = 128

CancelDisposition = Literal[
    "unattempted",
    "read_failed",
    "skipped_terminal",
    "skipped_cancel_pending",
    "acknowledged",
    "unknown",
    "refused_before_forward",
]


class CancelReadFailure(EvidenceModel):
    remote_id: ID
    snapshot_owner: ID


class CancelTarget(EvidenceModel):
    create: BatchOperationIntentV1
    receipt: AnthropicBatchCreateReceiptV1 | BatchOperationReceiptV1
    receipt_sha256: SHA256
    member_count: int = Field(gt=0)


class CancelSnapshot(EvidenceModel):
    approval: ManagedBatchApprovalV1
    owner_token: ID
    targets: tuple[CancelTarget, ...] = Field(max_length=_TARGET_LIMIT)


class CancelIntent(EvidenceModel):
    snapshot_sha256: SHA256
    create_receipt_sha256: SHA256
    operation: BatchOperationIntentV1


def managed_cancel_evidence_model(
    entity_id: str, *, anthropic: bool
) -> type[EvidenceModel] | None:
    """Identify private cancel records verified at the audit cut."""
    for prefix, model in (
        (_SNAPSHOT, CancelSnapshot),
        (_INTENT, CancelIntent),
        (_RECEIPT, BatchOperationReceiptV1),
        (_READ_FAILED, CancelReadFailure),
        (_TERMINAL, AnthropicBatchStatusV1 if anthropic else OpenAIBatchStatusV1),
    ):
        if entity_id.startswith(prefix):
            return model
    return None


def checked_cancel_diagnostic_intent(
    repository: Repository, run_id: str, submission_id: str, before: int
) -> BatchOperationIntentV1 | None:
    """Bind a managed HTTP diagnostic to the preceding private cancel intent."""
    row = repository.connection.execute(
        "SELECT fact_seq,receipt_sha256 FROM batch_facts "
        "WHERE run_id=? AND kind='cursor' AND entity_id=? AND fact_seq<?",
        (run_id, _INTENT + submission_id, before),
    ).fetchone()
    if row is None:
        return None
    checked = CancelIntent.model_validate_json(
        read_registered_metadata(repository, run_id, row[1])
    )
    operation = checked.operation
    snapshot_exists = repository.connection.execute(
        "SELECT 1 FROM batch_facts WHERE run_id=? AND kind='cursor' "
        "AND entity_id=? AND receipt_sha256=? AND fact_seq<?",
        (run_id, _SNAPSHOT + operation.owner_token, checked.snapshot_sha256, row[0]),
    ).fetchone()
    if snapshot_exists is None:
        raise IntegrityError("Managed Batch cancel diagnostic lacks its snapshot.")
    snapshot = CancelSnapshot.model_validate_json(
        read_registered_metadata(repository, run_id, checked.snapshot_sha256)
    )
    if snapshot.owner_token != operation.owner_token or not any(
        target.create.instance_id == submission_id
        and target.create.shard_id == operation.shard_id
        and target.receipt_sha256 == checked.create_receipt_sha256
        and target.receipt.remote_id == operation.remote_id
        for target in snapshot.targets
    ):
        raise IntegrityError("Managed Batch cancel diagnostic target differs.")
    return operation


def _verify_seal(repository: AuthorityRepository, run_id: str, seal: str) -> None:
    if repository.get_run(run_id).manifest_sha256 != seal:
        raise LifecycleError(
            "validation", "Batch cancellation requires the original saved run seal."
        )


def _openai_adapter(
    repository: AuthorityRepository,
    manifest: ExecutableRunManifestV13,
    seal: str,
    budget: InvocationBudget,
) -> tuple[OpenAIBatchAdapter, ManagedBatchApprovalV1]:
    run_id = manifest.run_id
    if (
        manifest.batch_context.endpoint != "responses"
        or manifest.staged_partition
        or has_study_approval(repository, run_id, bounded_reads=True)
    ):
        raise LifecycleError(
            "unsupported_capability",
            "This run has no ordinary OpenAI Batch cancellation authority.",
        )
    store = _direct_store_identity(repository)
    if manifest.ordinary_partition is not None:
        account = openai_account(repository, run_id)
        if account is None:
            raise LifecycleError(
                "validation",
                "No original OpenAI Batch credential is bound. Use local stop.",
            )
        key = _resolve_credentials("openai")._api_key()
        verifier = _key_mac(key, run_id, seal, store, account.nonce)
    else:
        direct_store = None if manifest.native_comparative else store
        shard = _verified_direct_shard(repository, manifest, bounded_reads=True)
        account = openai_sender(repository, run_id, direct_store, bounded_reads=True)
        if account is None:
            raise LifecycleError(
                "validation",
                "No original OpenAI Batch credential is bound. Use local stop.",
            )
        key = _resolve_credentials("openai")._api_key()
        verifier = _credential_mac(
            key, manifest, seal, shard.shard_id, account.nonce, direct_store
        )
    if not hmac.compare_digest(verifier, account.key_mac):
        raise LifecycleError(
            "validation", "Batch cancellation requires the original OpenAI credential."
        )
    approval = ordinary_approval(repository, manifest, seal, account)
    require_registered_batch_approval(repository, approval)
    adapter = OpenAIBatchAdapter(manifest.batch_context, budget=budget)
    adapter.bind_key(key)
    return adapter, approval


def _anthropic_adapter(
    repository: AuthorityRepository,
    manifest: ExecutableRunManifestV14,
    seal: str,
    budget: InvocationBudget,
) -> tuple[AnthropicBatchAdapter, ManagedBatchApprovalV1]:
    scope = ordinary_batch_scope(manifest)
    if scope is None:
        raise LifecycleError(
            "unsupported_capability",
            "This run has no ordinary Anthropic Batch cancellation authority.",
        )
    if manifest.ordinary_partition is None:
        account = anthropic_sender(repository, manifest.run_id, scope)
    else:
        account = anthropic_account(repository, manifest.run_id)
        scope = replace(
            scope,
            sender_entity=ANTHROPIC_ACCOUNT + ":" + _direct_store_identity(repository),
        )
    if account is None:
        raise LifecycleError(
            "validation",
            "No original Anthropic Batch credential is bound. Use local stop.",
        )
    # The credential is anchored to the first sealed shard, also for waves.
    # Snapshot verification checks each admitted target and its original dispatch.
    first = next(
        iter_verified_batch_shards(repository, manifest, through=0, bounded_reads=True),
        None,
    )
    if first is None or not isinstance(first[0], AnthropicBatchShardV1):
        raise IntegrityError("The original Messages Batch shard differs.")
    adapter, _ = _authenticate_ordinary_batch(
        scope,
        budget,
        seal,
        first[0],
        account.nonce,
        account,
        None,
        None,
        native_comparative=manifest.native_comparative,
    )
    adapter.budget = budget
    approval = anthropic_approval(repository, manifest, seal, account)
    require_registered_batch_approval(repository, approval)
    return adapter, approval


def _snapshot(
    owner: ManagedExecutor,
    adapter: OpenAIBatchAdapter | AnthropicBatchAdapter,
    approval: ManagedBatchApprovalV1,
    budget: InvocationBudget,
) -> tuple[CancelSnapshot, bool]:
    run_id = owner.run_id
    with (
        owner.repository() as repository,
        repository.execution_transaction(run_id, owner.owner.token),
    ):
        budget.read_ready()
        targets: list[CancelTarget] = []
        # Rank never-attempted reads first. A failed read rotates behind their
        # work and earlier failed reads, without authorizing a prior POST again.
        rows = repository.connection.execute(
            """
            WITH held_jobs(remote_id) AS (
                SELECT json_extract(record_json, '$.operation.remote_id')
                FROM batch_facts
                WHERE run_id=:run AND kind='cursor' AND entity_id LIKE :intent
                UNION
                SELECT remote_id FROM batch_operations
                WHERE run_id=:run AND kind='cancel'
                UNION
                SELECT s.remote_id FROM submissions s JOIN batch_facts t ON t.run_id=s.run_id
                    AND ((t.kind='cursor' AND t.entity_id=:terminal || s.submission_id)
                      OR (t.kind='status' AND t.entity_id=s.submission_id
                        AND json_extract(t.record_json, '$.state') IN
                          ('completed','failed','cancelled','expired')))
                WHERE s.run_id=:run
            ), delayed AS (
                SELECT json_extract(record_json, '$.remote_id') AS remote_id,
                       max(fact_seq) AS last_failure
                FROM batch_facts WHERE run_id=:run AND kind='cursor' AND entity_id LIKE :failed
                GROUP BY 1
            ), candidates AS (
                SELECT s.submission_id, s.remote_id, s.batch_uid, o.intent_sha256,
                       f.receipt_sha256 AS receipt, p.receipt_sha256 AS preparation,
                       o.record_json, p.ordinal,
                       row_number() OVER (PARTITION BY s.remote_id ORDER BY p.ordinal, s.submission_id) AS alias_rank
                FROM submissions s
                JOIN batch_operations o ON o.run_id=s.run_id AND o.instance_id=s.submission_id
                JOIN batch_facts f ON f.run_id=s.run_id AND f.entity_id=s.submission_id AND f.kind='operation'
                JOIN batch_preparations p ON p.run_id=s.run_id AND p.shard_id=s.batch_uid
                WHERE s.run_id=:run AND s.certainty='accepted' AND o.kind='create'
                  AND s.remote_id IS NOT NULL
                  AND NOT EXISTS (SELECT 1 FROM held_jobs h WHERE h.remote_id=s.remote_id)
            )
            SELECT c.submission_id, c.remote_id, c.batch_uid, c.intent_sha256, c.receipt,
                   c.preparation, c.record_json
            FROM candidates c LEFT JOIN delayed d ON d.remote_id=c.remote_id
            WHERE c.alias_rank=1
            ORDER BY coalesce(d.last_failure, 0), c.ordinal, c.submission_id LIMIT :lookahead
            """,
            {
                "run": run_id,
                "intent": _INTENT + "%",
                "terminal": _TERMINAL,
                "failed": _READ_FAILED + "%",
                "lookahead": _TARGET_LIMIT + 1,
            },
        ).fetchall()
        budget.read_ready()
        for row in rows[:_TARGET_LIMIT]:
            budget.read_ready()
            raw_intent = read_registered_metadata(repository, run_id, row[3])
            create = BatchOperationIntentV1.model_validate_json(raw_intent)
            if (
                canonical_bytes(create) != raw_intent
                or raw_intent.decode() != row[6]
                or (create.run_id, create.instance_id, create.shard_id, create.kind)
                != (run_id, row[0], row[2], "create")
                or read_batch_dispatch(repository, create).approval != approval
            ):
                raise IntegrityError(
                    "Batch cancel target differs from the checked create."
                )
            raw_receipt = read_registered_metadata(repository, run_id, row[4])
            if isinstance(adapter, AnthropicBatchAdapter):
                receipt = AnthropicBatchCreateReceiptV1.model_validate_json(raw_receipt)
                adapter.decode_receipt(raw_receipt, create)
            else:
                receipt = BatchOperationReceiptV1.model_validate_json(raw_receipt)
                adapter.decode_receipt(raw_receipt, create)
            if canonical_bytes(receipt) != raw_receipt or receipt.remote_id != row[1]:
                raise IntegrityError(
                    "Batch cancel target differs from its accepted receipt."
                )
            shard_type = (
                AnthropicBatchShardV1
                if isinstance(adapter, AnthropicBatchAdapter)
                else OpenAIBatchShardV1
            )
            shard = shard_type.model_validate_json(
                read_registered_metadata(repository, run_id, row[5])
            )
            if shard.shard_id != create.shard_id or shard.context != adapter.context():
                raise IntegrityError(
                    "Batch cancel target differs from its prepared job."
                )
            targets.append(
                CancelTarget(
                    create=create,
                    receipt=receipt,
                    receipt_sha256=row[4],
                    member_count=shard.member_count,
                )
            )
        snapshot = CancelSnapshot(
            approval=approval, owner_token=owner.owner.token, targets=tuple(targets)
        )
        budget.read_ready()
        record_stop(repository, run_id, owner.owner.token, remote=False)
        fact(
            repository,
            run_id,
            owner.owner.token,
            "cursor",
            _SNAPSHOT + owner.owner.token,
            snapshot,
        )
        budget.read_ready()
    return snapshot, len(rows) > _TARGET_LIMIT


async def _cancel_target(
    owner: ManagedExecutor,
    adapter: OpenAIBatchAdapter | AnthropicBatchAdapter,
    budget: InvocationBudget,
    snapshot: CancelSnapshot,
    target: CancelTarget,
) -> tuple[CancelDisposition, bool]:
    run_id = owner.run_id
    create = target.create
    job_id = target.receipt.remote_id
    assert job_id is not None
    submission_id = create.instance_id
    job = None
    initial_steps = budget.steps
    try:
        if isinstance(adapter, AnthropicBatchAdapter):
            assert isinstance(target.receipt, AnthropicBatchCreateReceiptV1)
            job = AcceptedJob(
                submission_id,
                job_id,
                target.member_count,
                (target.receipt.created_at, target.receipt.expires_at),
            )
            status = await budget.call(partial(adapter.retrieve, job))
            terminal = status.provider_state == "ended"
            pending = not terminal and (
                status.provider_state == "canceling"
                or status.cancel_initiated_at is not None
            )
        else:
            status = await budget.call(
                partial(adapter.status, submission_id, job_id, intent=create)
            )
            pending = status.provider_state == "cancelling"
            terminal = status.provider_state in (
                "cancelled",
                "completed",
                "failed",
                "expired",
            )
    except (BudgetExhausted, OSError, BatchEvidenceWithheld) as failure:
        exhausted = isinstance(failure, BudgetExhausted) or budget.closed
        if exhausted and budget.steps == initial_steps:
            return "unattempted", True
        # A status read that consumes the invocation budget also yields to
        # untouched targets on the next explicit pass.
        with owner.repository() as repository:
            fact(
                repository,
                run_id,
                owner.owner.token,
                "cursor",
                _READ_FAILED + submission_id,
                CancelReadFailure(
                    remote_id=job_id, snapshot_owner=snapshot.owner_token
                ),
            )
        return "read_failed", exhausted
    if status.submission_id != submission_id or status.remote_id != job_id:
        raise IntegrityError(
            "Current Batch status differs from the verified cancellation target."
        )
    if terminal or pending:
        # This observation settles eligibility without claiming a cancel send.
        with owner.repository() as repository:
            fact(
                repository,
                run_id,
                owner.owner.token,
                "cursor",
                _TERMINAL + submission_id,
                status,
            )
        return ("skipped_terminal" if terminal else "skipped_cancel_pending"), False
    logical = semantic_digest(
        "managed-batch-cancel-target-v1", [run_id, submission_id, job_id]
    )
    intent = BatchOperationIntentV1(
        run_id=run_id,
        shard_id=create.shard_id,
        logical_id=logical,
        instance_id=semantic_digest("batch-operation-instance-v1", [logical, 1]),
        sequence=1,
        kind="cancel",
        service_id=create.service_id,
        manifest_sha256=create.manifest_sha256,
        payload_sha256=bytes_digest(b""),
        owner_token=owner.owner.token,
        remote_id=job_id,
    )
    checked = CancelIntent(
        snapshot_sha256=bytes_digest(canonical_bytes(snapshot)),
        create_receipt_sha256=target.receipt_sha256,
        operation=intent,
    )
    crossed = False

    def guard() -> None:
        nonlocal crossed
        budget.read_ready()
        with (
            owner.repository() as repository,
            repository.execution_transaction(run_id, owner.owner.token),
        ):
            saved = latest(
                repository,
                run_id,
                "cursor",
                _SNAPSHOT + owner.owner.token,
                CancelSnapshot,
                require_retained=True,
            )
            if (
                crossed
                or saved != snapshot
                or target not in snapshot.targets
                or repository.connection.execute(
                    "SELECT 1 FROM batch_facts WHERE run_id=? AND kind='cursor' AND entity_id LIKE ? "
                    "AND (entity_id=? OR json_extract(record_json, '$.operation.remote_id')=?) LIMIT 1",
                    (run_id, _INTENT + "%", _INTENT + submission_id, job_id),
                ).fetchone()
                is not None
            ):
                raise IntegrityError(
                    "Batch cancel does not have an unused checked target."
                )
            reserve_evidence_capacity(
                repository.connection,
                run_id,
                intent.instance_id,
                byte_limit=8 * 1024**2,
                admission_limit=2**63 - 1,
            )
            fact(
                repository,
                run_id,
                owner.owner.token,
                "cursor",
                _INTENT + submission_id,
                checked,
            )
            budget.read_ready()
        crossed = True

    try:
        if isinstance(adapter, AnthropicBatchAdapter):
            # The adapter rechecks the exact job and timestamps at the real SDK boundary.
            assert job is not None
            adapter.cancel_job = lambda _: job
            raw = await budget.call(
                partial(adapter.invoke, intent, budget.payload(b""), guard)
            )
        else:
            raw = await budget.call(partial(adapter.cancel_accepted, intent, guard))
        receipt = adapter.decode_receipt(raw, intent)
    except BudgetExhausted:
        return ("unknown" if crossed else "unattempted"), True
    except (OSError, BatchEvidenceWithheld):
        return ("unknown" if crossed else "refused_before_forward"), False
    if not crossed or receipt.remote_id != job_id:
        raise IntegrityError(
            "Batch cancellation receipt differs from its checked target."
        )
    with owner.repository() as repository:

        def settle() -> None:
            fact(
                repository,
                run_id,
                owner.owner.token,
                "cursor",
                _RECEIPT + submission_id,
                receipt,
            )
            repository.release_operation_capacity(run_id, intent.instance_id)

        repository.record_reserved_fact(
            ReservedEvidence(
                run_id,
                intent.instance_id,
                semantic_digest("managed-batch-cancel-acknowledgment-v1", receipt),
                128 * 1024,
            ),
            owner.owner.token,
            settle,
        )
    return "acknowledged", False


async def cancel_managed_batch(
    root: Path, run_id: str, seal: str, budget: InvocationBudget
) -> ManagedBatchCancelPassV1:
    """Cancel a fixed checked set and report each selected target's disposition."""
    catalog = ManagedCatalog(root, wait_for_scope=True)
    with authority_repository(catalog, read_only=True) as repository:
        _verify_seal(repository, run_id, seal)
        manifest = _load_manifest(repository, run_id, unsealed=False)
        if not isinstance(
            manifest, (ExecutableRunManifestV13, ExecutableRunManifestV14)
        ):
            raise LifecycleError(
                "unsupported_capability",
                "Provider cancellation is unavailable on this managed Batch route. Use local stop and collect accepted jobs.",
            )
        if managed_executor_is_active(repository, run_id):
            raise LifecycleError(
                "execution",
                "The run is active. Stop local scheduling, then request cancellation after it drains.",
            )
        if isinstance(manifest, ExecutableRunManifestV13):
            adapter, approval = _openai_adapter(repository, manifest, seal, budget)
        else:
            adapter, approval = _anthropic_adapter(repository, manifest, seal, budget)

    def admit(repository: AuthorityRepository) -> None:
        budget.read_ready()
        _verify_seal(repository, run_id, seal)
        require_registered_batch_approval(repository, approval)

    try:
        with managed_executor(catalog, run_id, admit=admit) as owner:
            if isinstance(adapter, AnthropicBatchAdapter):
                assert isinstance(manifest, ExecutableRunManifestV14)
                adapter.publish_diagnostic = partial(
                    publish_anthropic_diagnostic, owner, manifest
                )
            snapshot, more = _snapshot(owner, adapter, approval, budget)
            counts: Counter[CancelDisposition] = Counter()
            exhausted = False
            for target in snapshot.targets:
                disposition, exhausted = await _cancel_target(
                    owner, adapter, budget, snapshot, target
                )
                counts[disposition] += 1
                if exhausted:
                    break
            selected = len(snapshot.targets)
            counts["unattempted"] += selected - sum(counts.values())
            return ManagedBatchCancelPassV1(
                selected=selected,
                additional_eligible=more,
                unattempted=counts["unattempted"],
                read_failed=counts["read_failed"],
                skipped_terminal=counts["skipped_terminal"],
                skipped_cancel_pending=counts["skipped_cancel_pending"],
                acknowledged=counts["acknowledged"],
                unknown=counts["unknown"],
                refused_before_forward=counts["refused_before_forward"],
                budget_exhausted=exhausted,
            )
    except OwnershipError:
        raise LifecycleError(
            "execution",
            "The run is busy or its original executor is unavailable. Inspect the saved run before repeating cancellation.",
        ) from None
    finally:
        await budget.close_reader(adapter)
