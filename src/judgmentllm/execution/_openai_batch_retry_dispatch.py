"""Owned replay of whole, verified-expired Responses Batch members."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import Field

from judgmentllm.batch_models import (
    OPENAI_ORDINARY_RETRY_MAX_INPUT_BYTES,
    OPENAI_ORDINARY_RETRY_MAX_REQUESTS,
    BatchMemberReceiptV1,
    BatchMemberV1,
    BatchOperationIntentV1,
    BatchOperationReceiptV1,
    BatchRunStatusV1,
    BatchShardV1,
    OpenAIBatchShardV1,
    padded_input_tokens,
)
from judgmentllm.evidence._base import EvidenceModel
from judgmentllm.execution._openai_batch_wave import _untouched
from judgmentllm.execution.openai_batch_retry import (
    OpenAIBatchRetryRequest,
    OpenAIBatchRetrySelection,
    _has_stop_command,
    _select,
)
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.models import ID
from judgmentllm.openai_batch_transport import row_framing
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import (
    SHA256,
    AttemptRecord,
    IntegrityError,
    RetryAuthorization,
    utc_now,
)
from judgmentllm.persistence.native_batch import (
    latest,
    put,
    read_reference,
    read_registered_metadata,
    register,
)
from judgmentllm.planning import stable_id
from judgmentllm.preparation.batch import (
    encode_row,
    frame_shard,
    reconstruct,
)

if TYPE_CHECKING:
    from judgmentllm.execution.openai_batch import OpenAIBatchSession
    from judgmentllm.persistence.repository import Repository
    from judgmentllm.preparation.manifest import ExecutableRunManifestV13

# pyright: reportPrivateUsage=false


class OpenAIBatchRetryCommand(EvidenceModel):
    retry_id: ID
    bundle_id: SHA256
    request_uids: tuple[ID, ...] | None


class OpenAIBatchRetryStatusV1(BatchRunStatusV1):
    retry_id: ID
    bundle_id: SHA256
    audit_manifest_sha256: SHA256
    retry_shard_id: ID
    eligible_requests: int
    selected_requests: int
    retried_requests: int
    successful_requests: int
    remaining_failed_requests: int


class RetryPlan(EvidenceModel):
    record_type: Literal["openai_batch_retry_v1"] = "openai_batch_retry_v1"
    run_id: ID
    command: OpenAIBatchRetryCommand
    source_manifest_sha256: SHA256
    audit_manifest_sha256: SHA256
    request_uids: tuple[ID, ...] = Field(min_length=1)
    eligibility_sha256: SHA256
    eligible_requests: int = Field(gt=0)
    shard: OpenAIBatchShardV1

    @property
    def retry_id(self) -> str:
        return self.command.retry_id


def read_plan(repository: Repository, run_id: str, retry_id: str) -> RetryPlan | None:
    row = repository.connection.execute(
        "SELECT selector_sha256,allow_completed FROM retry_operations "
        "WHERE run_id=? AND operation_id=?",
        (run_id, retry_id),
    ).fetchone()
    if row is None:
        return None
    plan = RetryPlan.model_validate_json(
        read_registered_metadata(repository, run_id, row["selector_sha256"])
    )
    if (
        row["allow_completed"]
        or bytes_digest(canonical_bytes(plan)) != row["selector_sha256"]
        or (plan.run_id, plan.retry_id, plan.shard.run_id) != (run_id, retry_id, run_id)
        or plan.shard.shard_id
        != stable_id("native-batch-retry-shard", run_id, retry_id)
    ):
        raise IntegrityError("OpenAI Batch retry authorization differs from its plan")
    return plan


def has_legacy_retry_authorization(
    repository: Repository,
    manifest: ExecutableRunManifestV13,
    shard: BatchShardV1,
    members: tuple[BatchMemberV1, ...],
) -> bool:
    """Recognize legacy preparation for reads without granting dispatch authority."""
    from judgmentllm.execution.retry import (
        DEFAULT_RETRY_POLICY,
        _authorization,
        _prior_outcomes,
    )

    if (
        not isinstance(shard, OpenAIBatchShardV1)
        or shard.member_count != 1
        or len(members) != 1
    ):
        return False
    run_id = manifest.run_id
    attempt = repository.get_attempt(run_id, members[0].attempt_id)
    operation_id = attempt.authorization_id
    if (
        attempt.attempt_number <= 1
        or attempt.request_uid != members[0].request_uid
        or operation_id is None
    ):
        return False
    row = repository.connection.execute(
        "SELECT r.selector_sha256,r.allow_completed FROM retry_operations r "
        "WHERE r.run_id=? AND r.operation_id=? AND NOT EXISTS ("
        "SELECT 1 FROM artifacts a WHERE a.run_id=r.run_id AND a.sha256=r.selector_sha256)",
        (run_id, operation_id),
    ).fetchone()
    if row is None:
        return False
    context = read_reference(
        repository,
        run_id,
        f"batch/retry-contexts/{bytes_digest(operation_id.encode('utf-8'))}.json",
        type(manifest.batch_context),
        bounded_reads=True,
    )
    if context != shard.context:
        return False

    tasks = repository.attempt_task_ids(run_id, attempt.attempt_id)
    prior = _prior_outcomes(
        repository, run_id, attempt.request_uid, tasks, attempt.attempt_number
    )
    legacy = _authorization(
        run_id,
        operation_id,
        attempt.request_uid,
        tasks,
        prior,
        bool(row["allow_completed"]),
        DEFAULT_RETRY_POLICY,
    )
    return legacy.selector_sha256 == row["selector_sha256"]


def verify_retry_members(
    repository: Repository,
    manifest: ExecutableRunManifestV13,
    shard: BatchShardV1,
    members: tuple[BatchMemberV1, ...],
) -> RetryPlan:
    run_id = manifest.run_id
    if not members:
        raise IntegrityError("OpenAI Batch retry lacks its attempts")
    leader = repository.get_attempt(run_id, members[0].attempt_id)
    plan = read_plan(repository, run_id, leader.authorization_id or "")
    if (
        plan is None
        or plan.shard != shard
        or plan.source_manifest_sha256 != repository.get_run(run_id).manifest_sha256
        or plan.shard.context != manifest.batch_context
        or plan.request_uids != tuple(m.request_uid for m in members)
        or len(set(plan.request_uids)) != shard.member_count
        or shard.membership_sha256
        != semantic_digest("batch-shard-members-v1", [m.member_key for m in members])
        or not repository.connection.execute(
            "SELECT 1 FROM batches WHERE run_id=? AND batch_uid=? AND membership_sha256=?",
            (run_id, shard.shard_id, shard.membership_sha256),
        ).fetchone()
    ):
        raise IntegrityError("OpenAI Batch retry shard differs from its authorization")
    for member in members:
        attempt = repository.get_attempt(run_id, member.attempt_id)
        parent = repository.get_attempt_for_request(
            run_id, member.request_uid, attempt_number=1
        )
        request = repository.get_request(run_id, member.request_uid)
        tasks = repository.request_task_ids(run_id, member.request_uid)
        if (
            parent is None
            or (attempt.attempt_number, attempt.authorization_id, attempt.request_uid)
            != (2, plan.retry_id, request.request_uid)
            or attempt.attempt_id
            != stable_id("attempt", run_id, request.request_uid, 2)
            or repository.attempt_task_ids(run_id, attempt.attempt_id) != tasks
            or (
                attempt.prompt_sha256,
                attempt.payload_sha256,
                attempt.membership_sha256,
            )
            != (parent.prompt_sha256, parent.payload_sha256, parent.membership_sha256)
            or (member.prompt.sha256, member.payload.sha256, member.membership_sha256)
            != (
                attempt.prompt_sha256,
                attempt.payload_sha256,
                attempt.membership_sha256,
            )
            or member.dependency_sha256 != request.dependency_sha256
            or member.member_key
            != semantic_digest(
                "batch-member-key-v1", [run_id, member.request_uid, member.attempt_id]
            )
            or not repository.connection.execute(
                "SELECT 1 FROM batch_member_receipts WHERE run_id=? AND attempt_id=? AND receipt_sha256=?",
                (run_id, parent.attempt_id, member.parent_receipt_sha256),
            ).fetchone()
        ):
            raise IntegrityError(
                "OpenAI Batch retry member differs from its original attempt"
            )
    return plan


def _selection_exceeds_wave() -> LifecycleError:
    return LifecycleError(
        "unsupported_capability",
        "Select fewer request UIDs to fit the retry within one sealed OpenAI Batch job",
    )


def _bounded_retry_inputs(
    session: OpenAIBatchSession,
    candidates: tuple[OpenAIBatchRetryRequest, ...],
) -> list[BatchMemberV1]:
    """Fit the selection using registered receipts before rebuilding any body."""
    context = session.manifest.batch_context
    partition = session.manifest.ordinary_partition
    if len(candidates) > context.limits.max_members:
        raise IntegrityError("OpenAI Batch retry exceeds the saved job limits")
    if partition is not None and len(candidates) > min(
        partition.max_requests, OPENAI_ORDINARY_RETRY_MAX_REQUESTS
    ):
        raise _selection_exceeds_wave()

    repository, run_id = session.repository, session.run_id
    originals: list[BatchMemberV1] = []
    input_bytes = estimated_tokens = 0
    for candidate in candidates:
        session.budget.remaining()
        indexed = repository.connection.execute(
            "SELECT receipt_sha256,record_json FROM batch_prepared_members "
            "WHERE run_id=? AND member_key=?",
            (run_id, candidate.member_key),
        ).fetchone()
        if indexed is None:
            raise IntegrityError("OpenAI Batch retry lacks its original preparation")
        raw = read_registered_metadata(repository, run_id, indexed["receipt_sha256"])
        original = BatchMemberV1.model_validate_json(indexed["record_json"])
        if (
            canonical_bytes(original) != raw
            or (
                original.run_id,
                original.shard_id,
                original.request_uid,
                original.attempt_id,
                original.member_key,
            )
            != (
                run_id,
                candidate.shard_id,
                candidate.request_uid,
                candidate.original_attempt_id,
                candidate.member_key,
            )
            or original.parent_receipt_sha256 is not None
        ):
            raise IntegrityError(
                "OpenAI Batch retry preparation differs from its receipt"
            )

        # Both custom IDs are SHA-256 hex strings, so swapping them preserves
        # the exact UTF-8 JSONL framing length, including its newline.
        prefix, suffix = row_framing(original.member_key, context.endpoint)
        row_bytes = len(prefix) + original.payload.byte_length + len(suffix)
        if row_bytes != original.row_bytes:
            raise IntegrityError("OpenAI Batch retry row differs from its sealed size")
        input_bytes += original.row_bytes
        if input_bytes > context.limits.max_input_bytes:
            raise IntegrityError("OpenAI Batch retry exceeds the saved job limits")
        if partition is not None:
            estimated_tokens += padded_input_tokens(original.row_bytes)
            if input_bytes > min(
                partition.max_input_bytes, OPENAI_ORDINARY_RETRY_MAX_INPUT_BYTES
            ) or (
                partition.queue_budget is not None
                and estimated_tokens > partition.queue_budget
            ):
                raise _selection_exceeds_wave()
        originals.append(original)
    return originals


def _prepare(
    session: OpenAIBatchSession,
    command: OpenAIBatchRetryCommand,
    selection: OpenAIBatchRetrySelection,
    candidates: tuple[OpenAIBatchRetryRequest, ...],
) -> RetryPlan:
    prepared = session.prepared
    assert prepared is not None
    repository, run_id = session.repository, session.run_id
    ordinal, position = repository.connection.execute(
        "SELECT (SELECT coalesce(max(ordinal),-1)+1 FROM batch_preparations WHERE run_id=?), "
        "(SELECT coalesce(max(position),-1)+1 FROM batch_prepared_members WHERE run_id=?)",
        (run_id, run_id),
    ).fetchone()
    shard_id = stable_id("native-batch-retry-shard", run_id, command.retry_id)
    originals = _bounded_retry_inputs(session, candidates)
    rows: list[bytes] = []
    members: list[tuple[AttemptRecord, BatchMemberV1, tuple[str, ...]]] = []
    for candidate, original in zip(candidates, originals, strict=True):
        session.budget.remaining()
        parent = read_reference(
            repository,
            run_id,
            f"batch/members/{candidate.member_key}.json",
            BatchMemberReceiptV1,
            registered=True,
        )
        if parent is None or (
            parent.identity.attempt_id,
            parent.identity.request_uid,
        ) != (
            original.attempt_id,
            original.request_uid,
        ):
            raise IntegrityError("OpenAI Batch retry lacks its original member receipt")
        _, wire = reconstruct(prepared, session.adapter, original)
        attempt_id = stable_id("attempt", run_id, candidate.request_uid, 2)
        attempt = AttemptRecord(
            run_id=run_id,
            attempt_id=attempt_id,
            request_uid=candidate.request_uid,
            attempt_number=2,
            authorization_id=command.retry_id,
            prompt_sha256=original.prompt.sha256,
            payload_sha256=original.payload.sha256,
            membership_sha256=original.membership_sha256,
        )
        key = semantic_digest(
            "batch-member-key-v1", [run_id, candidate.request_uid, attempt_id]
        )
        row = encode_row(key, wire)
        if len(row) != original.row_bytes:
            raise IntegrityError("OpenAI Batch retry row differs from its sealed size")
        member = original.model_copy(
            update={
                "shard_id": shard_id,
                "member_key": key,
                "attempt_id": attempt_id,
                "position": position + len(rows),
                "row_sha256": bytes_digest(row),
                "row_bytes": len(row),
                "parent_receipt_sha256": bytes_digest(canonical_bytes(parent)),
            }
        )
        rows.append(row)
        members.append((attempt, member, candidate.task_ids))
    context = session.manifest.batch_context
    body, media = frame_shard(context, rows)
    if (
        len(body) != sum(original.row_bytes for original in originals)
        or len(body) > context.limits.max_input_bytes
        or len(members) > context.limits.max_members
    ):
        raise IntegrityError("OpenAI Batch retry exceeds the saved job limits")
    partition = session.manifest.ordinary_partition
    if partition is not None and (
        len(body)
        > min(partition.max_input_bytes, OPENAI_ORDINARY_RETRY_MAX_INPUT_BYTES)
        or (
            partition.queue_budget is not None
            and sum(padded_input_tokens(len(row)) for row in rows)
            > partition.queue_budget
        )
    ):
        raise _selection_exceeds_wave()
    source = (
        prepared.store.put(body, media)
        if session.manifest.capture == "full"
        else prepared.store.hash_only(bytes_digest(body), len(body), media)
    )
    shard = OpenAIBatchShardV1(
        run_id=run_id,
        shard_id=shard_id,
        ordinal=ordinal,
        context=context,
        member_count=len(members),
        membership_sha256=semantic_digest(
            "batch-shard-members-v1", [m.member_key for _, m, _ in members]
        ),
        input=source,
    )
    plan = RetryPlan(
        run_id=run_id,
        command=command,
        shard=shard,
        source_manifest_sha256=selection.source_manifest_sha256,
        audit_manifest_sha256=selection.audit_manifest_sha256,
        request_uids=tuple(c.request_uid for c in candidates),
        eligibility_sha256=bytes_digest(canonical_bytes(list(candidates))),
        eligible_requests=len(selection.candidates),
    )
    plan_artifact, shard_artifact = (
        put(repository, run_id, plan),
        put(repository, run_id, shard),
    )
    member_artifacts = [put(repository, run_id, m) for _, m, _ in members]
    with repository.execution_transaction(run_id, session.token):
        if _has_stop_command(repository, run_id):
            raise LifecycleError("validation", "OpenAI Batch retry is stopped")
        register(repository, run_id, plan_artifact)
        repository.authorize_retry(
            RetryAuthorization(
                run_id=run_id,
                operation_id=command.retry_id,
                allow_completed=False,
                selector_sha256=plan_artifact.sha256,
            )
        )
        register(repository, run_id, source)
        register(repository, run_id, shard_artifact)
        repository.connection.execute(
            "INSERT INTO batches(run_id,batch_uid,state,provider,mode,membership_sha256,created_at) "
            "VALUES (?,?,'prepared','openai','batch_native',?,?)",
            (run_id, shard_id, shard.membership_sha256, utc_now()),
        )
        repository.connection.execute(
            "INSERT INTO batch_preparations VALUES (?,?,?,?,?)",
            (
                run_id,
                shard_id,
                ordinal,
                shard_artifact.sha256,
                canonical_bytes(shard).decode(),
            ),
        )
        for offset, ((attempt, member, tasks), artifact) in enumerate(
            zip(members, member_artifacts, strict=True)
        ):
            register(repository, run_id, artifact)
            repository.create_attempt(attempt, tasks)
            repository.connection.execute(
                "INSERT INTO batch_members VALUES (?,?,?,?)",
                (run_id, shard_id, attempt.attempt_id, offset),
            )
            repository.connection.execute(
                "INSERT INTO batch_prepared_members VALUES (?,?,?,?,?,?,?)",
                (
                    run_id,
                    shard_id,
                    member.member_key,
                    attempt.attempt_id,
                    member.position,
                    artifact.sha256,
                    canonical_bytes(member).decode(),
                ),
            )
    session.checkpoint("after_openai_retry_attempts", command.retry_id)
    return plan


def _eligibility(
    session: OpenAIBatchSession,
    command: OpenAIBatchRetryCommand,
    scratch: Path,
    plan: RetryPlan | None = None,
) -> tuple[OpenAIBatchRetrySelection, tuple[OpenAIBatchRetryRequest, ...]]:
    repository, run_id = session.repository, session.run_id
    repository.require_owner(run_id, session.token)
    if _has_stop_command(repository, run_id):
        raise LifecycleError("validation", "OpenAI Batch retry is stopped")
    session.budget.remaining()
    selection = _select(
        session.root,
        run_id,
        bundle_id=command.bundle_id,
        scratch_directory=scratch,
        request_uids=plan.request_uids if plan is not None else None,
        operation_id=plan.retry_id if plan is not None else None,
    )
    requested = plan.request_uids if plan is not None else command.request_uids
    requested_set = set(requested or ())
    candidates = tuple(
        row
        for row in selection.candidates
        if requested is None or row.request_uid in requested_set
    )
    if (
        selection.source_manifest_sha256 != session.manifest_sha256
        or not candidates
        or (requested is not None and len(candidates) != len(requested))
        or (
            plan is not None
            and (
                selection.audit_manifest_sha256 != plan.audit_manifest_sha256
                or bytes_digest(canonical_bytes(list(candidates)))
                != plan.eligibility_sha256
            )
        )
    ):
        raise LifecycleError(
            "validation",
            "OpenAI Batch retry requires verified expiration for every selected request",
        )
    session.budget.remaining()
    return selection, candidates


def retry_journal(
    repository: Repository, plan: RetryPlan, *, through_event: int | None = None
) -> list[BatchOperationIntentV1]:
    """Load only the two sequence-one identities permitted for the retry shard."""
    rows = repository.connection.execute(
        "SELECT record_json,intent_sha256 FROM batch_operations o "
        "WHERE run_id=? AND shard_id=? AND (? IS NULL OR EXISTS ("
        "SELECT 1 FROM events e WHERE e.run_id=o.run_id AND e.kind='artifact_registered' "
        "AND e.entity_kind='artifact' AND e.entity_id=o.intent_sha256 AND e.event_seq<=?)) "
        "ORDER BY rowid LIMIT 3",
        (plan.run_id, plan.shard.shard_id, through_event, through_event),
    ).fetchall()
    if len(rows) > 2:
        raise IntegrityError("OpenAI Batch retry has conflicting operation intents")
    intents = [BatchOperationIntentV1.model_validate_json(row[0]) for row in rows]
    for offset, intent in enumerate(intents):
        logical = semantic_digest(
            "batch-logical-operation-v1",
            [plan.run_id, plan.shard.shard_id, intent.kind, intent.remote_id],
        )
        if (
            intent.kind != ("upload", "create")[offset]
            or (
                intent.run_id,
                intent.shard_id,
                intent.manifest_sha256,
                intent.service_id,
                intent.sequence,
            )
            != (
                plan.run_id,
                plan.shard.shard_id,
                plan.source_manifest_sha256,
                plan.shard.context.service_id,
                1,
            )
            or intent.predecessor_sha256 is not None
            or (intent.logical_id, intent.instance_id)
            != (logical, semantic_digest("batch-operation-instance-v1", [logical, 1]))
            or bytes_digest(canonical_bytes(intent)) != rows[offset][1]
            or read_registered_metadata(repository, plan.run_id, rows[offset][1])
            != canonical_bytes(intent)
        ):
            raise IntegrityError("OpenAI Batch retry intent differs from its journal")
    if intents and (
        intents[0].remote_id is not None
        or intents[0].payload_sha256 != plan.shard.input.sha256
    ):
        raise IntegrityError("OpenAI Batch retry upload intent differs from its plan")
    return intents


def retry_receipt(
    session: OpenAIBatchSession,
    intent: BatchOperationIntentV1,
    *,
    projected_required: bool = False,
) -> BatchOperationReceiptV1 | None:
    receipt = read_reference(
        session.repository,
        session.run_id,
        session.receipt_reference(intent.instance_id),
        BatchOperationReceiptV1,
        bounded_reads=True,
    )
    projected = latest(
        session.repository,
        session.run_id,
        "operation",
        intent.instance_id,
        BatchOperationReceiptV1,
        require_retained=True,
        bounded_reads=True,
    )
    if (projected_required and projected is None) or (
        projected is not None and projected != receipt
    ):
        raise IntegrityError("OpenAI Batch retry receipt differs from its projection")
    if receipt is not None:
        receipt = session.adapter.decode_receipt(canonical_bytes(receipt), intent)
        if receipt.outcome != "accepted":
            raise IntegrityError("OpenAI Batch retry has no accepted receipt")
    return receipt


def verify_retry_create(
    session: OpenAIBatchSession, plan: RetryPlan, intent: BatchOperationIntentV1
) -> None:
    intents = retry_journal(session.repository, plan)
    if len(intents) != 2 or intents[1] != intent:
        raise IntegrityError("OpenAI Batch retry lacks its create intent")
    upload = retry_receipt(session, intents[0], projected_required=True)
    if (
        upload is None
        or intent.remote_id != upload.remote_id
        or intent.payload_sha256
        != bytes_digest(
            session.adapter.create_payload(session.manifest_sha256, plan.shard, upload)
        )
    ):
        raise IntegrityError(
            "OpenAI Batch retry create differs from its accepted upload"
        )

    submission = session.repository.get_submission(session.run_id, intent.instance_id)
    if (submission.batch_uid, submission.correlation_id, submission.payload_sha256) != (
        plan.shard.shard_id,
        intent.instance_id,
        intent.payload_sha256,
    ):
        raise IntegrityError(
            "OpenAI Batch retry submission differs from its create intent"
        )
    if submission.certainty == "accepted":
        receipt = retry_receipt(session, intent, projected_required=True)
        if receipt is None or receipt.remote_id != submission.remote_id:
            raise IntegrityError(
                "OpenAI Batch retry accepted job differs from its receipt"
            )


async def _recover(
    session: OpenAIBatchSession, intent: BatchOperationIntentV1
) -> BatchOperationReceiptV1 | None:
    receipt = retry_receipt(session, intent)
    if receipt is None:
        raw = await session.budget.call(
            lambda: session.adapter.reconcile_operation(intent)
        )
        if raw is None:
            return None
        receipt = session.adapter.decode_receipt(raw, intent)
        if receipt.outcome != "accepted":
            return None
        if intent.kind == "create":
            session.assert_create_projection_consistent(intent, receipt)
        session.accept_receipt(intent, receipt)
    elif not session.repository.connection.execute(
        "SELECT 1 FROM batch_facts WHERE run_id=? AND kind='operation' AND entity_id=?",
        (session.run_id, intent.instance_id),
    ).fetchone():
        if intent.kind == "create":
            submission = session.repository.get_submission(
                session.run_id, intent.instance_id
            )
            session._project_recovered_create(submission, intent, receipt)
        else:
            session.budget.reconcile_step()
            session.accept_receipt(intent, receipt)
    return receipt


async def dispatch_retry(
    session: OpenAIBatchSession,
    command: OpenAIBatchRetryCommand,
    scratch: Path,
    *,
    require_capacity: Callable[[], None] | None = None,
) -> tuple[RetryPlan, BatchOperationReceiptV1 | None]:
    repository, run_id = session.repository, session.run_id
    plan = read_plan(repository, run_id, command.retry_id)
    if plan is None:
        selection, candidates = _eligibility(session, command, scratch)
        if require_capacity is not None:
            require_capacity()
        plan = _prepare(session, command, selection, candidates)
    elif plan.command != command:
        raise LifecycleError(
            "validation", "OpenAI Batch retry ID is bound to a different selection"
        )
    from judgmentllm.execution.native_batch import members_for_manifest

    authorized = verify_retry_members(
        repository,
        session.manifest,
        plan.shard,
        tuple(members_for_manifest(repository, run_id, plan.shard.shard_id)),
    )

    def guard() -> None:
        if read_plan(repository, run_id, command.retry_id) != authorized:
            raise IntegrityError("OpenAI Batch retry authorization changed")
        _eligibility(session, command, scratch, authorized)
        if require_capacity is not None:
            require_capacity()

    intents = retry_journal(session.repository, plan)
    if len(intents) == 2:
        verify_retry_create(session, plan, intents[1])
        return plan, await _recover(session, intents[1])
    session.retry_forward = (plan.shard.shard_id, guard)
    guard()
    if intents:
        uploaded = await _recover(session, intents[0])
    else:
        payload = session.shard_payload(plan.shard)
        if not _untouched(session, plan.shard):
            raise IntegrityError("OpenAI Batch cannot prove the retry upload is unsent")
        uploaded = await session.mutate(plan.shard, "upload", payload)
    if uploaded is None:
        return plan, None
    guard()
    if not _untouched(session, plan.shard, uploaded=uploaded):
        raise IntegrityError("OpenAI Batch cannot prove the retry create is unsent")
    created = await session.mutate(
        plan.shard,
        "create",
        session.adapter.create_payload(session.manifest_sha256, plan.shard, uploaded),
        uploaded.remote_id,
    )
    return (
        plan,
        created if created is not None and created.outcome == "accepted" else None,
    )


def retry_counts(
    repository: Repository, plan: RetryPlan, *, accepted: bool
) -> dict[str, int]:
    count = repository.connection.execute(
        "SELECT count(*) FROM batch_prepared_members m "
        "WHERE m.run_id=? AND m.shard_id=? AND NOT EXISTS ("
        "SELECT 1 FROM attempt_tasks t WHERE t.run_id=m.run_id AND t.attempt_id=m.attempt_id "
        "AND NOT EXISTS (SELECT 1 FROM results r WHERE r.run_id=t.run_id AND r.attempt_id=t.attempt_id "
        "AND r.task_id=t.task_id AND r.status='complete'))",
        (plan.run_id, plan.shard.shard_id),
    ).fetchone()[0]
    return {
        "eligible_requests": plan.eligible_requests,
        "selected_requests": len(plan.request_uids),
        "retried_requests": len(plan.request_uids) if accepted else 0,
        "successful_requests": count,
        "remaining_failed_requests": len(plan.request_uids) - count,
    }


def retry_command(
    retry_id: str, bundle_id: str, request_uids: Sequence[str] | None
) -> OpenAIBatchRetryCommand:
    if isinstance(request_uids, str) or (
        request_uids is not None
        and (not request_uids or len(set(request_uids)) != len(request_uids))
    ):
        raise LifecycleError(
            "validation", "Select distinct original OpenAI Batch request UIDs"
        )
    return OpenAIBatchRetryCommand(
        retry_id=retry_id,
        bundle_id=bundle_id,
        request_uids=tuple(sorted(request_uids)) if request_uids is not None else None,
    )
