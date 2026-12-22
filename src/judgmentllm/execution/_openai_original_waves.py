"""Dispatch and collect sealed original Responses jobs in order."""

from __future__ import annotations

import asyncio
import hmac
import secrets
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypeVar, cast

from pydantic import Field

from judgmentllm._auth import _resolve_credentials
from judgmentllm._batch_wave_reservation import require_wave_run_open
from judgmentllm.batch_models import (
    OPENAI_BATCH_ROLES,
    OPENAI_ORDINARY_MAX_ESTIMATED_INPUT_TOKENS,
    BatchCursorV1,
    BatchMemberV1,
    BatchOperationIntentV1,
    BatchOperationReceiptV1,
    BatchRunStatusV1,
    BatchSubmitLimitsV1,
    OpenAIBatchShardV1,
    OpenAIOrdinaryPartitionV1,
    OpenAIOriginalJobV1,
    padded_input_tokens,
)
from judgmentllm.config import RunSpecification
from judgmentllm.evidence._base import EvidenceModel
from judgmentllm.execution._batch_processing import was_capacity_deferred
from judgmentllm.execution._openai_batch_admission import (
    DirectSender,
    _direct_create_identity,
    _direct_store_identity,
    _read_original_create_receipt,
    _require_direct_generation,
    _require_single_fact,
    _retry_account_error,
    _sender_intents,
    has_study_approval,
    requires_study_approval,
)
from judgmentllm.execution._openai_batch_wave import (
    _untouched,
    require_collector_eof,
)
from judgmentllm.execution.batch_settled import require_create_at_cut
from judgmentllm.execution.native_batch import (
    BatchSession,
    BudgetExhausted,
    CollectWaitScope,
    Fault,
    InvocationBudget,
    members_for_manifest,
)
from judgmentllm.execution.openai_batch import (
    OpenAIBatchSession,
    extend_result_prefix,
    original_source_read_steps,
    original_upload_read_steps,
    result_prefix,
    source_id,
)
from judgmentllm.execution.openai_batch_audit import verify_openai_member_evidence
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.models import ID
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import SHA256, IntegrityError
from judgmentllm.persistence.native_batch import (
    BATCH_METADATA_MAX_BYTES,
    latest,
    put,
    read_reference,
    rows,
    stopped,
)
from judgmentllm.preparation.batch import (
    initial_batch_member_ids,
    iter_verified_batch_shards,
    iter_verified_openai_study_shards,
    shard_membership_digest,
    verified_shard_rows,
)
from judgmentllm.preparation.freezing import FileGenerationWitnesses
from judgmentllm.providers.batch_protocol import BatchEvidenceWithheld
from judgmentllm.providers.openai_batch import OpenAIBatchAdapter

if TYPE_CHECKING:
    from judgmentllm.execution._openai_batch_retry_dispatch import RetryPlan
    from judgmentllm.persistence.repository import Repository
    from judgmentllm.preparation.manifest import ExecutableRunManifestV13

# pyright: reportPrivateUsage=false

ACCOUNT = "openai-original-wave-account"
CLAIM = "openai-original-wave:"
STUDY_STATUS_PAGE_SIZE = 128
T = TypeVar("T", bound=EvidenceModel)


class ReleasedJob(EvidenceModel):
    create_sha256: SHA256
    terminal_status_sha256: SHA256
    exhausted_cursor_sha256s: tuple[SHA256, ...]


class OriginalWaveClaim(EvidenceModel):
    source_manifest_sha256: SHA256
    shard_id: ID
    account_sha256: SHA256
    previous_release: ReleasedJob | None
    estimated_input_tokens: int = Field(
        gt=0, le=OPENAI_ORDINARY_MAX_ESTIMATED_INPUT_TOKENS
    )


def wave_record_type(entity: str) -> type[EvidenceModel] | None:
    if entity == ACCOUNT:
        return DirectSender
    return OriginalWaveClaim if entity.startswith(CLAIM) else None


@dataclass(frozen=True, slots=True)
class OriginalJob:
    shard: OpenAIBatchShardV1
    members: tuple[BatchMemberV1, ...]
    claim: OriginalWaveClaim | None
    intents: tuple[BatchOperationIntentV1, ...]
    upload: BatchOperationReceiptV1 | None
    create: BatchOperationReceiptV1 | None
    estimated_input_tokens: int | None


def _digest(model: EvidenceModel) -> str:
    return bytes_digest(canonical_bytes(model))


def _owned_fact(
    repository: Repository, run_id: str, entity: str, model: type[T]
) -> T | None:
    _require_single_fact(repository, run_id, entity)
    value = latest(
        repository,
        run_id,
        "cursor",
        entity,
        model,
        require_retained=True,
        bounded_reads=True,
    )
    if (
        value is not None
        and not repository.connection.execute(
            "SELECT 1 FROM events WHERE run_id=? AND kind='artifact_registered' "
            "AND entity_kind='artifact' AND entity_id=? AND owner_token IS NOT NULL",
            (run_id, _digest(value)),
        ).fetchone()
    ):
        raise IntegrityError("OpenAI Batch wave lacks its owned registration")
    return value


def _account(repository: Repository, run_id: str) -> DirectSender | None:
    value = _owned_fact(repository, run_id, ACCOUNT, DirectSender)
    if value is not None and (
        value.store_sha256 != _direct_store_identity(repository)
        or not repository.connection.execute(
            "SELECT 1 FROM events WHERE run_id=? AND kind='artifact_registered' "
            "AND entity_kind='artifact' AND entity_id=? AND owner_token=?",
            (run_id, _digest(value), value.owner_token),
        ).fetchone()
    ):
        raise IntegrityError("OpenAI Batch waves require their original owned store")
    return value


def verify_wave_operation(
    repository: Repository, intent: BatchOperationIntentV1, event_high_water_mark: int
) -> None:
    """Check the retained account and wave that owned this operation at a named cut."""
    run_id, shard_id = intent.run_id, intent.shard_id
    account = _account(repository, run_id)
    claim = _owned_fact(repository, run_id, CLAIM + shard_id, OriginalWaveClaim)
    if (
        account is None
        or claim is None
        or (claim.account_sha256, claim.shard_id, claim.source_manifest_sha256)
        != (_digest(account), shard_id, intent.manifest_sha256)
    ):
        raise IntegrityError(
            "OpenAI Batch audit operation lacks its original account and wave"
        )
    identity = repository.connection.execute(
        "SELECT c.event_seq FROM events i JOIN events c ON c.run_id=i.run_id "
        "AND c.kind='artifact_registered' AND c.entity_kind='artifact' "
        "AND c.entity_id=? AND c.owner_token IS NOT NULL AND c.event_seq<i.event_seq "
        "JOIN events a ON a.run_id=c.run_id AND a.kind='artifact_registered' "
        "AND a.entity_kind='artifact' AND a.entity_id=? AND a.owner_token=? "
        "AND a.event_seq<c.event_seq WHERE i.run_id=? AND i.kind='artifact_registered' "
        "AND i.entity_kind='artifact' AND i.entity_id=? AND i.owner_token=? "
        "AND i.event_seq<=?",
        (
            _digest(claim),
            _digest(account),
            account.owner_token,
            run_id,
            _digest(intent),
            intent.owner_token,
            event_high_water_mark,
        ),
    ).fetchone()
    if identity is None:
        raise IntegrityError(
            "OpenAI Batch audit operation lacks owned registration at its cut"
        )
    release = claim.previous_release
    if release is not None:
        for digest in (
            release.create_sha256,
            release.terminal_status_sha256,
            *release.exhausted_cursor_sha256s,
        ):
            if not repository.connection.execute(
                "SELECT 1 FROM events WHERE run_id=? AND entity_kind='artifact' "
                "AND kind='artifact_registered' AND entity_id=? AND owner_token IS NOT NULL "
                "AND event_seq<?",
                (run_id, digest, identity[0]),
            ).fetchone():
                raise IntegrityError(
                    "OpenAI Batch audit wave lacks original release evidence"
                )


def _key_mac(key: str, run_id: str, seal: str, store: str, nonce: str) -> str:
    return hmac.digest(
        key.encode(), canonical_bytes([ACCOUNT, run_id, seal, store, nonce]), "sha256"
    ).hex()


def _study_members(
    repository: Repository,
    manifest: ExecutableRunManifestV13,
    shard: OpenAIBatchShardV1,
    files: FileGenerationWitnesses | None = None,
) -> tuple[BatchMemberV1, ...]:
    """Verify one job's sealed member list and its registry crosswalk on demand."""
    run_id = manifest.run_id
    store = ArtifactStore(
        repository.run_directory(run_id),
        create=False,
        bounded_reads=True,
        verify_open=files.open if files is not None else None,
    )
    registered = repository.connection.execute(
        "SELECT b.position,b.attempt_id,m.position,m.member_key,m.record_json,m.receipt_sha256 "
        "FROM batch_members b LEFT JOIN batch_prepared_members m "
        "ON m.run_id=b.run_id AND m.attempt_id=b.attempt_id AND m.shard_id=b.batch_uid "
        "WHERE b.run_id=? AND b.batch_uid=? ORDER BY b.position LIMIT ?",
        (run_id, shard.shard_id, shard.member_count + 1),
    )
    members: list[BatchMemberV1] = []
    for offset, attempt, position, key, record, receipt in registered:
        if receipt is None:
            raise IntegrityError("OpenAI Batch job lacks its sealed member receipt")
        raw = store.read(
            repository.get_registered_artifact(run_id, receipt),
            max_bytes=BATCH_METADATA_MAX_BYTES,
        )
        member = BatchMemberV1.model_validate_json(raw)
        if (
            raw != record.encode()
            or canonical_bytes(member) != raw
            or (offset, run_id, shard.shard_id, position, key, attempt)
            != (
                len(members),
                member.run_id,
                member.shard_id,
                member.position,
                member.member_key,
                member.attempt_id,
            )
        ):
            raise IntegrityError("OpenAI Batch job differs from its member crosswalk")
        if members and member.position != members[-1].position + 1:
            raise IntegrityError("OpenAI Batch job has noncontiguous sealed members")
        members.append(member)
    if len(
        members
    ) != shard.member_count or shard.membership_sha256 != shard_membership_digest(
        manifest, members
    ):
        raise IntegrityError("OpenAI Batch job membership differs from the seal")
    return tuple(members)


def _estimate(
    partition: OpenAIOrdinaryPartitionV1,
    shard: OpenAIBatchShardV1,
    members: tuple[BatchMemberV1, ...],
) -> int:
    if (
        any(
            member.parent_receipt_sha256 is not None
            or (member.attempt_id, member.member_key)
            != initial_batch_member_ids(shard.run_id, member.request_uid)
            for member in members
        )
        or sum(member.row_bytes for member in members) != shard.input.byte_length
    ):
        raise IntegrityError(
            "OpenAI Batch prepared members differ from their sealed input"
        )
    estimate = sum(padded_input_tokens(member.row_bytes) for member in members)
    if partition.queue_budget is not None and estimate > partition.queue_budget:
        raise IntegrityError(
            "OpenAI Batch job exceeds its sealed queue planning allowance"
        )
    return estimate


def _read_jobs(
    repository: Repository,
    manifest: ExecutableRunManifestV13,
    seal: str,
    account: DirectSender | None,
    adapter: OpenAIBatchAdapter,
) -> Iterator[OriginalJob]:
    run_id = manifest.run_id
    partition = manifest.ordinary_partition
    assert partition is not None
    previous: BatchOperationReceiptV1 | None = None
    provider_capacity = partition.original_admission == "provider_capacity"
    unaccepted = False
    if repository.connection.execute(
        "SELECT 1 FROM batch_operations o LEFT JOIN batch_preparations p "
        "ON p.run_id=o.run_id AND p.shard_id=o.shard_id "
        "WHERE o.run_id=? AND p.ordinal IS NULL LIMIT 1",
        (run_id,),
    ).fetchone():
        raise IntegrityError("OpenAI original waves contain an unsealed operation")
    study = partition.envelope_version == 3
    shards = (
        (
            (shard, ())
            for shard in iter_verified_openai_study_shards(repository, manifest)
        )
        if study
        else iter_verified_batch_shards(
            repository,
            manifest,
            through=manifest.batch_shard_count - 1,
            bounded_reads=True,
        )
    )
    for raw_shard, members in shards:
        shard = cast(OpenAIBatchShardV1, raw_shard)
        if (
            shard.member_count > partition.max_requests
            or shard.input.byte_length > partition.max_input_bytes
        ):
            raise IntegrityError("OpenAI Batch job exceeds its sealed envelope")
        estimate = (
            shard.estimated_input_tokens
            if study
            else _estimate(partition, shard, members)
        )
        claim = _owned_fact(
            repository, run_id, CLAIM + shard.shard_id, OriginalWaveClaim
        )
        operations = repository.connection.execute(
            "SELECT record_json,intent_sha256 FROM batch_operations "
            "WHERE run_id=? AND shard_id=? ORDER BY rowid LIMIT 3",
            (run_id, shard.shard_id),
        ).fetchall()
        if claim is None:
            if (
                operations
                or repository.connection.execute(
                    "SELECT 1 FROM submissions WHERE run_id=? AND batch_uid=? "
                    "UNION ALL SELECT 1 FROM batches WHERE run_id=? AND batch_uid=? "
                    "AND remote_id IS NOT NULL LIMIT 1",
                    (run_id, shard.shard_id, run_id, shard.shard_id),
                ).fetchone()
            ):
                raise IntegrityError("OpenAI Batch operation lacks its original wave")
            job = OriginalJob(shard, members, None, (), None, None, estimate)
        else:
            if (
                account is None
                or (estimate is not None and claim.estimated_input_tokens != estimate)
                or (
                    partition.queue_budget is not None
                    and claim.estimated_input_tokens > partition.queue_budget
                )
                or (
                    (unaccepted or claim.previous_release is not None)
                    if provider_capacity
                    else shard.ordinal != 0 and previous is None
                )
                or (
                    claim.source_manifest_sha256,
                    claim.shard_id,
                    claim.account_sha256,
                    claim.previous_release.create_sha256
                    if claim.previous_release
                    else None,
                )
                != (
                    seal,
                    shard.shard_id,
                    _digest(account),
                    _digest(previous)
                    if not provider_capacity and previous is not None
                    else None,
                )
            ):
                raise IntegrityError(
                    "OpenAI Batch claim differs from its original wave"
                )
            intents = _sender_intents(
                repository,
                seal,
                shard,
                None,
                operations,
                bounded_reads=True,
                owned_claim=_digest(claim),
            )
            upload = _upload_receipt(repository, seal, adapter, shard, intents)
            create = _read_original_create_receipt(
                repository,
                seal,
                adapter,
                shard,
                intents,
                allow_missing=True,
                direct=True,
                bounded_reads=True,
                per_shard=True,
            )
            job = OriginalJob(
                shard, members, claim, tuple(intents), upload, create, estimate
            )
        yield job
        previous = job.create
        unaccepted |= job.create is None


def _upload_receipt(
    repository: Repository,
    seal: str,
    adapter: OpenAIBatchAdapter,
    shard: OpenAIBatchShardV1,
    intents: list[BatchOperationIntentV1],
) -> BatchOperationReceiptV1 | None:
    if not intents:
        return None
    upload = intents[0]
    logical = semantic_digest(
        "batch-logical-operation-v1", [shard.run_id, shard.shard_id, "upload", None]
    )
    if (
        upload.logical_id,
        upload.instance_id,
        upload.payload_sha256,
        upload.remote_id,
    ) != (
        logical,
        semantic_digest("batch-operation-instance-v1", [logical, 1]),
        shard.input.sha256,
        None,
    ) or upload.manifest_sha256 != seal:
        raise IntegrityError("OpenAI Batch upload differs from sealed input")
    receipt = read_reference(
        repository,
        shard.run_id,
        BatchSession.receipt_reference(upload.instance_id),
        BatchOperationReceiptV1,
        bounded_reads=True,
    )
    _require_single_fact(repository, shard.run_id, upload.instance_id, kind="operation")
    projected = latest(
        repository,
        shard.run_id,
        "operation",
        upload.instance_id,
        BatchOperationReceiptV1,
        require_retained=True,
        bounded_reads=True,
    )
    if projected is not None and projected != receipt:
        raise IntegrityError("OpenAI Batch upload receipt differs from its projection")
    if receipt is not None:
        adapter.decode_receipt(canonical_bytes(receipt), upload)
        if receipt.outcome != "accepted":
            raise IntegrityError("OpenAI Batch upload receipt is not accepted")
    return receipt


def original_jobs(
    repository: Repository,
    manifest: ExecutableRunManifestV13,
    seal: str,
    *,
    offset: int = 0,
) -> tuple[OpenAIOriginalJobV1, ...]:
    run_id = manifest.run_id
    partition = manifest.ordinary_partition
    assert partition is not None
    study = partition.envelope_version == 3
    jobs = _read_jobs(
        repository,
        manifest,
        seal,
        _account(repository, run_id),
        OpenAIBatchAdapter(manifest.batch_context),
    )
    return tuple(
        OpenAIOriginalJobV1(
            ordinal=job.shard.ordinal,
            shard_id=job.shard.shard_id,
            state=(
                "accepted"
                if job.create is not None
                else "acceptance_uncertain"
                if (len(job.intents) == 2 or (job.intents and job.upload is None))
                else "upload_accepted"
                if job.upload is not None
                else "capacity_waiting"
                if was_capacity_deferred(repository, run_id, job.shard.shard_id)
                else "ready"
                if job.claim is not None
                or job.shard.ordinal == 0
                or partition.original_admission == "provider_capacity"
                else "capacity_waiting"
            ),
            acceptance=_direct_create_identity(job.shard, seal, job.create)
            if job.create is not None
            else None,
            members=job.shard.member_count if study else None,
            input_bytes=job.shard.input.byte_length if study else None,
            estimated_input_tokens=job.shard.estimated_input_tokens,
            split_reason=job.shard.split_reason,
            collected_members=(
                repository.connection.execute(
                    "SELECT count(*) FROM batch_member_receipts WHERE run_id=? AND submission_id=?",
                    (run_id, job.create.instance_id),
                ).fetchone()[0]
                if job.create is not None
                else 0
            )
            if study
            else None,
        )
        for job in jobs
        if not study or offset <= job.shard.ordinal < offset + STUDY_STATUS_PAGE_SIZE
    )


def _original_release(
    session: OpenAIBatchSession,
    job: OriginalJob,
    *,
    files: FileGenerationWitnesses | None = None,
    recheck: bool = False,
) -> ReleasedJob | None:
    if job.create is None:
        return None
    members = (
        None
        if recheck
        else job.members
        or _study_members(session.repository, session.manifest, job.shard, files)
    )
    return _release(
        session, job.shard, members, (job.intents[-1], job.create), files=files
    )


def _release(
    session: OpenAIBatchSession,
    shard: OpenAIBatchShardV1,
    members: Iterable[BatchMemberV1] | None,
    accepted: tuple[BatchOperationIntentV1, BatchOperationReceiptV1],
    *,
    for_retry_wait: bool = False,
    files: FileGenerationWitnesses | None = None,
) -> ReleasedJob | None:
    """Release only an accepted terminal job with collector-owned EOF and exact results."""
    intent, receipt = accepted
    repository, run_id = session.repository, session.run_id
    session.budget.read_ready()
    submission = repository.get_submission(run_id, receipt.instance_id)
    if (
        for_retry_wait or shard.ordinal >= session.manifest.batch_shard_count
    ) and session.intent_for(submission) != accepted:
        raise IntegrityError("OpenAI Batch release acceptance changed")
    status = session.status_fact(
        receipt.instance_id, require_retained=True, bounded_reads=True
    )
    if (
        status is None
        or status.state == "running"
        or (for_retry_wait and status.provider_state not in ("completed", "expired"))
        or session.source_settlement(
            shard,
            submission,
            status,
            intent,
            receipt,
            require_retained=True,
            bounded_reads=True,
        )
        != "settled"
    ):
        return None
    if repository.connection.execute(
        "SELECT 1 FROM batch_facts WHERE run_id=? AND kind='conflict' LIMIT 1",
        (run_id,),
    ).fetchone():
        return None
    events, facts = repository.connection.execute(
        "SELECT (SELECT max(event_seq) FROM events WHERE run_id=?),"
        "(SELECT max(fact_seq) FROM batch_facts WHERE run_id=?)",
        (run_id, run_id),
    ).fetchone()
    require_create_at_cut(
        repository, run_id, facts, (receipt.instance_id, _digest(receipt))
    )
    observed: dict[str, tuple[BatchCursorV1, dict[int, str]]] = {}
    for role in OPENAI_BATCH_ROLES:
        if status.file_for(role) is None:
            continue
        source = source_id(
            session.manifest_sha256, shard.shard_id, receipt.instance_id, role
        )
        cursor = session.cursor(source, bounded_reads=True)
        assert cursor is not None and cursor.exhausted
        require_collector_eof(
            repository, cursor, fact_high_water_mark=facts, event_high_water_mark=events
        )
        observed[source] = (cursor, {})
    proof = ReleasedJob(
        create_sha256=_digest(receipt),
        terminal_status_sha256=_digest(status),
        exhausted_cursor_sha256s=tuple(
            _digest(cursor) for cursor, _ in observed.values()
        ),
    )
    if members is None:
        # Follow-up guards run under the same owner as the full proof. The
        # registered member/result links are immutable. Recheck source facts
        # above and each verified artifact generation before forwarding.
        assert files is not None
        files.require_unchanged()
        session.budget.read_ready()
        return proof
    store = ArtifactStore(
        session.store.root,
        create=False,
        bounded_reads=True,
        verify_open=files.open if files is not None else None,
    )
    for member in members:
        session.budget.read_ready()
        if files is not None:
            reference = store.reference_path(f"batch/members/{member.member_key}.json")
            if not reference.is_file():
                return None
            files.record(reference)
        linked = session._bound_member_receipt(member, submission)
        results_for_member = repository.get_results_for_attempt(
            run_id, member.attempt_id
        )
        tasks = repository.attempt_task_ids(run_id, member.attempt_id)
        if (
            linked is None
            or not tasks
            or tuple(row.task_id for row in results_for_member) != tasks
        ):
            return None
        source = observed.get(linked.source_id)
        if (
            source is None
            or linked.source_position in source[1]
            or linked.retained.relative_path is None
        ):
            raise IntegrityError(
                "OpenAI Batch release member differs from its source evidence"
            )
        verify_openai_member_evidence(
            repository,
            store,
            session.manifest,
            member,
            linked,
            tasks,
            submission_id=submission.submission_id,
            event_high_water_mark=events,
        )
        if any(
            (
                row.run_id,
                row.request_uid,
                row.attempt_id,
                row.manifest_sha256,
                row.raw_response_path,
            )
            != (
                run_id,
                member.request_uid,
                member.attempt_id,
                session.manifest_sha256,
                linked.retained.relative_path,
            )
            for row in results_for_member
        ):
            raise IntegrityError(
                "OpenAI Batch release results differ from their member receipt"
            )
        source[1][linked.source_position] = linked.retained.sha256
    for source_id_value, (cursor, positions) in observed.items():
        if cursor.position != len(positions) or any(
            i >= cursor.position for i in positions
        ):
            return None
        prefix = result_prefix(source_id_value)
        for position in range(cursor.position):
            prefix = extend_result_prefix(prefix, position, positions[position])
        if prefix != cursor.prefix_sha256:
            raise IntegrityError("OpenAI Batch release differs from its EOF prefix")
    if files is not None:
        files.require_unchanged()
    session.budget.read_ready()
    return proof


async def control_original_waves(
    action: str,
    run_id: str,
    root: Path,
    manifest: ExecutableRunManifestV13,
    budget: InvocationBudget,
    *,
    spec: RunSpecification | None,
    limits: BatchSubmitLimitsV1 | None,
    fault: Fault | None,
    alternate_authorities: tuple[object, ...],
    use_frozen_snapshot: bool,
    publish_settled_cut: bool,
) -> BatchRunStatusV1:
    from judgmentllm.native_batch import _batch_status, _errors
    from judgmentllm.openai_batch_transport import require_sdk

    with _errors(run_id, root):
        if (
            action == "cancel"
            or any(value is not None for value in alternate_authorities)
            or (use_frozen_snapshot or publish_settled_cut)
        ):
            raise LifecycleError(
                "unsupported_capability",
                "OpenAI original Batch waves require ordinary controls and original settings",
            )
        if limits is not None and action != "submit":
            raise LifecycleError("validation", "Batch submit limits require submit")
        _require_control_bounds(budget, manifest.ordinary_partition)
        if action != "stop":
            require_sdk()
        adapter = OpenAIBatchAdapter(manifest.batch_context, budget=budget)
        adapter.reconcile_uploads = False
        outcome: Literal["ok", "partial", "error"] = "ok"
        with OpenAIBatchSession(run_id, root, adapter, budget, fault) as session:
            assert isinstance(session, OpenAIBatchSession)
            if session.manifest != manifest or has_study_approval(
                session.repository, run_id
            ):
                raise IntegrityError("OpenAI Batch is missing ordinary wave authority")
            try:
                if action == "stop":
                    session.stop(remote=False)
                else:
                    wave_outcome = await _drive(
                        session, action=action, limits=limits, spec=spec
                    )
                    if wave_outcome is not None:
                        outcome = wave_outcome
                    elif action == "wait":
                        outcome = await session.wait_collect(spec, False)
                    if outcome == "ok":
                        session.finish()
                if budget.external_cancelled():
                    raise asyncio.CancelledError
            except asyncio.CancelledError as error:
                if budget.waiting:
                    budget.latch_wait_cancellation(error)
                raise
            except (BudgetExhausted, OSError, BatchEvidenceWithheld):
                if budget.external_cancelled():
                    raise asyncio.CancelledError from None
                outcome = "partial"
                if budget.scheduled is not None:
                    budget.scheduled.interrupted = True
            finally:
                await budget.close_reader(adapter)
            status = _batch_status(run_id, root)
        if session.selection_pending and status.collection is not None:
            codes = set(status.collection.codes)
            if session.collection_budget_unfit:
                codes.add("collection_budget_unfit")
            status = status.model_copy(
                update={
                    "collection": status.collection.model_copy(
                        update={
                            "selection_pending": True,
                            "codes": tuple(sorted(codes)),
                        }
                    )
                }
            )
        if status.outcome == "error" or status.batch.conflicts:
            outcome = "error"
        elif outcome == "ok" and (
            session.selection_pending
            or status.batch.unresolved_operations
            or (
                action in ("submit", "poll")
                and status.batch.accepted_jobs < status.batch.jobs
            )
            or (
                action in ("resume", "collect", "wait")
                and status.batch.recovery_required
            )
        ):
            outcome = "partial"
        return status.model_copy(update={"outcome": outcome})


async def _drive(
    session: OpenAIBatchSession,
    *,
    action: str,
    limits: BatchSubmitLimitsV1 | None,
    spec: RunSpecification | None,
) -> Literal["ok", "partial", "error"] | None:
    repository, run_id, manifest = session.repository, session.run_id, session.manifest
    seal = session.manifest_sha256
    account = _account(repository, run_id)
    if spec is not None:
        session.open_sources(spec, False)
    scheduled = session.budget.scheduled
    advance = scheduled if scheduled is not None and scheduled.advance_waves else None
    send = (action in ("submit", "resume") or advance is not None) and not stopped(
        repository, run_id
    )
    may_bind = send and (action == "submit" or advance is not None)
    candidate = prior = last = None
    total_bytes = 0
    for job in _read_jobs(repository, manifest, seal, account, session.adapter):
        session.budget.read_ready()
        total_bytes += job.shard.input.byte_length
        if account is None and may_bind and not _untouched(session, job.shard):
            raise IntegrityError("OpenAI Batch waves lack their original account")
        if job.create is not None:
            session.wave_creates[job.shard.shard_id] = (job.intents[-1], job.create)
        elif candidate is None:
            candidate, prior = job, last
        last = job
    if limits is not None:
        generation = manifest.generation.settings
        cap = generation.max_output_tokens if generation is not None else None
        if (
            (
                limits.max_members is not None
                and manifest.batch_member_count > limits.max_members
            )
            or (
                limits.max_input_bytes is not None
                and total_bytes > limits.max_input_bytes
            )
            or (
                limits.max_output_tokens is not None
                and (cap is None or cap > limits.max_output_tokens)
            )
        ):
            raise LifecycleError(
                "validation", "OpenAI Responses Batch exceeds its run submission limits"
            )
    if (account is None and not may_bind) or (
        account is not None and not send and not session.wave_creates
    ):
        return None
    account = _bind_account(session, account)
    study = (
        manifest.ordinary_partition is not None
        and manifest.ordinary_partition.envelope_version == 3
    )
    for intent, receipt in session.wave_creates.values():
        session.recover_verified_create(intent, receipt, recheck_scope=not study)
    if study and session.wave_creates:
        session.check_forward()
    _recover_retries(session)
    if advance is not None:
        scope = CollectWaitScope(
            seal,
            {
                receipt.instance_id: _digest(receipt)
                for _, receipt in session.wave_creates.values()
            },
        )
        if advance.scope is not None and advance.scope != scope:
            raise IntegrityError("OpenAI Batch accepted wave scope changed during wait")
        outcome = await session.wait_collect(spec, False)
        if outcome != "ok" or not send or advance.interrupted:
            return outcome
        if (
            advance.local_progress
            and asyncio.get_running_loop().time() >= session.budget.deadline
        ):
            # Collection used the regular pass deadline. Check release
            # evidence and consider any later send in a fresh pass.
            advance.pending = True
            return "partial"
        if last is not None and last.create is not None:
            if study:
                _allow_study_wave_verification(session.budget, last, None)
            release = _original_release(session, last)
            return "ok" if release is not None else "partial"
        if advance.local_progress:
            # Give the next upload a fresh pass after a collection checkpoint.
            advance.pending = True
            return "partial"
        if study:
            _allow_study_wave_verification(session.budget, prior, candidate)
        receipt = await _dispatch(session, candidate, prior, account, spec)
        if receipt is not None:
            accepted = scope.receipts
            accepted[receipt.instance_id] = _digest(receipt)
            advance.scope = CollectWaitScope(seal, accepted)
            advance.pending = advance.local_progress = True
        return "partial"
    if action == "wait":
        return None
    if action in ("collect", "resume"):
        selected = await session.collect_ready(spec, False)
        if action == "resume" and not selected:
            await session.poll()
            await session.collect_ready(spec, False)
    if action == "poll":
        await session.poll()
    if send:
        await _dispatch(session, candidate, prior, account, spec)
    return None


def _allow_study_wave_verification(
    budget: InvocationBudget, prior: OriginalJob | None, candidate: OriginalJob | None
) -> None:
    allow_study_wave_verification(
        budget,
        members=sum(
            job.shard.member_count for job in (prior, candidate) if job is not None
        ),
        bytes_to_read=candidate.shard.input.byte_length if candidate is not None else 0,
    )


def allow_study_wave_verification(
    budget: InvocationBudget, *, members: int, bytes_to_read: int
) -> None:
    """Give an authorized pass time to verify large local job evidence."""
    scheduled = budget.scheduled
    if scheduled is None or "deadline_seconds" in budget.options.model_fields_set:
        return
    budget.read_ready()
    allowance = (
        budget.options.deadline_seconds + members / 128 + bytes_to_read / (4 * 1024**2)
    )
    budget.deadline = min(
        scheduled.deadline, asyncio.get_running_loop().time() + allowance
    )


def _require_control_bounds(
    budget: InvocationBudget,
    partition: OpenAIOrdinaryPartitionV1 | None = None,
    *,
    submit: bool = False,
) -> None:
    options = budget.options
    max_steps, max_rows = 1024, 128
    deadline_limit = 30
    if partition is not None and partition.envelope_version >= 2:
        max_steps = max(
            max_steps, original_source_read_steps(partition.source_bytes) + 128
        )
        max_rows = max(max_rows, partition.max_requests)
        if partition.envelope_version >= 3:
            max_steps = max(
                max_steps,
                original_upload_read_steps(partition.max_input_bytes, reconciling=True)
                + 128,
            )
        if partition.original_admission is not None:
            if submit:
                deadline_limit = 1800
            elif budget.scheduled is not None:
                deadline_limit = 86_400
            defaults = {
                name: value
                for name, value in (
                    ("max_io_steps", max_steps),
                    ("max_result_rows", max_rows),
                    ("deadline_seconds", min(1800, deadline_limit)),
                )
                if name not in options.model_fields_set
            }
            if "deadline_seconds" in defaults:
                budget.deadline += (
                    defaults["deadline_seconds"] - options.deadline_seconds
                )
                if budget.scheduled is not None:
                    budget.deadline = min(budget.deadline, budget.scheduled.deadline)
            options = budget.options = options.model_copy(update=defaults)
    if (
        options.deadline_seconds > deadline_limit
        or options.max_polls > 30
        or options.max_io_steps > max_steps
        or options.max_result_rows > max_rows
    ):
        raise LifecycleError(
            "validation", "OpenAI original Batch control exceeds its bounds"
        )


def _bind_account(
    session: OpenAIBatchSession, account: DirectSender | None, *, retrying: bool = False
) -> DirectSender:
    repository, run_id, seal = (
        session.repository,
        session.run_id,
        session.manifest_sha256,
    )
    session.budget.remaining()
    credentials = _resolve_credentials("openai")
    if retrying and (account is None or credentials.status != "configured"):
        raise _retry_account_error()
    key = credentials._api_key()
    if account is None:
        store = _direct_store_identity(repository)
        nonce = secrets.token_hex(32)
        account = DirectSender(
            owner_token=session.token,
            store_sha256=store,
            nonce=nonce,
            key_mac=_key_mac(key, run_id, seal, store, nonce),
        )
        session.write_fact("cursor", ACCOUNT, account)
    elif not hmac.compare_digest(
        account.key_mac,
        _key_mac(key, run_id, seal, account.store_sha256, account.nonce),
    ):
        if retrying:
            raise _retry_account_error()
        raise LifecycleError(
            "validation", "OpenAI Batch waves require their original credential"
        )
    session.adapter.bind_key(key)

    def guard_account() -> None:
        repository.require_owner(run_id, session.token)
        if _account(repository, run_id) != account:
            raise IntegrityError("OpenAI Batch original account changed")

    session.original_account_guard = guard_account
    return account


def _recover_retries(
    session: OpenAIBatchSession,
    *,
    retry_id: str | None = None,
) -> tuple[OpenAIBatchShardV1, tuple[BatchMemberV1, ...]] | None:
    from judgmentllm.execution._openai_batch_retry_dispatch import (
        retry_journal,
        retry_receipt,
        verify_retry_create,
        verify_retry_members,
    )

    repository, run_id = session.repository, session.run_id
    previous = None
    for shard in rows(
        repository,
        "batch_preparations",
        run_id,
        OpenAIBatchShardV1,
        after=session.manifest.batch_shard_count - 1,
        bounded_reads=True,
    ):
        session.budget.read_ready()
        members = tuple(members_for_manifest(repository, run_id, shard.shard_id))
        plan = verify_retry_members(repository, session.manifest, shard, members)
        intents = retry_journal(repository, plan)
        if len(intents) == 2:
            intent = intents[-1]
            verify_retry_create(session, plan, intent)
            create = retry_receipt(session, intent)
            if create is not None:
                session.recover_verified_create(intent, create)
        if plan.retry_id != retry_id:
            previous = (shard, members)
    return previous


def prepare_wave_retry(
    session: OpenAIBatchSession,
    retry_id: str,
    *,
    waiting_jobs: tuple[RetryPlan, ...] = (),
) -> Callable[[OpenAIBatchShardV1 | None], bool]:
    """Bind the saved wave account and protect the one-job queue slot."""
    repository, run_id, manifest = session.repository, session.run_id, session.manifest
    partition = manifest.ordinary_partition
    study = partition is not None and partition.envelope_version == 3
    _require_control_bounds(session.budget, partition if study else None)
    if has_study_approval(repository, run_id):
        raise IntegrityError("OpenAI Batch is missing ordinary wave authority")
    account = _account(repository, run_id)
    jobs = tuple(
        _read_jobs(
            repository, manifest, session.manifest_sha256, account, session.adapter
        )
    )
    _bind_account(session, account, retrying=True)
    for job in jobs:
        if job.create is not None:
            session.recover_verified_create(job.intents[-1], job.create)
    previous_retry = _recover_retries(session, retry_id=retry_id)
    checked: dict[str, tuple[ReleasedJob, FileGenerationWitnesses]] = {}

    def released(
        shard: OpenAIBatchShardV1,
        members: Callable[[FileGenerationWitnesses | None], Iterable[BatchMemberV1]],
    ) -> bool:
        accepted = session.wave_creates.get(shard.shard_id)
        if accepted is None:
            return False
        prior = checked.get(shard.shard_id)
        if prior is not None:
            proof, files = prior
            return (
                _release(
                    session,
                    shard,
                    None,
                    accepted,
                    for_retry_wait=bool(waiting_jobs),
                    files=files,
                )
                == proof
            )
        files = FileGenerationWitnesses() if study else None
        proof = _release(
            session,
            shard,
            members(files),
            accepted,
            for_retry_wait=bool(waiting_jobs),
            files=files,
        )
        if proof is not None and files is not None:
            checked[shard.shard_id] = (proof, files)
        return proof is not None

    def require_capacity(prior: OpenAIBatchShardV1 | None) -> bool:
        session.check_forward()
        original = jobs if waiting_jobs else jobs[-1:]
        if not all(
            released(
                job.shard,
                lambda files, selected=job: (
                    selected.members
                    or _study_members(repository, manifest, selected.shard, files)
                ),
            )
            for job in original
        ):
            raise LifecycleError(
                "validation",
                "Collect and verify all original OpenAI Batch waves before retrying",
            )
        if previous_retry is not None:
            shard, members = previous_retry
            if not released(shard, lambda _files: members):
                raise LifecycleError(
                    "validation",
                    "Reconcile and collect the existing OpenAI Batch retry before starting another",
                )
        if prior is None:
            return True
        predecessors = (
            (job.shard for job in waiting_jobs if job.shard.ordinal <= prior.ordinal)
            if waiting_jobs
            else (prior,)
        )
        return all(
            released(
                shard,
                lambda _files, selected=shard: members_for_manifest(
                    repository, run_id, selected.shard_id
                ),
            )
            for shard in predecessors
        )

    return require_capacity


async def _dispatch(
    session: OpenAIBatchSession,
    candidate: OriginalJob | None,
    prior: OriginalJob | None,
    account: DirectSender,
    spec: RunSpecification | None,
) -> BatchOperationReceiptV1 | None:
    repository, run_id, manifest = session.repository, session.run_id, session.manifest
    if candidate is None or (
        candidate.intents and (len(candidate.intents) != 1 or candidate.upload is None)
    ):
        return None
    if not _untouched(session, candidate.shard, uploaded=candidate.upload):
        raise IntegrityError("OpenAI Batch cannot prove the next operation is unsent")
    partition = manifest.ordinary_partition
    assert partition is not None
    study = partition.envelope_version == 3
    files = FileGenerationWitnesses() if study and prior is not None else None
    release = None if prior is None else _original_release(session, prior, files=files)
    if prior is not None and release is None:
        return None
    members = candidate.members or _study_members(repository, manifest, candidate.shard)
    estimate = _estimate(partition, candidate.shard, members)
    if (
        candidate.estimated_input_tokens is not None
        and candidate.estimated_input_tokens != estimate
    ):
        raise IntegrityError("OpenAI Batch demand differs from the sealed members")
    claim = OriginalWaveClaim(
        source_manifest_sha256=session.manifest_sha256,
        shard_id=candidate.shard.shard_id,
        account_sha256=_digest(account),
        previous_release=release,
        estimated_input_tokens=estimate,
    )
    entity = CLAIM + candidate.shard.shard_id
    if candidate.claim is not None and candidate.claim != claim:
        raise IntegrityError("OpenAI Batch reserved wave differs from its sealed plan")
    if session.prepared is None:
        session.open_sources(spec, False)
    assert session.prepared is not None
    if not requires_study_approval(manifest, session.prepared.spec):
        raise IntegrityError(
            "OpenAI Batch wave differs from its original Responses configuration"
        )
    _require_direct_generation(manifest)
    if not study:
        verified_shard_rows(
            ArtifactStore(session.store.root, create=False, bounded_reads=True),
            candidate.shard,
            members,
        )
    budget = session.budget
    budget.remaining()
    if not study and (
        budget.options.max_io_steps - budget.steps
        < budget.payload_steps(candidate.shard.input.byte_length) + 8
    ):
        raise LifecycleError(
            "validation", "OpenAI Batch needs more I/O steps to dispatch its wave"
        )
    require_wave_run_open(repository, run_id, session.manifest_sha256)
    if candidate.claim is None:
        session.write_fact("cursor", entity, claim)
        session.checkpoint("after_openai_original_wave", candidate.shard.shard_id)

    def guard(intent: BatchOperationIntentV1) -> None:
        require_wave_run_open(repository, run_id, session.manifest_sha256)
        if (
            intent.shard_id != candidate.shard.shard_id
            or intent.sequence != 1
            or (_owned_fact(repository, run_id, entity, OriginalWaveClaim) != claim)
            or (
                prior is not None
                and _original_release(
                    session, prior, files=files, recheck=files is not None
                )
                != release
            )
        ):
            raise IntegrityError("OpenAI Batch forward differs from its original wave")

    session.original_wave_guard = guard
    session.ordinary_can_send = True
    if candidate.upload is not None:
        intent = candidate.intents[0]
        if (
            latest(
                repository,
                run_id,
                "operation",
                intent.instance_id,
                BatchOperationReceiptV1,
            )
            is None
        ):
            session.project_receipt(
                intent, candidate.upload, put(repository, run_id, candidate.upload)
            )
    with session.upload_payload(candidate.shard) as payload:
        receipt = await session.submit_shard(candidate.shard, payload)
    return receipt if receipt is not None and receipt.outcome == "accepted" else None
