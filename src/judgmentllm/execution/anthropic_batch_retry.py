"""Explicit retries of verified expirations in an ordinary Messages Batch."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Literal, TypeVar

from pydantic import Field, TypeAdapter

from judgmentllm.anthropic_batch_transport import (
    ORDINARY_MAX_INPUT_BYTES,
    ORDINARY_RETRY_MAX_REQUESTS,
    batch_source_id,
)
from judgmentllm.batch_models import (
    ANTHROPIC_BATCH_ADMISSION_PREFIX,
    AnthropicBatchAdmissionV1,
    AnthropicBatchCreateIdentityV1,
    AnthropicBatchReadyV1,
    AnthropicBatchShardV1,
    BatchCursorV1,
    BatchMemberV1,
    BatchRunStatusV1,
)
from judgmentllm.evidence._base import EvidenceModel
from judgmentllm.execution._anthropic_batch_retry_evidence import (
    _original_receipt,  # pyright: ignore[reportPrivateUsage]
    committed_member_receipt,
)
from judgmentllm.execution.anthropic_batch import (
    AnthropicBatchSession,
    collector_eof_event,
    ordinary_batch_scope,
    read_ordinary_create_proof,
)
from judgmentllm.execution.batch_exports import (
    AnthropicBatchJobProvenanceV1,
    AnthropicBatchMemberProvenanceV1,
    BatchAuditReportV3,
    audit_lines,
    export_batch_audit,
)
from judgmentllm.execution.batch_settled import require_create_at_cut
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.models import ID
from judgmentllm.persistence.artifacts import ArtifactStore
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
    BATCH_METADATA_MAX_BYTES,
    latest,
    put,
    read_registered_metadata,
    register,
    stopped,
)
from judgmentllm.persistence.repository import ReadOnlyRepository, Repository
from judgmentllm.planning import stable_id
from judgmentllm.preparation.batch import (
    encode_row,
    frame_shard,
    members_for,
    reconstruct,
    shard_framing,
)
from judgmentllm.preparation.manifest import ExecutableRunManifestV14

RETRY_SENDER_REFERENCE = "batch/ordinary-anthropic-retry-sender.json"
RETRY_CREATE_REFERENCE = "batch/ordinary-anthropic-retry-create.json"


class AnthropicBatchRetryRequestV1(EvidenceModel):
    request_uid: ID
    task_ids: tuple[ID, ...]
    original_attempt_id: ID
    member_key: SHA256
    reason: Literal[
        "verified_expiration",
        "successful",
        "other_provider_outcome",
        "missing_member_evidence",
        "original_source_unverified",
        "retry_slot_used",
    ]


class AnthropicBatchRetrySelectionV1(EvidenceModel):
    run_id: ID
    bundle_id: SHA256
    audit_manifest_sha256: SHA256
    source_manifest_sha256: SHA256
    create_proof_sha256: SHA256
    requests: tuple[AnthropicBatchRetryRequestV1, ...]


class AnthropicBatchRetryStatusV1(BatchRunStatusV1):
    retry_id: ID
    bundle_id: SHA256
    audit_manifest_sha256: SHA256
    retry_shard_id: ID
    retry_shard_ids: tuple[ID, ...] = Field(
        default=(), exclude_if=lambda value: not value
    )
    eligible_requests: int
    selected_requests: int
    retried_requests: int
    successful_requests: int
    remaining_failed_requests: int


class RetryCommand(EvidenceModel):
    retry_id: ID
    bundle_id: SHA256
    request_uids: tuple[ID, ...] | None
    create_proof_sha256: SHA256 | None


OriginalCreates = (
    AnthropicBatchCreateIdentityV1 | tuple[AnthropicBatchCreateIdentityV1, ...]
)


def create_commitment(original: OriginalCreates) -> str:
    if isinstance(original, AnthropicBatchCreateIdentityV1):
        return original.sha256
    return semantic_digest(
        "anthropic-original-retry-creates-v1", [job.sha256 for job in original]
    )


class RetrySelectionPlan(EvidenceModel):
    command: RetryCommand
    original: OriginalCreates
    audit_manifest_sha256: SHA256
    eligible_requests: int = Field(gt=0)
    request_uids: tuple[ID, ...] = Field(min_length=1)

    @property
    def originals(self) -> tuple[AnthropicBatchCreateIdentityV1, ...]:
        return self.original if isinstance(self.original, tuple) else (self.original,)


class RetryPlan(RetrySelectionPlan):
    record_type: Literal["anthropic_batch_retry_v1"] = "anthropic_batch_retry_v1"
    shard: AnthropicBatchShardV1

    @property
    def shards(self) -> tuple[AnthropicBatchShardV1, ...]:
        return (self.shard,)


class PartitionedRetryPlan(RetrySelectionPlan):
    record_type: Literal["anthropic_batch_retry_waves_v1"] = (
        "anthropic_batch_retry_waves_v1"
    )
    shards: tuple[AnthropicBatchShardV1, ...] = Field(min_length=2)


RetryAuthorizationPlan = RetryPlan | PartitionedRetryPlan
_PLAN = TypeAdapter(RetryAuthorizationPlan)


def retry_shard_id(run_id: str, retry_id: str, index: int) -> str:
    parts = (run_id, retry_id, index) if index else (run_id, retry_id)
    return stable_id("native-batch-retry-shard", *parts)


def retry_references(
    shard: AnthropicBatchShardV1, original_count: int
) -> tuple[str, str]:
    if shard.ordinal == original_count:
        return RETRY_SENDER_REFERENCE, RETRY_CREATE_REFERENCE
    return (
        f"batch/anthropic-retry-sender/{shard.shard_id}.json",
        f"batch/anthropic-retry-create/{shard.shard_id}.json",
    )


def _requested_uids(request_uids: Sequence[str] | None) -> tuple[str, ...] | None:
    if request_uids is None:
        return None
    if (
        isinstance(request_uids, str)
        or not request_uids
        or len(set(request_uids)) != len(request_uids)
    ):
        raise ValueError("Select distinct original Batch request UIDs")
    return tuple(sorted(request_uids))


def read_plan(
    repository: Repository, run_id: str, *, through_event: int | None = None
) -> RetryAuthorizationPlan | None:
    rows = repository.connection.execute(
        "SELECT r.operation_id,r.selector_sha256,r.allow_completed FROM retry_operations r WHERE r.run_id=? AND EXISTS (SELECT 1 FROM artifacts a WHERE a.run_id=r.run_id AND a.sha256=r.selector_sha256) LIMIT 2",
        (run_id,),
    ).fetchall()
    if not rows:
        return None
    if len(rows) != 1:
        raise IntegrityError("Anthropic Batch has conflicting retry registrations")
    retry_id, digest, allow_completed = rows[0]
    plan = _PLAN.validate_json(read_registered_metadata(repository, run_id, digest))
    if (
        allow_completed
        or bytes_digest(canonical_bytes(plan)) != digest
        or plan.command.retry_id != retry_id
        or not plan.originals
        or any(job.run_id != run_id for job in plan.originals)
        or any(
            (shard.run_id, shard.shard_id, shard.ordinal)
            != (
                run_id,
                retry_shard_id(run_id, retry_id, index),
                len(plan.originals) + index,
            )
            for index, shard in enumerate(plan.shards)
        )
        or (len(plan.shards) > 1 and not isinstance(plan.original, tuple))
        or sum(shard.member_count for shard in plan.shards) != len(plan.request_uids)
        or len(set(plan.request_uids)) != len(plan.request_uids)
        or plan.eligible_requests < len(plan.request_uids)
        or (
            plan.command.request_uids is not None
            and plan.command.request_uids != tuple(sorted(plan.request_uids))
        )
        or (
            plan.command.create_proof_sha256 is not None
            and plan.command.create_proof_sha256 != create_commitment(plan.original)
        )
    ):
        raise IntegrityError("Anthropic Batch retry differs from its registration")
    if (
        through_event is not None
        and repository.connection.execute(
            "WITH child AS (SELECT shard_id,receipt_sha256 FROM batch_preparations "
            "WHERE run_id=? AND ordinal>=?), expected(digest) AS (SELECT ? UNION ALL "
            "SELECT receipt_sha256 FROM child UNION ALL SELECT m.receipt_sha256 "
            "FROM batch_prepared_members m JOIN child c USING(shard_id) WHERE m.run_id=?) "
            "SELECT 1 FROM expected WHERE NOT EXISTS ("
            "SELECT 1 FROM events WHERE run_id=? AND entity_kind='artifact' "
            "AND kind='artifact_registered' AND entity_id=expected.digest AND event_seq<=?) LIMIT 1",
            (
                run_id,
                len(plan.originals),
                digest,
                run_id,
                run_id,
                through_event,
            ),
        ).fetchone()
    ):
        raise IntegrityError(
            "Anthropic Batch retry membership was unavailable at the cut"
        )
    return plan


_Record = TypeVar("_Record", bound=EvidenceModel)


def _audit_rows(
    artifacts: ArtifactStore,
    report: BatchAuditReportV3,
    name: str,
    model: type[_Record],
) -> Iterator[_Record]:
    file = next(file for file in report.manifest.files if file.name == name + ".jsonl")
    if file.artifact.relative_path is None:
        raise IntegrityError("Anthropic Batch retry requires a retained audit")
    for row in audit_lines(artifacts.reference_path(file.artifact.relative_path), file):
        yield model.model_validate_json(row)


def _settled_source(
    repository: Repository,
    proof: AnthropicBatchCreateIdentityV1,
    report: BatchAuditReportV3,
    members: Sequence[AnthropicBatchMemberProvenanceV1],
    *,
    wave: bool,
) -> str | None:
    run_id, submission_id = proof.run_id, proof.submission_id
    source = batch_source_id(
        proof.source_manifest_sha256, proof.shard_id, submission_id
    )
    ready_entity = "anthropic-ready:" + submission_id
    ready = latest(
        repository,
        run_id,
        "cursor",
        ready_entity,
        AnthropicBatchReadyV1,
        require_retained=True,
        bounded_reads=True,
    )
    cursor = latest(
        repository,
        run_id,
        "cursor",
        source,
        BatchCursorV1,
        require_retained=True,
        bounded_reads=True,
    )
    admission = latest(
        repository,
        run_id,
        "cursor",
        ANTHROPIC_BATCH_ADMISSION_PREFIX + source,
        AnthropicBatchAdmissionV1,
        require_retained=True,
        bounded_reads=True,
    )
    receipts = tuple(
        member.evidence for member in members if member.evidence is not None
    )
    if (
        ready is None
        or ready.status.provider_state != "ended"
        or ready.status.state != "completed"
        or ready.status.cancel_initiated_at is not None
        or ready.status.counts.processing != 0
        or ready.status.counts.canceled != 0
        or cursor is None
        or not cursor.exhausted
        or (cursor.run_id, cursor.submission_id, cursor.source_id)
        != (run_id, submission_id, source)
        or stopped(repository, run_id)
        or (admission is not None and admission.code != "admitted")
        or len(receipts) != len(members)
        or sorted(row.source_position for row in receipts)
        != list(range(cursor.position))
        or any(
            row.source_id != source or row.identity.submission_id != submission_id
            for row in receipts
        )
    ):
        return None
    counts = Counter(row.provider_result for row in receipts)
    if any(
        counts[status] != getattr(ready.status.counts, status)
        for status in ("succeeded", "errored", "expired")
    ):
        return None
    # Both the pinned terminal association and independent EOF confirmation
    # must already be in the selected immutable cut.
    for entity, record in ((ready_entity, ready), (source, cursor)):
        if not repository.connection.execute(
            "SELECT 1 FROM batch_facts WHERE run_id=? AND kind='cursor' AND entity_id=? "
            "AND fact_seq<=? AND receipt_sha256=? AND record_json=?",
            (
                run_id,
                entity,
                report.manifest.cut.fact_high_water_mark,
                bytes_digest(canonical_bytes(record)),
                canonical_bytes(record).decode(),
            ),
        ).fetchone():
            return None
    if wave:
        require_create_at_cut(
            repository,
            run_id,
            report.manifest.cut.fact_high_water_mark,
            (submission_id, bytes_digest(canonical_bytes(proof.create_receipt))),
        )
        if not repository.connection.execute(
            "SELECT 1 FROM events WHERE run_id=? AND event_seq<=? AND kind='artifact_registered' "
            "AND entity_kind='artifact' AND entity_id=? AND owner_token IS NOT NULL AND new_state=?",
            (
                run_id,
                report.manifest.cut.event_high_water_mark,
                bytes_digest(canonical_bytes(cursor)),
                collector_eof_event(ready),
            ),
        ).fetchone():
            return None
    if repository.connection.execute(
        "SELECT 1 FROM batch_facts WHERE run_id=? AND kind='conflict' AND "
        "(entity_id=? OR entity_id IN (SELECT member_key FROM batch_prepared_members WHERE run_id=? AND shard_id=?)) LIMIT 1",
        (run_id, submission_id, run_id, proof.shard_id),
    ).fetchone():
        return None
    return source


def inspect(
    repository: ReadOnlyRepository,
    manifest: ExecutableRunManifestV14,
    *,
    root: Path,
    scratch: Path,
    bundle_id: str,
    request_uids: Sequence[str] | None = None,
    expected_create_proof_sha256: str | None = None,
    retry_id: str | None = None,
) -> tuple[AnthropicBatchRetrySelectionV1, OriginalCreates]:
    run_id = manifest.run_id
    if ordinary_batch_scope(manifest) is None:
        raise LifecycleError(
            "unsupported_capability",
            "Retry requires an ordinary Anthropic Messages Batch",
        )
    wanted = _requested_uids(request_uids)
    seal = repository.get_run(run_id).manifest_sha256
    if seal is None:
        raise IntegrityError("Anthropic Batch retry lacks its original seal")
    original: OriginalCreates
    if manifest.ordinary_partition is None:
        proof = read_ordinary_create_proof(
            repository, run_id, seal, expected_create_proof_sha256
        )
        if proof.acceptance is None:
            raise LifecycleError(
                "validation",
                "Anthropic Batch retry requires the original committed create proof",
            )
        original = proof.acceptance
        originals = (original,)
    else:
        from judgmentllm.execution._anthropic_original_waves import original_jobs

        jobs = original_jobs(repository, manifest, seal)
        original = originals = tuple(
            job.acceptance for job in jobs if job.acceptance is not None
        )
        if len(originals) != manifest.batch_shard_count:
            raise LifecycleError(
                "validation",
                "Collect and verify all original Anthropic Batch jobs before retrying",
            )
        if (
            expected_create_proof_sha256 is not None
            and expected_create_proof_sha256 != create_commitment(original)
        ):
            raise LifecycleError(
                "validation",
                "Anthropic Batch retry original create proofs do not match",
                reason="batch_create_proof_mismatch",
            )
    report = export_batch_audit(
        run_id,
        root,
        bundle_id=bundle_id,
        scratch_directory=scratch,
        _inspection=repository,
    )
    if not isinstance(report, BatchAuditReportV3):
        raise IntegrityError("Anthropic Batch retry requires a named original audit")
    artifacts = ArtifactStore(
        repository.run_directory(run_id), create=False, bounded_reads=True
    )
    jobs = tuple(_audit_rows(artifacts, report, "jobs", AnthropicBatchJobProvenanceV1))
    if report.manifest.cut.source_manifest_sha256 != seal or tuple(
        (job.preparation.shard_id, job.submission_id, job.remote_id) for job in jobs
    ) != tuple(
        (job.shard_id, job.submission_id, job.create_receipt.remote_id)
        for job in originals
    ):
        raise LifecycleError(
            "validation", "Anthropic Batch retry requires the original-only audit"
        )
    members = tuple(
        _audit_rows(artifacts, report, "members", AnthropicBatchMemberProvenanceV1)
    )
    if len(members) != manifest.batch_member_count:
        raise IntegrityError(
            "Anthropic Batch retry audit differs from original membership"
        )
    plan = read_plan(repository, run_id)
    slot_used = plan is not None and plan.command.retry_id != retry_id
    by_shard: dict[str, list[AnthropicBatchMemberProvenanceV1]] = defaultdict(list)
    for member in members:
        by_shard[member.preparation.shard_id].append(member)
    sources = {
        job.shard_id: _settled_source(
            repository,
            job,
            report,
            by_shard[job.shard_id],
            wave=manifest.ordinary_partition is not None,
        )
        for job in originals
    }
    all_settled = all(source is not None for source in sources.values())
    requests: list[AnthropicBatchRetryRequestV1] = []
    for member in members:
        prepared, receipt = member.preparation, member.evidence
        if wanted is not None and prepared.request_uid not in wanted:
            continue
        tasks = repository.request_task_ids(run_id, prepared.request_uid)
        if receipt is None:
            reason = "missing_member_evidence"
        elif receipt.provider_result == "succeeded":
            reason = "successful"
        elif receipt.provider_result != "expired":
            reason = "other_provider_outcome"
        elif slot_used:
            reason = "retry_slot_used"
        elif (
            all_settled
            and receipt.source_id == sources.get(prepared.shard_id)
            and _verified_expiration(repository, manifest, member, tasks)
        ):
            reason = "verified_expiration"
        else:
            reason = "original_source_unverified"
        requests.append(
            AnthropicBatchRetryRequestV1(
                request_uid=prepared.request_uid,
                task_ids=tasks,
                original_attempt_id=prepared.attempt_id,
                member_key=prepared.member_key,
                reason=reason,
            )
        )
    if wanted is not None and len(requests) != len(wanted):
        raise ValueError(
            "Retry selection contains a request UID outside the original audit"
        )
    return AnthropicBatchRetrySelectionV1(
        run_id=run_id,
        bundle_id=bundle_id,
        source_manifest_sha256=seal,
        audit_manifest_sha256=bytes_digest(canonical_bytes(report.manifest)),
        create_proof_sha256=create_commitment(original),
        requests=tuple(requests),
    ), original


def _verified_expiration(
    repository: ReadOnlyRepository,
    manifest: ExecutableRunManifestV14,
    member: AnthropicBatchMemberProvenanceV1,
    tasks: tuple[str, ...],
) -> bool:
    run_id = manifest.run_id
    attempt_id = member.preparation.attempt_id
    if manifest.ordinary_partition is None:
        receipt = _original_receipt(
            repository,
            manifest,
            attempt_id=attempt_id,
            member_key=member.preparation.member_key,
        )
    else:
        receipt = committed_member_receipt(
            repository,
            run_id,
            attempt_id=attempt_id,
            member_key=member.preparation.member_key,
        )
    results = repository.get_results_for_attempt(run_id, attempt_id)
    return (
        receipt is not None
        and receipt == member.evidence
        and receipt.kind == "provider_error"
        and receipt.original is None
        and repository.get_attempt(run_id, attempt_id).state == "normalized"
        and bool(tasks)
        and len(member.result_ids) == len(tasks)
        and tuple(row.task_id for row in results) == tasks
        and all(row.status == "errored" for row in results)
    )


def command(
    retry_id: str,
    bundle_id: str,
    request_uids: Sequence[str] | None,
    expected: str | None,
) -> RetryCommand:
    return RetryCommand(
        retry_id=retry_id,
        bundle_id=bundle_id,
        request_uids=_requested_uids(request_uids),
        create_proof_sha256=expected,
    )


PreparedRetryMember = tuple[AttemptRecord, BatchMemberV1, tuple[str, ...]]


def _prepare_shard(
    session: AnthropicBatchSession,
    command: RetryCommand,
    manifest: ExecutableRunManifestV14,
    selected: Sequence[AnthropicBatchRetryRequestV1],
    parents: dict[str, BatchMemberV1],
    index: int,
    first_position: int,
    expected_bytes: int,
) -> tuple[AnthropicBatchShardV1, list[PreparedRetryMember]]:
    prepared = session.prepared
    assert prepared is not None
    repository, run_id, context = (
        session.repository,
        session.run_id,
        session.adapter.context(),
    )
    shard_id = retry_shard_id(run_id, command.retry_id, index)
    rows: list[bytes] = []
    members: list[PreparedRetryMember] = []
    for position, candidate in enumerate(selected, start=first_position):
        session.budget.remaining()
        parent = parents[candidate.request_uid]
        _, wire = reconstruct(prepared, session.adapter, parent)
        attempt_id = stable_id("attempt", run_id, parent.request_uid, 2)
        key = semantic_digest(
            "batch-member-key-v1", [run_id, parent.request_uid, attempt_id]
        )
        row = encode_row(key, wire)
        if len(row) != parent.row_bytes:
            raise IntegrityError("Anthropic Batch retry changed the sealed row length")
        receipt = repository.connection.execute(
            "SELECT receipt_sha256 FROM batch_member_receipts WHERE run_id=? AND attempt_id=? AND member_key=?",
            (run_id, parent.attempt_id, parent.member_key),
        ).fetchone()
        if receipt is None:
            raise IntegrityError(
                "Anthropic Batch retry lost its original member receipt"
            )
        attempt = AttemptRecord(
            run_id=run_id,
            attempt_id=attempt_id,
            request_uid=parent.request_uid,
            attempt_number=2,
            authorization_id=command.retry_id,
            prompt_sha256=parent.prompt.sha256,
            payload_sha256=parent.payload.sha256,
            membership_sha256=parent.membership_sha256,
        )
        member = parent.model_copy(
            update=dict(
                shard_id=shard_id,
                member_key=key,
                attempt_id=attempt_id,
                position=position,
                row_sha256=bytes_digest(row),
                row_bytes=len(row),
                parent_receipt_sha256=receipt[0],
            )
        )
        rows.append(row)
        members.append((attempt, member, candidate.task_ids))
    body, media = frame_shard(context, rows)
    if len(body) != expected_bytes:
        raise IntegrityError(
            "Anthropic Batch retry differs from its sealed row lengths"
        )
    source = (
        prepared.store.put(body, media)
        if prepared.spec.capture == "full"
        else prepared.store.hash_only(bytes_digest(body), len(body), media)
    )
    shard = AnthropicBatchShardV1(
        run_id=run_id,
        shard_id=shard_id,
        ordinal=manifest.batch_shard_count + index,
        context=context,
        input=source,
        member_count=len(rows),
        membership_sha256=semantic_digest(
            "batch-shard-members-v1", [m.member_key for _, m, _ in members]
        ),
    )
    return shard, members


def prepare(
    session: AnthropicBatchSession,
    command: RetryCommand,
    selection: AnthropicBatchRetrySelectionV1,
    original: OriginalCreates,
) -> RetryAuthorizationPlan:
    prepared = session.prepared
    assert prepared is not None
    repository, run_id, context = (
        session.repository,
        session.run_id,
        session.adapter.context(),
    )
    candidates = tuple(
        row for row in selection.requests if row.reason == "verified_expiration"
    )
    requested = set(command.request_uids) if command.request_uids is not None else None
    selected = tuple(
        row for row in candidates if requested is None or row.request_uid in requested
    )
    if not selected or (
        command.request_uids is not None and len(selected) != len(command.request_uids)
    ):
        raise LifecycleError(
            "validation",
            "Anthropic Batch retry requires verified expiration for every selected request",
        )
    manifest = session.manifest
    assert isinstance(manifest, ExecutableRunManifestV14)
    partition = manifest.ordinary_partition
    max_members = context.limits.max_members
    max_bytes = min(context.limits.max_input_bytes, ORDINARY_MAX_INPUT_BYTES)
    originals = original if isinstance(original, tuple) else (original,)
    if partition is not None:
        max_members = min(
            max_members, partition.max_requests, ORDINARY_RETRY_MAX_REQUESTS
        )
        max_bytes = partition.max_input_bytes
    wanted = {candidate.request_uid for candidate in selected}
    parents = {
        m.request_uid: m
        for job in originals
        for m in members_for(prepared, job.shard_id)
        if m.request_uid in wanted
    }
    if parents.keys() != wanted:
        raise IntegrityError("Anthropic Batch retry lacks its original members")
    prefix, separator, suffix, _ = shard_framing(context)
    overhead = len(prefix) + len(suffix)
    prepared_jobs: list[tuple[AnthropicBatchShardV1, list[PreparedRetryMember]]] = []
    start, size = 0, overhead
    for index, candidate in enumerate(selected):
        row_size = parents[candidate.request_uid].row_bytes
        if overhead + row_size > max_bytes:
            raise LifecycleError(
                "validation",
                "An Anthropic Batch retry request exceeds the sealed job byte limit",
            )
        if index > start and (
            index - start == max_members or size + len(separator) + row_size > max_bytes
        ):
            if partition is None:
                raise LifecycleError(
                    "validation",
                    "Anthropic Batch retry must fit one sealed job. Select fewer request UIDs.",
                )
            prepared_jobs.append(
                _prepare_shard(
                    session,
                    command,
                    manifest,
                    selected[start:index],
                    parents,
                    len(prepared_jobs),
                    manifest.batch_member_count + start,
                    size,
                )
            )
            start, size = index, overhead
        size += row_size + (len(separator) if index > start else 0)
    prepared_jobs.append(
        _prepare_shard(
            session,
            command,
            manifest,
            selected[start:],
            parents,
            len(prepared_jobs),
            manifest.batch_member_count + start,
            size,
        )
    )
    selection_plan = RetrySelectionPlan(
        command=command,
        original=original,
        audit_manifest_sha256=selection.audit_manifest_sha256,
        eligible_requests=len(candidates),
        request_uids=tuple(row.request_uid for row in selected),
    )
    shards = tuple(shard for shard, _ in prepared_jobs)
    plan = (
        RetryPlan(**selection_plan.model_dump(), shard=shards[0])
        if len(shards) == 1
        else PartitionedRetryPlan(**selection_plan.model_dump(), shards=shards)
    )
    if len(canonical_bytes(plan)) > BATCH_METADATA_MAX_BYTES:
        raise LifecycleError(
            "validation", "Anthropic Batch retry exceeds the saved plan size limit"
        )
    plan_artifact = put(repository, run_id, plan)
    with repository.execution_transaction(run_id, session.token):
        if stopped(repository, run_id) or read_plan(repository, run_id) is not None:
            raise IntegrityError("Anthropic Batch retry slot is unavailable")
        register(repository, run_id, plan_artifact)
        repository.authorize_retry(
            RetryAuthorization(
                run_id=run_id,
                operation_id=command.retry_id,
                allow_completed=False,
                selector_sha256=plan_artifact.sha256,
            )
        )
        for shard, members in prepared_jobs:
            shard_id = shard.shard_id
            shard_artifact = put(repository, run_id, shard)
            register(repository, run_id, shard.input)
            register(repository, run_id, shard_artifact)
            repository.connection.execute(
                "INSERT INTO batches(run_id,batch_uid,state,provider,mode,membership_sha256,created_at) "
                "VALUES (?,?,'prepared','anthropic','batch_native',?,?)",
                (run_id, shard_id, shard.membership_sha256, utc_now()),
            )
            repository.connection.execute(
                "INSERT INTO batch_preparations VALUES (?,?,?,?,?)",
                (
                    run_id,
                    shard_id,
                    shard.ordinal,
                    shard_artifact.sha256,
                    canonical_bytes(shard).decode(),
                ),
            )
            for offset, (attempt, member, tasks) in enumerate(members):
                artifact = put(repository, run_id, member)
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
    session.checkpoint("after_anthropic_retry_attempts", command.retry_id)
    return plan


def verify_retry_members(
    repository: Repository,
    manifest: ExecutableRunManifestV14,
    shard: AnthropicBatchShardV1,
    members: tuple[BatchMemberV1, ...],
) -> None:
    run_id = manifest.run_id
    plan = read_plan(repository, run_id)
    seal = repository.get_run(run_id).manifest_sha256
    partition = manifest.ordinary_partition
    index = shard.ordinal - manifest.batch_shard_count
    if (
        plan is None
        or not 0 <= index < len(plan.shards)
        or plan.shards[index] != shard
        or (partition is None)
        != isinstance(plan.original, AnthropicBatchCreateIdentityV1)
        or (
            partition is not None
            and (
                shard.member_count
                > min(partition.max_requests, ORDINARY_RETRY_MAX_REQUESTS)
                or shard.input.byte_length > partition.max_input_bytes
            )
        )
        or shard.context != manifest.batch_context
        or any(job.source_manifest_sha256 != seal for job in plan.originals)
        or len(members) != shard.member_count
        or shard.membership_sha256
        != semantic_digest("batch-shard-members-v1", [m.member_key for m in members])
    ):
        raise IntegrityError(
            "Anthropic Batch retry shard differs from its registration"
        )
    offset = sum(prior.member_count for prior in plan.shards[:index])
    if plan.request_uids[offset : offset + shard.member_count] != tuple(
        member.request_uid for member in members
    ):
        raise IntegrityError(
            "Anthropic Batch retry request order differs from its plan"
        )
    originals = {job.submission_id: job.shard_id for job in plan.originals}
    for position, member in enumerate(
        members, start=manifest.batch_member_count + offset
    ):
        attempt = repository.get_attempt(run_id, member.attempt_id)
        parent = repository.get_attempt_for_request(
            run_id, member.request_uid, attempt_number=1
        )
        request = repository.get_request(run_id, member.request_uid)
        binding = (
            repository.connection.execute(
                "SELECT submission_id,shard_id FROM batch_member_receipts WHERE run_id=? "
                "AND attempt_id=? AND receipt_sha256=?",
                (run_id, parent.attempt_id, member.parent_receipt_sha256),
            ).fetchone()
            if parent is not None
            else None
        )
        if (
            parent is None
            or (attempt.attempt_number, attempt.authorization_id, attempt.request_uid)
            != (2, plan.command.retry_id, member.request_uid)
            or attempt.attempt_id != stable_id("attempt", run_id, member.request_uid, 2)
            or repository.attempt_task_ids(run_id, attempt.attempt_id)
            != repository.request_task_ids(run_id, member.request_uid)
            or (member.prompt.sha256, member.payload.sha256, member.membership_sha256)
            != (parent.prompt_sha256, parent.payload_sha256, parent.membership_sha256)
            or (member.prompt.sha256, member.payload.sha256, member.membership_sha256)
            != (
                attempt.prompt_sha256,
                attempt.payload_sha256,
                attempt.membership_sha256,
            )
            or member.dependency_sha256 != request.dependency_sha256
            or (member.run_id, member.shard_id, member.position)
            != (run_id, shard.shard_id, position)
            or member.member_key
            != semantic_digest(
                "batch-member-key-v1", [run_id, member.request_uid, member.attempt_id]
            )
            or binding is None
            or originals.get(binding["submission_id"]) != binding["shard_id"]
        ):
            raise IntegrityError(
                "Anthropic Batch retry member differs from its original"
            )
