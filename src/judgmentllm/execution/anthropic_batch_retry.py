"""Explicit retries of verified failures in an ordinary Messages Batch."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from hashlib import sha256
from itertools import islice
from pathlib import Path
from typing import Literal, TypeVar

from pydantic import Field, TypeAdapter

from judgmentllm.anthropic_batch_transport import (
    ORDINARY_MAX_INPUT_BYTES,
    ORDINARY_RETRY_MAX_REQUESTS,
    batch_source_id,
    frame_member,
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
from judgmentllm.execution._anthropic_batch_failure import read_binding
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
    BatchAuditManifestV3,
    BatchAuditReportV3,
    audit_lines,
    export_batch_audit,
)
from judgmentllm.execution.batch_exports import report as audit_report
from judgmentllm.execution.batch_settled import require_create_at_cut
from judgmentllm.execution.managed_batch_exports import read_managed_batch_audit
from judgmentllm.execution.native_batch import InvocationBudget
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.models import ID
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.authority_repository import AuthorityRepository
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import (
    SHA256,
    ArtifactIdentity,
    AttemptRecord,
    IntegrityError,
    NotFoundError,
    RetryAuthorization,
    utc_now,
)
from judgmentllm.persistence.native_batch import (
    BATCH_METADATA_MAX_BYTES,
    latest,
    put,
    read_reference,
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
from judgmentllm.preparation.session import PreparedRun
from judgmentllm.providers.anthropic_batch import AnthropicBatchAdapter

RETRY_SENDER_REFERENCE = "batch/ordinary-anthropic-retry-sender.json"
RETRY_CREATE_REFERENCE = "batch/ordinary-anthropic-retry-create.json"


class AnthropicBatchRetryRequestV1(EvidenceModel):
    request_uid: ID
    task_ids: tuple[ID, ...]
    original_attempt_id: ID
    member_key: SHA256
    reason: Literal[
        "verified_expiration",
        "verified_server_error",
        "successful",
        "other_provider_outcome",
        "missing_member_evidence",
        "original_source_unverified",
        "retry_slot_used",
    ]

    @property
    def eligible(self) -> bool:
        return self.reason in ("verified_expiration", "verified_server_error")


class AnthropicBatchRetrySelectionV1(EvidenceModel):
    run_id: ID
    bundle_id: SHA256
    audit_manifest_sha256: SHA256
    source_manifest_sha256: SHA256
    create_proof_sha256: SHA256
    requests: tuple[AnthropicBatchRetryRequestV1, ...]
    sources_settled: bool = Field(default=True, exclude=True)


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
    automatic: bool = Field(default=False, exclude_if=lambda value: not value)
    concurrent_partitions: bool = Field(
        default=False, exclude_if=lambda value: not value
    )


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
    first_ordinal: int | None = Field(
        default=None, ge=0, exclude_if=lambda value: value is None
    )
    first_position: int | None = Field(
        default=None, ge=0, exclude_if=lambda value: value is None
    )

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


class RetryPlanReference(EvidenceModel):
    record_type: Literal["anthropic_batch_study_retry_v2"] = (
        "anthropic_batch_study_retry_v2"
    )
    body: ArtifactIdentity


class RetryStaging(EvidenceModel):
    selector_sha256: SHA256
    operation_id: ID | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class RetryMemberPage(EvidenceModel):
    selection_sha256: SHA256
    members: tuple[BatchMemberV1, ...] = Field(min_length=1, max_length=128)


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


def _retry_rows(
    repository: Repository,
    run_id: str,
    retry_id: str | None,
    through_event: int | None,
) -> Iterator[tuple[str, str, int]]:
    for row in repository.connection.execute(
        "SELECT r.operation_id,r.selector_sha256,r.allow_completed FROM retry_operations r "
        "WHERE r.run_id=? AND (? IS NULL OR r.operation_id=?) AND EXISTS "
        "(SELECT 1 FROM artifacts a WHERE a.run_id=r.run_id AND a.sha256=r.selector_sha256) "
        "AND (? IS NULL OR EXISTS (SELECT 1 FROM events e WHERE e.run_id=r.run_id "
        "AND e.kind='artifact_registered' AND e.entity_kind='artifact' "
        "AND e.entity_id=r.selector_sha256 AND e.event_seq<=?)) ORDER BY r.rowid",
        (run_id, retry_id, retry_id, through_event, through_event),
    ):
        yield row[0], row[1], row[2]


def read_plans(
    repository: Repository, run_id: str, *, through_event: int | None = None
) -> tuple[RetryAuthorizationPlan, ...]:
    plans = tuple(
        _read_plan(repository, run_id, record, through_event)
        for record in _retry_rows(repository, run_id, None, through_event)
    )
    if len(plans) > 1:
        if not repository.managed_authority or any(
            plan.first_ordinal is None or plan.first_position is None
            for plan in plans[1:]
        ):
            raise IntegrityError("Anthropic Batch has conflicting retry registrations")
        first = plans[0]
        next_ordinal = first.shards[-1].ordinal + 1
        next_position = (
            first.first_position + len(first.request_uids)
            if first.first_position is not None
            else None
        )
        for plan in plans[1:]:
            if (
                plan.originals != first.originals
                or plan.first_ordinal != next_ordinal
                or next_position is not None
                and plan.first_position != next_position
            ):
                raise IntegrityError(
                    "Anthropic Batch retry registrations differ from their directory"
                )
            next_ordinal += len(plan.shards)
            assert plan.first_position is not None
            next_position = plan.first_position + len(plan.request_uids)
    return plans


def read_plan(
    repository: Repository,
    run_id: str,
    retry_id: str | None = None,
    *,
    through_event: int | None = None,
) -> RetryAuthorizationPlan | None:
    if retry_id is None:
        plans = read_plans(repository, run_id, through_event=through_event)
        return plans[-1] if plans else None
    record = next(_retry_rows(repository, run_id, retry_id, through_event), None)
    return _read_plan(repository, run_id, record, through_event) if record else None


def _read_plan(
    repository: Repository,
    run_id: str,
    row: tuple[str, str, int],
    through_event: int | None,
) -> RetryAuthorizationPlan:
    retry_id, digest, allow_completed = row
    metadata = read_registered_metadata(repository, run_id, digest)
    try:
        reference = RetryPlanReference.model_validate_json(metadata)
    except ValueError:
        reference = None
    if reference is not None:
        if (
            canonical_bytes(reference) != metadata
            or repository.get_registered_artifact(run_id, reference.body.sha256)
            != reference.body
        ):
            raise IntegrityError("Anthropic study retry plan lost its body")
        if repository.managed_authority:
            body = repository.read_retained_artifact(
                run_id, reference.body, max_bytes=reference.body.byte_length
            )
        else:
            body = ArtifactStore(
                repository.run_directory(run_id), create=False, bounded_reads=True
            ).read(reference.body)
    else:
        body = metadata
    plan = _PLAN.validate_json(body)
    child_shards = plan.shards
    if not child_shards:
        raise IntegrityError("Anthropic Batch retry lacks its prepared jobs")
    if (
        allow_completed
        or canonical_bytes(plan) != body
        or plan.command.retry_id != retry_id
        or not plan.originals
        or (plan.first_ordinal is None) != (plan.first_position is None)
        or plan.first_ordinal is not None
        and (
            not repository.managed_authority or plan.first_ordinal < len(plan.originals)
        )
        or any(job.run_id != run_id for job in plan.originals)
        or any(
            (shard.run_id, shard.shard_id, shard.ordinal)
            != (
                run_id,
                retry_shard_id(run_id, retry_id, index),
                (
                    plan.first_ordinal
                    if plan.first_ordinal is not None
                    else len(plan.originals)
                )
                + index,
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
        and reference is not None
        and not repository.connection.execute(
            "SELECT 1 FROM events WHERE run_id=? AND entity_kind='artifact' "
            "AND kind='artifact_registered' AND entity_id=? AND event_seq<=?",
            (run_id, reference.body.sha256, through_event),
        ).fetchone()
    ):
        raise IntegrityError(
            "Anthropic study retry plan body was unavailable at the cut"
        )
    if (
        through_event is not None
        and repository.connection.execute(
            "WITH child AS (SELECT shard_id,receipt_sha256 FROM batch_preparations "
            "WHERE run_id=? AND ordinal>=? AND ordinal<=?), expected(digest) AS (SELECT ? UNION ALL "
            "SELECT receipt_sha256 FROM child UNION ALL SELECT m.receipt_sha256 "
            "FROM batch_prepared_members m JOIN child c USING(shard_id) WHERE m.run_id=?) "
            "SELECT 1 FROM expected WHERE NOT EXISTS ("
            "SELECT 1 FROM events WHERE run_id=? AND entity_kind='artifact' "
            "AND kind='artifact_registered' AND entity_id=expected.digest AND event_seq<=?) LIMIT 1",
            (
                run_id,
                child_shards[0].ordinal,
                child_shards[-1].ordinal,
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
    repository: ReadOnlyRepository | AuthorityRepository,
    manifest: ExecutableRunManifestV14,
    *,
    root: Path,
    scratch: Path | None,
    bundle_id: str,
    request_uids: Sequence[str] | None = None,
    expected_create_proof_sha256: str | None = None,
    retry_id: str | None = None,
    visit: Callable[[Repository, AnthropicBatchRetryRequestV1], None] | None = None,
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
    artifacts = ArtifactStore(
        repository.run_directory(run_id), create=False, bounded_reads=True
    )
    if isinstance(repository, AuthorityRepository):
        named = read_managed_batch_audit(
            repository, artifacts, run_id, bundle_id, seal, BatchAuditManifestV3
        )
        report = audit_report(repository, artifacts, named)
    else:
        report = export_batch_audit(
            run_id,
            root,
            bundle_id=bundle_id,
            scratch_directory=scratch,
            _inspection=repository,
        )
    if not isinstance(report, BatchAuditReportV3):
        raise IntegrityError("Anthropic Batch retry requires a named original audit")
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
    plan = read_plan(repository, run_id)
    partition = manifest.ordinary_partition
    study = partition is not None and partition.envelope_version == 2
    disjoint = study and repository.managed_authority
    slot_used = not disjoint and plan is not None and plan.command.retry_id != retry_id
    members = _audit_rows(
        artifacts, report, "members", AnthropicBatchMemberProvenanceV1
    )
    requests: list[AnthropicBatchRetryRequestV1] = []
    all_settled = True
    count = selected_count = 0
    for job, proof in zip(jobs, originals, strict=True):
        group = tuple(islice(members, job.preparation.member_count))
        if len(group) != job.preparation.member_count or any(
            member.preparation.shard_id != proof.shard_id for member in group
        ):
            raise IntegrityError(
                "Anthropic Batch retry audit differs from original membership"
            )
        count += len(group)
        source = _settled_source(
            repository,
            proof,
            report,
            group,
            wave=partition is not None,
        )
        all_settled &= source is not None
        for member in group:
            prepared, receipt = member.preparation, member.evidence
            if wanted is not None and prepared.request_uid not in wanted:
                continue
            tasks = repository.request_task_ids(run_id, prepared.request_uid)
            if receipt is None:
                reason = "missing_member_evidence"
            elif receipt.provider_result == "succeeded":
                reason = "successful"
            elif receipt.provider_result != "expired" and not (
                study
                and receipt.provider_result == "errored"
                and (binding := read_binding(repository, receipt)) is not None
                and binding.category == "server_error"
            ):
                reason = "other_provider_outcome"
            elif slot_used or (
                disjoint
                and (
                    prior := repository.get_attempt_for_request(
                        run_id, prepared.request_uid, attempt_number=2
                    )
                )
                is not None
                and prior.authorization_id != retry_id
            ):
                reason = "retry_slot_used"
            elif receipt.source_id == source and _verified_failure(
                repository, manifest, member, tasks
            ):
                reason = (
                    "verified_expiration"
                    if receipt.provider_result == "expired"
                    else "verified_server_error"
                )
            else:
                reason = "original_source_unverified"
            row = AnthropicBatchRetryRequestV1(
                request_uid=prepared.request_uid,
                task_ids=tasks,
                original_attempt_id=prepared.attempt_id,
                member_key=prepared.member_key,
                reason=reason,
            )
            selected_count += 1
            if visit is None:
                requests.append(row)
            else:
                visit(repository, row)
    if count != manifest.batch_member_count or next(members, None) is not None:
        raise IntegrityError(
            "Anthropic Batch retry audit differs from original membership"
        )
    if not all_settled:
        requests = [
            row.model_copy(update={"reason": "original_source_unverified"})
            if row.eligible
            else row
            for row in requests
        ]
    if wanted is not None and selected_count != len(wanted):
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
        sources_settled=all_settled,
    ), original


def _verified_failure(
    repository: Repository,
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


def _retry_attempt(member: BatchMemberV1, retry_id: str) -> AttemptRecord:
    return AttemptRecord(
        run_id=member.run_id,
        attempt_id=member.attempt_id,
        request_uid=member.request_uid,
        attempt_number=2,
        authorization_id=retry_id,
        prompt_sha256=member.prompt.sha256,
        payload_sha256=member.payload.sha256,
        membership_sha256=member.membership_sha256,
    )


@dataclass(frozen=True)
class ManagedRetryPreparation:
    repository: AuthorityRepository
    run_id: str
    token: str
    manifest: ExecutableRunManifestV14
    prepared: PreparedRun
    adapter: AnthropicBatchAdapter
    budget: InvocationBudget
    checkpoint: Callable[[str, str], None]


RetryPreparation = AnthropicBatchSession | ManagedRetryPreparation


def _retain_retry_input(
    session: RetryPreparation,
    pieces: Iterable[bytes],
    media_type: str,
    length: int,
) -> ArtifactIdentity:
    if isinstance(session, ManagedRetryPreparation):
        return session.repository.stage_batch_retry_content(
            session.run_id, pieces, media_type, length, owner_token=session.token
        )
    assert session.prepared is not None
    return session.prepared.store.put_stream(pieces, media_type, expected_length=length)


def _prepare_member(
    session: RetryPreparation,
    parent: BatchMemberV1,
    shard_id: str,
    position: int,
) -> tuple[BatchMemberV1, bytes]:
    prepared = session.prepared
    assert prepared is not None
    session.budget.remaining()
    _, wire = reconstruct(prepared, session.adapter, parent)
    run_id = session.run_id
    attempt_id = stable_id("attempt", run_id, parent.request_uid, 2)
    key = semantic_digest(
        "batch-member-key-v1", [run_id, parent.request_uid, attempt_id]
    )
    row = encode_row(key, wire)
    if len(row) != parent.row_bytes:
        raise IntegrityError("Anthropic Batch retry changed the sealed row length")
    receipt = session.repository.connection.execute(
        "SELECT receipt_sha256 FROM batch_member_receipts WHERE run_id=? AND attempt_id=? AND member_key=?",
        (run_id, parent.attempt_id, parent.member_key),
    ).fetchone()
    if receipt is None:
        raise IntegrityError("Anthropic Batch retry lost its original member receipt")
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
    return member, row


def _register_staging(
    session: RetryPreparation,
    command: RetryCommand,
    original: OriginalCreates,
    selection: AnthropicBatchRetrySelectionV1,
    selected: Sequence[AnthropicBatchRetryRequestV1],
) -> str:
    repository, run_id = session.repository, session.run_id
    reference = "batch/anthropic-study-retry-staging.json"
    if repository.managed_authority:
        prefix = "batch/anthropic-study-retry-staging/"
        reference = (
            prefix
            + semantic_digest("anthropic-retry-operation-v1", command.retry_id)
            + ".json"
        )
        for (pending,) in repository.connection.execute(
            "SELECT relative_name FROM authority_references WHERE run_id=? AND "
            "relative_name LIKE ? AND relative_name<>?",
            (run_id, prefix + "%", reference),
        ):
            staged = read_reference(repository, run_id, pending, RetryStaging)
            if (
                staged is None
                or staged.operation_id is None
                or read_plan(repository, run_id, staged.operation_id) is None
            ):
                raise LifecycleError(
                    "validation",
                    "Resume the staged Anthropic Batch retry selection first.",
                )
    claim = RetryStaging(
        operation_id=command.retry_id if repository.managed_authority else None,
        selector_sha256=semantic_digest(
            "anthropic-study-retry-selection-v2",
            [
                command,
                create_commitment(original),
                selection.audit_manifest_sha256,
                [candidate.request_uid for candidate in selected],
            ],
        ),
    )
    saved = read_reference(
        repository, run_id, reference, RetryStaging, bounded_reads=True
    )
    if saved is not None and saved != claim:
        raise LifecycleError(
            "validation",
            "Anthropic Batch retry registration belongs to a different selection",
        )
    artifact = put(repository, run_id, claim, reference=reference)
    with repository.execution_transaction(run_id, session.token):
        if stopped(repository, run_id):
            raise LifecycleError("validation", "Anthropic Batch retry is stopped")
        register(repository, run_id, artifact)
    return artifact.sha256


def _study_retry_members(
    session: RetryPreparation,
    selected: Sequence[AnthropicBatchRetryRequestV1],
    parents: dict[str, BatchMemberV1],
    shard_id: str,
    first_position: int,
    staging: str,
) -> Iterator[tuple[BatchMemberV1, AnthropicBatchRetryRequestV1]]:
    repository, run_id = session.repository, session.run_id
    for offset in range(0, len(selected), 128):
        candidates = selected[offset : offset + 128]
        position = first_position + offset
        reference = f"batch/anthropic-study-retry-pages/{shard_id}/{offset}.json"
        digest = semantic_digest(
            "anthropic-study-retry-page-v2",
            [staging, shard_id, position, [row.request_uid for row in candidates]],
        )
        page = read_reference(
            repository, run_id, reference, RetryMemberPage, bounded_reads=True
        )
        if page is not None:
            if page.selection_sha256 != digest or tuple(
                (m.position, m.request_uid, m.shard_id) for m in page.members
            ) != tuple(
                (position + i, row.request_uid, shard_id)
                for i, row in enumerate(candidates)
            ):
                raise IntegrityError(
                    "Anthropic Batch retry page differs from its selection"
                )
            try:
                repository.get_registered_artifact(
                    run_id, bytes_digest(canonical_bytes(page))
                )
            except NotFoundError:
                page = None
        if page is None:
            page = RetryMemberPage(
                selection_sha256=digest,
                members=tuple(
                    _prepare_member(
                        session, parents[row.request_uid], shard_id, position + i
                    )[0]
                    for i, row in enumerate(candidates)
                ),
            )
            artifact = put(repository, run_id, page, reference=reference)
            if artifact.byte_length > BATCH_METADATA_MAX_BYTES:
                raise IntegrityError(
                    "Anthropic Batch retry page exceeds its metadata bound"
                )
            with repository.execution_transaction(run_id, session.token):
                if stopped(repository, run_id):
                    raise LifecycleError(
                        "validation", "Anthropic Batch retry is stopped"
                    )
                register(repository, run_id, artifact)
            session.checkpoint("after_anthropic_retry_prepared_page", shard_id)
        yield from zip(page.members, candidates, strict=True)


def _prepare_shard(
    session: RetryPreparation,
    command: RetryCommand,
    manifest: ExecutableRunManifestV14,
    selected: Sequence[AnthropicBatchRetryRequestV1],
    parents: dict[str, BatchMemberV1],
    index: int,
    first_position: int,
    expected_bytes: int,
    *,
    staging: str | None,
    first_ordinal: int,
) -> tuple[AnthropicBatchShardV1, Callable[[], Iterable[PreparedRetryMember]]]:
    prepared = session.prepared
    assert prepared is not None
    run_id, context = session.run_id, session.adapter.context()
    shard_id = retry_shard_id(run_id, command.retry_id, index)
    if staging is None:
        rows: list[bytes] = []
        attempts: list[PreparedRetryMember] = []
        for position, candidate in enumerate(selected, start=first_position):
            member, row = _prepare_member(
                session, parents[candidate.request_uid], shard_id, position
            )
            rows.append(row)
            attempts.append(
                (_retry_attempt(member, command.retry_id), member, candidate.task_ids)
            )
        body, media = frame_shard(context, rows)
        if len(body) != expected_bytes:
            raise IntegrityError(
                "Anthropic Batch retry differs from its sealed row lengths"
            )
        source = (
            _retain_retry_input(session, (body,), media, len(body))
            if prepared.spec.capture == "full"
            else ArtifactStore.hash_only(bytes_digest(body), len(body), media)
        )
        keys = [member.member_key for _, member, _ in attempts]

        def legacy_job_members() -> Iterable[PreparedRetryMember]:
            return attempts

        read_job_members = legacy_job_members

    else:
        prefix, separator, suffix, media = shard_framing(context)
        keys: list[str] = []

        def staged_members() -> Iterator[
            tuple[BatchMemberV1, AnthropicBatchRetryRequestV1]
        ]:
            return _study_retry_members(
                session, selected, parents, shard_id, first_position, staging
            )

        def staged_job_members() -> Iterator[PreparedRetryMember]:
            for member, candidate in staged_members():
                yield (
                    _retry_attempt(member, command.retry_id),
                    member,
                    candidate.task_ids,
                )

        read_job_members = staged_job_members

        def chunks() -> Iterator[bytes]:
            yield prefix
            for member, candidate in staged_members():
                session.budget.remaining()
                if prepared.spec.capture == "full":
                    payload = (
                        session.repository.read_retained_artifact(
                            run_id, member.payload, max_bytes=member.payload.byte_length
                        )
                        if session.repository.managed_authority
                        else prepared.store.read(member.payload)
                    )
                    row = frame_member(member.member_key, payload)
                else:
                    _, wire = reconstruct(
                        prepared, session.adapter, parents[candidate.request_uid]
                    )
                    row = encode_row(member.member_key, wire)
                if (len(row), bytes_digest(row)) != (
                    member.row_bytes,
                    member.row_sha256,
                ):
                    raise IntegrityError(
                        "Anthropic Batch retry staged row differs from its seal"
                    )
                if keys:
                    yield separator
                keys.append(member.member_key)
                yield row
            yield suffix

        if prepared.spec.capture == "full":
            source = _retain_retry_input(session, chunks(), media, expected_bytes)
        else:
            digest = sha256()
            length = 0
            for chunk in chunks():
                length += len(chunk)
                digest.update(chunk)
            if length != expected_bytes:
                raise IntegrityError(
                    "Anthropic Batch retry differs from its sealed row lengths"
                )
            source = ArtifactStore.hash_only(digest.hexdigest(), length, media)

    shard = AnthropicBatchShardV1(
        run_id=run_id,
        shard_id=shard_id,
        ordinal=first_ordinal + index,
        context=context,
        input=source,
        member_count=len(selected),
        membership_sha256=semantic_digest("batch-shard-members-v1", keys),
    )
    return shard, read_job_members


def prepare(
    session: RetryPreparation,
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
    candidates = tuple(row for row in selection.requests if row.eligible)
    requested = set(command.request_uids) if command.request_uids is not None else None
    selected = tuple(
        row for row in candidates if requested is None or row.request_uid in requested
    )
    if (
        not selected
        or (
            command.request_uids is not None
            and len(selected) != len(command.request_uids)
        )
        or (
            command.automatic
            and any(row.reason != "verified_expiration" for row in selected)
        )
    ):
        raise LifecycleError(
            "validation",
            "Anthropic Batch retry requires verified eligibility for every selected request",
        )
    manifest = session.manifest
    assert isinstance(manifest, ExecutableRunManifestV14)
    partition = manifest.ordinary_partition
    max_members = context.limits.max_members
    max_bytes = min(context.limits.max_input_bytes, ORDINARY_MAX_INPUT_BYTES)
    originals = original if isinstance(original, tuple) else (original,)
    if partition is not None:
        max_members = (
            partition.max_requests
            if partition.envelope_version == 2
            else min(max_members, partition.max_requests, ORDINARY_RETRY_MAX_REQUESTS)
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
    study = partition is not None and partition.envelope_version == 2
    disjoint = study and repository.managed_authority
    first_ordinal, first_position = (
        manifest.batch_shard_count,
        manifest.batch_member_count,
    )
    if disjoint:
        first_ordinal, first_position = repository.connection.execute(
            "SELECT (SELECT coalesce(max(ordinal),-1)+1 FROM batch_preparations WHERE run_id=?), "
            "(SELECT coalesce(max(position),-1)+1 FROM batch_prepared_members WHERE run_id=?)",
            (run_id, run_id),
        ).fetchone()
    staging = (
        _register_staging(session, command, original, selection, selected)
        if study
        else None
    )
    prepared_jobs: list[
        tuple[AnthropicBatchShardV1, Callable[[], Iterable[PreparedRetryMember]]]
    ] = []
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
                    first_position + start,
                    size,
                    staging=staging,
                    first_ordinal=first_ordinal,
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
            first_position + start,
            size,
            staging=staging,
            first_ordinal=first_ordinal,
        )
    )
    selection_plan = RetrySelectionPlan(
        command=command,
        original=original,
        audit_manifest_sha256=selection.audit_manifest_sha256,
        eligible_requests=len(candidates),
        request_uids=tuple(row.request_uid for row in selected),
        first_ordinal=first_ordinal if disjoint else None,
        first_position=first_position if disjoint else None,
    )
    shards = tuple(shard for shard, _ in prepared_jobs)
    plan = (
        RetryPlan(**selection_plan.model_dump(), shard=shards[0])
        if len(shards) == 1
        else PartitionedRetryPlan(**selection_plan.model_dump(), shards=shards)
    )
    body = None
    if study:
        raw = canonical_bytes(plan)
        body = _retain_retry_input(session, (raw,), "application/json", len(raw))
        plan_artifact = put(repository, run_id, RetryPlanReference(body=body))
    else:
        if len(canonical_bytes(plan)) > BATCH_METADATA_MAX_BYTES:
            raise LifecycleError(
                "validation", "Anthropic Batch retry exceeds the saved plan size limit"
            )
        plan_artifact = put(repository, run_id, plan)
    with repository.execution_transaction(run_id, session.token):
        existing = read_plan(repository, run_id, command.retry_id if disjoint else None)
        if stopped(repository, run_id) or existing is not None:
            raise IntegrityError("Anthropic Batch retry slot is unavailable")
        if body is not None:
            register(repository, run_id, body)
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
            for offset, (attempt, member, tasks) in enumerate(members()):
                session.budget.remaining()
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
    operation_id = (
        repository.get_attempt(run_id, members[0].attempt_id).authorization_id
        if members
        else None
    )
    plan = read_plan(repository, run_id, operation_id) if operation_id else None
    seal = repository.get_run(run_id).manifest_sha256
    partition = manifest.ordinary_partition
    first_ordinal = (
        plan.first_ordinal
        if plan is not None and plan.first_ordinal is not None
        else manifest.batch_shard_count
    )
    index = shard.ordinal - first_ordinal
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
                > (
                    partition.max_requests
                    if partition.envelope_version == 2
                    else min(partition.max_requests, ORDINARY_RETRY_MAX_REQUESTS)
                )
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
    first_position = (
        plan.first_position
        if plan.first_position is not None
        else manifest.batch_member_count
    )
    for position, member in enumerate(members, start=first_position + offset):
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
