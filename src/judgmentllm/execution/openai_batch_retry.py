"""Offline selection of original OpenAI Responses Batch retry candidates."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Literal, TypeVar

from judgmentllm.batch_models import (
    OPENAI_BATCH_ROLES,
    BatchCursorV1,
    BatchMemberReceiptV1,
    BatchMemberV1,
    BatchStopV1,
    OpenAIBatchAbsentV1,
    OpenAIBatchAdmissionV1,
    OpenAIBatchReadyV1,
    OpenAIBatchSourceBindingV1,
    OpenAIBatchStatusV1,
)
from judgmentllm.evidence._base import EvidenceModel
from judgmentllm.execution._openai_batch_admission import (
    CREATE_EVIDENCE_ERRORS,
    _read_original_create_receipt,
    _sender_intents,
)
from judgmentllm.execution._openai_batch_failure import (
    _commitment,
    failure_inspection_paths,
    read_member_failure_category,
)
from judgmentllm.execution._openai_batch_wave import require_collector_eof
from judgmentllm.execution.batch_exports import (
    BatchAuditCutV1,
    BatchAuditManifestV2,
    BatchAuditReportV2,
    BatchMemberProvenanceV1,
    BatchOperationProvenanceV1,
    OpenAIBatchJobProvenanceV1,
    audit_lines,
    export_batch_audit,
)
from judgmentllm.execution.managed_batch_exports import read_managed_batch_audit
from judgmentllm.execution.native_batch import BatchSession, verify_operation_receipt
from judgmentllm.execution.native_retry_disposition import original_source_disputed
from judgmentllm.execution.openai_batch import (
    extend_result_prefix,
    job_scope,
    result_prefix,
    source_id,
)
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.models import ID
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.authority_batch import read_batch_dispatch
from judgmentllm.persistence.authority_repository import AuthorityRepository
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import SHA256, IntegrityError
from judgmentllm.persistence.native_batch import (
    latest,
    read_reference,
    read_registered_metadata,
    stopped,
)
from judgmentllm.persistence.repository import ReadOnlyRepository, Repository
from judgmentllm.preparation.freezing import FileGenerationWitnesses
from judgmentllm.preparation.manifest import ExecutableRunManifestV13
from judgmentllm.providers.openai_batch import OpenAIBatchAdapter
from judgmentllm.providers.openai_batch_response import OpenAIBatchFailureCategory

# pyright: reportPrivateUsage=false

RetryReason = Literal[
    "verified_expiration",
    "successful",
    "response_received",
    "superseded",
    "stopped",
    "missing_member_evidence",
    "failure_unverified_or_disputed",
    "invalid_json_line",
    "failure_not_normalized_at_cut",
    "original_job_or_sources_unverified",
]
_Record = TypeVar("_Record", bound=EvidenceModel)


class OpenAIBatchRetryRequest(EvidenceModel):
    request_uid: ID
    task_ids: tuple[ID, ...]
    original_attempt_id: ID
    member_key: SHA256
    shard_id: ID
    submission_id: ID | None
    reason: RetryReason
    failure_category: OpenAIBatchFailureCategory | None = None


class OpenAIBatchRetrySelection(EvidenceModel):
    run_id: ID
    bundle_id: SHA256
    audit_manifest_sha256: SHA256
    source_manifest_sha256: SHA256
    requests: tuple[OpenAIBatchRetryRequest, ...]

    @property
    def candidates(self) -> tuple[OpenAIBatchRetryRequest, ...]:
        return tuple(
            row for row in self.requests if row.reason == "verified_expiration"
        )


def _companion_rows(
    store: ArtifactStore,
    manifest: BatchAuditManifestV2,
    name: str,
    model: type[_Record],
) -> Iterator[_Record]:
    file = next(file for file in manifest.files if file.name == name + ".jsonl")
    if file.artifact.relative_path is None:
        raise IntegrityError("retry inspection requires retained audit companions")
    path = store.reference_path(file.artifact.relative_path)
    for raw in audit_lines(path, file):
        yield model.model_validate_json(raw)


def _fact_at_cut(
    repository: Repository,
    run_id: str,
    cut: BatchAuditCutV1,
    kind: Literal["status", "cursor", "operation"],
    entity: str,
    model: type[_Record],
) -> _Record | None:
    """Require the current fact to agree with the named cut."""
    record = latest(
        repository,
        run_id,
        kind,
        entity,
        model,
        require_retained=True,
        bounded_reads=True,
    )
    if (
        record is not None
        and repository.connection.execute(
            "SELECT 1 FROM batch_facts WHERE run_id=? AND kind=? AND entity_id=? "
            "AND receipt_sha256=? AND fact_seq<=?",
            (
                run_id,
                kind,
                entity,
                bytes_digest(canonical_bytes(record)),
                cut.fact_high_water_mark,
            ),
        ).fetchone()
    ):
        return record
    return None


def openai_source_receipts(
    repository: Repository, cut: BatchAuditCutV1, cursor: BatchCursorV1
) -> Iterator[tuple[int, str]]:
    """Stream the retained receipt digests at a named source cut."""
    for row in repository.connection.execute(
        "SELECT json_extract(b.record_json,'$.source_position'), "
        "json_extract(b.record_json,'$.retained.sha256') "
        "FROM batch_member_receipts b JOIN events e ON e.run_id=b.run_id "
        "AND e.kind='observation_recorded' AND e.entity_kind='observation' "
        "AND e.entity_id=b.observation_id AND e.event_seq<=? "
        "WHERE b.run_id=? AND b.submission_id=? "
        "AND json_extract(b.record_json,'$.source_id')=? ORDER BY 1",
        (
            cut.event_high_water_mark,
            cursor.run_id,
            cursor.submission_id,
            cursor.source_id,
        ),
    ):
        yield row[0], row[1]


def covers_openai_source(
    repository: Repository, cut: BatchAuditCutV1, cursor: BatchCursorV1
) -> bool:
    """Rebuild the exhausted prefix from exactly one audited receipt per position."""
    prefix, count = result_prefix(cursor.source_id), 0
    for position, digest in openai_source_receipts(repository, cut, cursor):
        if position != count:
            return False
        prefix = extend_result_prefix(prefix, count, digest)
        count += 1
    return (count, prefix) == (cursor.position, cursor.prefix_sha256)


def _settled_original_status(
    repository: Repository,
    cut: BatchAuditCutV1,
    job: OpenAIBatchJobProvenanceV1,
    operations: list[BatchOperationProvenanceV1],
    *,
    original_waves: bool,
    expiration_only: bool = False,
) -> OpenAIBatchStatusV1 | None:
    """Verify the accepted original job and both result roles at the named cut."""
    shard, submission_id = job.preparation, job.submission_id
    run_id, seal = shard.run_id, cut.source_manifest_sha256
    if submission_id is None or len(operations) != 2:
        return None
    upload, create = operations
    if (
        (upload.intent.kind, create.intent.kind) != ("upload", "create")
        or upload.receipt is None
        or create.receipt is None
        or (create.intent.instance_id, create.receipt.remote_id)
        != (submission_id, job.remote_id)
    ):
        return None
    if isinstance(repository, AuthorityRepository):
        adapter = OpenAIBatchAdapter(shard.context)
        upload_approval = read_batch_dispatch(repository, upload.intent)
        create_approval = read_batch_dispatch(repository, create.intent)
        if (
            upload_approval.approval != create_approval.approval
            or upload_approval.action not in ("submit", "advance")
            or create_approval.action not in ("submit", "advance")
            or upload.intent.payload_sha256 != shard.input.sha256
            or create.intent.remote_id != upload.receipt.remote_id
            or repository.get_submission(run_id, submission_id).certainty != "accepted"
        ):
            return None
        for operation in (upload, create):
            assert operation.receipt is not None
            proof = read_reference(
                repository,
                run_id,
                BatchSession.receipt_reference(operation.intent.instance_id),
                type(operation.receipt),
                registered=True,
            )
            if (
                proof != operation.receipt
                or verify_operation_receipt(
                    adapter, operation.intent, operation.receipt
                )
                != proof
                or _fact_at_cut(
                    repository,
                    run_id,
                    cut,
                    "operation",
                    operation.intent.instance_id,
                    type(operation.receipt),
                )
                != proof
            ):
                return None
    else:
        try:
            # Named wave audits already check each intent against its owned claim.
            # Upload and create can belong to different owners.
            intents = (
                [upload.intent, create.intent]
                if original_waves
                else _sender_intents(
                    repository,
                    seal,
                    shard,
                    upload.intent.owner_token,
                    [
                        (
                            canonical_bytes(row.intent).decode(),
                            bytes_digest(canonical_bytes(row.intent)),
                        )
                        for row in operations
                    ],
                    bounded_reads=True,
                )
            )
            for intent in intents:
                logical = semantic_digest(
                    "batch-logical-operation-v1",
                    [run_id, shard.shard_id, intent.kind, intent.remote_id],
                )
                if (intent.logical_id, intent.instance_id) != (
                    logical,
                    semantic_digest("batch-operation-instance-v1", [logical, 1]),
                ):
                    return None
            receipt = _read_original_create_receipt(
                repository,
                seal,
                OpenAIBatchAdapter(shard.context),
                shard,
                intents,
                allow_missing=True,
                direct=original_waves,
                bounded_reads=True,
                per_shard=original_waves,
            )
            if (
                receipt != create.receipt
                or latest(
                    repository,
                    run_id,
                    "operation",
                    upload.intent.instance_id,
                    type(upload.receipt),
                    require_retained=True,
                    bounded_reads=True,
                )
                != upload.receipt
            ):
                return None
        except CREATE_EVIDENCE_ERRORS:
            return None

    status = _fact_at_cut(
        repository, run_id, cut, "status", submission_id, OpenAIBatchStatusV1
    )
    if (
        status is None
        or (
            status.submission_id,
            status.remote_id,
            status.input_file_id,
            status.endpoint,
        )
        != (submission_id, job.remote_id, upload.receipt.remote_id, "/v1/responses")
        or status.state == "running"
        or expiration_only
        and (status.provider_state != "expired" or status.error_file_id is None)
        or status.error_file_id is not None
        and status.error_file_id == status.output_file_id
    ):
        return None

    create_sha256 = bytes_digest(canonical_bytes(create.receipt))
    covered_positions = 0
    for role in OPENAI_BATCH_ROLES:
        source = source_id(seal, shard.shard_id, submission_id, role)
        ready = _fact_at_cut(
            repository,
            run_id,
            cut,
            "cursor",
            "openai-ready:" + source,
            OpenAIBatchReadyV1,
        )
        if ready is None or (
            ready.run_id,
            ready.manifest_sha256,
            ready.shard_id,
            ready.submission_id,
            ready.source_id,
            ready.role,
        ) != (run_id, seal, shard.shard_id, submission_id, source, role):
            return None
        pinned = OpenAIBatchStatusV1.model_validate_json(
            read_registered_metadata(repository, run_id, ready.status_sha256)
        )
        if (
            job_scope(pinned) != job_scope(status)
            or not pinned.knows_role(role)
            or (pinned.file_for(role) != status.file_for(role))
        ):
            return None
        if pinned.file_for(role) is None:
            absent = _fact_at_cut(
                repository,
                run_id,
                cut,
                "cursor",
                "openai-absent:" + source,
                OpenAIBatchAbsentV1,
            )
            if absent is None or absent.ready != ready:
                return None
            continue
        binding = _fact_at_cut(
            repository,
            run_id,
            cut,
            "cursor",
            "openai-binding:" + source,
            OpenAIBatchSourceBindingV1,
        )
        cursor = _fact_at_cut(repository, run_id, cut, "cursor", source, BatchCursorV1)
        admission = _fact_at_cut(
            repository,
            run_id,
            cut,
            "cursor",
            "openai-admission:" + source,
            OpenAIBatchAdmissionV1,
        )
        if (
            binding is None
            or (binding.ready, binding.job, binding.create_receipt_sha256)
            != (ready, pinned, create_sha256)
            or cursor is None
            or (cursor.run_id, cursor.submission_id, cursor.source_id)
            != (run_id, submission_id, source)
            or not cursor.exhausted
            or not covers_openai_source(repository, cut, cursor)
        ):
            return None
        if not repository.managed_authority and (
            admission is None
            or (
                admission.run_id,
                admission.source_id,
                admission.frontier,
                admission.code,
            )
            != (run_id, source, cursor.position, "source_exhausted")
        ):
            return None
        if original_waves or repository.managed_authority:
            require_collector_eof(
                repository,
                cursor,
                fact_high_water_mark=cut.fact_high_water_mark,
                event_high_water_mark=cut.event_high_water_mark,
                binding=binding,
            )
        covered_positions += cursor.position
    (receipt_count,) = repository.connection.execute(
        "SELECT count(*) FROM batch_member_receipts b JOIN events e ON e.run_id=b.run_id "
        "AND e.kind='observation_recorded' AND e.entity_kind='observation' "
        "AND e.entity_id=b.observation_id AND e.event_seq<=? "
        "WHERE b.run_id=? AND b.submission_id=?",
        (cut.event_high_water_mark, run_id, submission_id),
    ).fetchone()
    if covered_positions != receipt_count:
        return None
    return status


def _expiration_source(
    cut: BatchAuditCutV1,
    job: OpenAIBatchJobProvenanceV1,
    status: OpenAIBatchStatusV1 | None,
) -> str | None:
    if (
        status is None
        or status.provider_state != "expired"
        or status.error_file_id is None
    ):
        return None
    return source_id(
        cut.source_manifest_sha256,
        job.preparation.shard_id,
        status.submission_id,
        "error",
    )


def _has_stop_command(repository: Repository, run_id: str) -> bool:
    """Recognize durable stop intent before its registry facts are projected."""
    for kind in ("stop", "cancel_all"):
        if stopped(repository, run_id, kind):
            return True
        command = read_reference(
            repository, run_id, f"batch/{kind}.json", BatchStopV1, bounded_reads=True
        )
        if command is not None:
            if (command.run_id, command.kind) != (run_id, kind):
                raise IntegrityError("batch stop reference conflicts with its run")
            return True
    return False


def _evaluate(
    repository: Repository,
    cut: BatchAuditCutV1,
    member: BatchMemberProvenanceV1,
    tasks: tuple[str, ...],
    is_stopped: bool,
    operation_id: str | None,
) -> tuple[RetryReason | None, OpenAIBatchFailureCategory | None]:
    original, receipt = member.preparation, member.evidence
    run_id = original.run_id
    if repository.connection.execute(
        "SELECT 1 FROM attempts WHERE run_id=? AND request_uid=? AND attempt_number>1 "
        "AND NOT (authorization_id IS ? AND ? IS NOT NULL "
        "AND attempt_number=2 AND state='prepared') LIMIT 1",
        (run_id, original.request_uid, operation_id, operation_id),
    ).fetchone():
        return "superseded", None
    results = repository.get_results_for_attempt(run_id, original.attempt_id)
    if any(row.status == "complete" for row in results):
        return "successful", None
    if is_stopped:
        return "stopped", None
    if receipt is None:
        return "missing_member_evidence", None
    if receipt.kind == "response":
        return "response_received", None
    category = read_member_failure_category(
        repository, receipt, through_event=cut.event_high_water_mark
    )
    if category is None:
        return "failure_unverified_or_disputed", None
    if category == "invalid_json_line":
        return "invalid_json_line", category
    if (
        not tasks
        or len(member.result_ids) != len(tasks)
        or tuple(row.task_id for row in results) != tasks
        or any(row.status != "errored" for row in results)
        or repository.get_attempt(run_id, original.attempt_id).state != "normalized"
    ):
        return "failure_not_normalized_at_cut", category
    # Caller still has to verify the original job and both result roles.
    return None, category


def read_retry_cut(
    repository: Repository, run_id: str, bundle_id: str, audit_digest: str, seal: str
) -> BatchAuditManifestV2:
    """Reopen the named audit manifest originally verified at authorization."""
    manifest = read_reference(
        repository,
        run_id,
        f"batch/audits/{bundle_id}.json",
        BatchAuditManifestV2,
        registered=True,
    )
    if manifest is None or (
        manifest.run_id,
        manifest.bundle_id,
        manifest.cut.source_manifest_sha256,
        bytes_digest(canonical_bytes(manifest)),
    ) != (run_id, bundle_id, seal, audit_digest):
        raise IntegrityError("OpenAI Batch retry audit differs from its verified cut")
    return manifest


def verify_registered_expirations(
    repository: Repository,
    manifest: BatchAuditManifestV2,
    retry_id: str,
    selection: Iterator[tuple[OpenAIBatchRetryRequest, BatchMemberV1, BatchMemberV1]],
    check_budget: Callable[[], object],
    files: FileGenerationWitnesses,
) -> tuple[str, ...]:
    """Recheck the selected members and their original sources under ownership."""
    run_id, cut = manifest.run_id, manifest.cut
    store = ArtifactStore(
        repository.run_directory(run_id),
        create=False,
        bounded_reads=True,
        verify_open=files.open,
    )
    jobs = {
        job.preparation.shard_id: job
        for job in _companion_rows(store, manifest, "jobs", OpenAIBatchJobProvenanceV1)
    }
    operations: dict[str, list[BatchOperationProvenanceV1]] = defaultdict(list)
    for operation in _companion_rows(
        store, manifest, "operations", BatchOperationProvenanceV1
    ):
        if operation.intent.kind in ("upload", "create"):
            operations[operation.intent.shard_id].append(operation)
    sources: dict[str, str | None] = {}
    dispute_digests: list[str] = []
    is_stopped = _has_stop_command(repository, run_id)
    for candidate, original, retried in selection:
        check_budget()
        if original.shard_id not in sources:
            job = jobs.get(original.shard_id)
            sources[original.shard_id] = (
                None
                if job is None
                else _expiration_source(
                    cut,
                    job,
                    _settled_original_status(
                        repository,
                        cut,
                        job,
                        operations[original.shard_id],
                        original_waves=True,
                        expiration_only=True,
                    ),
                )
            )
        reference = f"batch/members/{original.member_key}.json"
        parent_digest = retried.parent_receipt_sha256
        if parent_digest is None:
            raise IntegrityError(
                "OpenAI Batch retry lacks its original expiration proof"
            )
        registered = repository.get_registered_artifact(run_id, parent_digest)
        if registered.relative_path is None:
            raise IntegrityError("OpenAI Batch retry original receipt was not retained")
        files.record(store.reference_path(reference))
        files.record(store.reference_path(registered.relative_path))
        receipt = read_reference(
            repository,
            run_id,
            reference,
            BatchMemberReceiptV1,
            registered=True,
        )
        if receipt is None or (
            receipt.source_id != sources[original.shard_id]
            or bytes_digest(canonical_bytes(receipt)) != parent_digest
        ):
            raise IntegrityError("OpenAI Batch retry original expiration proof differs")
        if store.verify(receipt.retained) is None:
            raise IntegrityError(
                "OpenAI Batch retry original failure evidence was not retained"
            )
        results = tuple(
            row[0]
            for row in repository.attempt_result_links(
                run_id, original.attempt_id, through=cut.result_high_water_mark
            )
        )
        reason, category = _evaluate(
            repository,
            cut,
            BatchMemberProvenanceV1(
                preparation=original,
                evidence=receipt,
                result_ids=results,
            ),
            candidate.task_ids,
            is_stopped,
            retry_id,
        )
        if reason is not None or category != candidate.failure_category:
            raise LifecycleError(
                "validation",
                "OpenAI Batch retry requires verified expiration for every selected request",
            )
        dispute_digests.append(_commitment(receipt, "disputed").sha256)
    return tuple(dispute_digests)


def select_openai_batch_retry_candidates(
    root: Path,
    run_id: str,
    *,
    bundle_id: str,
    scratch_directory: Path,
    request_uids: Sequence[str] | None = None,
) -> OpenAIBatchRetrySelection:
    """Evaluate all or explicitly selected original physical requests in one saved audit."""
    return _select(
        root,
        run_id,
        bundle_id=bundle_id,
        scratch_directory=scratch_directory,
        request_uids=request_uids,
    )


def _select(
    root: Path,
    run_id: str,
    *,
    bundle_id: str,
    scratch_directory: Path,
    request_uids: Sequence[str] | None,
    operation_id: str | None = None,
) -> OpenAIBatchRetrySelection:
    if not bundle_id:
        raise ValueError("retry inspection requires a named Batch audit")
    selected = set(request_uids or ())
    if request_uids is not None and (
        isinstance(request_uids, str)
        or not selected
        or len(selected) != len(request_uids)
    ):
        raise ValueError(
            "retry inspection requires a nonempty selection of unique request UIDs"
        )
    root, scratch_directory, run_directory = failure_inspection_paths(
        root, run_id, scratch_directory
    )
    repository = ReadOnlyRepository(
        root, preserve_files=True, scratch_directory=scratch_directory
    )
    with repository:
        report = export_batch_audit(
            run_id,
            root,
            bundle_id=bundle_id,
            scratch_directory=scratch_directory,
            _inspection=repository,
        )
        if not isinstance(report, BatchAuditReportV2):
            raise LifecycleError(
                "unsupported_capability",
                "retry inspection requires an OpenAI Responses Batch audit",
            )
        return _select_audit(
            repository,
            ArtifactStore(run_directory, create=False, bounded_reads=True),
            report.manifest,
            selected if request_uids is not None else None,
            operation_id,
        )


def select_managed_openai_batch_retry(
    repository: AuthorityRepository,
    run_id: str,
    *,
    bundle_id: str,
    request_uids: Sequence[str] | None,
    operation_id: str | None = None,
    visit: Callable[[Repository, OpenAIBatchRetryRequest], None] | None = None,
    require_settled_sources: bool = False,
) -> OpenAIBatchRetrySelection:
    seal = repository.get_run(run_id).manifest_sha256
    if seal is None:
        raise IntegrityError("Managed OpenAI Batch retry requires its original seal")
    selected = set(request_uids or ())
    if request_uids is not None and (
        isinstance(request_uids, str)
        or not selected
        or len(selected) != len(request_uids)
    ):
        raise ValueError(
            "retry inspection requires a nonempty selection of unique request UIDs"
        )
    artifacts = ArtifactStore(
        repository.run_directory(run_id), create=False, bounded_reads=True
    )
    audit = read_managed_batch_audit(
        repository, artifacts, run_id, bundle_id, seal, BatchAuditManifestV2
    )
    if not isinstance(audit, BatchAuditManifestV2):
        raise IntegrityError(
            "Managed OpenAI Batch requires its original Responses audit"
        )
    return _select_audit(
        repository,
        artifacts,
        audit,
        selected if request_uids is not None else None,
        operation_id,
        visit=visit,
        require_settled_sources=require_settled_sources,
    )


def _select_audit(
    repository: Repository,
    artifacts: ArtifactStore,
    audit: BatchAuditManifestV2,
    selected: set[str] | None,
    operation_id: str | None,
    *,
    visit: Callable[[Repository, OpenAIBatchRetryRequest], None] | None = None,
    require_settled_sources: bool = False,
) -> OpenAIBatchRetrySelection:
    run_id, bundle_id = audit.run_id, audit.bundle_id
    jobs = {
        row.preparation.shard_id: row
        for row in _companion_rows(artifacts, audit, "jobs", OpenAIBatchJobProvenanceV1)
    }
    if not jobs or any(
        row.preparation.context.endpoint != "responses" for row in jobs.values()
    ):
        raise LifecycleError(
            "unsupported_capability",
            "retry inspection requires an OpenAI Responses Batch audit",
        )
    operations: dict[str, list[BatchOperationProvenanceV1]] = defaultdict(list)
    for row in _companion_rows(
        artifacts, audit, "operations", BatchOperationProvenanceV1
    ):
        if row.intent.kind in ("upload", "create"):
            operations[row.intent.shard_id].append(row)
    cut = audit.cut
    manifest = ExecutableRunManifestV13.model_validate_json(
        read_registered_metadata(repository, run_id, cut.source_manifest_sha256)
    )
    is_stopped = _has_stop_command(repository, run_id)
    settled_jobs: dict[str, OpenAIBatchStatusV1 | None] = {}
    requests: list[OpenAIBatchRetryRequest] = []
    seen: set[str] = set()
    for member in _companion_rows(artifacts, audit, "members", BatchMemberProvenanceV1):
        original = member.preparation
        if original.parent_receipt_sha256 is not None or (
            selected is not None and original.request_uid not in selected
        ):
            continue
        job = jobs[original.shard_id]
        tasks = repository.request_task_ids(run_id, original.request_uid)
        reason, category = _evaluate(
            repository, cut, member, tasks, is_stopped, operation_id
        )
        shard_id = original.shard_id
        if (require_settled_sources or reason is None) and shard_id not in settled_jobs:
            settled_jobs[shard_id] = _settled_original_status(
                repository,
                cut,
                job,
                operations[shard_id],
                original_waves=manifest.ordinary_partition is not None,
                expiration_only=not require_settled_sources,
            )
            if require_settled_sources and (
                (status := settled_jobs[shard_id]) is None
                or original_source_disputed(
                    repository, run_id, shard_id, status.submission_id
                )
            ):
                raise LifecycleError(
                    "validation",
                    "Collect and verify the original OpenAI Batch sources for this selection.",
                )
        if reason is None:
            reason = (
                "verified_expiration"
                if member.evidence is not None
                and member.evidence.source_id
                == _expiration_source(cut, job, settled_jobs[shard_id])
                else "original_job_or_sources_unverified"
            )
        row = OpenAIBatchRetryRequest(
            request_uid=original.request_uid,
            task_ids=tasks,
            original_attempt_id=original.attempt_id,
            member_key=original.member_key,
            shard_id=original.shard_id,
            submission_id=job.submission_id,
            reason=reason,
            failure_category=category,
        )
        if visit is None or selected is not None:
            if row.request_uid in seen:
                raise IntegrityError(
                    "Retry inspection found a duplicate original request."
                )
            seen.add(row.request_uid)
        if visit is None:
            requests.append(row)
        else:
            visit(repository, row)
    if selected is not None and seen != selected:
        raise ValueError(
            "retry inspection selection contains a request outside the named audit"
        )
    return OpenAIBatchRetrySelection(
        run_id=run_id,
        bundle_id=bundle_id,
        audit_manifest_sha256=bytes_digest(canonical_bytes(audit)),
        source_manifest_sha256=cut.source_manifest_sha256,
        requests=tuple(requests),
    )
