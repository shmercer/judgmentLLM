"""Private category commitments for original OpenAI Responses Batch failures."""

from pathlib import Path
from typing import Literal

from judgmentllm.batch_models import (
    BatchCursorV1,
    BatchDiagnosticV1,
    BatchMemberReceiptV1,
    BatchOperationReceiptV1,
    OpenAIBatchAdmissionV1,
    OpenAIBatchSourceBindingV1,
)
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.hashing import bytes_digest, canonical_bytes
from judgmentllm.persistence.models import (
    ArtifactIdentity,
    IntegrityError,
    NotFoundError,
)
from judgmentllm.persistence.native_batch import (
    latest,
    read_reference,
    read_registered_metadata,
)
from judgmentllm.persistence.repository import ReadOnlyRepository, Repository
from judgmentllm.providers.openai_batch_response import (
    MEMBER_FAILURE_CATEGORIES,
    OpenAIBatchFailureCategory,
)

_MEDIA_TYPE = "application/vnd.judgmentllm.openai-batch-member-failure+json"


def _is_failure(receipt: BatchMemberReceiptV1) -> bool:
    return (
        receipt.kind == "provider_error"
        and receipt.disposition == "redacted"
        and receipt.original is None
        and receipt.identity.observation_id is not None
        and (
            receipt.usage.provider,
            receipt.usage.endpoint,
            receipt.usage.provider_outcome,
        )
        == ("openai", "responses", "provider_failure")
    )


def _commitment(
    receipt: BatchMemberReceiptV1,
    category: OpenAIBatchFailureCategory | Literal["disputed"],
) -> ArtifactIdentity:
    # The entire receipt digest binds the source and position, observation,
    # member, attempt, usage and screened derivative without changing any of them.
    raw = canonical_bytes(
        [
            1,
            "openai-batch-member-failure",
            bytes_digest(canonical_bytes(receipt)),
            category,
        ]
    )
    return ArtifactStore.hash_only(bytes_digest(raw), len(raw), _MEDIA_TYPE)


def bind_initial(
    repository: Repository,
    receipt: BatchMemberReceiptV1,
    category: OpenAIBatchFailureCategory,
) -> None:
    """Register between observation_recorded and response_saved in the owned write."""
    if not _is_failure(receipt) or category not in MEMBER_FAILURE_CATEGORIES:
        raise IntegrityError(
            "OpenAI Batch failure evidence lacks its original observation"
        )
    repository.register_artifact(
        receipt.identity.run_id, _commitment(receipt, category)
    )


def _registered(
    repository: Repository, run_id: str, expected: ArtifactIdentity
) -> ArtifactIdentity | None:
    try:
        return repository.get_registered_artifact(run_id, expected.sha256)
    except NotFoundError:
        return None


def _bound_category(
    repository: Repository,
    receipt: BatchMemberReceiptV1,
    *,
    through_event: int | None = None,
) -> OpenAIBatchFailureCategory | None:
    identity = receipt.identity
    if (
        not _is_failure(receipt)
        or _registered(repository, identity.run_id, _commitment(receipt, "disputed"))
        is not None
    ):
        return None
    found: list[OpenAIBatchFailureCategory] = []
    for category in MEMBER_FAILURE_CATEGORIES:
        expected = _commitment(receipt, category)
        registration = _registered(repository, identity.run_id, expected)
        if registration is None:
            continue
        if (
            registration != expected
            or repository.connection.execute(
                "SELECT 1 FROM batch_member_receipts b "
                "JOIN attempts a USING(run_id,attempt_id) "
                "JOIN observations o USING(run_id,observation_id,attempt_id,submission_id,observation_key) "
                "JOIN events registered ON registered.run_id=b.run_id "
                "AND registered.entity_kind='artifact' AND registered.kind='artifact_registered' "
                "JOIN events observed ON observed.event_seq=registered.event_seq-1 "
                "AND observed.run_id=b.run_id AND observed.owner_token=registered.owner_token "
                "AND observed.entity_kind='observation' AND observed.entity_id=b.observation_id "
                "AND observed.kind='observation_recorded' "
                "JOIN events saved ON saved.event_seq=registered.event_seq+1 "
                "AND saved.run_id=b.run_id AND saved.owner_token=registered.owner_token "
                "AND saved.entity_kind='attempt' AND saved.entity_id=b.attempt_id "
                "AND saved.kind='transition' AND saved.new_state='response_saved' "
                "WHERE b.run_id=? AND b.attempt_id=? AND b.member_key=? AND b.receipt_sha256=? "
                "AND a.attempt_number=1 AND o.kind='provider_error' AND o.raw_sha256=? "
                "AND registered.entity_id=? AND (? IS NULL OR saved.event_seq<=?) LIMIT 1",
                (
                    identity.run_id,
                    identity.attempt_id,
                    receipt.member_key,
                    bytes_digest(canonical_bytes(receipt)),
                    receipt.retained.sha256,
                    expected.sha256,
                    through_event,
                    through_event,
                ),
            ).fetchone()
            is None
        ):
            return None
        found.append(category)
    return found[0] if len(found) == 1 else None


def compare_replay(
    repository: Repository,
    token: str,
    receipt: BatchMemberReceiptV1,
    category: OpenAIBatchFailureCategory | None,
) -> None:
    bound = _bound_category(repository, receipt)
    if bound is not None and bound != category:
        with repository.execution_transaction(receipt.identity.run_id, token):
            repository.register_artifact(
                receipt.identity.run_id, _commitment(receipt, "disputed")
            )


def _verified_source(
    repository: Repository, receipt: BatchMemberReceiptV1, manifest_sha256: str
) -> bool:
    from judgmentllm.execution.openai_batch import source_id

    run_id = receipt.identity.run_id
    submission_id = receipt.identity.submission_id
    submission = repository.get_submission(run_id, submission_id)
    binding = latest(
        repository,
        run_id,
        "cursor",
        "openai-binding:" + receipt.source_id,
        OpenAIBatchSourceBindingV1,
        require_retained=True,
        bounded_reads=True,
    )
    create = latest(
        repository,
        run_id,
        "operation",
        submission_id,
        BatchOperationReceiptV1,
        require_retained=True,
        bounded_reads=True,
    )
    return (
        binding is not None
        and create is not None
        and submission.certainty == create.outcome == "accepted"
        and create.instance_id == submission_id
        and binding.create_receipt_sha256 == bytes_digest(canonical_bytes(create))
        and (binding.job.remote_id, binding.job.endpoint)
        == (create.remote_id, "/v1/responses")
        and create.remote_id == submission.remote_id
        and (
            binding.ready.run_id,
            binding.ready.manifest_sha256,
            binding.ready.shard_id,
            binding.ready.submission_id,
            binding.ready.source_id,
        )
        == (
            run_id,
            manifest_sha256,
            submission.batch_uid,
            submission_id,
            receipt.source_id,
        )
        and receipt.source_id
        == source_id(
            manifest_sha256, binding.ready.shard_id, submission_id, binding.ready.role
        )
    )


def _position_matches(repository: Repository, receipt: BatchMemberReceiptV1) -> bool:
    from judgmentllm.execution.openai_batch import extend_result_prefix, result_prefix

    run_id = receipt.identity.run_id
    submission_id = receipt.identity.submission_id
    source, position = receipt.source_id, receipt.source_position
    if (
        latest(
            repository,
            run_id,
            "withheld",
            f"{source}:{position}",
            BatchDiagnosticV1,
            require_retained=True,
            bounded_reads=True,
        )
        is not None
    ):
        return False
    cursor = latest(
        repository,
        run_id,
        "cursor",
        source,
        BatchCursorV1,
        require_retained=True,
        bounded_reads=True,
    )
    if cursor is not None and (
        cursor.run_id,
        cursor.submission_id,
        cursor.source_id,
    ) != (run_id, submission_id, source):
        return False
    if cursor is None or cursor.position <= position:
        # An observation can commit before the cursor. Withhold if another
        # member has already been committed at that same unfinished position.
        frontier = cursor.position if cursor is not None else 0
        return (
            frontier == position
            and (cursor is None or not cursor.exhausted)
            and repository.connection.execute(
                "SELECT 1 FROM batch_member_receipts WHERE run_id=? AND submission_id=? "
                "AND member_key<>? AND json_extract(record_json,'$.source_id')=? "
                "AND json_extract(record_json,'$.source_position')=? LIMIT 1",
                (run_id, submission_id, receipt.member_key, source, position),
            ).fetchone()
            is None
        )

    prefix = result_prefix(source)
    if position:
        previous = repository.connection.execute(
            "SELECT receipt_sha256 FROM batch_facts WHERE run_id=? AND kind='cursor' "
            "AND entity_id=? AND json_extract(record_json,'$.position')=? "
            "AND coalesce(json_extract(record_json,'$.exhausted'),0)=0 LIMIT 2",
            (run_id, source, position),
        ).fetchall()
        if len(previous) != 1:
            return False
        cursor_before = BatchCursorV1.model_validate_json(
            read_registered_metadata(repository, run_id, previous[0][0])
        )
        if (
            cursor_before.run_id,
            cursor_before.submission_id,
            cursor_before.source_id,
            cursor_before.position,
            cursor_before.exhausted,
        ) != (run_id, submission_id, source, position, False):
            return False
        prefix = cursor_before.prefix_sha256
    step = BatchCursorV1(
        run_id=run_id,
        submission_id=submission_id,
        source_id=source,
        position=position + 1,
        prefix_sha256=extend_result_prefix(prefix, position, receipt.retained.sha256),
    )
    raw = canonical_bytes(step)
    digest = bytes_digest(raw)
    return (
        repository.connection.execute(
            "SELECT 1 FROM batch_facts WHERE run_id=? AND kind='cursor' "
            "AND entity_id=? AND receipt_sha256=? AND record_json=? LIMIT 1",
            (run_id, source, digest, raw.decode()),
        ).fetchone()
        is not None
        and read_registered_metadata(repository, run_id, digest) == raw
    )


def failure_inspection_paths(
    root: Path, run_id: str, scratch_directory: Path
) -> tuple[Path, Path, Path]:
    root = root.resolve()
    scratch_directory = scratch_directory.resolve()
    if scratch_directory.is_relative_to(root):
        raise ValueError("verification scratch must be outside the execution store")
    run = root / "runs" / bytes_digest(run_id.encode("utf-8"))
    if run.resolve() != run:
        raise IntegrityError(
            "OpenAI Batch failure inspection requires the original run path"
        )
    return root, scratch_directory, run


def read_member_failure_category(
    repository: Repository, receipt: BatchMemberReceiptV1, *, through_event: int
) -> OpenAIBatchFailureCategory | None:
    """Read the original classification with current member and submission disputes."""
    run_id = receipt.identity.run_id
    if not _is_failure(receipt) or (
        read_reference(
            repository,
            run_id,
            f"batch/members/{receipt.member_key}.json",
            BatchMemberReceiptV1,
            registered=True,
        )
        != receipt
    ):
        return None
    category = _bound_category(repository, receipt, through_event=through_event)
    if category is None:
        return None
    # Disputes are read in the current snapshot, even for a saved earlier cut.
    for key in (receipt.member_key, receipt.identity.submission_id):
        if (
            latest(
                repository,
                run_id,
                "conflict",
                key,
                BatchDiagnosticV1,
                require_retained=True,
                bounded_reads=True,
            )
            is not None
        ):
            return None
    return category


def inspect_member_failure_category(
    root: Path,
    run_id: str,
    *,
    bundle_id: str,
    attempt_id: str,
    member_key: str,
    scratch_directory: Path,
) -> OpenAIBatchFailureCategory | None:
    """Inspect a verified named cut, withholding categories disputed since that cut."""
    from judgmentllm.execution.batch_exports import (
        BatchAuditReportV2,
        BatchMemberProvenanceV1,
        audit_lines,
        export_batch_audit,
    )

    root, scratch_directory, run = failure_inspection_paths(
        root, run_id, scratch_directory
    )
    report = export_batch_audit(
        run_id, root, bundle_id=bundle_id, scratch_directory=scratch_directory
    )
    if not isinstance(report, BatchAuditReportV2):
        return None
    companion = next(
        file for file in report.manifest.files if file.name == "members.jsonl"
    )
    path = ArtifactStore(run, create=False, bounded_reads=True).verify(
        companion.artifact
    )
    assert path is not None
    receipt = None
    for line in audit_lines(path, companion):
        member = BatchMemberProvenanceV1.model_validate_json(line)
        if (member.preparation.attempt_id, member.preparation.member_key) == (
            attempt_id,
            member_key,
        ):
            receipt = member.evidence
    if receipt is None or not _is_failure(receipt):
        return None

    with ReadOnlyRepository(
        root, preserve_files=True, scratch_directory=scratch_directory
    ) as repository:
        repository.connection.execute("BEGIN")
        return verified_member_failure_category(
            repository,
            receipt,
            report.manifest.cut.source_manifest_sha256,
            through_event=report.manifest.cut.event_high_water_mark,
        )


def verified_member_failure_category(
    repository: Repository,
    receipt: BatchMemberReceiptV1,
    manifest_sha256: str,
    *,
    through_event: int,
) -> OpenAIBatchFailureCategory | None:
    """Recheck a named original observation against its source and current disputes."""
    run_id = receipt.identity.run_id
    category = read_member_failure_category(
        repository, receipt, through_event=through_event
    )
    if category is None:
        return None
    source = latest(
        repository,
        run_id,
        "cursor",
        "openai-admission:" + receipt.source_id,
        OpenAIBatchAdmissionV1,
        require_retained=True,
        bounded_reads=True,
    )
    if (
        source is None
        or (source.run_id, source.source_id) != (run_id, receipt.source_id)
        or source.code == "source_conflict"
        or not _verified_source(repository, receipt, manifest_sha256)
        or not _position_matches(repository, receipt)
    ):
        return None
    return category
