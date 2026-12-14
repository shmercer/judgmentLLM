"""Project original rubric tasks against a verified OpenAI Responses audit cut."""

from collections.abc import Generator
from contextlib import ExitStack, closing
from itertools import zip_longest
from pathlib import Path
from typing import Literal

from pydantic import ConfigDict, Field

from judgmentllm.execution.batch_crosswalk import BatchCrosswalkAuditV1
from judgmentllm.execution.batch_exports import (
    BatchAuditFileV1,
    BatchAuditReportV2,
    BatchMemberProvenanceV1,
    audit_lines,
    export_batch_audit,
)
from judgmentllm.execution.batch_settled import require_create_at_cut
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.models import ID, StrictModel
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import (
    SHA256,
    ArtifactIdentity,
    ExecutionModel,
    IntegrityError,
    NotFoundError,
)
from judgmentllm.persistence.repository import ReadOnlyRepository
from judgmentllm.planning import stable_id
from judgmentllm.preparation import (
    _load_manifest,  # pyright: ignore[reportPrivateUsage]
    _verify_metadata,  # pyright: ignore[reportPrivateUsage]
)
from judgmentllm.preparation.manifest import ExecutableRunManifestV13
from judgmentllm.results import RubricResult


class BatchRubricTaskV1(StrictModel):
    """One original logical task with its prepared physical identity."""

    model_config = ConfigDict(frozen=True)

    task_id: ID
    item_id: ID
    trait_id: ID
    request_uid: ID
    shard_id: ID
    member_key: SHA256
    score_requested: Literal[True] = True
    explanation_requested: bool


class BatchRubricScheduleV1(ExecutionModel):
    """Small descriptor for the original tasks and their verified audit cut."""

    rubric_schedule_version: Literal[1] = 1
    row_schema: Literal["batch-rubric-task-v1"] = "batch-rubric-task-v1"
    run_id: ID
    requested_model: ID
    row_count: int = Field(ge=0)
    file: ArtifactIdentity
    audit: BatchCrosswalkAuditV1
    artifacts: dict[Literal["rubric_schedule", "audit_manifest"], str]


def require_canonical_rubric_run_directory(root: Path, directory: Path) -> None:
    """Check the physical source path without opening a registry or creating scratch."""
    try:
        resolved = directory.resolve(strict=True)
    except FileNotFoundError:
        raise NotFoundError("rubric Batch run directory is missing") from None
    except (OSError, RuntimeError):
        raise IntegrityError("rubric Batch run directory cannot be resolved") from None
    if (
        resolved != directory
        or resolved == root
        or not resolved.is_relative_to(root)
        or not resolved.is_dir()
    ):
        raise LifecycleError(
            "execution",
            "rubric Batch run directory must be canonical and inside its store",
        )


def _planned_rows(
    repository: ReadOnlyRepository,
    manifest: ExecutableRunManifestV13,
    directory: Path,
    member_file: BatchAuditFileV1,
) -> Generator[BatchRubricTaskV1, None, None]:
    run_id = manifest.run_id
    groups = manifest.trait_groups
    traits = tuple(trait.trait_id for trait in manifest.traits)
    grouped_traits = sorted(trait for group in groups for trait in group)
    if (
        any(not group for group in groups)
        or len(set(traits)) != len(traits)
        or grouped_traits != sorted(traits)
    ):
        raise IntegrityError("rubric Batch groups differ from the sealed traits")
    _verify_metadata(repository, manifest)
    expected = (
        (essay.record_id, group)
        for essay in repository.iter_input_records(run_id, "response")
        for group in groups
    )
    relative = member_file.artifact.relative_path
    assert relative is not None
    ordinal = 0
    with closing(audit_lines(directory / relative, member_file)) as lines:
        for position, (planned, line) in enumerate(zip_longest(expected, lines)):
            if planned is None or line is None:
                raise IntegrityError("rubric Batch members differ from the sealed plan")
            item_id, group = planned
            member = BatchMemberProvenanceV1.model_validate_json(line).preparation
            task_ids = tuple(
                stable_id("task", "rubric", item_id, trait_id) for trait_id in group
            )
            if (
                member.position != position
                or member.membership_sha256
                != semantic_digest("attempt-membership", list(task_ids))
                or repository.request_task_ids(run_id, member.request_uid) != task_ids
                or repository.attempt_task_ids(run_id, member.attempt_id) != task_ids
            ):
                raise IntegrityError(
                    "rubric Batch member differs from its planned tasks"
                )
            for task_id, trait_id in zip(task_ids, group, strict=True):
                task = repository.get_task(run_id, task_id)
                if (task.item_id, task.trait_id, task.scheduling_ordinal) != (
                    item_id,
                    trait_id,
                    ordinal,
                ):
                    raise IntegrityError(
                        "rubric Batch task differs from the sealed plan"
                    )
                ordinal += 1
                yield BatchRubricTaskV1(
                    task_id=task_id,
                    item_id=item_id,
                    trait_id=trait_id,
                    request_uid=member.request_uid,
                    shard_id=member.shard_id,
                    member_key=member.member_key,
                    explanation_requested=manifest.execution.explanations,
                )
    if repository.connection.execute(
        "SELECT 1 FROM tasks WHERE run_id=? AND scheduling_ordinal>=? "
        "UNION ALL SELECT 1 FROM requests WHERE run_id=? AND scheduling_ordinal>=? "
        "LIMIT 1",
        (run_id, ordinal, run_id, manifest.batch_member_count),
    ).fetchone():
        raise IntegrityError("rubric Batch registry contains extra planned identities")


def _verify_result_links(
    repository: ReadOnlyRepository, directory: Path, audit: BatchAuditReportV2
) -> None:
    cut, run_id = audit.manifest.cut, audit.run_id
    file = next(file for file in audit.manifest.files if file.name == "results.jsonl")
    relative = file.artifact.relative_path
    assert relative is not None
    rows = repository.connection.execute(
        "SELECT r.task_id,r.request_uid,r.attempt_id,t.item_id,t.trait_id FROM results r "
        "JOIN tasks t ON t.run_id=r.run_id AND t.task_id=r.task_id "
        "WHERE r.run_id=? AND r.result_seq<=? ORDER BY r.result_seq",
        (run_id, cut.result_high_water_mark),
    )
    with closing(audit_lines(directory / relative, file)) as lines:
        for row, line in zip_longest(rows, lines):
            if row is None or line is None:
                raise IntegrityError(
                    "rubric Batch result identities differ from the cut"
                )
            result = RubricResult.model_validate_json(line)
            if (result.run_id, result.manifest_sha256) != (
                run_id,
                cut.source_manifest_sha256,
            ) or (
                result.task_id,
                result.request_uid,
                result.attempt_id,
                result.item_id,
                result.trait_id,
            ) != tuple(row):
                raise IntegrityError(
                    "rubric Batch result differs from its planned task"
                )


def write_batch_rubric_schedule(
    run_id: str,
    root: Path,
    *,
    destination: Path,
    source_manifest_sha256: str,
    bundle_id: str,
    audit_manifest_sha256: str,
    require_settled: bool,
    scratch_directory: Path,
) -> BatchRubricScheduleV1:
    from judgmentllm.execution._openai_batch_admission import (
        _has_direct_sender,  # pyright: ignore[reportPrivateUsage]
        read_ordinary_direct_create_proof,
    )

    output = ArtifactStore(destination, create=False, bounded_reads=True)
    if output.root != destination:
        raise IntegrityError("rubric schedule destination changed during inspection")
    with ExitStack() as staging:
        repository = ReadOnlyRepository(
            root, preserve_files=True, scratch_directory=scratch_directory
        )
        with repository:
            repository.connection.execute("BEGIN")
            directory = repository.run_directory(run_id)
            require_canonical_rubric_run_directory(root, directory)
            manifest = _load_manifest(
                repository, run_id, unsealed=False, registered_manifest=True
            )
            if not isinstance(manifest, ExecutableRunManifestV13) or (
                not _has_direct_sender(repository, run_id)
            ):
                raise LifecycleError(
                    "unsupported_capability",
                    "rubric schedule requires an accepted ordinary OpenAI Responses Batch",
                )
            if repository.get_run(run_id).manifest_sha256 != source_manifest_sha256:
                raise IntegrityError("rubric Batch preparation differs from its pin")
            proof = read_ordinary_direct_create_proof(
                repository, run_id, source_manifest_sha256, None, bounded_reads=True
            )
            if proof.state != "accepted" or proof.acceptance is None:
                raise IntegrityError("rubric Batch lacks its original create receipt")
            audit = export_batch_audit(
                run_id,
                root,
                bundle_id=bundle_id,
                scratch_directory=scratch_directory,
                settled_audit_sha256=audit_manifest_sha256 if require_settled else None,
            )
            if not isinstance(audit, BatchAuditReportV2) or (
                audit.manifest.cut.source_manifest_sha256 != source_manifest_sha256
                or bytes_digest(canonical_bytes(audit.manifest))
                != audit_manifest_sha256
            ):
                raise IntegrityError("rubric Batch audit differs from its pinned cut")
            cut = audit.manifest.cut
            acceptance = proof.acceptance
            require_create_at_cut(
                repository,
                run_id,
                cut.fact_high_water_mark,
                (
                    acceptance.submission_id,
                    bytes_digest(canonical_bytes(acceptance.create_receipt)),
                ),
            )
            files = {file.name: file for file in audit.manifest.files}
            member_file = files["members.jsonl"]
            if (
                files["jobs.jsonl"].rows != manifest.batch_shard_count
                or member_file.rows != manifest.batch_member_count
            ):
                raise IntegrityError(
                    "rubric Batch cut differs from original membership"
                )
            _verify_result_links(repository, directory, audit)
            require_canonical_rubric_run_directory(root, directory)
            planned = _planned_rows(repository, manifest, directory, member_file)
            with closing(planned):
                staged = staging.enter_context(
                    output.staged_stream(
                        (canonical_bytes(row) + b"\n" for row in planned),
                        "application/x-ndjson",
                    )
                )
        identity = staged.identity
        assert identity.relative_path is not None
        report = BatchRubricScheduleV1(
            run_id=run_id,
            requested_model=manifest.batch_context.model,
            row_count=len(manifest.traits)
            * next(
                source.record_count
                for source in manifest.sources
                if source.role == "response"
            ),
            file=identity,
            audit=BatchCrosswalkAuditV1(
                bundle_id=bundle_id, manifest_sha256=audit_manifest_sha256, cut=cut
            ),
            artifacts={
                "rubric_schedule": str(output.root / identity.relative_path),
                "audit_manifest": audit.manifest_path,
            },
        )
        require_canonical_rubric_run_directory(root, directory)
        staged.publish()
        return report
