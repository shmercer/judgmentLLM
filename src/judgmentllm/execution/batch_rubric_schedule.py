"""Project original rubric tasks against a verified direct Batch audit cut."""

from collections.abc import Generator, Iterator
from contextlib import ExitStack, closing
from itertools import zip_longest
from pathlib import Path
from typing import Literal

from pydantic import ConfigDict, Field

from judgmentllm._lifecycle_store import status_repository
from judgmentllm.anthropic_batch_transport import HAIKU_SENDER, SONNET_SENDER
from judgmentllm.batch_models import AnthropicBatchCreateIdentityV1, BatchMemberV1
from judgmentllm.execution.batch_crosswalk import BatchCrosswalkAuditV1
from judgmentllm.execution.batch_exports import (
    AnthropicBatchControlProvenanceV1,
    AnthropicBatchJobProvenanceV1,
    AnthropicBatchMemberProvenanceV1,
    AnthropicBatchOperationProvenanceV1,
    BatchAuditManifestV2,
    BatchAuditManifestV3,
    BatchAuditManifestV4,
    BatchAuditManifestV5,
    BatchAuditReportV2,
    BatchAuditReportV3,
    BatchAuditReportV4,
    BatchAuditReportV5,
    BatchMemberProvenanceV1,
    StudyGeminiBatchJobProvenanceV1,
    audit_lines,
    audit_records,
    export_batch_audit,
    verify_audit_results,
)
from judgmentllm.execution.batch_settled import require_create_at_cut
from judgmentllm.execution.managed_batch_exports import inspect_managed_batch_audit
from judgmentllm.gemini_batch_models import CONFIGURED_DEVELOPER_ROUTE
from judgmentllm.gemini_batch_transport import GEMINI_BATCH_NATIVE_MODELS
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.models import ID, StrictModel
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.authority import directory_uses_authority
from judgmentllm.persistence.authority_repository import AuthorityRepository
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
from judgmentllm.persistence.native_batch import read_registered_metadata
from judgmentllm.persistence.repository import ReadOnlyRepository, Repository
from judgmentllm.planning import stable_id
from judgmentllm.preparation import (
    _load_manifest,  # pyright: ignore[reportPrivateUsage]
    _verify_metadata,  # pyright: ignore[reportPrivateUsage]
)
from judgmentllm.preparation.batch import (
    initial_batch_member_ids,
    iter_verified_batch_shards,
    verified_shard_rows,
)
from judgmentllm.preparation.manifest import (
    ExecutableRunManifestV13,
    ExecutableRunManifestV14,
    ExecutableRunManifestV16,
    ExecutableRunManifestV17,
    ExecutableRunManifestV20,
    ExecutableRunManifestV21,
)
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


class _BatchRubricSchedule(ExecutionModel):
    row_schema: Literal["batch-rubric-task-v1"] = "batch-rubric-task-v1"
    run_id: ID
    requested_model: ID
    row_count: int = Field(ge=0)
    file: ArtifactIdentity
    audit: BatchCrosswalkAuditV1
    artifacts: dict[Literal["rubric_schedule", "audit_manifest"], str]


class BatchRubricScheduleV1(_BatchRubricSchedule):
    """Descriptor for the original tasks and their verified audit cut."""

    rubric_schedule_version: Literal[1] = 1
    audit_manifest: BatchAuditManifestV4 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    create_receipt_sha256: SHA256 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class BatchRubricScheduleV2(_BatchRubricSchedule):
    """Descriptor for the original wave tasks and a verified named cut."""

    rubric_schedule_version: Literal[2] = 2
    audit_manifest: BatchAuditManifestV2 | BatchAuditManifestV3 | BatchAuditManifestV5
    cut_kind: Literal["original", "combined"]
    disposition: Literal["partial", "settled", "unknown"]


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


def _require_artifact_at_cut(
    repository: ReadOnlyRepository, run_id: str, digest: str, event_cut: int
) -> None:
    if not repository.connection.execute(
        "SELECT 1 FROM events WHERE run_id=? AND entity_kind='artifact' "
        "AND kind='artifact_registered' AND entity_id=? AND event_seq<=?",
        (run_id, digest, event_cut),
    ).fetchone():
        raise IntegrityError(
            "Anthropic rubric audit artifact was unavailable at the cut"
        )


def _verify_anthropic_cut(
    repository: ReadOnlyRepository,
    audit: BatchAuditReportV3,
    acceptance: AnthropicBatchCreateIdentityV1,
    audit_sha256: str,
) -> None:
    run_id, cut = audit.run_id, audit.manifest.cut
    event_cut, fact_cut = cut.event_high_water_mark, cut.fact_high_water_mark
    connection = repository.connection
    acknowledged = connection.execute(
        "SELECT min(event_seq) FROM events WHERE run_id=? AND entity_id=? "
        "AND entity_kind='submission' AND kind='transition' AND new_state='acknowledged'",
        (run_id, acceptance.submission_id),
    ).fetchone()[0]
    if (
        acknowledged is None
        or acknowledged > event_cut
        or not connection.execute(
            "SELECT 1 FROM events WHERE run_id=? AND event_seq=?",
            (run_id, event_cut),
        ).fetchone()
        or not connection.execute(
            "SELECT 1 FROM events WHERE run_id=? AND entity_kind='run' AND entity_id=? "
            "AND kind='manifest_sealed' AND event_seq<=?",
            (run_id, run_id, event_cut),
        ).fetchone()
        or not connection.execute(
            "SELECT 1 FROM events WHERE run_id=? AND entity_kind='artifact' AND entity_id=? "
            "AND kind='artifact_registered' AND event_seq>?",
            (run_id, audit_sha256, event_cut),
        ).fetchone()
    ):
        raise IntegrityError(
            "Anthropic rubric audit lacks its historical event boundary"
        )

    receipt = acceptance.create_receipt
    receipt_digest = bytes_digest(canonical_bytes(receipt))
    for digest in (cut.source_manifest_sha256, receipt.intent_sha256, receipt_digest):
        _require_artifact_at_cut(repository, run_id, digest, event_cut)

    # Create receipts can register before projection. Use each operation's
    # own submission event for visibility. Check the first excluded fact to
    # detect mismatched watermarks. Later facts can reuse an artifact whose
    # registration predates this cut, without themselves being visible then.
    last_event = last_fact_at_cut = 0
    facts = connection.execute(
        "SELECT f.fact_seq,f.kind,f.entity_id,f.receipt_sha256,f.record_json,e.event_seq,"
        "CASE WHEN f.kind='operation' THEN ("
        "SELECT min(a.event_seq) FROM events a WHERE a.run_id=f.run_id AND a.entity_id=f.entity_id "
        "AND a.entity_kind='submission' AND a.kind='transition' AND a.new_state='acknowledged') "
        "ELSE e.event_seq END "
        "FROM batch_facts f LEFT JOIN events e ON e.run_id=f.run_id "
        "AND e.entity_kind='artifact' AND e.kind='artifact_registered' "
        "AND e.entity_id=f.receipt_sha256 WHERE f.run_id=? AND f.fact_seq<=coalesce(("
        "SELECT min(n.fact_seq) FROM batch_facts n WHERE n.run_id=f.run_id AND n.fact_seq>?),?) "
        "ORDER BY f.fact_seq",
        (run_id, fact_cut, fact_cut),
    )
    controls_file = next(
        file for file in audit.manifest.files if file.name == "controls.jsonl"
    )
    with closing(
        audit_records(
            repository.run_directory(run_id),
            controls_file,
            AnthropicBatchControlProvenanceV1,
        )
    ) as controls:
        for sequence, kind, entity, digest, raw, registered, visible in facts:
            if sequence > fact_cut:
                if visible is None or visible <= event_cut:
                    raise IntegrityError(
                        "Anthropic rubric audit fact and event cuts differ"
                    )
                break
            if kind == "operation" and (
                (entity, digest) != (acceptance.submission_id, receipt_digest)
                or registered is None
                or registered > acknowledged
            ):
                raise IntegrityError(
                    "Anthropic rubric audit operation lacks a projection event"
                )
            if visible is None or not last_event < visible <= event_cut:
                raise IntegrityError(
                    "Anthropic rubric audit fact and event cuts differ"
                )
            if kind != "cursor" or entity not in (HAIKU_SENDER, SONNET_SENDER):
                control = next(controls, None)
                if control is None or (
                    control.fact_seq,
                    control.kind,
                    control.entity_id,
                    control.receipt_sha256,
                    canonical_bytes(control.record).decode(),
                ) != (sequence, kind, entity, digest, raw):
                    raise IntegrityError(
                        "Anthropic rubric audit controls differ from the cut"
                    )
            last_fact_at_cut = sequence
            last_event = visible
        if last_fact_at_cut != fact_cut or next(controls, None) is not None:
            raise IntegrityError(
                "Anthropic rubric audit fact watermark lacks its event"
            )


def _anthropic_members(
    repository: ReadOnlyRepository,
    manifest: ExecutableRunManifestV14,
    directory: Path,
    audit: BatchAuditReportV3,
    acceptance: AnthropicBatchCreateIdentityV1,
) -> Generator[BatchMemberV1]:
    run_id, cut = audit.run_id, audit.manifest.cut
    files = {file.name: file for file in audit.manifest.files}
    ((shard, members),) = tuple(
        iter_verified_batch_shards(repository, manifest, through=0, bounded_reads=True)
    )
    connection = repository.connection
    _require_artifact_at_cut(
        repository,
        run_id,
        bytes_digest(canonical_bytes(shard)),
        cut.event_high_water_mark,
    )
    with closing(
        audit_records(directory, files["jobs.jsonl"], AnthropicBatchJobProvenanceV1)
    ) as jobs:
        job = next(jobs, None)
        if (
            job is None
            or next(jobs, None) is not None
            or (
                job.preparation,
                job.submission_id,
                job.remote_id,
            )
            != (shard, acceptance.submission_id, acceptance.create_receipt.remote_id)
        ):
            raise IntegrityError("Anthropic rubric audit job differs from the original")
    operation_file = files["operations.jsonl"]
    with closing(
        audit_records(directory, operation_file, AnthropicBatchOperationProvenanceV1)
    ) as operations:
        operation = next(operations, None)
        if (
            (cut.operation_count, operation_file.rows) != (1, 1)
            or operation is None
            or next(operations, None) is not None
            or operation.receipt != acceptance.create_receipt
            or bytes_digest(canonical_bytes(operation.intent))
            != acceptance.create_receipt.intent_sha256
        ):
            raise IntegrityError(
                "Anthropic rubric audit create differs from the original"
            )

    receipts = results = 0
    with closing(
        audit_records(
            directory, files["members.jsonl"], AnthropicBatchMemberProvenanceV1
        )
    ) as links:
        for member, link in zip_longest(members, links):
            if member is None or link is None or link.preparation != member:
                raise IntegrityError(
                    "Anthropic rubric audit members differ from preparation"
                )
            _require_artifact_at_cut(
                repository,
                run_id,
                bytes_digest(canonical_bytes(member)),
                cut.event_high_water_mark,
            )
            evidence = link.evidence
            bridge = connection.execute(
                "SELECT b.submission_id,b.shard_id,b.member_key,b.observation_id,b.receipt_sha256 "
                "FROM batch_member_receipts b WHERE b.run_id=? AND b.attempt_id=? AND EXISTS ("
                "SELECT 1 FROM events e WHERE e.run_id=b.run_id AND e.entity_kind='observation' "
                "AND e.kind='observation_recorded' AND e.entity_id=b.observation_id AND e.event_seq<=?)",
                (run_id, member.attempt_id, cut.event_high_water_mark),
            ).fetchone()
            if (bridge is None) != (evidence is None):
                raise IntegrityError(
                    "Anthropic rubric audit receipt differs from the cut"
                )
            observation_id = None
            if evidence is not None:
                assert bridge is not None
                observation_id = evidence.identity.observation_id
                raw = canonical_bytes(evidence)
                digest = bytes_digest(raw)
                _require_artifact_at_cut(
                    repository, run_id, digest, cut.event_high_water_mark
                )
                if (
                    tuple(bridge)
                    != (
                        acceptance.submission_id,
                        member.shard_id,
                        member.member_key,
                        observation_id,
                        digest,
                    )
                    or (
                        evidence.identity.run_id,
                        evidence.identity.request_uid,
                        evidence.identity.attempt_id,
                        evidence.identity.submission_id,
                        evidence.member_key,
                    )
                    != (
                        run_id,
                        member.request_uid,
                        member.attempt_id,
                        acceptance.submission_id,
                        member.member_key,
                    )
                    or read_registered_metadata(repository, run_id, digest) != raw
                ):
                    raise IntegrityError(
                        "Anthropic rubric audit receipt differs from its member"
                    )
                receipts += 1
            result_ids = (
                row[0]
                for row in connection.execute(
                    "SELECT r.result_seq FROM results r JOIN attempt_tasks t "
                    "ON t.run_id=r.run_id AND t.attempt_id=r.attempt_id AND t.task_id=r.task_id "
                    "WHERE r.run_id=? AND r.attempt_id=? AND r.request_uid=? AND r.observation_id=? "
                    "AND r.result_seq<=? ORDER BY r.result_seq",
                    (
                        run_id,
                        member.attempt_id,
                        member.request_uid,
                        observation_id,
                        cut.result_high_water_mark,
                    ),
                )
            )
            if tuple(result_ids) != link.result_ids:
                raise IntegrityError(
                    "Anthropic rubric audit member results differ from the cut"
                )
            results += len(link.result_ids)
            yield member

    result_count, last_result = connection.execute(
        "SELECT count(*),coalesce(max(r.result_seq),0) FROM results r "
        "WHERE r.run_id=? AND EXISTS (SELECT 1 FROM events e WHERE e.run_id=r.run_id "
        "AND e.entity_kind='result' AND e.entity_id=CAST(r.result_seq AS TEXT) "
        "AND e.kind='result_recorded' AND e.event_seq<=?)",
        (run_id, cut.event_high_water_mark),
    ).fetchone()
    if (receipts, results, cut.result_high_water_mark) != (
        cut.member_receipt_count,
        result_count,
        last_result,
    ) or results != files["results.jsonl"].rows:
        raise IntegrityError(
            "Anthropic rubric audit membership counts differ from the cut"
        )


def _planned_rows(
    repository: Repository,
    manifest: ExecutableRunManifestV13
    | ExecutableRunManifestV14
    | ExecutableRunManifestV16
    | ExecutableRunManifestV21,
    members: Iterator[BatchMemberV1],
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
    ordinal = 0
    for position, (planned, member) in enumerate(zip_longest(expected, members)):
        if planned is None or member is None:
            raise IntegrityError("rubric Batch members differ from the sealed plan")
        item_id, group = planned
        task_ids = tuple(
            stable_id("task", "rubric", item_id, trait_id) for trait_id in group
        )
        if isinstance(
            manifest,
            ExecutableRunManifestV14
            | ExecutableRunManifestV16
            | ExecutableRunManifestV21,
        ):
            request = repository.get_request(run_id, member.request_uid)
            attempt = repository.get_attempt(run_id, member.attempt_id)
            if (
                (member.attempt_id, member.member_key)
                != initial_batch_member_ids(run_id, member.request_uid)
                or member.parent_receipt_sha256 is not None
                or (request.scheduling_ordinal, request.dependency_sha256)
                != (position, member.dependency_sha256)
                or (
                    attempt.request_uid,
                    attempt.attempt_number,
                    attempt.authorization_id,
                )
                != (member.request_uid, 1, None)
                or (
                    attempt.prompt_sha256,
                    attempt.payload_sha256,
                    attempt.membership_sha256,
                )
                != (
                    member.prompt.sha256,
                    member.payload.sha256,
                    member.membership_sha256,
                )
            ):
                raise IntegrityError(
                    "rubric Batch member differs from its original attempt"
                )
        if (
            member.position != position
            or member.membership_sha256
            != semantic_digest("attempt-membership", list(task_ids))
            or repository.request_task_ids(run_id, member.request_uid) != task_ids
            or repository.attempt_task_ids(run_id, member.attempt_id) != task_ids
        ):
            raise IntegrityError("rubric Batch member differs from its planned tasks")
        for task_id, trait_id in zip(task_ids, group, strict=True):
            task = repository.get_task(run_id, task_id)
            if (task.item_id, task.trait_id, task.scheduling_ordinal) != (
                item_id,
                trait_id,
                ordinal,
            ):
                raise IntegrityError("rubric Batch task differs from the sealed plan")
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
    repository: Repository,
    directory: Path,
    audit: BatchAuditReportV2 | BatchAuditReportV3,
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


def _verify_gemini_schedule_cut(
    repository: ReadOnlyRepository,
    audit: BatchAuditReportV4,
    manifest: ExecutableRunManifestV16,
    *,
    audit_sha256: str,
    expected_receipt: str | None,
    require_settled: bool,
    scratch_directory: Path,
) -> str:
    """Bind the already-verified V4 evidence and normalized rows to the plan."""
    from judgmentllm.execution.gemini_batch import CARRIER, SOURCE

    run_id, cut = audit.run_id, audit.manifest.cut
    connection = repository.connection
    create = connection.execute(
        "SELECT o.instance_id,f.receipt_sha256 FROM batch_operations o "
        "JOIN batch_facts f ON f.run_id=o.run_id AND f.kind='operation' "
        "AND f.entity_id=o.instance_id AND f.fact_seq<=? "
        "JOIN batch_facts c ON c.run_id=f.run_id AND c.kind='cursor' "
        "AND c.entity_id=? AND c.fact_seq<f.fact_seq "
        "AND c.receipt_sha256=json_extract(f.record_json,'$.carrier_sha256') "
        "AND json_extract(c.record_json,'$.route')=? "
        "WHERE o.run_id=? AND o.kind='create' "
        "AND json_extract(f.record_json,'$.outcome')='accepted' LIMIT 2",
        (cut.fact_high_water_mark, CARRIER, CONFIGURED_DEVELOPER_ROUTE, run_id),
    ).fetchall()
    if len(create) != 1 or (
        expected_receipt is not None and create[0][1] != expected_receipt
    ):
        raise IntegrityError(
            "Gemini rubric audit lacks its original configured create receipt"
        )
    submission, receipt_sha256 = create[0]
    event_cut = cut.event_high_water_mark
    if (
        not connection.execute(
            "SELECT 1 FROM events WHERE run_id=? AND event_seq=?",
            (run_id, event_cut),
        ).fetchone()
        or not connection.execute(
            "SELECT 1 FROM events WHERE run_id=? AND entity_kind='run' AND entity_id=? "
            "AND kind='manifest_sealed' AND event_seq<=?",
            (run_id, run_id, event_cut),
        ).fetchone()
        or not connection.execute(
            "SELECT 1 FROM events WHERE run_id=? AND entity_kind='artifact' "
            "AND kind='artifact_registered' AND entity_id=? AND event_seq>?",
            (run_id, audit_sha256, event_cut),
        ).fetchone()
    ):
        raise IntegrityError("Gemini rubric audit lacks its historical event boundary")

    # Configured Gemini registers each fact artifact in its projection transaction.
    fact_frontier, late_facts = connection.execute(
        "SELECT coalesce(max(CASE WHEN e.event_seq<=? THEN f.fact_seq END),0),"
        "count(CASE WHEN f.fact_seq<=? AND (e.event_seq IS NULL OR e.event_seq>?) THEN 1 END) "
        "FROM batch_facts f LEFT JOIN events e ON e.run_id=f.run_id "
        "AND e.entity_kind='artifact' AND e.kind='artifact_registered' "
        "AND e.entity_id=f.receipt_sha256 WHERE f.run_id=?",
        (event_cut, cut.fact_high_water_mark, event_cut, run_id),
    ).fetchone()
    if (fact_frontier, late_facts) != (cut.fact_high_water_mark, 0):
        raise IntegrityError("Gemini rubric audit fact and event cuts differ")

    result_count, last_result = connection.execute(
        "SELECT count(*),coalesce(max(r.result_seq),0) FROM results r "
        "JOIN events e ON e.run_id=r.run_id AND e.entity_kind='result' "
        "AND e.entity_id=CAST(r.result_seq AS TEXT) "
        "AND e.kind='result_recorded' AND e.event_seq<=? WHERE r.run_id=?",
        (event_cut, run_id),
    ).fetchone()
    if last_result != cut.result_high_water_mark or any(
        file.rows != result_count
        for file in audit.manifest.files
        if file.name.startswith("results")
    ):
        raise IntegrityError("Gemini rubric audit results differ from the event cut")
    if require_settled and (
        cut.member_receipt_count != manifest.batch_member_count
        or not connection.execute(
            "SELECT 1 FROM batch_facts WHERE run_id=? AND kind='cursor' AND entity_id=? "
            "AND fact_seq<=? AND json_extract(record_json,'$.exhausted')=1",
            (run_id, SOURCE + submission, cut.fact_high_water_mark),
        ).fetchone()
    ):
        raise IntegrityError("Gemini rubric audit is not a final named cut")

    # All result views must agree with the registry. Check the result's own
    # rubric IDs and provenance against the original attempt's task mapping.
    verify_audit_results(
        repository,
        audit.manifest,
        manifest.task_kind,
        scratch_directory=scratch_directory,
    )
    links = connection.execute(
        "SELECT r.task_id,r.request_uid,r.attempt_id,t.item_id,t.trait_id,r.status "
        "FROM results r JOIN tasks t ON t.run_id=r.run_id AND t.task_id=r.task_id "
        "JOIN attempt_tasks a ON a.run_id=r.run_id AND a.attempt_id=r.attempt_id AND a.task_id=r.task_id "
        "JOIN batch_prepared_members m ON m.run_id=r.run_id AND m.attempt_id=r.attempt_id "
        "JOIN attempts p ON p.run_id=r.run_id AND p.attempt_id=m.attempt_id AND p.request_uid=r.request_uid "
        "JOIN batch_member_receipts b ON b.run_id=r.run_id AND b.attempt_id=r.attempt_id "
        "AND b.observation_id=r.observation_id AND b.submission_id=? "
        "WHERE r.run_id=? AND r.result_seq<=? ORDER BY r.result_seq",
        (submission, run_id, cut.result_high_water_mark),
    )
    for result, row in zip_longest(
        repository.iter_results(run_id, high_water_mark=cut.result_high_water_mark),
        links,
    ):
        if (
            not isinstance(result, RubricResult)
            or row is None
            or (
                (
                    result.task_id,
                    result.request_uid,
                    result.attempt_id,
                    result.item_id,
                    result.trait_id,
                    result.status,
                )
                != tuple(row)
                or (
                    result.run_id,
                    result.manifest_sha256,
                    result.provider,
                    result.endpoint,
                    result.model,
                    result.mode,
                )
                != (
                    run_id,
                    cut.source_manifest_sha256,
                    "gemini",
                    manifest.batch_context.endpoint,
                    manifest.batch_context.model,
                    "batch_native",
                )
            )
        ):
            raise IntegrityError(
                "Gemini rubric audit result differs from its original task"
            )
    return receipt_sha256


def _gemini_planned_members(
    repository: ReadOnlyRepository,
    directory: Path,
    manifest: ExecutableRunManifestV16 | ExecutableRunManifestV21,
) -> Iterator[BatchMemberV1]:
    store = ArtifactStore(directory, create=False, bounded_reads=True)
    if (
        repository.get_registered_artifact(
            manifest.run_id, manifest.specification.sha256
        )
        != manifest.specification
    ):
        raise IntegrityError("Gemini rubric specification differs from the seal")
    store.verify(manifest.specification)
    for source in manifest.sources:
        if source.snapshot is not None:
            store.verify(source.snapshot)
    for shard, members in iter_verified_batch_shards(
        repository, manifest, bounded_reads=True, through=manifest.batch_shard_count - 1
    ):
        if manifest.capture == "full":
            verified_shard_rows(store, shard, members)
        for member in members:
            store.verify(member.prompt)
            store.verify(member.payload)
            yield member


def _study_gemini_rubric_cut(
    repository: ReadOnlyRepository,
    directory: Path,
    manifest: ExecutableRunManifestV20 | ExecutableRunManifestV21,
    audit: BatchAuditReportV5,
) -> tuple[Literal["original", "combined"], Literal["partial", "settled"]]:
    from judgmentllm.execution._vertex_batch_results import SOURCE as VERTEX_SOURCE
    from judgmentllm.execution.gemini_batch import SOURCE

    jobs = next(file for file in audit.manifest.files if file.name == "jobs.jsonl")
    kind = "combined" if jobs.rows > manifest.batch_shard_count else "original"
    prefix = VERTEX_SOURCE if isinstance(manifest, ExecutableRunManifestV21) else SOURCE
    settled, found = True, 0
    for job in audit_records(directory, jobs, StudyGeminiBatchJobProvenanceV1):
        found += 1
        if job.submission_id is None:
            settled = False
            continue
        cursor = repository.connection.execute(
            "SELECT json_extract(record_json,'$.position'),json_extract(record_json,'$.exhausted') "
            "FROM batch_facts WHERE run_id=? AND kind='cursor' AND entity_id=? "
            "AND fact_seq<=? ORDER BY fact_seq DESC LIMIT 1",
            (
                manifest.run_id,
                prefix + job.submission_id,
                audit.manifest.cut.fact_high_water_mark,
            ),
        ).fetchone()
        settled &= cursor is not None and tuple(cursor) == (
            job.preparation.member_count,
            1,
        )
    if found != jobs.rows or found < manifest.batch_shard_count:
        raise IntegrityError(
            "Gemini study rubric audit has an incomplete job directory"
        )
    return kind, "settled" if settled else "partial"


def _write_managed_rubric_schedule(
    run_id: str,
    root: Path,
    *,
    destination: Path,
    source_manifest_sha256: str,
    bundle_id: str,
    audit_manifest_sha256: str,
    require_settled: bool,
    include_retries: bool,
) -> BatchRubricScheduleV2:
    output = ArtifactStore(destination, create=False, bounded_reads=True)
    if output.root != destination:
        raise IntegrityError("rubric schedule destination changed during inspection")
    with ExitStack() as staging:
        with status_repository(root) as repository:
            if not isinstance(repository, AuthorityRepository):
                raise IntegrityError("rubric schedule lacks a checked managed reader")
            directory = repository.run_directory(run_id)
            require_canonical_rubric_run_directory(root, directory)
            manifest = _load_manifest(repository, run_id, unsealed=False)
            if (
                not isinstance(
                    manifest,
                    ExecutableRunManifestV13
                    | ExecutableRunManifestV14
                    | ExecutableRunManifestV20,
                )
                or manifest.task_kind != "rubric"
            ):
                raise LifecycleError(
                    "unsupported_capability",
                    "Managed rubric schedule requires an ordinary native Batch run",
                )
            original = ArtifactStore(directory, create=False, bounded_reads=True)
            audit = inspect_managed_batch_audit(
                repository, original, manifest, bundle_id
            )
            if not isinstance(
                audit, BatchAuditReportV2 | BatchAuditReportV3 | BatchAuditReportV5
            ):
                raise IntegrityError("Managed rubric schedule lacks its provider audit")
            cut = audit.manifest.cut
            if (
                cut.source_manifest_sha256 != source_manifest_sha256
                or bytes_digest(canonical_bytes(audit.manifest))
                != audit_manifest_sha256
            ):
                raise IntegrityError(
                    "Managed rubric schedule differs from its pinned audit"
                )
            files = {file.name: file for file in audit.manifest.files}
            jobs, member_file = files["jobs.jsonl"], files["members.jsonl"]
            if (
                jobs.rows < manifest.batch_shard_count
                or member_file.rows < manifest.batch_member_count
            ):
                raise IntegrityError("Managed rubric audit lacks original membership")
            kind: Literal["original", "combined"] = (
                "combined" if jobs.rows > manifest.batch_shard_count else "original"
            )
            if include_retries != (kind == "combined"):
                raise LifecycleError(
                    "validation",
                    "Managed rubric audit differs from the requested retry scope",
                )
            model = (
                AnthropicBatchMemberProvenanceV1
                if isinstance(manifest, ExecutableRunManifestV14)
                else BatchMemberProvenanceV1
            )
            settled = cut.member_receipt_count == member_file.rows
            with closing(audit_records(directory, member_file, model)) as links:
                for link in links:
                    settled &= (
                        link.evidence is not None
                        and link.evidence.disposition != "withheld"
                    )
            if require_settled and not settled:
                raise IntegrityError("Managed rubric Batch audit is not settled")
            if isinstance(audit, BatchAuditReportV2 | BatchAuditReportV3):
                _verify_result_links(repository, directory, audit)
            members = (
                member
                for _, group in iter_verified_batch_shards(
                    repository,
                    manifest,
                    through=manifest.batch_shard_count - 1,
                    bounded_reads=True,
                )
                for member in group
            )
            with closing(_planned_rows(repository, manifest, members)) as rows:
                staged = staging.enter_context(
                    output.staged_stream(
                        (canonical_bytes(row) + b"\n" for row in rows),
                        "application/x-ndjson",
                    )
                )
        identity = staged.identity
        assert identity.relative_path is not None
        report = BatchRubricScheduleV2(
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
            audit_manifest=audit.manifest,
            cut_kind=kind,
            disposition="settled" if settled else "partial",
        )
        staged.publish()
        return report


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
    create_receipt_sha256: str | None = None,
    include_retries: bool = False,
) -> BatchRubricScheduleV1 | BatchRubricScheduleV2:
    if directory_uses_authority(root):
        if create_receipt_sha256 is not None:
            raise LifecycleError(
                "validation", "Managed rubric schedules use the original named audit"
            )
        return _write_managed_rubric_schedule(
            run_id,
            root,
            destination=destination,
            source_manifest_sha256=source_manifest_sha256,
            bundle_id=bundle_id,
            audit_manifest_sha256=audit_manifest_sha256,
            require_settled=require_settled,
            include_retries=include_retries,
        )

    from judgmentllm.execution._openai_batch_admission import (
        _direct_manifest_scope,  # pyright: ignore[reportPrivateUsage]
        _has_direct_sender,  # pyright: ignore[reportPrivateUsage]
        read_ordinary_direct_create_proof,
    )
    from judgmentllm.execution.openai_batch_audit import inspect_openai_wave_cut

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
            if (
                not isinstance(
                    manifest,
                    ExecutableRunManifestV13
                    | ExecutableRunManifestV14
                    | ExecutableRunManifestV16
                    | ExecutableRunManifestV21,
                )
                or manifest.task_kind != "rubric"
                or isinstance(manifest, ExecutableRunManifestV13)
                and (
                    not _direct_manifest_scope(manifest)
                    or manifest.ordinary_partition is None
                    and not _has_direct_sender(repository, run_id)
                )
                or isinstance(manifest, ExecutableRunManifestV16)
                and not isinstance(manifest, ExecutableRunManifestV20)
                and (
                    isinstance(manifest, ExecutableRunManifestV17)
                    or manifest.batch_shard_count != 1
                    or manifest.batch_context.model not in GEMINI_BATCH_NATIVE_MODELS
                )
            ):
                raise LifecycleError(
                    "unsupported_capability",
                    "rubric schedule requires ordinary direct OpenAI, Anthropic or configured Gemini Batch",
                )
            if repository.get_run(run_id).manifest_sha256 != source_manifest_sha256:
                raise IntegrityError("rubric Batch preparation differs from its pin")
            openai_waves = (
                isinstance(manifest, ExecutableRunManifestV13)
                and manifest.ordinary_partition is not None
            )
            anthropic_waves = (
                isinstance(manifest, ExecutableRunManifestV14)
                and manifest.ordinary_partition is not None
            )
            gemini_study = isinstance(
                manifest, (ExecutableRunManifestV20, ExecutableRunManifestV21)
            )
            if include_retries and not (
                openai_waves or anthropic_waves or gemini_study
            ):
                raise LifecycleError(
                    "unsupported_capability",
                    "including retries requires ordinary OpenAI or Anthropic rubric Batch waves",
                )
            wave_cut = None
            receipt_sha256 = None
            acceptance = None
            if create_receipt_sha256 is not None and (
                gemini_study or not isinstance(manifest, ExecutableRunManifestV16)
            ):
                raise LifecycleError(
                    "validation",
                    "the create receipt pin is for configured Gemini Batch",
                )
            if isinstance(manifest, ExecutableRunManifestV16) and not gemini_study:
                audit = export_batch_audit(
                    run_id,
                    root,
                    bundle_id=bundle_id,
                    scratch_directory=scratch_directory,
                    _expected_manifest_sha256=audit_manifest_sha256,
                    _inspection=repository,
                )
                if not isinstance(audit, BatchAuditReportV4):
                    raise IntegrityError("rubric Batch audit differs from its provider")
                receipt_sha256 = _verify_gemini_schedule_cut(
                    repository,
                    audit,
                    manifest,
                    audit_sha256=audit_manifest_sha256,
                    expected_receipt=create_receipt_sha256,
                    require_settled=require_settled,
                    scratch_directory=scratch_directory,
                )
            elif openai_waves or anthropic_waves or gemini_study:
                audit = export_batch_audit(
                    run_id,
                    root,
                    bundle_id=bundle_id,
                    scratch_directory=scratch_directory,
                    _expected_manifest_sha256=audit_manifest_sha256,
                    _inspection=repository,
                )
                if isinstance(
                    manifest, (ExecutableRunManifestV20, ExecutableRunManifestV21)
                ) and isinstance(audit, BatchAuditReportV5):
                    wave_cut = _study_gemini_rubric_cut(
                        repository, directory, manifest, audit
                    )
                elif isinstance(manifest, ExecutableRunManifestV13) and isinstance(
                    audit, BatchAuditReportV2
                ):
                    wave_cut = inspect_openai_wave_cut(
                        repository, directory, manifest, audit
                    )
                elif isinstance(manifest, ExecutableRunManifestV14) and isinstance(
                    audit, BatchAuditReportV3
                ):
                    from judgmentllm.execution.anthropic_wave_audit import (
                        inspect_anthropic_wave_cut,
                    )

                    wave_cut = inspect_anthropic_wave_cut(
                        repository,
                        directory,
                        manifest,
                        audit,
                        scratch_directory=scratch_directory,
                    )
                else:
                    raise IntegrityError("rubric Batch audit differs from its provider")
                kind, disposition = wave_cut
                if (kind == "combined") != include_retries:
                    raise LifecycleError(
                        "validation",
                        "rubric Batch audit differs from the requested retry scope",
                    )
                if require_settled and disposition != "settled":
                    raise IntegrityError("rubric Batch audit cut is not settled")
            else:
                if isinstance(manifest, ExecutableRunManifestV14):
                    from judgmentllm.execution.anthropic_batch import (
                        read_ordinary_create_proof,
                    )

                    proof = read_ordinary_create_proof(
                        repository, run_id, source_manifest_sha256, None
                    )
                else:
                    proof = read_ordinary_direct_create_proof(
                        repository,
                        run_id,
                        source_manifest_sha256,
                        None,
                        bounded_reads=True,
                    )
                if proof.state != "accepted" or proof.acceptance is None:
                    raise IntegrityError(
                        "rubric Batch lacks its original create receipt"
                    )
                acceptance = proof.acceptance
                audit = export_batch_audit(
                    run_id,
                    root,
                    bundle_id=bundle_id,
                    scratch_directory=scratch_directory,
                    settled_audit_sha256=audit_manifest_sha256
                    if require_settled
                    else None,
                )
                if not isinstance(audit, BatchAuditReportV2 | BatchAuditReportV3):
                    raise IntegrityError("rubric Batch audit differs from its provider")
                require_create_at_cut(
                    repository,
                    run_id,
                    audit.manifest.cut.fact_high_water_mark,
                    (
                        acceptance.submission_id,
                        bytes_digest(canonical_bytes(acceptance.create_receipt)),
                    ),
                )
            if (
                audit.manifest.cut.source_manifest_sha256 != source_manifest_sha256
                or bytes_digest(canonical_bytes(audit.manifest))
                != audit_manifest_sha256
            ):
                raise IntegrityError("rubric Batch audit differs from its pinned cut")
            cut = audit.manifest.cut
            files = {file.name: file for file in audit.manifest.files}
            member_file = files["members.jsonl"]
            if wave_cut is None and (
                files["jobs.jsonl"].rows != manifest.batch_shard_count
                or member_file.rows != manifest.batch_member_count
            ):
                raise IntegrityError(
                    "rubric Batch cut differs from original membership"
                )
            if isinstance(audit, BatchAuditReportV2 | BatchAuditReportV3):
                _verify_result_links(repository, directory, audit)
            require_canonical_rubric_run_directory(root, directory)
            with ExitStack() as reading:
                if isinstance(
                    manifest, (ExecutableRunManifestV16, ExecutableRunManifestV21)
                ):
                    members = _gemini_planned_members(repository, directory, manifest)
                elif wave_cut is not None:
                    members = (
                        member
                        for _, group in iter_verified_batch_shards(
                            repository,
                            manifest,
                            through=manifest.batch_shard_count - 1,
                            bounded_reads=True,
                        )
                        for member in group
                    )
                elif isinstance(manifest, ExecutableRunManifestV14):
                    if not isinstance(audit, BatchAuditReportV3) or not isinstance(
                        acceptance, AnthropicBatchCreateIdentityV1
                    ):
                        raise IntegrityError(
                            "rubric Batch audit differs from its provider"
                        )
                    _verify_anthropic_cut(
                        repository, audit, acceptance, audit_manifest_sha256
                    )
                    verify_audit_results(
                        repository,
                        audit.manifest,
                        manifest.task_kind,
                        scratch_directory=scratch_directory,
                    )
                    members = reading.enter_context(
                        closing(
                            _anthropic_members(
                                repository, manifest, directory, audit, acceptance
                            )
                        )
                    )
                else:
                    records = reading.enter_context(
                        closing(
                            audit_records(
                                directory, member_file, BatchMemberProvenanceV1
                            )
                        )
                    )
                    members = (link.preparation for link in records)
                with closing(_planned_rows(repository, manifest, members)) as planned:
                    staged = staging.enter_context(
                        output.staged_stream(
                            (canonical_bytes(row) + b"\n" for row in planned),
                            "application/x-ndjson",
                        )
                    )
        identity = staged.identity
        assert identity.relative_path is not None
        report_fields = dict(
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
        report = (
            BatchRubricScheduleV2.model_validate(
                dict(
                    report_fields,
                    audit_manifest=audit.manifest,
                    cut_kind=wave_cut[0],
                    disposition=wave_cut[1],
                )
            )
            if wave_cut is not None
            and isinstance(
                audit, (BatchAuditReportV2, BatchAuditReportV3, BatchAuditReportV5)
            )
            else BatchRubricScheduleV1.model_validate(
                dict(
                    report_fields,
                    audit_manifest=audit.manifest
                    if isinstance(audit, BatchAuditReportV4)
                    else None,
                    create_receipt_sha256=receipt_sha256,
                )
            )
        )
        require_canonical_rubric_run_directory(root, directory)
        staged.publish()
        return report
