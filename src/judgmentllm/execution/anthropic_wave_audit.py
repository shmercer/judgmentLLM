"""Read original and retry rubric membership at a published Messages wave cut."""

from collections import Counter
from contextlib import closing
from itertools import zip_longest
from pathlib import Path
from typing import Literal

from judgmentllm.anthropic_batch_transport import (
    HAIKU_SENDER,
    SONNET_SENDER,
    batch_source_id,
)
from judgmentllm.batch_models import (
    ANTHROPIC_BATCH_ADMISSION_PREFIX,
    AnthropicBatchAdmissionV1,
    AnthropicBatchContextV1,
    AnthropicBatchCreateReceiptV1,
    AnthropicBatchReadyV1,
    BatchCursorV1,
    BatchDiagnosticV1,
    BatchMemberV1,
)
from judgmentllm.execution._anthropic_batch_retry_evidence import (
    committed_member_receipt,
)
from judgmentllm.execution._anthropic_original_waves import (
    verify_wave_result_prefix,
    wave_create_receipts_at_cut,
    wave_record_type,
)
from judgmentllm.execution.anthropic_batch import (
    _verify_ready_identity,  # pyright: ignore[reportPrivateUsage]
    collector_eof_event,
    ordinary_batch_scope,
    withheld_result_digest,
)
from judgmentllm.execution.anthropic_batch_retry import read_plans
from judgmentllm.execution.batch_exports import (
    AnthropicBatchControlProvenanceV1,
    AnthropicBatchJobProvenanceV1,
    AnthropicBatchMemberProvenanceV1,
    BatchAuditCutV1,
    BatchAuditFileV1,
    BatchAuditReportV3,
    audit_records,
    verify_audit_results,
)
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import IntegrityError
from judgmentllm.persistence.native_batch import latest, read_registered_metadata
from judgmentllm.persistence.repository import ReadOnlyRepository
from judgmentllm.preparation.batch import iter_verified_batch_shards
from judgmentllm.preparation.manifest import ExecutableRunManifestV14
from judgmentllm.providers.anthropic_batch import AcceptedJob
from judgmentllm.results import RubricResult


def _verify_member(
    repository: ReadOnlyRepository,
    store: ArtifactStore,
    cut: BatchAuditCutV1,
    context: AnthropicBatchContextV1,
    capture: str,
    member: BatchMemberV1,
    link: AnthropicBatchMemberProvenanceV1,
    create: AnthropicBatchCreateReceiptV1 | None,
    attempt_number: Literal[1, 2],
) -> None:
    run_id = member.run_id
    connection = repository.connection
    observed = connection.execute(
        "SELECT 1 FROM batch_member_receipts b JOIN events e ON e.run_id=b.run_id "
        "AND e.entity_id=b.observation_id AND e.entity_kind='observation' "
        "AND e.kind='observation_recorded' WHERE b.run_id=? AND b.attempt_id=? "
        "AND e.event_seq<=?",
        (run_id, member.attempt_id, cut.event_high_water_mark),
    ).fetchone()
    receipt = (
        committed_member_receipt(
            repository,
            run_id,
            attempt_id=member.attempt_id,
            member_key=member.member_key,
            attempt_number=attempt_number,
        )
        if observed is not None
        else None
    )
    if receipt != link.evidence or (observed is not None and receipt is None):
        raise IntegrityError(
            "Anthropic rubric audit member receipt differs from the cut"
        )
    if receipt is not None and (
        create is None
        or receipt.identity.submission_id != create.instance_id
        or receipt.source_id
        != batch_source_id(
            cut.source_manifest_sha256, member.shard_id, create.instance_id
        )
        or repository.get_registered_artifact(run_id, receipt.retained.sha256)
        != receipt.retained
        or receipt.capture != capture
        or (store.verify(receipt.retained) is not None) != (capture == "full")
    ):
        raise IntegrityError("Anthropic rubric audit receipt differs from its source")
    rows = connection.execute(
        "SELECT r.result_seq,r.observation_id,r.task_id,r.status,r.record_json "
        "FROM attempt_tasks t JOIN results r ON r.run_id=t.run_id "
        "AND r.task_id=t.task_id AND r.attempt_id=t.attempt_id "
        "WHERE t.run_id=? AND t.attempt_id=? AND r.result_seq<=? "
        "ORDER BY r.result_seq",
        (run_id, member.attempt_id, cut.result_high_water_mark),
    ).fetchall()
    if tuple(row[0] for row in rows) != link.result_ids or (receipt is None and rows):
        raise IntegrityError(
            "Anthropic rubric audit member results differ from the cut"
        )
    if receipt is None:
        return
    tasks = repository.attempt_task_ids(run_id, member.attempt_id)
    if len(rows) != len(tasks) or {row[2] for row in rows} != set(tasks):
        raise IntegrityError("Anthropic rubric audit receipt lacks its task results")
    for _, observation, task, status, raw in rows:
        result = RubricResult.model_validate_json(raw)
        if (
            observation != receipt.identity.observation_id
            or (result.task_id, result.status, result.raw_response_path)
            != (task, status, receipt.retained.relative_path)
            or (result.attempt_id, result.request_uid)
            != (member.attempt_id, member.request_uid)
            or (result.provider, result.endpoint, result.model, result.mode)
            != ("anthropic", context.endpoint, context.model, "batch_native")
            or (result.status == "complete" and receipt.provider_result != "succeeded")
        ):
            raise IntegrityError(
                "Anthropic rubric audit result differs from its receipt"
            )


def _verify_exhausted_prefix(
    repository: ReadOnlyRepository,
    cut: BatchAuditCutV1,
    ready: AnthropicBatchReadyV1,
    cursor: BatchCursorV1,
    positions: dict[int, str],
) -> bool:
    """Verify the named collector checkpoints and every available prefix input."""
    run_id, source = cursor.run_id, cursor.source_id
    if any(position >= cursor.position for position in positions):
        raise IntegrityError(
            "Anthropic rubric audit receipt is beyond its exhausted source"
        )
    # Withholding entities use the source followed by a colon and position.
    controls = repository.connection.execute(
        "WITH source_facts AS ("
        "SELECT * FROM batch_facts WHERE run_id=? AND kind='cursor' AND entity_id=? AND fact_seq<=? "
        "UNION ALL SELECT * FROM batch_facts WHERE run_id=? AND kind='withheld' "
        "AND entity_id>=? AND entity_id<? AND fact_seq<=?) "
        "SELECT f.kind,f.entity_id,f.receipt_sha256,f.record_json,e.event_seq,e.owner_token,e.new_state "
        "FROM source_facts f LEFT JOIN events e ON e.run_id=f.run_id AND e.entity_kind='artifact' "
        "AND e.kind='artifact_registered' AND e.entity_id=f.receipt_sha256 ORDER BY f.fact_seq",
        (
            run_id,
            source,
            cut.fact_high_water_mark,
            run_id,
            source + ":",
            source + ";",
            cut.fact_high_water_mark,
        ),
    )
    prefix = semantic_digest("anthropic-batch-prefix-v1", [source])
    position = last_cursor_event = 0
    marker: str | None = None
    eof = False
    attributable = True
    for kind, entity, digest, raw, event, owner, state in controls:
        if (
            eof
            or event is None
            or event > cut.event_high_water_mark
            or owner is None
            or read_registered_metadata(repository, run_id, digest) != raw.encode()
        ):
            raise IntegrityError(
                "Anthropic rubric audit lacks an owned source checkpoint"
            )
        if kind == "withheld":
            diagnostic = BatchDiagnosticV1.model_validate_json(raw)
            if (
                marker is not None
                or entity != f"{source}:{position}"
                or position in positions
                or diagnostic.code not in ("limit_exhausted", "unsafe_evidence")
            ):
                raise IntegrityError(
                    "Anthropic rubric audit withholding differs from its source"
                )
            marker = withheld_result_digest(
                source,
                position,
                over_limit=diagnostic.code == "limit_exhausted",
            )
            continue
        step = BatchCursorV1.model_validate_json(raw)
        if (
            (step.run_id, step.submission_id, step.source_id)
            != (run_id, cursor.submission_id, source)
            or event <= last_cursor_event
            or step.index_sha256 is not None
        ):
            raise IntegrityError(
                "Anthropic rubric audit checkpoint differs from its source"
            )
        if step.exhausted:
            if (
                step != cursor
                or state != collector_eof_event(ready)
                or (step.position, step.prefix_sha256) != (position, prefix)
                or marker is not None
            ):
                raise IntegrityError(
                    "Anthropic rubric audit lacks its verified collector EOF"
                )
            eof = True
            continue
        if step.position != position + 1:
            raise IntegrityError(
                "Anthropic rubric audit checkpoint skipped a source position"
            )
        row_digest = positions.get(position) if marker is None else marker
        if row_digest is not None:
            if step.prefix_sha256 != semantic_digest(
                "batch-result-prefix-step-v1", [prefix, position, row_digest]
            ):
                raise IntegrityError(
                    "Anthropic rubric audit checkpoint differs from its prefix"
                )
        # A duplicate can advance an owned checkpoint without a retained
        # observation at that position. Keep it unattributed and unsettled.
        attributable &= position in positions
        prefix = step.prefix_sha256
        position += 1
        last_cursor_event = event
        marker = None
    if not eof:
        raise IntegrityError(
            "Anthropic rubric audit lacks collector-owned EOF at the cut"
        )
    return attributable


def _job_disposition(
    repository: ReadOnlyRepository,
    cut: BatchAuditCutV1,
    job: AnthropicBatchJobProvenanceV1,
    create: AnthropicBatchCreateReceiptV1,
    members: list[AnthropicBatchMemberProvenanceV1],
) -> Literal["partial", "settled", "unknown"]:
    shard, submission = job.preparation, create.instance_id
    run_id, seal = shard.run_id, cut.source_manifest_sha256
    source = batch_source_id(seal, shard.shard_id, submission)
    ready = latest(
        repository,
        run_id,
        "cursor",
        "anthropic-ready:" + submission,
        AnthropicBatchReadyV1,
        require_retained=True,
        bounded_reads=True,
        through_fact=cut.fact_high_water_mark,
    )
    cursor = latest(
        repository,
        run_id,
        "cursor",
        source,
        BatchCursorV1,
        require_retained=True,
        bounded_reads=True,
        through_fact=cut.fact_high_water_mark,
    )
    admission = latest(
        repository,
        run_id,
        "cursor",
        ANTHROPIC_BATCH_ADMISSION_PREFIX + source,
        AnthropicBatchAdmissionV1,
        require_retained=True,
        bounded_reads=True,
        through_fact=cut.fact_high_water_mark,
    )
    receipts = [link.evidence for link in members if link.evidence is not None]
    if ready is not None:
        _verify_ready_identity(
            ready,
            seal,
            shard.shard_id,
            AcceptedJob(
                submission,
                create.remote_id,
                shard.member_count,
                (create.created_at, create.expires_at),
            ),
            bytes_digest(canonical_bytes(create)),
        )
    if (ready is None and (receipts or cursor is not None)) or (
        cursor is not None
        and (cursor.run_id, cursor.submission_id, cursor.source_id)
        != (run_id, submission, source)
    ):
        raise IntegrityError("Anthropic rubric audit lacks its pinned result source")
    complete = False
    if ready is not None and cursor is not None and cursor.exhausted:
        positions = {
            receipt.source_position: receipt.retained.sha256 for receipt in receipts
        }
        if len(positions) != len(receipts):
            raise IntegrityError(
                "Anthropic rubric audit receipts share a source position"
            )
        attributable = _verify_exhausted_prefix(
            repository, cut, ready, cursor, positions
        )
        if attributable and len(receipts) == shard.member_count:
            counts = Counter(receipt.provider_result for receipt in receipts)
            if not verify_wave_result_prefix(ready, cursor, counts, positions):
                raise IntegrityError(
                    "Anthropic rubric audit differs from its exhausted result source"
                )
            complete = True
    if admission is not None and admission.code == "source_conflict":
        return "unknown"
    if complete and (admission is None or admission.code == "admitted"):
        return "settled"
    return "partial"


def _verify_controls(
    repository: ReadOnlyRepository,
    directory: Path,
    run_id: str,
    cut: BatchAuditCutV1,
    file: BatchAuditFileV1,
) -> None:
    facts = (
        (sequence, kind, entity, digest, raw)
        for sequence, kind, entity, digest, raw in repository.connection.execute(
            "SELECT fact_seq,kind,entity_id,receipt_sha256,record_json FROM batch_facts "
            "WHERE run_id=? AND fact_seq<=? ORDER BY fact_seq",
            (run_id, cut.fact_high_water_mark),
        )
        if not (
            kind == "cursor"
            and (
                entity in (HAIKU_SENDER, SONNET_SENDER)
                or wave_record_type(entity) is not None
            )
        )
    )
    with closing(
        audit_records(directory, file, AnthropicBatchControlProvenanceV1)
    ) as controls:
        for fact, control in zip_longest(facts, controls):
            if control is None or fact != (
                control.fact_seq,
                control.kind,
                control.entity_id,
                control.receipt_sha256,
                canonical_bytes(control.record).decode(),
            ):
                raise IntegrityError(
                    "Anthropic rubric audit controls differ from the cut"
                )


def inspect_anthropic_wave_cut(
    repository: ReadOnlyRepository,
    directory: Path,
    manifest: ExecutableRunManifestV14,
    audit: BatchAuditReportV3,
    *,
    scratch_directory: Path,
) -> tuple[Literal["original", "combined"], Literal["partial", "settled", "unknown"]]:
    """Inspect a V3 audit already verified against its wave publication event."""
    if manifest.ordinary_partition is None or ordinary_batch_scope(manifest) is None:
        raise IntegrityError("Anthropic rubric audit lacks ordinary wave authority")
    run_id, cut = audit.run_id, audit.manifest.cut
    connection = repository.connection
    files = {file.name: file for file in audit.manifest.files}
    job_count = connection.execute(
        "SELECT count(*) FROM batch_preparations p WHERE p.run_id=? AND EXISTS ("
        "SELECT 1 FROM events e WHERE e.run_id=p.run_id AND e.entity_kind='artifact' "
        "AND e.kind='artifact_registered' AND e.entity_id=p.receipt_sha256 AND e.event_seq<=?)",
        (run_id, cut.event_high_water_mark),
    ).fetchone()[0]
    if files["jobs.jsonl"].rows != job_count or job_count < manifest.batch_shard_count:
        raise IntegrityError(
            "Anthropic rubric audit jobs differ from the historical cut"
        )
    combined = job_count > manifest.batch_shard_count
    plans = (
        read_plans(repository, run_id, through_event=cut.event_high_water_mark)
        if combined
        else ()
    )
    if combined:
        if not plans or job_count != manifest.batch_shard_count + sum(
            len(plan.shards) for plan in plans
        ):
            raise IntegrityError("Anthropic rubric audit lacks its retry authorization")

    _verify_controls(repository, directory, run_id, cut, files["controls.jsonl"])
    accepted = wave_create_receipts_at_cut(
        repository,
        manifest,
        cut.source_manifest_sha256,
        event_cut=cut.event_high_water_mark,
        plans=plans,
    )
    store = ArtifactStore(directory, create=False, bounded_reads=True)
    original_accepted = receipt_count = result_count = member_count = 0
    settled, unknown = True, False
    with (
        closing(
            audit_records(directory, files["jobs.jsonl"], AnthropicBatchJobProvenanceV1)
        ) as jobs,
        closing(
            audit_records(
                directory, files["members.jsonl"], AnthropicBatchMemberProvenanceV1
            )
        ) as links,
    ):
        for (shard, group), job in zip(
            iter_verified_batch_shards(
                repository, manifest, through=job_count - 1, bounded_reads=True
            ),
            jobs,
            strict=True,
        ):
            if shard != job.preparation:
                raise IntegrityError(
                    "Anthropic rubric audit job differs from preparation"
                )
            create = accepted.pop(shard.shard_id, None)
            expected = (
                (create.instance_id, create.remote_id) if create else (None, None)
            )
            if (job.submission_id, job.remote_id) != expected:
                raise IntegrityError(
                    "Anthropic rubric audit job acceptance differs from the cut"
                )
            original = shard.ordinal < manifest.batch_shard_count
            if create is not None:
                if (
                    latest(
                        repository,
                        run_id,
                        "operation",
                        create.instance_id,
                        AnthropicBatchCreateReceiptV1,
                        require_retained=True,
                        bounded_reads=True,
                        through_fact=cut.fact_high_water_mark,
                    )
                    != create
                ):
                    raise IntegrityError(
                        "Anthropic rubric audit job lacks its verified create at the cut"
                    )
                original_accepted += original
            group_links: list[AnthropicBatchMemberProvenanceV1] = []
            for member in group:
                link = next(links, None)
                if link is None or link.preparation != member:
                    raise IntegrityError(
                        "Anthropic rubric audit member differs from preparation"
                    )
                _verify_member(
                    repository,
                    store,
                    cut,
                    job.preparation.context,
                    manifest.capture,
                    member,
                    link,
                    create,
                    1 if original else 2,
                )
                receipt_count += link.evidence is not None
                result_count += len(link.result_ids)
                member_count += 1
                group_links.append(link)
            disposition = (
                _job_disposition(repository, cut, job, create, group_links)
                if create
                else "partial"
            )
            settled &= disposition == "settled"
            unknown |= disposition == "unknown"
        if next(links, None) is not None or member_count != files["members.jsonl"].rows:
            raise IntegrityError("Anthropic rubric audit contains unexpected members")
    if (
        accepted
        or not original_accepted
        or (combined and original_accepted != manifest.batch_shard_count)
    ):
        raise IntegrityError(
            "Anthropic rubric audit lacks original acceptance at the cut"
        )
    count, frontier = connection.execute(
        "SELECT count(*),coalesce(max(r.result_seq),0) FROM results r WHERE r.run_id=? AND EXISTS ("
        "SELECT 1 FROM events e WHERE e.run_id=r.run_id AND e.entity_kind='result' "
        "AND e.kind='result_recorded' AND e.entity_id=CAST(r.result_seq AS TEXT) AND e.event_seq<=?)",
        (run_id, cut.event_high_water_mark),
    ).fetchone()
    if (count, frontier, files["results.jsonl"].rows, cut.member_receipt_count) != (
        result_count,
        cut.result_high_water_mark,
        result_count,
        receipt_count,
    ):
        raise IntegrityError(
            "Anthropic rubric audit results differ from the historical cut"
        )
    if connection.execute(
        "SELECT 1 FROM results WHERE run_id=? AND result_seq<=? AND status='complete' "
        "GROUP BY task_id HAVING count(*)>1 LIMIT 1",
        (run_id, cut.result_high_water_mark),
    ).fetchone():
        raise IntegrityError(
            "Anthropic rubric audit has multiple admitted scores for one task"
        )
    verify_audit_results(
        repository,
        audit.manifest,
        manifest.task_kind,
        scratch_directory=scratch_directory,
    )
    unknown |= (
        connection.execute(
            "SELECT 1 FROM batch_facts WHERE run_id=? AND fact_seq<=? AND kind='conflict' LIMIT 1",
            (run_id, cut.fact_high_water_mark),
        ).fetchone()
        is not None
    )
    return (
        "combined" if combined else "original",
        "unknown" if unknown else "settled" if settled else "partial",
    )
