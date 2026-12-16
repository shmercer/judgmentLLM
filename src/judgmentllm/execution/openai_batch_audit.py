"""Verify a saved V2 audit against the original OpenAI Batch registry."""

from __future__ import annotations

import csv
from collections.abc import Generator
from contextlib import closing
from itertools import zip_longest
from pathlib import Path
from typing import Literal, TypeVar

from judgmentllm.batch_models import (
    OPENAI_BATCH_ROLES,
    BatchCursorV1,
    BatchDiagnosticV1,
    BatchMemberReceiptV1,
    BatchMemberV1,
    BatchOperationIntentV1,
    BatchOperationReceiptV1,
    OpenAIBatchAbsentV1,
    OpenAIBatchAdmissionV1,
    OpenAIBatchReadyV1,
    OpenAIBatchSourceBindingV1,
    OpenAIBatchStatusV1,
)
from judgmentllm.evidence._base import EvidenceModel
from judgmentllm.execution._openai_batch_admission import (
    APPROVAL,
    COMPARATIVE_SENDER,
    DIRECT_SENDER,
    SENDER,
    _read_original_create_receipt,  # pyright: ignore[reportPrivateUsage]
)
from judgmentllm.execution._openai_batch_retry_dispatch import (
    RetryPlan,
    read_plan,
    retry_jobs,
    retry_journal,
    verify_retry_members,
)
from judgmentllm.execution.batch_exports import (
    BatchAuditCutV1,
    BatchAuditManifestV2,
    BatchAuditReportV2,
    BatchMemberProvenanceV1,
    BatchOperationProvenanceV1,
    OpenAIBatchControlProvenanceV1,
    OpenAIBatchJobProvenanceV1,
    audit_lines,
    verify_audit_results,
)
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import IntegrityError
from judgmentllm.persistence.native_batch import read_registered_metadata
from judgmentllm.persistence.repository import Repository
from judgmentllm.planning import stable_id
from judgmentllm.preparation.batch import iter_verified_batch_shards
from judgmentllm.preparation.manifest import ExecutableRunManifestV13
from judgmentllm.providers.openai_batch import OpenAIBatchAdapter

_AuditRow = TypeVar("_AuditRow", bound=EvidenceModel)
OpenAIWaveCutKind = Literal["original", "combined"]
OpenAIWaveDisposition = Literal["partial", "settled", "unknown"]


def _openai_audit_rows(
    bundle: BatchAuditManifestV2,
    paths: dict[str, Path],
    name: str,
    model: type[_AuditRow],
) -> Generator[_AuditRow]:
    jsonl, cells = name + ".jsonl", name + ".csv"
    files = {file.name: file for file in bundle.files}
    fields = tuple(model.model_fields)
    count = 0
    with (
        closing(audit_lines(paths[jsonl], files[jsonl])) as source,
        closing(audit_lines(paths[cells], files[cells])) as cell_stream,
    ):
        reader = (
            next(csv.reader((line.decode("utf-8"),), strict=True))
            for line in cell_stream
        )
        if tuple(next(reader, ())) != fields:
            raise IntegrityError("OpenAI Batch audit companion header differs")
        for line, cell_row in zip_longest(source, reader):
            if line is None or cell_row is None:
                raise IntegrityError("OpenAI Batch audit companion row set differs")
            record = model.model_validate_json(line)
            data = record.model_dump(mode="json")
            if canonical_bytes(record) + b"\n" != line or cell_row != [
                canonical_bytes(data[field]).decode() for field in fields
            ]:
                raise IntegrityError("OpenAI Batch audit companion encoding differs")
            count += 1
            yield record
    if count != files[jsonl].rows or count != files[cells].rows:
        raise IntegrityError("OpenAI Batch audit companion row count differs")


def _verify_openai_audit_member(
    repository: Repository,
    store: ArtifactStore,
    manifest: ExecutableRunManifestV13,
    cut: BatchAuditCutV1,
    job: OpenAIBatchJobProvenanceV1,
    member: BatchMemberV1,
    link: BatchMemberProvenanceV1,
) -> None:
    run_id = manifest.run_id
    connection = repository.connection
    attempt = repository.get_attempt(run_id, member.attempt_id)
    request = repository.get_request(run_id, member.request_uid)
    tasks = repository.attempt_task_ids(run_id, attempt.attempt_id)
    request_tasks = repository.request_task_ids(run_id, request.request_uid)
    if (
        link.preparation != member
        or attempt.request_uid != request.request_uid
        or attempt.attempt_id
        != stable_id("attempt", run_id, request.request_uid, attempt.attempt_number)
        or member.member_key
        != semantic_digest(
            "batch-member-key-v1", [run_id, request.request_uid, attempt.attempt_id]
        )
        or member.dependency_sha256 != request.dependency_sha256
        or (member.prompt.sha256, member.payload.sha256, member.membership_sha256)
        != (attempt.prompt_sha256, attempt.payload_sha256, attempt.membership_sha256)
        or member.membership_sha256
        != semantic_digest("attempt-membership", list(tasks))
    ):
        raise IntegrityError(
            "OpenAI Batch audit member differs from its request or attempt"
        )
    if job.preparation.ordinal < manifest.batch_shard_count:
        if (
            request.scheduling_ordinal != member.position
            or attempt.attempt_number != 1
            or attempt.authorization_id is not None
            or member.parent_receipt_sha256 is not None
            or tasks != request_tasks
        ):
            raise IntegrityError(
                "OpenAI Batch audit member differs from the sealed schedule"
            )
    else:
        parent = stable_id("attempt", run_id, member.request_uid, 1)
        if (
            attempt.attempt_number <= 1
            or attempt.authorization_id is None
            or (
                manifest.ordinary_partition is None
                and member.shard_id
                != stable_id(
                    "native-batch-retry-shard", run_id, attempt.authorization_id
                )
            )
            or not tasks
            or any(task not in request_tasks for task in tasks)
            or not connection.execute(
                "SELECT 1 FROM batch_member_receipts b JOIN events e ON e.run_id=b.run_id "
                "AND e.entity_kind='observation' AND e.entity_id=b.observation_id "
                "AND e.kind='observation_recorded' AND e.event_seq<=? "
                "WHERE b.run_id=? AND b.attempt_id=? AND b.receipt_sha256=?",
                (
                    cut.event_high_water_mark,
                    run_id,
                    parent,
                    member.parent_receipt_sha256,
                ),
            ).fetchone()
        ):
            raise IntegrityError(
                "OpenAI Batch audit retry differs from its original member"
            )

    result_ids = verify_openai_member_evidence(
        repository,
        store,
        manifest,
        member,
        link.evidence,
        tasks,
        submission_id=job.submission_id,
        event_high_water_mark=cut.event_high_water_mark,
        result_high_water_mark=cut.result_high_water_mark,
    )
    if result_ids != link.result_ids:
        raise IntegrityError("OpenAI Batch audit member results differ from the cut")


def verify_openai_member_evidence(
    repository: Repository,
    store: ArtifactStore,
    manifest: ExecutableRunManifestV13,
    member: BatchMemberV1,
    evidence: BatchMemberReceiptV1 | None,
    tasks: tuple[str, ...],
    *,
    submission_id: str | None,
    event_high_water_mark: int,
    result_high_water_mark: int | None = None,
) -> tuple[int, ...]:
    """Verify one member's registered receipt, observation, artifacts and result links."""
    run_id = manifest.run_id
    connection = repository.connection
    bridge = connection.execute(
        "SELECT b.* FROM batch_member_receipts b JOIN events e ON e.run_id=b.run_id "
        "AND e.entity_kind='observation' AND e.entity_id=b.observation_id "
        "AND e.kind='observation_recorded' AND e.event_seq<=? "
        "WHERE b.run_id=? AND b.attempt_id=?",
        (event_high_water_mark, run_id, member.attempt_id),
    ).fetchone()
    if (bridge is None) != (evidence is None):
        raise IntegrityError("OpenAI Batch audit member receipt differs from the cut")
    results = connection.execute(
        "SELECT result_seq,request_uid,task_id,observation_id FROM results "
        "WHERE run_id=? AND attempt_id=? AND (? IS NULL OR result_seq<=?) ORDER BY result_seq",
        (run_id, member.attempt_id, result_high_water_mark, result_high_water_mark),
    ).fetchall()
    if any(
        evidence is None
        or (row["request_uid"], row["observation_id"])
        != (member.request_uid, evidence.identity.observation_id)
        or row["task_id"] not in tasks
        for row in results
    ):
        raise IntegrityError("OpenAI Batch audit member results differ from the cut")
    result_ids = tuple(row[0] for row in results)
    if bridge is None or evidence is None:
        return result_ids
    identity = evidence.identity
    observation = repository.get_observation(run_id, bridge["observation_id"])
    raw = canonical_bytes(evidence)
    if (
        (
            identity.run_id,
            identity.request_uid,
            identity.attempt_id,
            identity.submission_id,
        )
        != (run_id, member.request_uid, member.attempt_id, submission_id)
        or (evidence.member_key, evidence.capture)
        != (member.member_key, manifest.capture)
        or (
            bridge["submission_id"],
            bridge["shard_id"],
            bridge["member_key"],
            bridge["observation_id"],
            bridge["observation_key"],
            bridge["receipt_sha256"],
            bridge["record_json"],
        )
        != (
            identity.submission_id,
            member.shard_id,
            member.member_key,
            identity.observation_id,
            evidence.observation_key,
            bytes_digest(raw),
            raw.decode(),
        )
        or (
            observation.submission_id,
            observation.attempt_id,
            observation.observation_key,
            observation.kind,
            observation.raw_sha256,
        )
        != (
            identity.submission_id,
            member.attempt_id,
            evidence.observation_key,
            evidence.kind,
            evidence.retained.sha256,
        )
    ):
        raise IntegrityError(
            "OpenAI Batch audit member receipt differs from its observation"
        )
    if store.bounded_reads:
        receipt = repository.get_registered_artifact(run_id, bridge["receipt_sha256"])
        if receipt.byte_length != len(raw) or store.verify(receipt) is None:
            raise IntegrityError("OpenAI Batch audit receipt differs from registration")
        retained = repository.get_registered_artifact(run_id, evidence.retained.sha256)
        if (retained.relative_path, retained.byte_length) != (
            evidence.retained.relative_path,
            evidence.retained.byte_length,
        ):
            raise IntegrityError(
                "OpenAI Batch audit retained member differs from registration"
            )
        store.verify(retained)
    else:
        store.read(repository.get_artifact(run_id, bridge["receipt_sha256"]))
        store.verify(evidence.retained)
    return result_ids


def _verify_openai_audit_metadata(
    repository: Repository,
    store: ArtifactStore,
    run_id: str,
    digest: str,
    byte_length: int,
    label: str,
) -> None:
    if store.bounded_reads:
        artifact = repository.get_registered_artifact(run_id, digest)
        if (artifact.media_type, artifact.byte_length) != (
            "application/json",
            byte_length,
        ):
            raise IntegrityError(
                f"OpenAI Batch audit {label} differs from registration"
            )
        retained = store.verify(artifact) is not None
    else:
        retained = repository.get_artifact(run_id, digest).relative_path is not None
    if not retained:
        raise IntegrityError(f"OpenAI Batch audit {label} was not retained")


def _verify_openai_audit_controls(
    repository: Repository,
    store: ArtifactStore,
    bundle: BatchAuditManifestV2,
    paths: dict[str, Path],
    *,
    original_waves: bool,
) -> None:
    run_id, cut = bundle.run_id, bundle.cut
    connection = repository.connection
    if (
        cut.fact_high_water_mark
        and not connection.execute(
            "SELECT 1 FROM batch_facts WHERE run_id=? AND fact_seq=?",
            (run_id, cut.fact_high_water_mark),
        ).fetchone()
    ):
        raise IntegrityError("OpenAI Batch audit fact boundary differs from the cut")
    original = connection.execute(
        "SELECT fact_seq,kind,entity_id,receipt_sha256,record_json FROM batch_facts "
        "WHERE run_id=? AND fact_seq<=? AND NOT (kind='cursor' AND entity_id IN (?,?,?,?)) "
        "ORDER BY fact_seq",
        (
            run_id,
            cut.fact_high_water_mark,
            APPROVAL,
            SENDER,
            COMPARATIVE_SENDER,
            DIRECT_SENDER,
        ),
    )
    controls = _openai_audit_rows(
        bundle, paths, "controls", OpenAIBatchControlProvenanceV1
    )
    from judgmentllm.execution._openai_original_waves import wave_record_type

    public = (
        row
        for row in original
        if not original_waves
        or row["kind"] != "cursor"
        or wave_record_type(row["entity_id"]) is None
    )
    for control, row in zip_longest(controls, public):
        if (
            control is None
            or row is None
            or (
                control.fact_seq,
                control.kind,
                control.entity_id,
                control.receipt_sha256,
                canonical_bytes(control.record).decode(),
            )
            != tuple(row)
        ):
            raise IntegrityError("OpenAI Batch audit control differs from the cut")
        raw = row["record_json"].encode()
        if bytes_digest(raw) != control.receipt_sha256:
            raise IntegrityError("OpenAI Batch audit control differs from its receipt")
        _verify_openai_audit_metadata(
            repository,
            store,
            run_id,
            control.receipt_sha256,
            len(raw),
            "control receipt",
        )
        if (
            isinstance(control.record, BatchDiagnosticV1)
            and control.record.code == "conflicting_terminal"
        ):
            # The diagnostic body is identical for different jobs. Ownership
            # comes from this fact's entity and that submission's prior create.
            owner = connection.execute(
                "SELECT 1 FROM submissions s JOIN batch_operations o "
                "ON o.run_id=s.run_id AND o.instance_id=s.submission_id AND o.shard_id=s.batch_uid "
                "JOIN batch_facts f ON f.run_id=s.run_id AND f.kind='operation' AND f.entity_id=o.instance_id "
                "JOIN events e ON e.run_id=s.run_id AND e.entity_kind='submission' "
                "AND e.entity_id=s.submission_id AND e.kind='transition' AND e.new_state='acknowledged' "
                "WHERE s.run_id=? AND s.submission_id=? AND s.certainty='accepted' "
                "AND o.kind='create' AND f.fact_seq<? AND e.event_seq<=? "
                "AND json_extract(f.record_json,'$.outcome')='accepted' "
                "AND json_extract(f.record_json,'$.remote_id')=s.remote_id "
                "AND json_extract(f.record_json,'$.instance_id')=s.submission_id "
                "AND json_extract(f.record_json,'$.intent_sha256')=o.intent_sha256",
                (
                    run_id,
                    control.entity_id,
                    control.fact_seq,
                    cut.event_high_water_mark,
                ),
            ).fetchone()
            if control.kind != "conflict" or owner is None:
                raise IntegrityError(
                    "OpenAI Batch terminal conflict lacks its owning submission at the cut"
                )


def _verify_openai_audit_operations(
    repository: Repository,
    store: ArtifactStore,
    bundle: BatchAuditManifestV2,
    paths: dict[str, Path],
    *,
    original_waves: bool,
    retries: dict[str, tuple[RetryPlan, OpenAIBatchJobProvenanceV1]],
) -> None:
    run_id, cut = bundle.run_id, bundle.cut
    original = repository.connection.execute(
        "SELECT o.*, (SELECT f.record_json FROM batch_facts f WHERE f.run_id=o.run_id "
        "AND f.kind='operation' AND f.entity_id=o.instance_id AND f.fact_seq<=? "
        "ORDER BY f.fact_seq DESC LIMIT 1) AS receipt "
        "FROM batch_operations o JOIN events e ON e.run_id=o.run_id "
        "AND e.entity_kind='artifact' AND e.entity_id=o.intent_sha256 "
        "AND e.kind='artifact_registered' AND e.event_seq<=? WHERE o.run_id=? ORDER BY o.rowid",
        (cut.fact_high_water_mark, cut.event_high_water_mark, run_id),
    )
    operations = _openai_audit_rows(
        bundle, paths, "operations", BatchOperationProvenanceV1
    )
    uploads: dict[str, BatchOperationReceiptV1] = {}
    count = 0
    for operation, row in zip_longest(operations, original):
        if operation is None or row is None:
            raise IntegrityError(
                "OpenAI Batch audit operation set differs from the cut"
            )
        intent, receipt = operation.intent, operation.receipt
        raw = canonical_bytes(intent)
        if (
            (
                intent.run_id,
                intent.shard_id,
                intent.logical_id,
                intent.instance_id,
                intent.kind,
                intent.sequence,
                intent.manifest_sha256,
            )
            != (
                run_id,
                row["shard_id"],
                row["logical_id"],
                row["instance_id"],
                row["kind"],
                row["sequence"],
                cut.source_manifest_sha256,
            )
            or (raw.decode(), bytes_digest(raw))
            != (row["record_json"], row["intent_sha256"])
            or (None if receipt is None else canonical_bytes(receipt).decode())
            != row["receipt"]
            or (
                receipt is not None
                and (receipt.instance_id, receipt.intent_sha256)
                != (intent.instance_id, row["intent_sha256"])
            )
        ):
            raise IntegrityError("OpenAI Batch audit operation differs from the cut")
        if original_waves:
            from judgmentllm.execution._openai_original_waves import (
                verify_wave_operation,
            )

            retry = retries.get(intent.shard_id)
            if retry is None:
                verify_wave_operation(repository, intent, cut.event_high_water_mark)
            else:
                plan, job = retry
                _verify_retry_operation(
                    repository, store, cut, plan, job, operation, uploads
                )
        _verify_openai_audit_metadata(
            repository,
            store,
            run_id,
            row["intent_sha256"],
            len(raw),
            "operation intent",
        )
        count += 1
    if count != cut.operation_count:
        raise IntegrityError("OpenAI Batch audit operation count differs from the cut")


def _verify_retry_operation(
    repository: Repository,
    store: ArtifactStore,
    cut: BatchAuditCutV1,
    plan: RetryPlan,
    job: OpenAIBatchJobProvenanceV1,
    operation: BatchOperationProvenanceV1,
    uploads: dict[str, BatchOperationReceiptV1],
) -> None:
    intent, receipt = operation.intent, operation.receipt
    if (
        intent
        not in retry_journal(repository, plan, through_event=cut.event_high_water_mark)
        or not repository.connection.execute(
            "SELECT 1 FROM retry_operations r JOIN events p ON p.run_id=r.run_id "
            "AND p.kind='artifact_registered' AND p.entity_kind='artifact' "
            "AND p.entity_id=r.selector_sha256 AND p.owner_token IS NOT NULL "
            "JOIN events i ON i.run_id=p.run_id AND p.event_seq<i.event_seq "
            "WHERE r.operation_id=? AND r.run_id=? AND i.kind='artifact_registered' "
            "AND i.entity_kind='artifact' AND i.entity_id=? AND i.owner_token=? AND i.event_seq<=?",
            (
                plan.retry_id,
                plan.run_id,
                bytes_digest(canonical_bytes(intent)),
                intent.owner_token,
                cut.event_high_water_mark,
            ),
        ).fetchone()
    ):
        raise IntegrityError("OpenAI Batch audit operation lacks its owned retry plan")
    adapter = OpenAIBatchAdapter(plan.shard.context)
    if intent.kind == "create":
        upload = uploads.get(intent.shard_id)
        if (
            upload is None
            or upload.remote_id != intent.remote_id
            or bytes_digest(
                adapter.create_payload(plan.source_manifest_sha256, plan.shard, upload)
            )
            != intent.payload_sha256
        ):
            raise IntegrityError(
                "OpenAI Batch audit retry differs from its accepted upload"
            )
        accepted = (
            (None, None) if receipt is None else (intent.instance_id, receipt.remote_id)
        )
        if (job.submission_id, job.remote_id) != accepted:
            raise IntegrityError(
                "OpenAI Batch audit retry job differs from its create receipt"
            )
    if receipt is not None:
        raw = canonical_bytes(receipt)
        adapter.decode_receipt(raw, intent)
        _verify_openai_audit_metadata(
            repository,
            store,
            plan.run_id,
            bytes_digest(raw),
            len(raw),
            "retry operation receipt",
        )
        if receipt.outcome != "accepted":
            raise IntegrityError("OpenAI Batch audit retry lacks an accepted receipt")
        if intent.kind == "upload":
            uploads[intent.shard_id] = receipt


def verify_named_openai(
    repository: Repository,
    store: ArtifactStore,
    manifest: ExecutableRunManifestV13,
    bundle: BatchAuditManifestV2,
    paths: dict[str, Path],
    *,
    scratch_directory: Path | None = None,
) -> None:
    run_id, cut = bundle.run_id, bundle.cut
    connection = repository.connection
    # Child journals are registered in the same transaction as their shard.
    # An attempt can exist before that transaction and does not imply a member.
    last_shard = connection.execute(
        "SELECT coalesce(max(p.ordinal),-1) FROM batch_preparations p JOIN events e "
        "ON e.run_id=p.run_id AND e.entity_kind='artifact' AND e.entity_id=p.receipt_sha256 "
        "AND e.kind='artifact_registered' AND e.event_seq<=? WHERE p.run_id=?",
        (cut.event_high_water_mark, run_id),
    ).fetchone()[0]
    if (
        not connection.execute(
            "SELECT 1 FROM events WHERE run_id=? AND event_seq=?",
            (run_id, cut.event_high_water_mark),
        ).fetchone()
        or not connection.execute(
            "SELECT 1 FROM events WHERE run_id=? AND entity_kind='run' AND entity_id=? "
            "AND kind='manifest_sealed' AND event_seq<=?",
            (run_id, run_id, cut.event_high_water_mark),
        ).fetchone()
    ):
        raise IntegrityError("OpenAI Batch audit cut differs from the sealed registry")

    jobs = _openai_audit_rows(bundle, paths, "jobs", OpenAIBatchJobProvenanceV1)
    members = _openai_audit_rows(bundle, paths, "members", BatchMemberProvenanceV1)
    receipts = results = 0
    retries: dict[str, tuple[RetryPlan, OpenAIBatchJobProvenanceV1]] = {}
    shards = iter_verified_batch_shards(
        repository, manifest, through=last_shard, bounded_reads=store.bounded_reads
    )
    for job, prepared in zip_longest(jobs, shards):
        if job is None or prepared is None or job.preparation != prepared[0]:
            raise IntegrityError("OpenAI Batch audit jobs differ from the cut")
        submission = connection.execute(
            "SELECT s.submission_id,s.remote_id FROM submissions s JOIN events e "
            "ON e.run_id=s.run_id AND e.entity_kind='submission' AND e.entity_id=s.submission_id "
            "AND e.kind='transition' AND e.new_state='acknowledged' AND e.event_seq<=? "
            "WHERE s.run_id=? AND s.batch_uid=? AND s.certainty='accepted'",
            (cut.event_high_water_mark, run_id, job.preparation.shard_id),
        ).fetchone()
        if (job.submission_id, job.remote_id) != (
            tuple(submission) if submission is not None else (None, None)
        ):
            raise IntegrityError(
                "OpenAI Batch audit job differs from its submission at the cut"
            )
        if (
            manifest.ordinary_partition is not None
            and job.preparation.ordinal >= manifest.batch_shard_count
        ):
            plan = verify_retry_members(repository, manifest, prepared[0], prepared[1])
            retries[job.preparation.shard_id] = (plan, job)
        for member in prepared[1]:
            link = next(members, None)
            if link is None:
                raise IntegrityError(
                    "OpenAI Batch audit member set differs from the cut"
                )
            _verify_openai_audit_member(
                repository, store, manifest, cut, job, member, link
            )
            receipts += link.evidence is not None
            results += len(link.result_ids)
    result_count, last_result = connection.execute(
        "SELECT count(*),coalesce(max(r.result_seq),0) FROM results r JOIN events e "
        "ON e.run_id=r.run_id AND e.entity_kind='result' AND e.entity_id=CAST(r.result_seq AS TEXT) "
        "AND e.kind='result_recorded' AND e.event_seq<=? WHERE r.run_id=?",
        (cut.event_high_water_mark, run_id),
    ).fetchone()
    if (
        next(members, None) is not None
        or receipts != cut.member_receipt_count
        or (results, cut.result_high_water_mark) != (result_count, last_result)
        or any(
            file.rows != results
            for file in bundle.files
            if file.name.startswith("results")
        )
    ):
        raise IntegrityError(
            "OpenAI Batch audit member or result count differs from the cut"
        )

    original_waves = manifest.ordinary_partition is not None
    _verify_openai_audit_controls(
        repository, store, bundle, paths, original_waves=original_waves
    )
    _verify_openai_audit_operations(
        repository, store, bundle, paths, original_waves=original_waves, retries=retries
    )
    verify_audit_results(
        repository, bundle, manifest.task_kind, scratch_directory=scratch_directory
    )


def _cut_fact(
    repository: Repository,
    bundle: BatchAuditManifestV2,
    kind: str,
    entity: str,
    model: type[_AuditRow],
) -> _AuditRow | None:
    row = repository.connection.execute(
        "SELECT receipt_sha256 FROM batch_facts WHERE run_id=? AND kind=? AND entity_id=? "
        "AND fact_seq<=? ORDER BY fact_seq DESC LIMIT 1",
        (bundle.run_id, kind, entity, bundle.cut.fact_high_water_mark),
    ).fetchone()
    if row is None:
        return None
    return model.model_validate_json(
        read_registered_metadata(repository, bundle.run_id, row[0])
    )


def _wave_source_receipt_count(
    repository: Repository,
    cut: BatchAuditCutV1,
    cursor: BatchCursorV1,
) -> int:
    """Verify the exhausted prefix and count only attributable member receipts."""
    from judgmentllm.execution.openai_batch import (
        extend_result_prefix,
        responses_withheld_digest,
        result_prefix,
    )
    from judgmentllm.execution.openai_batch_retry import openai_source_receipts

    source, run = cursor.source_id, cursor.run_id
    prefix = result_prefix(source)
    retained = 0
    withheld = bytes_digest(canonical_bytes(BatchDiagnosticV1(code="unsafe_evidence")))
    receipts = openai_source_receipts(repository, cut, cursor)
    receipt = next(receipts, None)
    for position in range(cursor.position):
        if receipt is not None and receipt[0] == position:
            prefix = extend_result_prefix(prefix, position, receipt[1])
            retained += 1
            receipt = next(receipts, None)
            continue
        prefix = extend_result_prefix(
            prefix, position, responses_withheld_digest(source, position)
        )
        step = BatchCursorV1(
            run_id=run,
            submission_id=cursor.submission_id,
            source_id=source,
            position=position + 1,
            prefix_sha256=prefix,
        )
        # The marker can survive interruption before the cursor advances.
        if not repository.connection.execute(
            "SELECT 1 FROM batch_facts w JOIN batch_facts c ON c.run_id=w.run_id "
            "AND c.fact_seq>w.fact_seq AND c.kind='cursor' AND c.entity_id=? "
            "AND c.receipt_sha256=? AND c.fact_seq<=? "
            "JOIN events e ON e.run_id=c.run_id AND e.entity_kind='artifact' "
            "AND e.entity_id=c.receipt_sha256 AND e.kind='artifact_registered' "
            "AND e.owner_token IS NOT NULL AND e.event_seq<=? "
            "WHERE w.run_id=? AND w.kind='withheld' AND w.entity_id=? AND w.receipt_sha256=?",
            (
                source,
                bytes_digest(canonical_bytes(step)),
                cut.fact_high_water_mark,
                cut.event_high_water_mark,
                run,
                f"{source}:{position}",
                withheld,
            ),
        ).fetchone():
            raise IntegrityError(
                "OpenAI rubric Batch EOF has an unverified source position"
            )
    if receipt is not None or prefix != cursor.prefix_sha256:
        raise IntegrityError("OpenAI rubric Batch EOF differs from its verified prefix")
    return retained


def _wave_job_has_source_conflict(
    repository: Repository,
    bundle: BatchAuditManifestV2,
    job: OpenAIBatchJobProvenanceV1,
    submission: str,
) -> bool:
    from judgmentllm.execution.openai_batch import source_id

    conflict = False
    for role in OPENAI_BATCH_ROLES:
        source = source_id(
            bundle.cut.source_manifest_sha256,
            job.preparation.shard_id,
            submission,
            role,
        )
        admission = _cut_fact(
            repository,
            bundle,
            "cursor",
            "openai-admission:" + source,
            OpenAIBatchAdmissionV1,
        )
        if admission is not None:
            if (admission.run_id, admission.source_id) != (bundle.run_id, source):
                raise IntegrityError(
                    "OpenAI rubric Batch admission differs from its source"
                )
            conflict |= admission.code == "source_conflict"
    return conflict


def _wave_job_settled(
    repository: Repository,
    bundle: BatchAuditManifestV2,
    job: OpenAIBatchJobProvenanceV1,
    create: BatchOperationReceiptV1,
    input_file_id: str,
) -> bool:
    from judgmentllm.execution._openai_batch_wave import require_collector_eof
    from judgmentllm.execution.openai_batch import job_scope, source_id

    shard, cut, submission = job.preparation, bundle.cut, create.instance_id
    status = _cut_fact(repository, bundle, "status", submission, OpenAIBatchStatusV1)
    if status is None or status.state == "running":
        return False
    if (
        status.submission_id,
        status.remote_id,
        status.input_file_id,
        status.endpoint,
    ) != (submission, job.remote_id, input_file_id, "/v1/responses"):
        raise IntegrityError("OpenAI rubric Batch status differs from its accepted job")
    covered = 0
    settled = True
    for role in OPENAI_BATCH_ROLES:
        source = source_id(cut.source_manifest_sha256, shard.shard_id, submission, role)
        ready = _cut_fact(
            repository, bundle, "cursor", "openai-ready:" + source, OpenAIBatchReadyV1
        )
        if not status.knows_role(role) or ready is None:
            settled = False
            continue
        if (
            ready.run_id,
            ready.manifest_sha256,
            ready.shard_id,
            ready.submission_id,
            ready.source_id,
            ready.role,
        ) != (
            bundle.run_id,
            cut.source_manifest_sha256,
            shard.shard_id,
            submission,
            source,
            role,
        ):
            raise IntegrityError(
                "OpenAI rubric Batch ready evidence differs from its accepted job"
            )
        pinned = OpenAIBatchStatusV1.model_validate_json(
            read_registered_metadata(repository, bundle.run_id, ready.status_sha256)
        )
        if (
            job_scope(pinned) != job_scope(status)
            or not pinned.knows_role(role)
            or pinned.file_for(role) != status.file_for(role)
        ):
            settled = False
            continue
        if pinned.file_for(role) is None:
            absent = _cut_fact(
                repository,
                bundle,
                "cursor",
                "openai-absent:" + source,
                OpenAIBatchAbsentV1,
            )
            if absent is None or absent.ready != ready:
                settled = False
            continue
        binding = _cut_fact(
            repository,
            bundle,
            "cursor",
            "openai-binding:" + source,
            OpenAIBatchSourceBindingV1,
        )
        cursor = _cut_fact(repository, bundle, "cursor", source, BatchCursorV1)
        if binding is None or cursor is None or not cursor.exhausted:
            settled = False
            continue
        if (binding.ready, binding.job, binding.create_receipt_sha256) != (
            ready,
            pinned,
            bytes_digest(canonical_bytes(create)),
        ) or (cursor.run_id, cursor.submission_id, cursor.source_id) != (
            bundle.run_id,
            submission,
            source,
        ):
            raise IntegrityError(
                "OpenAI rubric Batch EOF differs from its accepted job"
            )
        require_collector_eof(
            repository,
            cursor,
            fact_high_water_mark=cut.fact_high_water_mark,
            event_high_water_mark=cut.event_high_water_mark,
            binding=binding,
        )
        retained = _wave_source_receipt_count(repository, cut, cursor)
        if retained != cursor.position:
            # Withholding proves cursor progress without attributing a result.
            settled = False
        covered += retained
    return settled and covered == shard.member_count


def inspect_openai_wave_cut(
    repository: Repository,
    directory: Path,
    manifest: ExecutableRunManifestV13,
    audit: BatchAuditReportV2,
) -> tuple[OpenAIWaveCutKind, OpenAIWaveDisposition]:
    """Classify a verified named cut without consulting current run status."""
    bundle, cut = audit.manifest, audit.manifest.cut
    job_files = {
        file.name: directory / file.artifact.relative_path
        for file in bundle.files
        if file.name in ("jobs.jsonl", "jobs.csv")
        and file.artifact.relative_path is not None
    }
    original_accepted = False
    settled = True
    source_conflict = False
    job_count = 0
    with closing(
        _openai_audit_rows(bundle, job_files, "jobs", OpenAIBatchJobProvenanceV1)
    ) as jobs:
        for job in jobs:
            job_count += 1
            shard, submission = job.preparation, job.submission_id
            if submission is None:
                settled = False
                continue
            create = _cut_fact(
                repository, bundle, "operation", submission, BatchOperationReceiptV1
            )
            intents = [
                BatchOperationIntentV1.model_validate_json(row[0])
                for row in repository.connection.execute(
                    "SELECT o.record_json FROM batch_operations o JOIN events e ON "
                    "e.run_id=o.run_id AND e.entity_kind='artifact' AND e.entity_id=o.intent_sha256 "
                    "AND e.kind='artifact_registered' AND e.event_seq<=? "
                    "WHERE o.run_id=? AND o.shard_id=? ORDER BY o.rowid LIMIT 3",
                    (cut.event_high_water_mark, bundle.run_id, shard.shard_id),
                )
            ]
            if (
                create is None
                or len(intents) != 2
                or (intents[0].kind, intents[1].kind) != ("upload", "create")
                or (create.instance_id, create.remote_id, create.outcome)
                != (submission, job.remote_id, "accepted")
                or intents[1].remote_id is None
            ):
                raise IntegrityError(
                    "OpenAI rubric Batch lacks an accepted create receipt at the cut"
                )
            upload = _cut_fact(
                repository,
                bundle,
                "operation",
                intents[0].instance_id,
                BatchOperationReceiptV1,
            )
            if upload is None or (upload.outcome, upload.remote_id) != (
                "accepted",
                intents[1].remote_id,
            ):
                raise IntegrityError(
                    "OpenAI rubric Batch lacks its accepted upload at the cut"
                )
            if shard.ordinal < manifest.batch_shard_count:
                verified_create = _read_original_create_receipt(
                    repository,
                    cut.source_manifest_sha256,
                    OpenAIBatchAdapter(shard.context),
                    shard,
                    intents,
                    allow_missing=False,
                    direct=True,
                    bounded_reads=True,
                    per_shard=True,
                )
                if verified_create != create:
                    raise IntegrityError(
                        "OpenAI rubric Batch create receipt differs from the cut"
                    )
                original_accepted = True
            source_conflict |= _wave_job_has_source_conflict(
                repository, bundle, job, submission
            )
            if not _wave_job_settled(
                repository, bundle, job, create, intents[1].remote_id
            ):
                settled = False
    if not original_accepted or job_count < manifest.batch_shard_count:
        raise IntegrityError(
            "OpenAI rubric Batch lacks original acceptance or membership at the cut"
        )
    connection = repository.connection
    if connection.execute(
        "SELECT 1 FROM results r JOIN batch_member_receipts b ON r.run_id=b.run_id "
        "AND r.attempt_id=b.attempt_id WHERE r.run_id=? AND r.result_seq<=? AND "
        "(r.status IS NOT json_extract(r.record_json,'$.status') OR "
        "json_extract(r.record_json,'$.raw_response_path') IS NOT "
        "json_extract(b.record_json,'$.retained.relative_path')) LIMIT 1",
        (bundle.run_id, cut.result_high_water_mark),
    ).fetchone():
        raise IntegrityError(
            "OpenAI rubric Batch result differs from its member receipt"
        )
    if connection.execute(
        "SELECT 1 FROM results WHERE run_id=? AND result_seq<=? "
        "AND status='complete' GROUP BY task_id HAVING count(*)>1 LIMIT 1",
        (bundle.run_id, cut.result_high_water_mark),
    ).fetchone():
        raise IntegrityError(
            "OpenAI rubric Batch cut has multiple admitted scores for one task"
        )
    kind: OpenAIWaveCutKind = (
        "combined" if job_count > manifest.batch_shard_count else "original"
    )
    if (
        settled
        and connection.execute(
            "SELECT 1 FROM batch_prepared_members m JOIN attempt_tasks t "
            "ON t.run_id=m.run_id AND t.attempt_id=m.attempt_id "
            "WHERE m.run_id=? AND m.position<? AND NOT EXISTS "
            "(SELECT 1 FROM results r WHERE r.run_id=m.run_id AND r.attempt_id=m.attempt_id "
            "AND r.task_id=t.task_id AND r.result_seq<=?) LIMIT 1",
            (bundle.run_id, cut.member_receipt_count, cut.result_high_water_mark),
        ).fetchone()
    ):
        settled = False
    if settled and kind == "combined":
        for (retry_id,) in connection.execute(
            "SELECT r.operation_id FROM retry_operations r JOIN events e ON "
            "e.run_id=r.run_id AND e.entity_kind='artifact' AND e.entity_id=r.selector_sha256 "
            "AND e.kind='artifact_registered' AND e.event_seq<=? WHERE r.run_id=?",
            (cut.event_high_water_mark, bundle.run_id),
        ):
            plan = read_plan(repository, bundle.run_id, retry_id)
            if plan is None:
                raise IntegrityError(
                    "OpenAI rubric Batch retry lacks its sealed selection"
                )
            if any(
                not connection.execute(
                    "SELECT 1 FROM batch_preparations WHERE run_id=? AND shard_id=? AND ordinal=?",
                    (bundle.run_id, job.shard.shard_id, job.shard.ordinal),
                ).fetchone()
                or job.shard.ordinal >= job_count
                for job in retry_jobs(plan)
            ):
                settled = False
                break
    if (
        source_conflict
        or connection.execute(
            "SELECT 1 FROM batch_facts WHERE run_id=? AND fact_seq<=? AND kind='conflict' LIMIT 1",
            (bundle.run_id, cut.fact_high_water_mark),
        ).fetchone()
    ):
        return kind, "unknown"
    return kind, "settled" if settled else "partial"
