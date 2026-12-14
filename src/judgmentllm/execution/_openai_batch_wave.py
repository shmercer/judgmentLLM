"""Owned release and follow-up claim for two original OpenAI Responses shards."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from judgmentllm._batch_wave_policy import (
    _job_key,  # pyright: ignore[reportPrivateUsage]
    _PoolScope,  # pyright: ignore[reportPrivateUsage]
    _VerifiedPoolSnapshot,  # pyright: ignore[reportPrivateUsage]
    select_capacity_wave,
)
from judgmentllm._batch_wave_reservation import (
    read_initial_wave_reservation,
    require_wave_run_open,
    verify_owned_wave_plan,
)
from judgmentllm.batch_job_plan import BatchJobPlanV2, BatchPlannedJobV2
from judgmentllm.batch_models import (
    BatchCursorV1,
    BatchMemberV1,
    BatchOperationIntentV1,
    BatchOperationReceiptV1,
    OpenAIBatchShardV1,
    OpenAIBatchSourceBindingV1,
)
from judgmentllm.evidence._base import EvidenceModel
from judgmentllm.execution._openai_batch_admission import (
    _direct_manifest_scope,  # pyright: ignore[reportPrivateUsage]
    _original_create_receipt,  # pyright: ignore[reportPrivateUsage]
    _require_direct_generation,  # pyright: ignore[reportPrivateUsage]
    _sender_intents,  # pyright: ignore[reportPrivateUsage]
    requires_study_approval,
)
from judgmentllm.execution.batch_exports import (
    BatchAuditManifestV2,
    export_batch_audit,
)
from judgmentllm.execution.batch_settled import require_create_at_cut
from judgmentllm.execution.openai_batch import (
    collector_eof_event,
    extend_result_prefix,
    result_prefix,
    source_id,
)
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
)
from judgmentllm.persistence.repository import Repository
from judgmentllm.preparation.batch import iter_verified_batch_shards

if TYPE_CHECKING:
    from judgmentllm.execution.openai_batch import OpenAIBatchSession

_MEDIA = "application/vnd.judgmentllm.openai-batch-followup-wave+json"


class _FollowupWave(EvidenceModel):
    run_id: ID
    source_manifest_sha256: SHA256
    shard_id: ID
    job: BatchPlannedJobV2
    previous_create_sha256: SHA256
    previous_bundle_id: SHA256
    previous_audit_sha256: SHA256


def read_openai_followup_wave(
    repository: Repository, run_id: str
) -> _FollowupWave | None:
    rows = repository.connection.execute(
        "SELECT a.sha256 FROM artifacts a WHERE a.run_id=? AND a.media_type=? LIMIT 2",
        (run_id, _MEDIA),
    ).fetchall()
    if not rows:
        return None
    if len(rows) != 1:
        raise IntegrityError("OpenAI Batch has conflicting follow-up claims")
    digest = rows[0][0]
    if not repository.connection.execute(
        "SELECT 1 FROM events WHERE run_id=? AND kind='artifact_registered' "
        "AND entity_kind='artifact' AND entity_id=? AND owner_token IS NOT NULL",
        (run_id, digest),
    ).fetchone():
        raise IntegrityError("OpenAI Batch follow-up claim lacks owned registration")
    store = ArtifactStore(
        repository.run_directory(run_id), create=False, bounded_reads=True
    )
    raw = store.read(
        repository.get_registered_artifact(run_id, digest),
        max_bytes=BATCH_METADATA_MAX_BYTES,
    )
    try:
        claim = _FollowupWave.model_validate_json(raw)
    except ValueError:
        raise IntegrityError("OpenAI Batch follow-up claim is invalid") from None
    if (
        canonical_bytes(claim) != raw
        or claim.run_id != run_id
        or claim.source_manifest_sha256 != repository.get_run(run_id).manifest_sha256
    ):
        raise IntegrityError("OpenAI Batch follow-up claim differs from its run seal")
    return claim


def _sealed_partition(
    job: BatchPlannedJobV2,
    shard: OpenAIBatchShardV1,
    members: tuple[BatchMemberV1, ...],
) -> None:
    if (job.ordinal, job.input_bytes) != (
        shard.ordinal,
        shard.input.byte_length,
    ) or tuple(
        (m.source_shard_id, m.member_key, m.request_uid, m.attempt_id, m.position)
        for m in job.members
    ) != tuple(
        (m.shard_id, m.member_key, m.request_uid, m.attempt_id, m.position)
        for m in members
    ):
        raise IntegrityError(
            "OpenAI Batch wave partition differs from its sealed shard"
        )


def _untouched(
    session: OpenAIBatchSession,
    shard: OpenAIBatchShardV1,
    *,
    uploaded: BatchOperationReceiptV1 | None = None,
) -> bool:
    """Check the next original operation, including evidence outside its SQL row."""
    repository, run_id = session.repository, session.run_id
    kind = "upload" if uploaded is None else "create"
    remote_id = None if uploaded is None else uploaded.remote_id
    logical = semantic_digest(
        "batch-logical-operation-v1", [run_id, shard.shard_id, kind, remote_id]
    )
    instance = semantic_digest("batch-operation-instance-v1", [logical, 1])
    row = repository.connection.execute(
        "SELECT state,remote_id FROM batches WHERE run_id=? AND batch_uid=?",
        (run_id, shard.shard_id),
    ).fetchone()
    if row is None or tuple(row) != ("prepared", None):
        return False
    if repository.connection.execute(
        "SELECT 1 FROM batch_operations WHERE run_id=? AND "
        "((shard_id=? AND (? IS NULL OR kind<>'upload')) OR logical_id=? OR instance_id=?) "
        "UNION ALL SELECT 1 FROM submissions WHERE run_id=? AND "
        "(batch_uid=? OR batch_uid IS NULL OR submission_id=? OR correlation_id=?) "
        "UNION ALL SELECT 1 FROM events WHERE run_id=? AND entity_kind='submission' AND entity_id=? "
        "UNION ALL SELECT 1 FROM batch_members m JOIN attempts a USING(run_id,attempt_id) "
        "WHERE m.run_id=? AND m.batch_uid=? AND a.state<>'prepared' LIMIT 1",
        (
            run_id,
            shard.shard_id,
            remote_id,
            logical,
            instance,
            run_id,
            shard.shard_id,
            instance,
            instance,
            run_id,
            instance,
            run_id,
            shard.shard_id,
        ),
    ).fetchone():
        return False

    payload_sha256 = (
        shard.input.sha256
        if uploaded is None
        else bytes_digest(
            session.adapter.create_payload(session.manifest_sha256, shard, uploaded)
        )
    )
    # The original intent is deterministic for each recorded owner. Check
    # retained forms even if the operation table has lost its row.
    for (owner_token,) in repository.connection.execute(
        "SELECT owner_token FROM events WHERE run_id=? AND entity_kind='run' "
        "AND kind IN ('owner_acquired','owner_recovered')",
        (run_id,),
    ):
        intent = BatchOperationIntentV1(
            run_id=run_id,
            shard_id=shard.shard_id,
            logical_id=logical,
            instance_id=instance,
            sequence=1,
            kind=kind,
            service_id=shard.context.service_id,
            manifest_sha256=session.manifest_sha256,
            payload_sha256=payload_sha256,
            owner_token=owner_token,
            remote_id=remote_id,
        )
        digest = bytes_digest(canonical_bytes(intent))
        if repository.connection.execute(
            "SELECT 1 FROM artifacts WHERE run_id=? AND sha256=? "
            "UNION ALL SELECT 1 FROM events WHERE run_id=? AND kind='artifact_registered' "
            "AND entity_kind='artifact' AND entity_id=? LIMIT 1",
            (run_id, digest, run_id, digest),
        ).fetchone():
            return False
        if session.store.reference_path(f"objects/{digest[:2]}/{digest}").exists():
            return False
    if repository.connection.execute(
        "SELECT 1 FROM batch_facts WHERE run_id=? AND ("
        "(kind='operation' AND entity_id=?) OR "
        "(kind='cursor' AND entity_id LIKE 'openai-diagnostic:%' "
        "AND json_extract(record_json,'$.binding_id')=?)) LIMIT 1",
        (run_id, instance, instance),
    ).fetchone():
        return False
    if session.store.reference_path(session.receipt_reference(instance)).exists():
        raise IntegrityError("OpenAI Batch follow-up has a receipt without its intent")
    return True


def _verify_release(
    session: OpenAIBatchSession,
    shard: OpenAIBatchShardV1,
    members: tuple[BatchMemberV1, ...],
    audit: BatchAuditManifestV2,
    initial_sha256: str,
) -> tuple[str, tuple[BatchCursorV1, ...]]:
    repository, run_id = session.repository, session.run_id
    rows = repository.connection.execute(
        "SELECT o.record_json,o.intent_sha256,e.owner_token FROM batch_operations o "
        "JOIN events e ON e.run_id=o.run_id AND e.entity_kind='artifact' "
        "AND e.kind='artifact_registered' AND e.entity_id=o.intent_sha256 "
        "JOIN events c ON c.run_id=e.run_id AND c.kind='artifact_registered' "
        "AND c.entity_kind='artifact' AND c.entity_id=? AND c.event_seq<e.event_seq "
        "WHERE o.run_id=? AND o.shard_id=? AND e.event_seq<=? ORDER BY o.rowid LIMIT 3",
        (initial_sha256, run_id, shard.shard_id, audit.cut.event_high_water_mark),
    ).fetchall()
    if len(rows) != 2 or rows[0][2] is None or rows[0][2] != rows[1][2]:
        raise IntegrityError(
            "OpenAI Batch release lacks its original owned send journal"
        )
    intents = _sender_intents(
        repository,
        session.manifest_sha256,
        shard,
        rows[0][2],
        [(row[0], row[1]) for row in rows],
        bounded_reads=True,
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
            raise IntegrityError("OpenAI Batch release operation identity differs")
    receipt = _original_create_receipt(
        session, shard, intents, allow_missing=True, bounded_reads=True
    )
    submission = session.accepted_submission(shard.shard_id)
    if (
        receipt is None
        or submission is None
        or submission.submission_id != receipt.instance_id
    ):
        raise IntegrityError("OpenAI Batch release lacks its original create receipt")
    receipt_sha256 = bytes_digest(canonical_bytes(receipt))
    require_create_at_cut(
        repository,
        run_id,
        audit.cut.fact_high_water_mark,
        (receipt.instance_id, receipt_sha256),
    )
    # Ready/EOF evidence requires a projected terminal status. Reuse the
    # original intent and receipt verified above for all source checks.
    status = session.status_fact(
        submission.submission_id, require_retained=True, bounded_reads=True
    )
    if (
        status is None
        or status.state != "completed"
        or status.provider_state != "completed"
        or session.source_settlement(
            shard,
            submission,
            status,
            intents[-1],
            receipt,
            require_retained=True,
            bounded_reads=True,
        )
        != "settled"
    ):
        raise IntegrityError(
            "OpenAI Batch release requires a completed job and settled sources"
        )
    output = source_id(
        session.manifest_sha256, shard.shard_id, submission.submission_id, "output"
    )
    output_eof = session.cursor(output, bounded_reads=True)
    error_eof = session.cursor(
        source_id(
            session.manifest_sha256, shard.shard_id, submission.submission_id, "error"
        ),
        bounded_reads=True,
    )
    if (
        output_eof is None
        or not output_eof.exhausted
        or output_eof.position != len(members)
        or (error_eof is not None and error_eof.position != 0)
    ):
        raise IntegrityError(
            "OpenAI Batch release requires EOF for the exact original outcomes"
        )

    positions: dict[int, str] = {}
    for member in members:
        link = session._bound_member_receipt(member, submission)  # pyright: ignore[reportPrivateUsage]
        results = repository.get_results_for_attempt(run_id, member.attempt_id)
        tasks = repository.attempt_task_ids(run_id, member.attempt_id)
        if (
            link is None
            or link.kind != "response"
            or link.source_id != output
            or link.source_position >= output_eof.position
            or link.source_position in positions
            or not tasks
            or tuple(row.task_id for row in results) != tuple(tasks)
            or any(row.status != "complete" for row in results)
            or not repository.connection.execute(
                "SELECT 1 FROM batch_member_receipts WHERE run_id=? AND attempt_id=? AND receipt_sha256=?",
                (run_id, member.attempt_id, bytes_digest(canonical_bytes(link))),
            ).fetchone()
        ):
            raise IntegrityError(
                "OpenAI Batch release lacks exact completed member evidence"
            )
        positions[link.source_position] = link.retained.sha256
    prefix = result_prefix(output)
    for position in range(len(members)):
        prefix = extend_result_prefix(prefix, position, positions[position])
    if prefix != output_eof.prefix_sha256 or (
        error_eof is not None
        and error_eof.prefix_sha256 != result_prefix(error_eof.source_id)
    ):
        raise IntegrityError(
            "OpenAI Batch EOF prefix differs from its original member receipts"
        )
    return receipt_sha256, (output_eof,) if error_eof is None else (
        output_eof,
        error_eof,
    )


def require_collector_eof(
    repository: Repository,
    cursor: BatchCursorV1,
    *,
    fact_high_water_mark: int,
    event_high_water_mark: int,
) -> None:
    binding = latest(
        repository,
        cursor.run_id,
        "cursor",
        "openai-binding:" + cursor.source_id,
        OpenAIBatchSourceBindingV1,
        require_retained=True,
        bounded_reads=True,
    )
    digest = bytes_digest(canonical_bytes(cursor))
    if (
        binding is None
        or not repository.connection.execute(
            "SELECT 1 FROM batch_facts f JOIN events e ON e.run_id=f.run_id "
            "AND e.kind='artifact_registered' AND e.entity_kind='artifact' "
            "AND e.entity_id=f.receipt_sha256 AND e.owner_token IS NOT NULL "
            "WHERE f.run_id=? AND f.kind='cursor' AND f.entity_id=? AND f.receipt_sha256=? "
            "AND f.fact_seq<=? AND e.event_seq<=? AND e.new_state=?",
            (
                cursor.run_id,
                cursor.source_id,
                digest,
                fact_high_water_mark,
                event_high_water_mark,
                collector_eof_event(binding),
            ),
        ).fetchone()
    ):
        raise IntegrityError(
            "OpenAI Batch release lacks collector-owned EOF and final File verification"
        )


def reserve_openai_followup_wave(
    session: OpenAIBatchSession,
    plan: BatchJobPlanV2,
    *,
    bundle_id: str | None = None,
    scope: _PoolScope | None = None,
    verified_pool: _VerifiedPoolSnapshot | None = None,
) -> OpenAIBatchShardV1 | None:
    """Return a locally claimed, untouched shard for use under this same owner.

    The durable record commits release and reservation together. This seam
    supplies neither credential authority nor permission to forward. Any
    registered send intent requires the ordinary receipt recovery path.
    """
    from judgmentllm.native_batch import _batch_verification_scratch  # pyright: ignore[reportPrivateUsage]

    plan = verify_owned_wave_plan(session.ownership, plan)
    manifest, repository, run_id = session.manifest, session.repository, session.run_id
    if (
        session.prepared is None
        or not _direct_manifest_scope(manifest)
        or not requires_study_approval(manifest, session.prepared.spec)
        or manifest.capture != "full"
        or manifest.batch_shard_count != 2
        or len(plan.jobs) != 2
        or plan.queue is None
    ):
        raise IntegrityError(
            "OpenAI Batch follow-up requires two original direct rubric shards"
        )
    _require_direct_generation(manifest)
    first, second = plan.jobs
    bound = tuple(iter_verified_batch_shards(repository, manifest, bounded_reads=True))
    if len(bound) != 2:
        raise IntegrityError("OpenAI Batch follow-up requires the two sealed shards")
    (prior, prior_members), (target, target_members) = bound
    assert isinstance(prior, OpenAIBatchShardV1) and isinstance(
        target, OpenAIBatchShardV1
    )
    _sealed_partition(first, prior, prior_members)
    _sealed_partition(second, target, target_members)
    initial = read_initial_wave_reservation(repository, run_id)
    if (
        initial is None
        or initial.job != first
        or initial.unit != plan.queue.unit
        or initial.planned_demand != first.estimated_input_tokens
        or initial.input_token_estimate_method != plan.input_token_estimate_method
    ):
        raise IntegrityError("OpenAI Batch follow-up differs from its initial claim")
    existing = read_openai_followup_wave(repository, run_id)
    if existing is not None:
        if (
            existing.job != second
            or existing.shard_id != target.shard_id
            or (bundle_id is not None and bundle_id != existing.previous_bundle_id)
        ):
            raise IntegrityError(
                "OpenAI Batch follow-up disagrees with its registered claim"
            )
        bundle_id = existing.previous_bundle_id
    if not _untouched(session, target) or bundle_id is None:
        return None
    if re.fullmatch(r"[0-9a-f]{64}", bundle_id) is None:
        raise IntegrityError("OpenAI Batch release requires a named audit bundle")
    report = export_batch_audit(
        run_id,
        repository.root,
        bundle_id=bundle_id,
        scratch_directory=_batch_verification_scratch(repository.root),
    )
    audit = report.manifest
    if (
        not isinstance(audit, BatchAuditManifestV2)
        or audit.cut.source_manifest_sha256 != plan.source_manifest_sha256
        or audit.cut.operation_count != 2
        or audit.cut.member_receipt_count != len(prior_members)
    ):
        raise IntegrityError(
            "OpenAI Batch release audit does not cover the completed first shard"
        )
    receipt_sha256, cursors = _verify_release(
        session, prior, prior_members, audit, bytes_digest(canonical_bytes(initial))
    )
    wave = select_capacity_wave(
        plan,
        {
            _job_key(plan, first): "verified_terminal",
            _job_key(plan, second): "eligible_unsent",
        },
        scope=scope,
        verified_pool=verified_pool,
    )
    if wave.job_ordinals != (second.ordinal,):
        return None
    claim = _FollowupWave(
        run_id=run_id,
        source_manifest_sha256=plan.source_manifest_sha256,
        shard_id=target.shard_id,
        job=second,
        previous_create_sha256=receipt_sha256,
        previous_bundle_id=bundle_id,
        previous_audit_sha256=bytes_digest(canonical_bytes(audit)),
    )
    raw = canonical_bytes(claim)
    if len(raw) > BATCH_METADATA_MAX_BYTES:
        raise IntegrityError("OpenAI Batch follow-up claim exceeds its metadata bound")
    store = ArtifactStore(
        repository.run_directory(run_id), create=False, bounded_reads=True
    )

    # The OS owner spans the audit read, the release/claim transaction and
    # the caller's subsequent intent. Recheck mutable registry frontiers
    # under the write lock before using the named audit as current evidence.
    with repository.execution_transaction(run_id, session.token):
        require_wave_run_open(repository, run_id, plan.source_manifest_sha256)
        if not _untouched(session, target):
            return None
        frontiers = repository.connection.execute(
            "SELECT (SELECT coalesce(max(fact_seq),0) FROM batch_facts WHERE run_id=?),"
            "(SELECT coalesce(max(result_seq),0) FROM results WHERE run_id=?),"
            "(SELECT count(*) FROM submissions WHERE run_id=?),"
            "(SELECT count(*) FROM batch_operations WHERE run_id=?),"
            "(SELECT count(*) FROM batch_facts WHERE run_id=? AND kind='conflict')",
            (run_id, run_id, run_id, run_id, run_id),
        ).fetchone()
        if tuple(frontiers) != (
            audit.cut.fact_high_water_mark,
            audit.cut.result_high_water_mark,
            1,
            2,
            0,
        ):
            raise IntegrityError(
                "OpenAI Batch release audit is stale or has conflicting evidence"
            )
        for cursor in cursors:
            require_collector_eof(
                repository,
                cursor,
                fact_high_water_mark=audit.cut.fact_high_water_mark,
                event_high_water_mark=audit.cut.event_high_water_mark,
            )
        current = read_openai_followup_wave(repository, run_id)
        if current is not None and current != claim:
            raise IntegrityError(
                "OpenAI Batch follow-up disagrees with its registered claim"
            )
        if current is None:
            repository._register_artifact(  # pyright: ignore[reportPrivateUsage]
                run_id, store.put(raw, _MEDIA)
            )
    if current is None:
        session.checkpoint("after_openai_followup_claim", target.shard_id)
    return target
