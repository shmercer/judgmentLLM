"""Local retry authorization and deterministic child shard registration."""

from __future__ import annotations

from collections.abc import Iterator
from hashlib import sha256
from tempfile import TemporaryFile
from typing import TYPE_CHECKING

from pydantic import Field

from judgmentllm.batch_models import BatchMemberV1, BatchShardV1, shard_model
from judgmentllm.evidence._base import EvidenceModel
from judgmentllm.execution._gemini_batch_retry_evidence import (
    GeminiBackend,
    GeminiBatchRetryCandidateV1,
    GeminiBatchRetryInspectionV1,
    partition_retry_inputs,
)
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.models import ID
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
    fact,
    latest,
    put,
    register,
    rows,
    stopped,
)
from judgmentllm.planning import stable_id
from judgmentllm.preparation.batch import (
    reconstruct_gemini_member,
    shard_membership_digest,
)
from judgmentllm.preparation.manifest import (
    ExecutableRunManifestV20,
    ExecutableRunManifestV21,
)

if TYPE_CHECKING:
    from judgmentllm.execution.native_batch import BatchSession
    from judgmentllm.persistence.repository import Repository

RETRY_PLAN = "gemini-study-retry-plan:"
RETRY_SHARD = "gemini-study-retry-shard:"
RETRY_READY = "gemini-study-retry-ready:"


class GeminiRetryPlanV1(EvidenceModel):
    run_id: ID
    retry_id: ID
    backend: GeminiBackend
    bundle_id: SHA256
    manifest_sha256: SHA256
    selection_sha256: SHA256
    member_count: int = Field(gt=0)


class GeminiRetryShardV1(EvidenceModel):
    plan_sha256: SHA256
    command_ordinal: int = Field(ge=0)
    shard_sha256: SHA256
    shard_id: ID
    candidate_sha256: tuple[SHA256, ...] = Field(min_length=1, max_length=25_000)


class GeminiRetryReadyV1(EvidenceModel):
    plan_sha256: SHA256
    jobs: int = Field(gt=0)
    members: int = Field(gt=0)


def _plan_key(retry_id: str) -> str:
    return RETRY_PLAN + semantic_digest("gemini-batch-retry-id-v1", retry_id)


def _shard_id(run_id: str, retry_id: str, ordinal: int) -> str:
    return stable_id("gemini-study-retry-shard", run_id, retry_id, ordinal)


def _original(
    repository: Repository, run_id: str, candidate: GeminiBatchRetryCandidateV1
) -> BatchMemberV1:
    row = repository.connection.execute(
        "SELECT record_json,receipt_sha256 FROM batch_prepared_members "
        "WHERE run_id=? AND attempt_id=? AND member_key=?",
        (run_id, candidate.original_attempt_id, candidate.original_member_key),
    ).fetchone()
    bridge = repository.connection.execute(
        "SELECT receipt_sha256 FROM batch_member_receipts WHERE run_id=? "
        "AND attempt_id=? AND member_key=?",
        (run_id, candidate.original_attempt_id, candidate.original_member_key),
    ).fetchone()
    if (
        row is None
        or bridge is None
        or bridge[0] != candidate.original_member_receipt_sha256
        or repository.connection.execute(
            "SELECT 1 FROM batch_facts WHERE run_id=? AND kind='conflict' AND entity_id=? LIMIT 1",
            (run_id, candidate.original_member_key),
        ).fetchone()
        is not None
    ):
        raise IntegrityError("Gemini retry lacks its original member receipt")
    member = BatchMemberV1.model_validate_json(row[0])
    if (
        member.run_id != run_id
        or member.request_uid != candidate.request_uid
        or member.payload.sha256 != candidate.original_input_sha256
        or member.member_key != candidate.original_member_key
        or member.attempt_id != candidate.original_attempt_id
        or bytes_digest(canonical_bytes(member)) != row[1]
        or member.parent_receipt_sha256 is not None
    ):
        raise IntegrityError("Gemini retry member differs from its original request")
    return member


def register_retry(
    session: BatchSession, retry_id: str, inspection: GeminiBatchRetryInspectionV1
) -> None:
    """Register only after caller approval and provider qualification."""
    from judgmentllm.execution._gemini_batch_retry_evidence import (
        require_gemini_retry_qualification,
    )

    require_gemini_retry_qualification(inspection.backend)
    repository, run_id = session.repository, session.run_id
    manifest, prepared = session.manifest, session.prepared
    if (
        not isinstance(manifest, (ExecutableRunManifestV20, ExecutableRunManifestV21))
        or prepared is None
    ):
        raise IntegrityError("Gemini retry requires the original study preparation")
    if stopped(repository, run_id):
        raise LifecycleError(
            "validation", "A stopped Gemini Batch cannot authorize a new attempt"
        )
    candidates = inspection.candidates
    if (
        inspection.run_id != run_id
        or inspection.backend != manifest.batch_context.study_capacity.backend
        or not candidates
        or any(candidate.backend != inspection.backend for candidate in candidates)
        or len({candidate.request_uid for candidate in candidates}) != len(candidates)
    ):
        raise LifecycleError(
            "validation", "Gemini retry requires a unique verified selection"
        )
    digest = sha256(b"judgmentllm.gemini-batch-retry-selection.v1\n")
    for candidate in candidates:
        digest.update(canonical_bytes(candidate) + b"\n")
    command = GeminiRetryPlanV1(
        run_id=run_id,
        retry_id=retry_id,
        backend=inspection.backend,
        bundle_id=inspection.bundle_id,
        manifest_sha256=session.manifest_sha256,
        selection_sha256=digest.hexdigest(),
        member_count=len(candidates),
    )
    plan_sha = bytes_digest(canonical_bytes(command))
    existing = latest(
        repository,
        run_id,
        "cursor",
        _plan_key(retry_id),
        GeminiRetryPlanV1,
        require_retained=True,
    )
    if existing is not None and existing != command:
        raise LifecycleError(
            "validation", "Gemini retry ID already binds a different selection"
        )
    ready = latest(
        repository,
        run_id,
        "cursor",
        RETRY_READY + plan_sha,
        GeminiRetryReadyV1,
        require_retained=True,
    )
    if ready is not None:
        if (
            existing is None
            or ready.plan_sha256 != plan_sha
            or ready.members != command.member_count
        ):
            raise IntegrityError(
                "Gemini retry preparation differs from its authorized selection"
            )
        return
    with repository.execution_transaction(run_id, session.token):
        artifact = put(repository, run_id, command)
        register(repository, run_id, artifact)
        repository.authorize_retry(
            RetryAuthorization(
                run_id=run_id,
                operation_id=retry_id,
                selector_sha256=plan_sha,
            )
        )
        if existing is None:
            repository.connection.execute(
                "INSERT INTO batch_facts(run_id,kind,entity_id,receipt_sha256,record_json) "
                "VALUES (?,'cursor',?,?,?)",
                (
                    run_id,
                    _plan_key(retry_id),
                    artifact.sha256,
                    canonical_bytes(command).decode(),
                ),
            )
    session.checkpoint("after_gemini_retry_authorization", retry_id)

    def inputs() -> Iterator[tuple[GeminiBatchRetryCandidateV1, int]]:
        for candidate in candidates:
            session.budget.read_ready()
            yield candidate, _original(repository, run_id, candidate).row_bytes

    count = 0
    for index, group in enumerate(
        partition_retry_inputs(inputs(), manifest.batch_context.limits)
    ):
        _register_shard(session, command, index, group)
        count += 1
    fact(
        repository,
        run_id,
        session.token,
        "cursor",
        RETRY_READY + plan_sha,
        GeminiRetryReadyV1(
            plan_sha256=plan_sha, jobs=count, members=command.member_count
        ),
        settle=session.budget.read_ready,
    )


def _register_shard(
    session: BatchSession,
    command: GeminiRetryPlanV1,
    offset: int,
    candidates: tuple[GeminiBatchRetryCandidateV1, ...],
) -> None:
    repository, run_id, prepared = session.repository, session.run_id, session.prepared
    assert prepared is not None
    shard_id = _shard_id(run_id, command.retry_id, offset)
    plan_sha = bytes_digest(canonical_bytes(command))
    candidate_shas = tuple(
        bytes_digest(canonical_bytes(candidate)) for candidate in candidates
    )
    prior = latest(
        repository,
        run_id,
        "cursor",
        RETRY_SHARD + shard_id,
        GeminiRetryShardV1,
        require_retained=True,
    )
    if prior is not None:
        if (
            prior.plan_sha256,
            prior.command_ordinal,
            prior.shard_id,
            prior.candidate_sha256,
        ) != (
            plan_sha,
            offset,
            shard_id,
            candidate_shas,
        ):
            raise IntegrityError(
                "Gemini retry partition differs from its registered selection"
            )
        return
    ordinal = repository.connection.execute(
        "SELECT coalesce(max(ordinal),-1)+1 FROM batch_preparations WHERE run_id=?",
        (run_id,),
    ).fetchone()[0]
    position = repository.connection.execute(
        "SELECT coalesce(max(position),-1)+1 FROM batch_prepared_members WHERE run_id=?",
        (run_id,),
    ).fetchone()[0]
    members: list[tuple[BatchMemberV1, AttemptRecord, tuple[str, ...]]] = []
    with TemporaryFile("w+b", buffering=0) as spool:
        digest = sha256()
        for index, candidate in enumerate(candidates):
            session.budget.read_ready()
            parent = _original(repository, run_id, candidate)
            if (
                repository.get_attempt_for_request(
                    run_id, parent.request_uid, attempt_number=2
                )
                is not None
            ):
                raise IntegrityError(
                    "Gemini original request already has a new attempt"
                )
            dependency = prepared.dependency_for_request(parent.request_uid)
            compiled = reconstruct_gemini_member(prepared, parent, dependency.request)
            attempt_id = stable_id("attempt", run_id, parent.request_uid, 2)
            key = semantic_digest(
                "batch-member-key-v1", [run_id, parent.request_uid, attempt_id]
            )
            field = b'"member_key":"' if command.backend == "vertex" else b'"key":"'
            prefix = b"{" + field + parent.member_key.encode("ascii") + b'","request":'
            if not compiled.row.startswith(prefix):
                raise IntegrityError(
                    "Gemini retry original row has a different key framing"
                )
            row = (
                b"{"
                + field
                + key.encode("ascii")
                + b'","request":'
                + compiled.row[len(prefix) :]
            )
            if len(row) != parent.row_bytes or spool.write(row) != len(row):
                raise IntegrityError(
                    "Gemini retry row differs from its original framing"
                )
            digest.update(row)
            attempt = AttemptRecord(
                run_id=run_id,
                attempt_id=attempt_id,
                request_uid=parent.request_uid,
                attempt_number=2,
                prompt_sha256=parent.prompt.sha256,
                payload_sha256=parent.payload.sha256,
                membership_sha256=parent.membership_sha256,
                authorization_id=command.retry_id,
            )
            member = parent.model_copy(
                update={
                    "shard_id": shard_id,
                    "member_key": key,
                    "attempt_id": attempt_id,
                    "position": position + index,
                    "row_sha256": bytes_digest(row),
                    "parent_receipt_sha256": candidate.original_member_receipt_sha256,
                }
            )
            members.append(
                (
                    member,
                    attempt,
                    tuple(task.task_id for task in dependency.request.tasks),
                )
            )
        size = spool.tell()
        if size > session.manifest.batch_context.limits.max_input_bytes:
            raise IntegrityError("Gemini retry exceeds the sealed job byte limit")
        spool.seek(0)
        source = (
            session.store.put_stream(
                iter(lambda: spool.read(65_536), b""),
                "application/x-ndjson",
                expected_length=size,
                expected_sha256=digest.hexdigest(),
            )
            if session.manifest.capture == "full"
            else session.store.hash_only(
                digest.hexdigest(), size, "application/x-ndjson"
            )
        )
    shard = shard_model(session.manifest.batch_context).model_validate(
        dict(
            run_id=run_id,
            shard_id=shard_id,
            ordinal=ordinal,
            member_count=len(members),
            membership_sha256=shard_membership_digest(
                session.manifest, [member for member, _, _ in members]
            ),
            input=source,
            context=session.manifest.batch_context,
        )
    )
    shard_artifact = put(repository, run_id, shard)
    binding = GeminiRetryShardV1(
        plan_sha256=plan_sha,
        command_ordinal=offset,
        shard_sha256=shard_artifact.sha256,
        shard_id=shard_id,
        candidate_sha256=candidate_shas,
    )
    proof = put(repository, run_id, binding)
    with repository.execution_transaction(run_id, session.token):
        for artifact in (source, shard_artifact, proof):
            register(repository, run_id, artifact)
        repository.connection.execute(
            "INSERT INTO batches(run_id,batch_uid,state,provider,mode,membership_sha256,created_at) "
            "VALUES (?,?,'prepared',?,'batch_native',?,?)",
            (
                run_id,
                shard_id,
                session.manifest.generation.provider,
                shard.membership_sha256,
                utc_now(),
            ),
        )
        repository.connection.execute(
            "INSERT INTO batch_preparations VALUES (?,?,?,?,?)",
            (
                run_id,
                shard_id,
                ordinal,
                shard_artifact.sha256,
                canonical_bytes(shard).decode(),
            ),
        )
        for index, (member, attempt, tasks) in enumerate(members):
            session.budget.read_ready()
            repository.create_attempt(attempt, tasks)
            artifact = put(repository, run_id, member)
            register(repository, run_id, artifact)
            repository.connection.execute(
                "INSERT INTO batch_members VALUES (?,?,?,?)",
                (run_id, shard_id, attempt.attempt_id, index),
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
        repository.connection.execute(
            "INSERT INTO batch_facts(run_id,kind,entity_id,receipt_sha256,record_json) "
            "VALUES (?,'cursor',?,?,?)",
            (
                run_id,
                RETRY_SHARD + shard_id,
                proof.sha256,
                canonical_bytes(binding).decode(),
            ),
        )
    session.checkpoint("after_gemini_retry_shard", shard_id)


def retry_shards(
    repository: Repository,
    manifest: ExecutableRunManifestV20 | ExecutableRunManifestV21,
    *,
    retry_id: str | None = None,
) -> Iterator[BatchShardV1]:
    run_id = manifest.run_id
    command = (
        latest(
            repository,
            run_id,
            "cursor",
            _plan_key(retry_id),
            GeminiRetryPlanV1,
            require_retained=True,
        )
        if retry_id is not None
        else None
    )
    if retry_id is not None and command is None:
        raise IntegrityError("Gemini retry has no durable authorization")
    for shard in rows(
        repository,
        "batch_preparations",
        run_id,
        shard_model(manifest.batch_context),
        after=manifest.batch_shard_count - 1,
        bounded_reads=True,
    ):
        proof = latest(
            repository,
            run_id,
            "cursor",
            RETRY_SHARD + shard.shard_id,
            GeminiRetryShardV1,
            require_retained=True,
        )
        if (
            proof is None
            or proof.shard_id != shard.shard_id
            or proof.shard_sha256 != bytes_digest(canonical_bytes(shard))
            or len(proof.candidate_sha256) != shard.member_count
            or canonical_bytes(shard.context) != canonical_bytes(manifest.batch_context)
        ):
            raise IntegrityError(
                "Gemini retry partition lacks its original authorization proof"
            )
        authorization = repository.connection.execute(
            "SELECT r.operation_id,p.record_json FROM retry_operations r "
            "JOIN batch_facts p ON p.run_id=r.run_id AND p.kind='cursor' AND p.receipt_sha256=r.selector_sha256 "
            "WHERE r.run_id=? AND r.selector_sha256=? AND r.allow_completed=0",
            (run_id, proof.plan_sha256),
        ).fetchall()
        if len(authorization) != 1:
            raise IntegrityError("Gemini retry partition has no unique authorization")
        original = GeminiRetryPlanV1.model_validate_json(authorization[0][1])
        if (
            original.run_id != run_id
            or original.retry_id != authorization[0][0]
            or original.manifest_sha256
            != repository.get_manifest(run_id).artifact.sha256
            or original.backend != manifest.batch_context.study_capacity.backend
            or original.member_count < shard.member_count
            or bytes_digest(canonical_bytes(original)) != proof.plan_sha256
            or shard.shard_id
            != _shard_id(run_id, original.retry_id, proof.command_ordinal)
        ):
            raise IntegrityError(
                "Gemini retry authorization differs from its original partition"
            )
        if command is None or proof.plan_sha256 == bytes_digest(
            canonical_bytes(command)
        ):
            yield shard


def dispatch_shards(
    repository: Repository,
    manifest: ExecutableRunManifestV20 | ExecutableRunManifestV21,
    retry_id: str | None,
) -> Iterator[BatchShardV1]:
    if retry_id is not None:
        command = latest(
            repository,
            manifest.run_id,
            "cursor",
            _plan_key(retry_id),
            GeminiRetryPlanV1,
            require_retained=True,
        )
        if command is None:
            raise IntegrityError("Gemini retry has no durable authorization")
        plan_sha = bytes_digest(canonical_bytes(command))
        ready = latest(
            repository,
            manifest.run_id,
            "cursor",
            RETRY_READY + plan_sha,
            GeminiRetryReadyV1,
            require_retained=True,
        )
        shards = tuple(retry_shards(repository, manifest, retry_id=retry_id))
        if (
            ready is None
            or ready.plan_sha256 != plan_sha
            or len(shards) != ready.jobs
            or sum(shard.member_count for shard in shards) != ready.members
            or ready.members != command.member_count
        ):
            raise IntegrityError(
                "Gemini retry has no complete authorized job directory"
            )
        yield from shards
    else:
        yield from rows(
            repository,
            "batch_preparations",
            manifest.run_id,
            shard_model(manifest.batch_context),
            through=manifest.batch_shard_count - 1,
            bounded_reads=True,
        )
