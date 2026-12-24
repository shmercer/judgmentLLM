"""Local retry authorization and deterministic child shard registration."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from hashlib import sha256
from itertools import groupby
from tempfile import TemporaryFile
from typing import TYPE_CHECKING

from pydantic import Field

from judgmentllm.batch_models import (
    BatchDetailV1,
    BatchMemberV1,
    BatchShardV1,
    padded_input_tokens,
    shard_model,
)
from judgmentllm.evidence._base import EvidenceModel
from judgmentllm.execution._gemini_batch_retry_evidence import (
    GeminiBackend,
    GeminiBatchRetryCandidateV1,
    GeminiBatchRetryInspectionV1,
    partition_retry_inputs,
)
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.models import ID
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.authority_batch import ManagedBatchApprovalV1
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
    RetryAuthorization,
    utc_now,
)
from judgmentllm.persistence.native_batch import (
    fact,
    latest,
    put,
    read_registered_metadata,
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
from judgmentllm.preparation.session import PreparedRun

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
    member_count: int = Field(ge=0)
    automatic: bool = Field(default=False, exclude_if=lambda value: not value)
    submitted_selector: ArtifactIdentity | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    managed_approval_sha256: SHA256 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class GeminiRetryShardV1(EvidenceModel):
    plan_sha256: SHA256
    command_ordinal: int = Field(ge=0)
    shard_sha256: SHA256
    shard_id: ID
    candidate_sha256: tuple[SHA256, ...] = Field(min_length=1, max_length=25_000)


class GeminiRetryReadyV1(EvidenceModel):
    plan_sha256: SHA256
    jobs: int = Field(ge=0)
    members: int = Field(ge=0)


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


@dataclass(frozen=True)
class _Registration:
    repository: Repository
    prepared: PreparedRun
    manifest: ExecutableRunManifestV20 | ExecutableRunManifestV21
    token: str
    check: Callable[[], None]
    checkpoint: Callable[[str, str], None]
    managed_approval: ManagedBatchApprovalV1 | None = None
    selector: ArtifactIdentity | None = None
    automatic: bool = False


def register_managed_retry(
    repository: AuthorityRepository,
    prepared: PreparedRun,
    manifest: ExecutableRunManifestV20,
    token: str,
    approval: ManagedBatchApprovalV1,
    retry_id: str,
    inspection: GeminiBatchRetryInspectionV1,
    *,
    check: Callable[[], None],
    checkpoint: Callable[[str, str], None],
    requested: Sequence[str] | None,
    automatic: bool,
) -> None:
    if manifest.native_batch_retry_version != 1 or inspection.backend != "developer":
        raise LifecycleError(
            "unsupported_capability",
            "Gemini retry requires a managed retry-capable seal",
        )
    if automatic and (
        not manifest.execution.automatic_retry
        or any(candidate.code != 14 for candidate in inspection.candidates)
    ):
        raise IntegrityError(
            "Gemini automatic retry requires its saved policy and verified code 14."
        )
    selector = None
    if requested is not None:
        canonical = tuple(sorted(requested))
        size = sum(len(uid.encode("utf-8")) + 1 for uid in canonical)
        selector = repository.stage_batch_retry_content(
            manifest.run_id,
            (uid.encode("utf-8") + b"\n" for uid in canonical),
            "text/plain",
            size,
            owner_token=token,
        )
    _register(
        _Registration(
            repository,
            prepared,
            manifest,
            token,
            check,
            checkpoint,
            approval,
            selector,
            automatic,
        ),
        retry_id,
        inspection,
    )


def register_retry(
    session: BatchSession, retry_id: str, inspection: GeminiBatchRetryInspectionV1
) -> None:
    """Register only after caller approval and provider qualification."""
    from judgmentllm.execution._gemini_batch_retry_evidence import (
        require_gemini_retry_qualification,
    )

    require_gemini_retry_qualification(inspection.backend)
    repository = session.repository
    manifest, prepared = session.manifest, session.prepared
    if (
        not isinstance(manifest, (ExecutableRunManifestV20, ExecutableRunManifestV21))
        or prepared is None
    ):
        raise IntegrityError("Gemini retry requires the original study preparation")
    _register(
        _Registration(
            repository,
            prepared,
            manifest,
            session.token,
            session.budget.read_ready,
            session.checkpoint,
        ),
        retry_id,
        inspection,
    )


def _register(
    registration: _Registration,
    retry_id: str,
    inspection: GeminiBatchRetryInspectionV1,
) -> None:
    repository, manifest = registration.repository, registration.manifest
    run_id = manifest.run_id
    if stopped(repository, run_id):
        raise LifecycleError(
            "validation", "A stopped Gemini Batch cannot authorize a new attempt"
        )
    candidates = inspection.candidates
    if (
        inspection.run_id != run_id
        or inspection.backend != manifest.batch_context.study_capacity.backend
        or not candidates
        and registration.managed_approval is None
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
        manifest_sha256=registration.prepared.manifest_sha256,
        selection_sha256=digest.hexdigest(),
        member_count=len(candidates),
        submitted_selector=registration.selector,
        automatic=registration.automatic,
        managed_approval_sha256=(
            bytes_digest(canonical_bytes(registration.managed_approval))
            if registration.managed_approval is not None
            else None
        ),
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
    with repository.execution_transaction(run_id, registration.token):
        artifact = put(repository, run_id, command)
        register(repository, run_id, artifact)
        if registration.selector is not None:
            register(repository, run_id, registration.selector)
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
    registration.checkpoint("after_gemini_retry_authorization", retry_id)

    def inputs() -> Iterator[tuple[GeminiBatchRetryCandidateV1, int]]:
        for candidate in candidates:
            registration.check()
            yield candidate, _original(repository, run_id, candidate).row_bytes

    count = 0

    def groups() -> Iterator[tuple[GeminiBatchRetryCandidateV1, ...]]:
        if command.managed_approval_sha256 is None:
            yield from partition_retry_inputs(inputs(), manifest.batch_context.limits)
            return

        # A subset of one sealed original partition retains its request, byte
        # and input-token envelope. Do not merge originals into a larger job.
        def original_shard(candidate: GeminiBatchRetryCandidateV1) -> str:
            registration.check()
            return _original(repository, run_id, candidate).shard_id

        for _, same_original in groupby(candidates, original_shard):
            yield tuple(same_original)

    for index, group in enumerate(groups()):
        _register_shard(registration, command, index, group)
        count += 1
    fact(
        repository,
        run_id,
        registration.token,
        "cursor",
        RETRY_READY + plan_sha,
        GeminiRetryReadyV1(
            plan_sha256=plan_sha, jobs=count, members=command.member_count
        ),
        settle=registration.check,
    )


def _register_shard(
    registration: _Registration,
    command: GeminiRetryPlanV1,
    offset: int,
    candidates: tuple[GeminiBatchRetryCandidateV1, ...],
) -> None:
    repository, prepared = registration.repository, registration.prepared
    manifest = registration.manifest
    run_id = manifest.run_id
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
    with TemporaryFile(
        "w+b",
        buffering=0,
        dir=repository.root if command.managed_approval_sha256 is not None else None,
    ) as spool:
        digest = sha256()
        for index, candidate in enumerate(candidates):
            registration.check()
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
        if size > manifest.batch_context.limits.max_input_bytes:
            raise IntegrityError("Gemini retry exceeds the sealed job byte limit")
        spool.seek(0)
        media = "application/x-ndjson"
        if manifest.capture != "full":
            source = ArtifactStore.hash_only(digest.hexdigest(), size, media)
        elif isinstance(repository, AuthorityRepository):
            source = repository.stage_batch_retry_content(
                run_id,
                iter(lambda: spool.read(65_536), b""),
                media,
                size,
                owner_token=registration.token,
            )
        else:
            source = ArtifactStore(
                repository.run_directory(run_id), create=False
            ).put_stream(
                iter(lambda: spool.read(65_536), b""),
                media,
                expected_length=size,
                expected_sha256=digest.hexdigest(),
            )
        if source.sha256 != digest.hexdigest():
            raise IntegrityError("Gemini retry spool changed before sealing")
    size_evidence = (
        {
            "estimated_input_tokens": sum(
                padded_input_tokens(member.row_bytes) for member, _, _ in members
            )
        }
        if command.managed_approval_sha256 is not None
        else {}
    )
    shard = shard_model(manifest.batch_context).model_validate(
        dict(
            run_id=run_id,
            shard_id=shard_id,
            ordinal=ordinal,
            member_count=len(members),
            membership_sha256=shard_membership_digest(
                manifest, [member for member, _, _ in members]
            ),
            input=source,
            context=manifest.batch_context,
            **size_evidence,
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
    with repository.execution_transaction(run_id, registration.token):
        for artifact in (source, shard_artifact, proof):
            register(repository, run_id, artifact)
        if command.managed_approval_sha256 is not None:
            for candidate in candidates:
                register(repository, run_id, put(repository, run_id, candidate))
        repository.connection.execute(
            "INSERT INTO batches(run_id,batch_uid,state,provider,mode,membership_sha256,created_at) "
            "VALUES (?,?,'prepared',?,'batch_native',?,?)",
            (
                run_id,
                shard_id,
                manifest.generation.provider,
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
            registration.check()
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
    registration.checkpoint("after_gemini_retry_shard", shard_id)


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


def managed_retry_ready(
    repository: Repository, plan: GeminiRetryPlanV1, shards: Sequence[BatchShardV1]
) -> bool:
    plan_sha = bytes_digest(canonical_bytes(plan))
    ready = latest(
        repository,
        plan.run_id,
        "cursor",
        RETRY_READY + plan_sha,
        GeminiRetryReadyV1,
        require_retained=True,
    )
    if ready is None:
        return False
    if (ready.plan_sha256, ready.jobs, ready.members) != (
        plan_sha,
        len(shards),
        plan.member_count,
    ) or sum(shard.member_count for shard in shards) != ready.members:
        raise IntegrityError(
            "Gemini retry readiness differs from its checked job directory"
        )
    return True


def gemini_retry_batch_detail(
    repository: AuthorityRepository,
    manifest: ExecutableRunManifestV20,
    detail: BatchDetailV1,
) -> BatchDetailV1:
    """Keep missing-result counts distinct from recoverable collection work."""
    from judgmentllm.execution._gemini_study_release import managed_original_settlements
    from judgmentllm.execution.native_retry_disposition import partition_disposition

    run = manifest.run_id
    closed_missing = fenced_jobs = 0
    pending = False
    for shard in retry_shards(repository, manifest):
        disposition = partition_disposition(repository, shard)
        if not disposition.closed:
            pending = True
        if disposition.state == "fenced":
            fenced_jobs += 1
        if disposition.state in ("failed", "fenced"):
            closed_missing += repository.connection.execute(
                "SELECT count(*) FROM batch_prepared_members m WHERE m.run_id=? AND m.shard_id=? "
                "AND NOT EXISTS (SELECT 1 FROM results r WHERE r.run_id=m.run_id AND r.attempt_id=m.attempt_id)",
                (run, shard.shard_id),
            ).fetchone()[0]
    if detail.missing_members > closed_missing:
        for shard_id, settlement in managed_original_settlements(
            repository, manifest
        ).items():
            if settlement == "no_output":
                closed_missing += repository.connection.execute(
                    "SELECT count(*) FROM batch_prepared_members m WHERE m.run_id=? AND m.shard_id=? "
                    "AND NOT EXISTS (SELECT 1 FROM results r WHERE r.run_id=m.run_id AND r.attempt_id=m.attempt_id)",
                    (run, shard_id),
                ).fetchone()[0]
    active = managed_retry_plan(repository, run)
    if active is not None and not pending:
        shards = tuple(retry_shards(repository, manifest, retry_id=active.retry_id))
        pending = not managed_retry_ready(repository, active, shards)
    return detail.model_copy(
        update={
            "fenced_retry_jobs": fenced_jobs,
            "recovery_required": bool(
                pending
                or detail.unresolved_operations
                or detail.conflicts
                or detail.accepted_collection_pending
                or detail.missing_members > closed_missing
            ),
        }
    )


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
        shards = tuple(retry_shards(repository, manifest, retry_id=retry_id))
        if not managed_retry_ready(repository, command, shards):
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


def require_managed_retry_partition(
    repository: AuthorityRepository,
    approval: ManagedBatchApprovalV1,
    shard: BatchShardV1,
    *,
    check: Callable[[], None],
) -> None:
    """Revalidate the checked partition and its original member evidence before forwarding."""
    from judgmentllm.execution.native_retry_disposition import (
        GeminiRetrySourceDisputed,
        gemini_retry_cache_limit_fence,
        original_conflict,
    )

    run_id = approval.run_id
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
        or (proof.shard_id, proof.shard_sha256)
        != (shard.shard_id, bytes_digest(canonical_bytes(shard)))
        or len(proof.candidate_sha256) != shard.member_count
    ):
        raise IntegrityError("Gemini retry lacks its exact checked partition")
    command = GeminiRetryPlanV1.model_validate_json(
        read_registered_metadata(repository, run_id, proof.plan_sha256)
    )
    ready = latest(
        repository,
        run_id,
        "cursor",
        RETRY_READY + proof.plan_sha256,
        GeminiRetryReadyV1,
        require_retained=True,
    )
    if (
        command.run_id != run_id
        or command.backend != "developer"
        or command.manifest_sha256 != approval.manifest_sha256
        or command.managed_approval_sha256 != bytes_digest(canonical_bytes(approval))
        or ready is None
        or ready.plan_sha256 != proof.plan_sha256
        or ready.members != command.member_count
        or proof.command_ordinal >= ready.jobs
        or _shard_id(run_id, command.retry_id, proof.command_ordinal) != shard.shard_id
    ):
        raise IntegrityError("Gemini retry lacks its original checked authority")
    if gemini_retry_cache_limit_fence(repository, shard) is not None:
        raise IntegrityError(
            "Gemini retry was closed under its saved cache creation limit."
        )
    if original_conflict(repository, shard):
        raise GeminiRetrySourceDisputed(
            "Gemini retry original result source is disputed."
        )
    from judgmentllm.execution.native_batch import members_for_manifest

    members = tuple(members_for_manifest(repository, run_id, shard.shard_id))
    if len(members) != shard.member_count:
        raise IntegrityError(
            "Gemini retry membership differs from its checked partition"
        )
    for member, digest in zip(members, proof.candidate_sha256, strict=True):
        check()
        candidate = GeminiBatchRetryCandidateV1.model_validate_json(
            read_registered_metadata(repository, run_id, digest)
        )
        if command.automatic and candidate.code != 14:
            raise IntegrityError(
                "Gemini automatic retry lacks an eligible member outcome."
            )
        original = _original(repository, run_id, candidate)
        attempt = repository.get_attempt(run_id, member.attempt_id)
        if (
            member.request_uid != original.request_uid
            or member.parent_receipt_sha256 != candidate.original_member_receipt_sha256
            or member.membership_sha256 != original.membership_sha256
            or member.payload != original.payload
            or attempt.attempt_number != 2
            or attempt.authorization_id != command.retry_id
        ):
            raise IntegrityError(
                "Gemini retry attempt differs from its checked selection"
            )


def managed_retry_plan(
    repository: AuthorityRepository, run_id: str, retry_id: str | None = None
) -> GeminiRetryPlanV1 | None:
    """Locate the checked operation by selector identity, or the latest operation."""
    if retry_id is None:
        row = repository.connection.execute(
            "SELECT entity_id FROM batch_facts WHERE run_id=? AND kind='cursor' "
            "AND entity_id LIKE ? ORDER BY fact_seq DESC LIMIT 1",
            (run_id, RETRY_PLAN + "%"),
        ).fetchone()
        if row is None:
            return None
        reference: str = row[0]
    else:
        reference = _plan_key(retry_id)
    plan = latest(
        repository,
        run_id,
        "cursor",
        reference,
        GeminiRetryPlanV1,
        require_retained=True,
    )
    if plan is None:
        return None
    if (
        plan.run_id != run_id
        or plan.managed_approval_sha256 is None
        or reference != _plan_key(plan.retry_id)
        or plan.manifest_sha256 != repository.get_manifest(run_id).artifact.sha256
    ):
        raise IntegrityError("Gemini retry plan differs from its managed registration")
    return plan


def managed_retry_selector(
    repository: AuthorityRepository, plan: GeminiRetryPlanV1
) -> tuple[str, ...] | None:
    selector = plan.submitted_selector
    if selector is None:
        return None
    if repository.get_registered_artifact(plan.run_id, selector.sha256) != selector:
        raise IntegrityError("Gemini retry lost its registered selector")
    with repository.open_retained_artifact(
        plan.run_id, selector, max_bytes=selector.byte_length
    ) as reader:
        # Original request UIDs are fixed-size canonical identifiers.
        out = tuple(line.decode("utf-8").rstrip("\n") for line in reader)
    if len(out) != plan.member_count or len(set(out)) != len(out):
        raise IntegrityError(
            "Gemini retry selector differs from its registered membership"
        )
    return out
