"""Owned append-only native batch metadata and immutable receipt publication."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Literal, TypeVar

from judgmentllm.batch_models import (
    GEMINI_BATCH_EXECUTION,
    GEMINI_BATCH_PREPARATION,
    VERTEX_BATCH_EXECUTION,
    BatchDetailV1,
    BatchOperationIntentV1,
    BatchShardV1,
    BatchStopV1,
    ManagedBatchCancellationV1,
)
from judgmentllm.evidence._base import EvidenceModel
from judgmentllm.persistence.artifacts import ArtifactStore, open_regular_file
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import (
    ArtifactIdentity,
    ArtifactIntegrityError,
    IntegrityError,
    NotFoundError,
    SubmissionRecord,
)
from judgmentllm.persistence.repository import Repository

T = TypeVar("T", bound=EvidenceModel)


def require_storage(repository: Repository) -> None:
    if not repository.native_batch_supported:
        raise IntegrityError("native batch requires a fresh schema-4 store")


def put(
    repository: Repository,
    run_id: str,
    model: EvidenceModel,
    *,
    reference: str | None = None,
) -> ArtifactIdentity:
    """Only already authorized typed facts reach this boundary."""
    model = type(model).model_validate_json(canonical_bytes(model))
    if repository.managed_authority:
        with repository.transaction():
            store = repository.receipt_store(run_id)
            identity = store.put(canonical_bytes(model), "application/json")
            if reference is not None:
                store.publish_reference(identity, reference)
            return identity
    store = ArtifactStore(repository.run_directory(run_id), create=False)
    identity = store.put(canonical_bytes(model), "application/json")
    if reference is not None:
        store.publish_reference(identity, reference)
    return identity


def register(repository: Repository, run_id: str, identity: ArtifactIdentity) -> None:
    try:
        old = repository.get_artifact(run_id, identity.sha256)
    except NotFoundError:
        repository.register_artifact(run_id, identity)
    else:
        # A permitted export/body may share source bytes with another media
        # type; its publication never rewrites the original artifact metadata.
        if old.byte_length != identity.byte_length:
            raise IntegrityError("batch artifact registration conflicts")


def record_operation_intent(
    repository: Repository,
    intent: BatchOperationIntentV1,
    metadata: ArtifactIdentity,
    body: ArtifactIdentity,
    *,
    owner_token: str,
    bind: Callable[[BatchOperationIntentV1], None],
) -> None:
    """Persist the sender journal and its route-specific bindings together."""
    run_id = intent.run_id
    raw = canonical_bytes(intent)
    if (
        intent.owner_token != owner_token
        or intent.instance_id
        != semantic_digest(
            "batch-operation-instance-v1", [intent.logical_id, intent.sequence]
        )
        or intent.manifest_sha256 != repository.get_manifest(run_id).artifact.sha256
        or (metadata.sha256, metadata.byte_length) != (bytes_digest(raw), len(raw))
        or body.sha256 != intent.payload_sha256
    ):
        raise IntegrityError("Batch operation intent differs from its committed work.")
    with repository.execution_transaction(run_id, owner_token):
        register(repository, run_id, metadata)
        register(repository, run_id, body)
        repository.connection.execute(
            "INSERT INTO batch_operations VALUES (?,?,?,?,?,?,?,?)",
            (
                run_id,
                intent.logical_id,
                intent.instance_id,
                intent.sequence,
                intent.kind,
                intent.shard_id,
                metadata.sha256,
                raw.decode(),
            ),
        )
        if intent.kind == "create":
            repository._insert(  # pyright: ignore[reportPrivateUsage]
                "submissions",
                SubmissionRecord(
                    run_id=run_id,
                    submission_id=intent.instance_id,
                    correlation_id=intent.instance_id,
                    payload_sha256=intent.payload_sha256,
                    batch_uid=intent.shard_id,
                ),
            )
            repository.transition(
                "submission", run_id, intent.instance_id, "submitting"
            )
        bind(intent)


BATCH_METADATA_MAX_BYTES = 4_194_304


def read_registered_metadata(repository: Repository, run_id: str, digest: str) -> bytes:
    """Read a retained Batch record through the guarded metadata boundary."""
    if repository.managed_authority:
        return repository.read_retained_artifact(
            run_id,
            repository.get_registered_artifact(run_id, digest),
            max_bytes=BATCH_METADATA_MAX_BYTES,
        )
    store = ArtifactStore(
        repository.run_directory(run_id), create=False, bounded_reads=True
    )
    return store.read(
        repository.get_registered_artifact(run_id, digest),
        max_bytes=BATCH_METADATA_MAX_BYTES,
    )


def read_reference(
    repository: Repository,
    run_id: str,
    reference: str,
    model: type[T],
    *,
    registered: bool = False,
    bounded_reads: bool = False,
) -> T | None:
    if repository.managed_authority:
        store = repository.receipt_store(run_id)
        try:
            raw = store.read_reference(reference, max_bytes=BATCH_METADATA_MAX_BYTES)
        except FileNotFoundError:
            return None
    else:
        bounded = registered or bounded_reads
        store = legacy_store = ArtifactStore(
            repository.run_directory(run_id), create=False, bounded_reads=bounded
        )
        path = legacy_store.reference_path(reference)
        if not path.exists():
            return None
        if path.is_symlink():
            raise IntegrityError("batch receipt reference is invalid")
        with (
            open_regular_file(path, max_bytes=BATCH_METADATA_MAX_BYTES)
            if bounded
            else path.open("rb")
        ) as stream:
            raw = stream.read(BATCH_METADATA_MAX_BYTES + 1)
    if len(raw) > BATCH_METADATA_MAX_BYTES:
        raise IntegrityError("batch metadata receipt exceeds its bound")
    digest = bytes_digest(raw)
    identity = ArtifactIdentity(
        sha256=digest,
        byte_length=len(raw),
        media_type="application/json",
        relative_path=f"objects/{digest[:2]}/{digest}",
    )
    if registered:
        try:
            commitment = repository.get_registered_artifact(run_id, digest)
        except NotFoundError:
            raise IntegrityError(
                "batch metadata reference has no registration"
            ) from None
        if (commitment.byte_length, commitment.relative_path) != (
            identity.byte_length,
            identity.relative_path,
        ):
            raise IntegrityError(
                "batch metadata reference differs from its registration"
            )
        if not repository.managed_authority:
            store.verify(commitment)
    value = model.model_validate_json(raw)
    if canonical_bytes(value) != raw:
        raise IntegrityError("batch receipt encoding conflicts")
    if not registered and not repository.managed_authority:
        store.verify(identity)
    return value


def fact(
    repository: Repository,
    run_id: str,
    token: str,
    kind: str,
    entity: str,
    model: EvidenceModel,
    *,
    reference: str | None = None,
    settle: Callable[[], None] | None = None,
) -> str:
    if settle is not None:
        settle()
    artifact = (
        None
        if repository.managed_authority
        else put(repository, run_id, model, reference=reference)
    )
    with repository.execution_transaction(run_id, token):
        if artifact is None:
            artifact = put(repository, run_id, model, reference=reference)
        if settle is not None:
            settle()
        register(repository, run_id, artifact)
        if (
            repository.connection.execute(
                "SELECT 1 FROM batch_facts WHERE run_id=? AND kind=? AND entity_id=? AND receipt_sha256=?",
                (run_id, kind, entity, artifact.sha256),
            ).fetchone()
            is None
        ):
            if settle is not None:
                settle()
            repository.connection.execute(
                "INSERT INTO batch_facts(run_id,kind,entity_id,receipt_sha256,record_json) VALUES (?,?,?,?,?)",
                (
                    run_id,
                    kind,
                    entity,
                    artifact.sha256,
                    canonical_bytes(model).decode(),
                ),
            )
    return artifact.sha256


def latest(
    repository: Repository,
    run_id: str,
    kind: str,
    entity: str,
    model: type[T],
    *,
    require_retained: bool = False,
    bounded_reads: bool = False,
    through_fact: int | None = None,
) -> T | None:
    bound = " AND fact_seq<=?" if through_fact is not None else ""
    parameters = (run_id, kind, entity)
    row = repository.connection.execute(
        "SELECT record_json,receipt_sha256 FROM batch_facts WHERE run_id=? AND kind=? AND entity_id=?"
        + bound
        + " ORDER BY fact_seq DESC LIMIT 1",
        (*parameters, through_fact) if through_fact is not None else parameters,
    ).fetchone()
    if row is None:
        return None
    result = model.model_validate_json(row[0])
    raw = canonical_bytes(result)
    if bytes_digest(raw) != row[1]:
        raise IntegrityError("batch fact identity conflicts")
    identity = repository.get_registered_artifact(run_id, row[1])
    if bounded_reads and identity.byte_length != len(raw):
        raise IntegrityError("batch fact length conflicts")
    if identity.relative_path is not None:
        if bounded_reads and identity.byte_length > BATCH_METADATA_MAX_BYTES:
            raise ArtifactIntegrityError("retained input exceeds its byte limit")
        if repository.managed_authority:
            if (
                repository.read_retained_artifact(
                    run_id, identity, max_bytes=BATCH_METADATA_MAX_BYTES
                )
                != raw
            ):
                raise IntegrityError("batch fact differs from its retained receipt")
        else:
            store = ArtifactStore(
                repository.run_directory(run_id),
                create=False,
                bounded_reads=bounded_reads,
            )
            store.verify(identity)
    elif require_retained:
        raise IntegrityError("batch fact requires a retained artifact")
    return result


def stopped(repository: Repository, run_id: str, kind: str = "stop") -> bool:
    return (
        repository.connection.execute(
            "SELECT 1 FROM batch_facts WHERE run_id=? AND kind=? LIMIT 1",
            (run_id, kind),
        ).fetchone()
        is not None
    )


def checked_local_no_forward(
    repository: Repository, run_id: str, operation_id: str
) -> bool:
    """Find the owner's committed refusal at the managed Batch forward guard."""
    return (
        repository.managed_authority
        and repository.connection.execute(
            "SELECT 1 FROM events WHERE run_id=? AND entity_kind='submission' AND entity_id=? "
            "AND kind='transition' AND new_state='local_forward_not_started' LIMIT 1",
            (run_id, operation_id),
        ).fetchone()
        is not None
    )


def rows(
    repository: Repository,
    table: str,
    run_id: str,
    model: type[T],
    *,
    accepted_only: bool = False,
    after: int = -1,
    through: int | None = None,
    bounded_reads: bool = False,
    artifacts: ArtifactStore | None = None,
) -> Iterator[T]:
    # Callers choose a static table; keyset pages never retain the run product.
    columns = {"batch_preparations": "ordinal", "batch_prepared_members": "position"}
    column = columns[table]
    accepted = (
        " AND EXISTS(SELECT 1 FROM submissions s WHERE s.run_id=p.run_id "
        "AND s.batch_uid=p.shard_id AND s.certainty='accepted')"
        if accepted_only
        else ""
    )
    upper = f" AND p.{column}<=?" if through is not None else ""
    while True:
        page = repository.connection.execute(
            f"SELECT p.{column},p.record_json,p.receipt_sha256,p.shard_id "
            f"FROM {table} p WHERE p.run_id=? AND p.{column}>?{upper}{accepted} "
            f"ORDER BY p.{column} LIMIT 128",
            (run_id, after, through) if through is not None else (run_id, after),
        ).fetchall()
        if not page:
            return
        for row in page:
            result = model.model_validate_json(row[1])
            raw = canonical_bytes(result)
            if bytes_digest(raw) != row[2]:
                raise IntegrityError("batch preparation receipt conflicts")
            if isinstance(result, BatchShardV1) and (
                result.shard_id,
                result.ordinal,
            ) != (row["shard_id"], row["ordinal"]):
                raise IntegrityError("Batch shard index differs from its receipt")
            identity = repository.get_registered_artifact(run_id, row[2])
            if repository.managed_authority:
                if (
                    repository.read_retained_artifact(
                        run_id, identity, max_bytes=BATCH_METADATA_MAX_BYTES
                    )
                    != raw
                ):
                    raise IntegrityError(
                        "batch preparation differs from its retained receipt"
                    )
            else:
                store = artifacts or ArtifactStore(
                    repository.run_directory(run_id),
                    create=False,
                    bounded_reads=bounded_reads,
                )
                if store.verify(identity) is None and bounded_reads:
                    raise IntegrityError("batch preparation receipt must be retained")
            yield result
        after = int(page[-1][0])


def record_stop(
    repository: Repository, run_id: str, token: str | None, *, remote: bool
) -> None:
    """Record the checked stop in the original authority scope."""
    if token is None and (not repository.managed_authority or remote):
        raise IntegrityError("External stop requires managed local authority.")
    command = BatchStopV1(run_id=run_id, kind="cancel_all" if remote else "stop")
    reference = f"batch/{command.kind}.json"
    artifact = (
        None
        if repository.managed_authority
        else put(repository, run_id, command, reference=reference)
    )
    scope = (
        repository.transaction()
        if token is None
        else repository.execution_transaction(run_id, token)
    )
    with scope:
        if artifact is None:
            artifact = put(repository, run_id, command, reference=reference)
        register(repository, run_id, artifact)
        if token is None:
            if not stopped(repository, run_id):
                repository.connection.execute(
                    "INSERT INTO batch_facts(run_id,kind,entity_id,receipt_sha256,record_json) "
                    "VALUES (?,'stop',?,?,?)",
                    (
                        run_id,
                        run_id,
                        artifact.sha256,
                        canonical_bytes(command).decode(),
                    ),
                )
        else:
            if remote:
                fact(repository, run_id, token, "cancel_all", run_id, command)
            fact(
                repository,
                run_id,
                token,
                "stop",
                run_id,
                BatchStopV1(run_id=run_id, kind="stop"),
            )
        if repository.get_run(run_id).state not in ("completed", "cancelled"):
            repository.transition("run", run_id, run_id, "cancelled")


def restore_stops(repository: Repository, run_id: str, token: str) -> None:
    for kind in ("cancel_all", "stop"):
        command = read_reference(repository, run_id, f"batch/{kind}.json", BatchStopV1)
        if command is not None:
            if command.run_id != run_id or command.kind != kind:
                raise IntegrityError("batch stop reference conflicts with its run")
            record_stop(repository, run_id, token, remote=kind == "cancel_all")


def detail(
    repository: Repository,
    run_id: str,
    shard_count: int,
    *,
    gemini_file_version: Literal[1, 2, 3] = 1,
    report_accepted_collection: bool = False,
) -> BatchDetailV1:
    connection = repository.connection
    shard_count = int(
        connection.execute(
            "SELECT count(*) FROM batch_preparations WHERE run_id=?", (run_id,)
        ).fetchone()[0]
    )
    accepted = int(
        connection.execute(
            "SELECT count(*) FROM submissions WHERE run_id=? AND batch_uid IS NOT NULL AND certainty='accepted'",
            (run_id,),
        ).fetchone()[0]
    )
    unresolved = int(
        connection.execute(
            "SELECT count(*) FROM batch_operations o WHERE o.run_id=? AND NOT EXISTS(SELECT 1 FROM batch_facts f WHERE f.run_id=o.run_id AND f.kind='operation' AND f.entity_id=o.instance_id)",
            (run_id,),
        ).fetchone()[0]
    )
    missing = int(
        connection.execute(
            "SELECT count(*) FROM (SELECT attempt_id FROM attempts WHERE run_id=? "
            "EXCEPT SELECT attempt_id FROM results WHERE run_id=?)",
            (run_id, run_id),
        ).fetchone()[0]
    )
    conflicts = int(
        connection.execute(
            "SELECT count(*) FROM batch_facts WHERE run_id=? AND kind='conflict'",
            (run_id,),
        ).fetchone()[0]
    )
    unread_sources = bool(
        connection.execute(
            "SELECT EXISTS(SELECT 1 FROM submissions s LEFT JOIN ("
            "SELECT json_extract(f.record_json,'$.submission_id') submission_id,count(*) sources "
            "FROM batch_facts f WHERE f.run_id=? AND f.kind='cursor' "
            "AND json_extract(f.record_json,'$.exhausted')=1 AND NOT EXISTS(SELECT 1 FROM batch_facts n "
            "WHERE n.run_id=f.run_id AND n.kind=f.kind AND n.entity_id=f.entity_id AND n.fact_seq>f.fact_seq) "
            "GROUP BY submission_id) e ON e.submission_id=s.submission_id "
            "WHERE s.run_id=? AND s.batch_uid IS NOT NULL AND s.certainty='accepted' AND coalesce(e.sources,0)<2)",
            (run_id, run_id),
        ).fetchone()[0]
    )
    context = connection.execute(
        "SELECT json_extract(context_json,'$.protocol') FROM batch_runs WHERE run_id=?",
        (run_id,),
    ).fetchone()
    protocol = context[0] if context is not None else None
    if protocol == "openai-native-batch-v1":
        from judgmentllm.execution.openai_batch import (
            collection_summary,
            ready_sources,
            source_done,
        )

        ready = list(ready_sources(repository, run_id))
        unread_sources = len(ready) < 2 * accepted or any(
            not source_done(repository, run_id, source) for source in ready
        )
        collection = collection_summary(repository, run_id)
        unread_sources |= bool(collection.failed_sources or collection.prelude_failed)
    elif protocol == "anthropic-native-batch-v1":
        from judgmentllm.execution.anthropic_batch import collection_summary

        ready_count = connection.execute(
            "SELECT count(*) FROM batch_facts WHERE run_id=? AND kind='cursor' AND entity_id LIKE 'anthropic-ready:%'",
            (run_id,),
        ).fetchone()[0]
        collection = collection_summary(repository, run_id)
        unread_sources = ready_count < accepted or bool(
            collection.pending_sources or collection.failed_sources
        )
    elif protocol == GEMINI_BATCH_EXECUTION:
        from judgmentllm.execution.gemini_batch import collection_summary

        collection = collection_summary(
            repository, run_id, file_version=gemini_file_version
        )
        unread_sources = bool(collection.pending_sources or collection.failed_sources)
    elif protocol == VERTEX_BATCH_EXECUTION:
        from judgmentllm.execution.vertex_batch import collection_summary

        collection = collection_summary(repository, run_id)
        unread_sources = bool(collection.pending_sources or collection.failed_sources)
    local_stop = stopped(repository, run_id)
    stopped_before_forward = 0
    if local_stop and repository.managed_authority:
        stopped_before_forward = int(
            connection.execute(
                "SELECT count(*) FROM batch_operations o WHERE o.run_id=? AND EXISTS "
                "(SELECT 1 FROM events e WHERE e.run_id=o.run_id AND e.entity_kind='submission' "
                "AND e.entity_id=o.instance_id AND e.new_state='local_forward_not_started')",
                (run_id,),
            ).fetchone()[0]
        )
        unresolved -= stopped_before_forward
    cancellation = None
    if (
        repository.managed_authority
        and connection.execute(
            "SELECT 1 FROM batch_facts WHERE run_id=? AND kind='cursor' "
            "AND entity_id LIKE 'managed-cancel-snapshot:%' LIMIT 1",
            (run_id,),
        ).fetchone()
        is not None
    ):
        requested, acknowledged, terminal = connection.execute(
            """
            SELECT
                count(DISTINCT CASE WHEN entity_id LIKE 'managed-cancel-intent:%' THEN entity_id END),
                count(DISTINCT CASE WHEN entity_id LIKE 'managed-cancel-receipt:%' THEN entity_id END),
                count(DISTINCT CASE WHEN entity_id LIKE 'managed-cancel-terminal:%'
                    AND json_extract(record_json, '$.state') != 'running' THEN entity_id END)
            FROM batch_facts WHERE run_id=? AND kind='cursor' AND entity_id LIKE 'managed-cancel-%'
            """,
            (run_id,),
        ).fetchone()
        cancellation = ManagedBatchCancellationV1(
            requested=requested,
            acknowledged=acknowledged,
            unresolved=requested - acknowledged,
            observed_terminal_jobs=terminal,
        )
    return BatchDetailV1(
        local_stop=local_stop,
        stopped_before_forward=stopped_before_forward,
        managed_cancellation=cancellation,
        cancel_all=stopped(repository, run_id, "cancel_all"),
        jobs=shard_count,
        accepted_jobs=accepted,
        unresolved_operations=unresolved,
        missing_members=missing,
        conflicts=conflicts,
        accepted_collection_pending=unread_sources
        if report_accepted_collection
        else None,
        recovery_required=protocol != GEMINI_BATCH_PREPARATION
        and bool(unresolved or missing or conflicts or unread_sources),
    )
