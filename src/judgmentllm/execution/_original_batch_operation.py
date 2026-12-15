"""Check the durable journal before a reserved original operation can be sent."""

from typing import Literal

from judgmentllm.batch_models import BatchOperationIntentV1, BatchShardV1
from judgmentllm.execution.native_batch import BatchSession
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import IntegrityError


def operation_is_unsent(
    session: BatchSession,
    shard: BatchShardV1,
    *,
    kind: Literal["upload", "create"],
    remote_id: str | None,
    payload_sha256: str,
    diagnostic_kind: str,
    diagnostic_entities: str,
    diagnostic_binding: str = "$.binding_id",
) -> bool:
    """Check the original operation, including evidence outside its SQL row."""
    repository, run_id = session.repository, session.run_id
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

    # The intent is deterministic for each recorded owner. Check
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
        "(kind=? AND entity_id LIKE ? "
        "AND json_extract(record_json,?)=?)) LIMIT 1",
        (
            run_id,
            instance,
            diagnostic_kind,
            diagnostic_entities,
            diagnostic_binding,
            instance,
        ),
    ).fetchone():
        return False
    if session.store.reference_path(session.receipt_reference(instance)).exists():
        raise IntegrityError("Batch has a receipt without its operation intent")
    return True
