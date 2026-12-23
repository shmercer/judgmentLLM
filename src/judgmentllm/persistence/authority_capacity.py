"""Capacity admission shared by execution routes using managed authority."""

from __future__ import annotations

import sqlite3
from typing import Literal

from judgmentllm.persistence.authority import AuthorityBackpressure, ManagedCatalog
from judgmentllm.persistence.hashing import semantic_digest
from judgmentllm.persistence.models import ExecutionModel, IntegrityError
from judgmentllm.storage import available_storage

RECOVERY_OWNER_CHARGE = 128 * 1024
RECOVERY_OWNER_CAPACITY = 2 * RECOVERY_OWNER_CHARGE


class AuthorityStorageReport(ExecutionModel):
    storage_report_version: Literal[1] = 1
    database_bytes: int
    wal_bytes: int
    database_freelist_bytes: int
    volume_free_bytes: int | None
    retained_objects: int
    retained_object_bytes: int
    unsealed_stages: int
    unsealed_chunk_bytes: int
    reserved_bytes: int


def inspect_authority_storage(catalog: ManagedCatalog) -> AuthorityStorageReport:
    """Measure retained and staged data without changing checkpoint or retention state."""
    with catalog.snapshot_session() as session:
        connection = session.connection
        database_bytes, wal_bytes = session.storage_file_lengths()
        (page_size,) = connection.execute("PRAGMA page_size").fetchone()
        (free_pages,) = connection.execute("PRAGMA freelist_count").fetchone()
        retained_count, retained_bytes = connection.execute(
            "SELECT count(*),coalesce(sum(byte_length),0) FROM authority_objects"
        ).fetchone()
        (stages,) = connection.execute(
            "SELECT count(*) FROM authority_content_stages WHERE sealed_sha256 IS NULL"
        ).fetchone()
        (staged_bytes,) = connection.execute(
            "SELECT coalesce(sum(length(c.body)),0) "
            "FROM authority_content_stages AS s JOIN authority_content_chunks AS c "
            "ON c.stage_id=s.stage_id WHERE s.sealed_sha256 IS NULL"
        ).fetchone()
        (reserved,) = connection.execute(
            "SELECT coalesce(sum(remaining),0) FROM authority_reservations WHERE remaining>0"
        ).fetchone()
    return AuthorityStorageReport(
        database_bytes=database_bytes,
        wal_bytes=wal_bytes,
        database_freelist_bytes=page_size * free_pages,
        volume_free_bytes=available_storage(catalog.root),
        retained_objects=retained_count,
        retained_object_bytes=retained_bytes,
        unsealed_stages=stages,
        unsealed_chunk_bytes=staged_bytes,
        reserved_bytes=reserved,
    )


def recovery_reservation_id(operation_id: str) -> str:
    """Keep control-write headroom distinct from retained evidence bytes."""
    return "recovery-owner/" + semantic_digest(
        "managed-recovery-owner-v1", operation_id
    )


def reserve_evidence_capacity(
    database: sqlite3.Connection,
    run_id: str,
    operation_id: str,
    *,
    byte_limit: int,
    admission_limit: int,
    recovery_ownership: bool = False,
) -> None:
    """Reserve capacity in the same checked transaction as a new send intent.

    This ledger bounds charged evidence and preserves checked recovery writes.
    It does not reserve filesystem space. The checked intent transaction itself
    must succeed before the caller can issue a send permit.
    """
    if not database.in_transaction:
        raise IntegrityError(
            "Evidence capacity must be reserved with its submission intent."
        )
    if (
        type(byte_limit) is not int
        or type(admission_limit) is not int
        or not 0 < byte_limit <= admission_limit <= 2**63 - 1
    ):
        raise ValueError("Evidence capacity requires bounded integer storage limits.")
    requested = [(operation_id, byte_limit)]
    if recovery_ownership:
        requested.append(
            (recovery_reservation_id(operation_id), RECOVERY_OWNER_CAPACITY)
        )
    needed: list[tuple[str, int]] = []
    for key, size in requested:
        prior = database.execute(
            "SELECT byte_limit FROM authority_reservations WHERE run_id=? AND operation_id=?",
            (run_id, key),
        ).fetchone()
        if prior is None:
            needed.append((key, size))
        elif prior[0] != size:
            raise IntegrityError(
                "Existing operation has a different evidence reservation."
            )
    if not needed:
        return
    added = sum(size for _, size in needed)
    outstanding = database.execute(
        "SELECT coalesce(sum(remaining), 0) FROM authority_reservations WHERE remaining>0"
    ).fetchone()[0]
    if outstanding + added > admission_limit:
        raise AuthorityBackpressure(
            "Local run storage is holding new submissions to preserve space for "
            "accepted evidence. Recover or settle outstanding operations in "
            "the original store before admitting more work."
        )
    database.executemany(
        "INSERT INTO authority_reservations VALUES (?,?,?,?)",
        ((run_id, key, size, size) for key, size in needed),
    )


def release_evidence_capacity(
    database: sqlite3.Connection, run_id: str, operation_id: str
) -> None:
    """Release the remainder alongside the caller's verified terminal disposition."""
    if not database.in_transaction:
        raise IntegrityError(
            "Evidence capacity must be released with its terminal disposition."
        )
    database.execute(
        "UPDATE authority_reservations SET remaining=0 WHERE run_id=? AND operation_id=?",
        (run_id, operation_id),
    )
