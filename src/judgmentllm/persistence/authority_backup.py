"""Create and verify detached copies of a checked active catalog."""

from __future__ import annotations

import hashlib
import sqlite3
import tempfile
from collections.abc import Iterator
from contextlib import closing
from itertools import zip_longest
from pathlib import Path
from time import monotonic
from typing import Annotated, Literal

from pydantic import Field

from judgmentllm.persistence._authority_io import require_separate_output
from judgmentllm.persistence.artifacts import ArtifactStore, open_regular_file
from judgmentllm.persistence.authority import ManagedCatalog
from judgmentllm.persistence.authority_content import copy_verified
from judgmentllm.persistence.hashing import bytes_digest, canonical_bytes
from judgmentllm.persistence.models import (
    SHA256,
    ArtifactIdentity,
    ExecutionModel,
    IntegrityError,
    PersistenceError,
)
from judgmentllm.persistence.schema import verify_authority_schema
from judgmentllm.storage import storage_write

_BLOCK = 1024**2
_RECEIPT_LIMIT = 4096
_RECEIPT_NAME = "backup.json"
_SQLITE_MEDIA = "application/vnd.sqlite3"
_SNAPSHOT_ROWS = (
    ("results", "result_seq"),
    ("attempts", "run_id,attempt_id"),
    ("attempt_tasks", "run_id,attempt_id,position"),
    ("submissions", "run_id,submission_id"),
    ("observations", "run_id,observation_id"),
    ("batch_members", "run_id,batch_uid,position"),
    ("batch_operations", "run_id,instance_id"),
    ("batch_facts", "fact_seq"),
    ("batch_member_receipts", "run_id,attempt_id"),
    ("usage_revisions", "revision_seq"),
    ("authority_cuts", "run_id,cut_id"),
    ("authority_references", "run_id,relative_name"),
)


class AuthorityBackupV1(ExecutionModel):
    backup_version: Literal[1] = 1
    database: ArtifactIdentity
    run_count: Annotated[int, Field(ge=0)]
    retained_objects: Annotated[int, Field(ge=0)]
    retained_bytes: Annotated[int, Field(ge=0)]


class AuthorityBackupReport(ExecutionModel):
    receipt_sha256: SHA256
    backup: AuthorityBackupV1


def _database_inventory(database: Path) -> tuple[int, int, int]:
    # Only detached private copies reach this factory. The active database
    # always opens through ManagedCatalog, even for the backup source.
    try:
        with closing(
            sqlite3.connect(f"{database.as_uri()}?mode=ro&immutable=1", uri=True)
        ) as connection:
            connection.execute("PRAGMA trusted_schema=OFF")
            if connection.execute("PRAGMA journal_mode").fetchone() != ("delete",):
                raise IntegrityError("Detached backup requires a single SQLite file.")
            verify_authority_schema(connection)
            if (
                connection.execute("PRAGMA integrity_check").fetchall() != [("ok",)]
                or connection.execute("PRAGMA foreign_key_check").fetchone() is not None
            ):
                raise IntegrityError("Detached backup failed SQLite integrity checks.")
            (runs,) = connection.execute("SELECT count(*) FROM runs").fetchone()
            count = size = 0
            for digest, length in connection.execute(
                "SELECT sha256,byte_length FROM authority_objects"
            ):
                copy_verified(
                    connection,
                    ArtifactIdentity(
                        sha256=digest,
                        byte_length=length,
                        relative_path=f"objects/{digest[:2]}/{digest}",
                    ),
                    None,
                    max_bytes=length,
                )
                count += 1
                size += length
            return runs, count, size
    except sqlite3.Error as exc:
        raise IntegrityError("Detached backup database could not be verified.") from exc


def _copy_snapshot(catalog: ManagedCatalog, target: Path) -> None:
    busy_since: float | None = None

    def progress(status: int, _remaining: int, _total: int) -> None:
        nonlocal busy_since
        if status in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED}:
            current = monotonic()
            busy_since = current if busy_since is None else busy_since
            if current - busy_since > 10:
                raise PersistenceError(
                    "Managed backup is waiting for a locked database."
                )
        else:
            busy_since = None

    with closing(sqlite3.connect(target)) as destination:
        with catalog.snapshot() as source:
            (pages,) = source.execute("PRAGMA page_count").fetchone()
            (page_size,) = source.execute("PRAGMA page_size").fetchone()
            with storage_write(
                "copying the managed catalog",
                target.parent,
                required_bytes=pages * page_size,
            ):
                source.backup(destination, pages=256, progress=progress, sleep=0.05)
            for table, order in _SNAPSHOT_ROWS:
                query = f"SELECT * FROM {table} ORDER BY {order}"
                original = map(tuple, source.execute(query))
                copied = map(tuple, destination.execute(query))
                if any(left != right for left, right in zip_longest(original, copied)):
                    raise IntegrityError(
                        f"Detached backup differs from its pinned snapshot in {table}."
                    )
        if destination.execute("PRAGMA journal_mode=DELETE").fetchone() != ("delete",):
            raise IntegrityError("Detached backup could not close its SQLite journal.")


def _blocks(path: Path, length: int) -> Iterator[bytes]:
    with open_regular_file(path, byte_length=length) as stream:
        while block := stream.read(_BLOCK):
            yield block


def create_verified_backup(
    catalog: ManagedCatalog, destination: Path
) -> AuthorityBackupReport:
    """Copy a consistent checked snapshot and seal it only after verification."""
    require_separate_output(catalog.root, destination)
    with (
        storage_write("staging the managed backup", catalog.root.parent),
        tempfile.TemporaryDirectory(prefix=".backup-", dir=catalog.root.parent) as root,
    ):
        database = Path(root) / "backup.sqlite3"
        _copy_snapshot(catalog, database)
        count, retained_objects, retained_bytes = _database_inventory(database)
        length = database.stat().st_size
        with open_regular_file(database, byte_length=length) as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        identity = ArtifactIdentity(
            sha256=digest,
            byte_length=length,
            media_type=_SQLITE_MEDIA,
            relative_path=f"objects/{digest[:2]}/{digest}",
        )
        with storage_write("publishing the managed backup", destination):
            output = ArtifactStore(destination, bounded_reads=True)
            output.put_expected_stream(
                _blocks(database, length),
                identity,
                phase="publishing the managed backup",
            )
            receipt = AuthorityBackupV1(
                database=identity,
                run_count=count,
                retained_objects=retained_objects,
                retained_bytes=retained_bytes,
            )
            reference = output.put(canonical_bytes(receipt), "application/json")
            output.publish_reference(reference, _RECEIPT_NAME)
    return AuthorityBackupReport(receipt_sha256=reference.sha256, backup=receipt)


def verify_detached_backup(
    destination: Path, receipt_sha256: SHA256
) -> AuthorityBackupReport:
    """Verify a pinned backup without opening any active store."""
    output = ArtifactStore(destination, create=False, bounded_reads=True)
    raw = output.read_reference(_RECEIPT_NAME, max_bytes=_RECEIPT_LIMIT)
    if bytes_digest(raw) != receipt_sha256:
        raise IntegrityError("Detached backup differs from the pinned receipt.")
    receipt = AuthorityBackupV1.model_validate_json(raw)
    artifact = receipt.database
    if (
        canonical_bytes(receipt) != raw
        or artifact.media_type != _SQLITE_MEDIA
        or artifact.relative_path != f"objects/{artifact.sha256[:2]}/{artifact.sha256}"
    ):
        raise IntegrityError("Detached backup metadata is invalid.")
    assert artifact.relative_path is not None
    with (
        storage_write(
            "verifying the detached backup",
            Path(tempfile.gettempdir()),
            required_bytes=artifact.byte_length,
        ),
        tempfile.TemporaryDirectory(prefix="judgmentllm-backup-") as root,
    ):
        private = Path(root) / "backup.sqlite3"
        digest = hashlib.sha256()
        length = 0
        with private.open("xb") as stream:
            for block in _blocks(
                output.reference_path(artifact.relative_path), artifact.byte_length
            ):
                length += len(block)
                if length > artifact.byte_length:
                    raise IntegrityError(
                        "Detached backup exceeds its committed length."
                    )
                digest.update(block)
                stream.write(block)
        if length != artifact.byte_length or digest.hexdigest() != artifact.sha256:
            raise IntegrityError("Detached backup differs from its committed database.")
        if _database_inventory(private) != (
            receipt.run_count,
            receipt.retained_objects,
            receipt.retained_bytes,
        ):
            raise IntegrityError("Detached backup inventory differs from its receipt.")
    return AuthorityBackupReport(receipt_sha256=receipt_sha256, backup=receipt)
