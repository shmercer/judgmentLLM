"""Bounded, immutable content for the managed authority catalog."""

from __future__ import annotations

import hashlib
import io
import os
import sqlite3
import uuid
from collections.abc import Callable, Iterable, Iterator
from contextlib import nullcontext
from dataclasses import dataclass
from io import BytesIO
from itertools import chain, islice
from typing import TYPE_CHECKING, BinaryIO, cast

from judgmentllm.persistence.authority import (
    ManagedCatalog,
    ManagedSession,
    ReservedEvidence,
)
from judgmentllm.persistence.hashing import semantic_digest
from judgmentllm.persistence.models import ArtifactIdentity, ArtifactIntegrityError

if TYPE_CHECKING:
    from typing_extensions import Buffer

CONTENT_CHUNK_BYTES = 256 * 1024
_CHUNKS_PER_COMMIT = 8
_METADATA_BOUND = 4 * 1024**2


@dataclass(frozen=True)
class ReservedCapture:
    """One immutable retained component of an already admitted operation."""

    run_id: str
    operation_id: str
    component: str

    @property
    def stage_id(self) -> str:
        return semantic_digest(
            "managed-capture-v1", [self.run_id, self.operation_id, self.component]
        )

    def debit(self, kind: str, value: object, size: int) -> ReservedEvidence:
        return ReservedEvidence(
            self.run_id,
            self.operation_id,
            semantic_digest("managed-capture-charge-v1", [self.stage_id, kind, value]),
            size,
        )


def _chunked(pieces: Iterable[bytes]) -> Iterator[bytes]:
    pending = bytearray()
    for piece in pieces:
        if type(piece) is not bytes:
            raise TypeError("Managed content requires exact bytes.")
        view = memoryview(piece)
        while view:
            take = min(len(view), CONTENT_CHUNK_BYTES - len(pending))
            pending.extend(view[:take])
            view = view[take:]
            if len(pending) == CONTENT_CHUNK_BYTES:
                yield bytes(pending)
                pending.clear()
    if pending:
        yield bytes(pending)


def _verified_identity(identity: ArtifactIdentity) -> ArtifactIdentity:
    checked = ArtifactIdentity.model_validate_json(identity.model_dump_json())
    if checked.relative_path != f"objects/{checked.sha256[:2]}/{checked.sha256}":
        raise ArtifactIntegrityError(
            "Managed content requires a canonical retained identity."
        )
    return checked


class ManagedContent:
    """Place approved retained bytes in the catalog before authority references them."""

    def __init__(self, scope: ManagedCatalog | ManagedSession) -> None:
        self._scope = scope

    def put_stream(
        self,
        chunks: Iterable[bytes],
        media_type: str,
        *,
        max_bytes: int,
        expected_sha256: str | None = None,
        expected_length: int | None = None,
        reserved: ReservedCapture | None = None,
    ) -> ArtifactIdentity:
        """Stage local approved bytes in batches, then seal their exact identity.

        Only a sealed object's digest can bind a reference. Incomplete staging
        does not become authority. The input must not perform provider I/O.
        """
        if max_bytes < 0:
            raise ValueError("Managed content requires a nonnegative byte limit.")
        stage = uuid.uuid4().hex if reserved is None else reserved.stage_id
        self._write(
            lambda database: database.execute(
                "INSERT OR IGNORE INTO authority_content_stages(stage_id) VALUES (?)",
                (stage,),
            ),
            reserved.debit("start", media_type, 4096) if reserved is not None else None,
        )
        digest = hashlib.sha256()
        length = 0
        ordinal = 0
        pieces = _chunked(chunks)
        first = next(pieces, None)
        while first is not None:
            batch = tuple(chain((first,), islice(pieces, _CHUNKS_PER_COMMIT - 1)))
            for part in batch:
                length += len(part)
                if length > max_bytes or (
                    expected_length is not None and length > expected_length
                ):
                    raise ArtifactIntegrityError(
                        "Managed content exceeds its committed length or limit."
                    )
                digest.update(part)
            first = next(pieces, None)
            if first is None and (
                (expected_sha256 is not None and digest.hexdigest() != expected_sha256)
                or (expected_length is not None and length != expected_length)
            ):
                # An incomplete final group cannot acquire a reservation charge
                # or an ordinal that would prevent replay of the original bytes.
                raise ArtifactIntegrityError(
                    "Managed content differs from its expected identity."
                )
            charge = None
            if reserved is not None:
                lengths_and_digests = [
                    [len(part), hashlib.sha256(part).hexdigest()] for part in batch
                ]
                charge = reserved.debit(
                    "chunks",
                    [ordinal, lengths_and_digests],
                    4096 + 2 * sum(map(len, batch)),
                )
            data = [
                (stage, number, part)
                for number, part in enumerate(batch, start=ordinal)
            ]
            self._write(
                lambda database, rows=data: database.executemany(
                    "INSERT INTO authority_content_chunks VALUES (?,?,?)", rows
                ),
                charge,
            )
            ordinal += len(batch)
        exact = digest.hexdigest()
        if (expected_sha256 is not None and exact != expected_sha256) or (
            expected_length is not None and length != expected_length
        ):
            raise ArtifactIntegrityError(
                "Managed content differs from its expected identity."
            )
        result = ArtifactIdentity(
            sha256=exact,
            byte_length=length,
            media_type=media_type,
            relative_path=f"objects/{exact[:2]}/{exact}",
        )
        self._write(
            lambda database: _seal_content(
                database, stage, exact, length, preserve_stage=reserved is not None
            ),
            reserved.debit("seal", [exact, length], 4096)
            if reserved is not None
            else None,
        )
        return result

    def _write(
        self,
        operation: Callable[[sqlite3.Connection], object],
        evidence: ReservedEvidence | None,
    ) -> None:
        owned = (
            self._scope.session()
            if isinstance(self._scope, ManagedCatalog)
            else nullcontext(self._scope)
        )
        with owned as session:
            if evidence is None:
                with session.transaction() as database:
                    operation(database)
            else:

                def record(database: sqlite3.Connection) -> None:
                    operation(database)

                session.record_reserved_evidence(evidence, record)

    def copy_verified(
        self, identity: ArtifactIdentity, destination: BinaryIO, *, max_bytes: int
    ) -> None:
        """Verify a bounded copy into a private destination before publication."""
        snapshot = (
            self._scope.snapshot()
            if isinstance(self._scope, ManagedCatalog)
            else nullcontext(self._scope.connection)
        )
        with snapshot as database:
            copy_verified(database, identity, destination, max_bytes=max_bytes)

    def read(self, identity: ArtifactIdentity, *, max_bytes: int) -> bytes:
        output = BytesIO()
        self.copy_verified(identity, output, max_bytes=max_bytes)
        return output.getvalue()


def _seal_content(
    database: sqlite3.Connection,
    stage: str,
    exact: str,
    length: int,
    *,
    preserve_stage: bool,
) -> None:
    stage_row = database.execute(
        "SELECT sealed_sha256 FROM authority_content_stages WHERE stage_id=?", (stage,)
    ).fetchone()
    if stage_row is None:
        raise ArtifactIntegrityError("Managed content stage is missing.")
    if stage_row[0] is not None:
        if stage_row[0] != exact:
            raise ArtifactIntegrityError(
                "Managed capture conflicts with its sealed identity."
            )
        return
    prior = database.execute(
        "SELECT byte_length FROM authority_objects WHERE sha256=?", (exact,)
    ).fetchone()
    if prior is None:
        captured = database.execute(
            "SELECT coalesce(sum(length(body)),0) FROM authority_content_chunks WHERE stage_id=?",
            (stage,),
        ).fetchone()[0]
        if captured != length:
            raise ArtifactIntegrityError(
                "Managed content stage differs from its committed length."
            )
        database.execute(
            "INSERT INTO authority_objects VALUES (?,?,?)", (exact, length, stage)
        )
    elif prior[0] == length:
        database.execute(
            "DELETE FROM authority_content_chunks WHERE stage_id=?", (stage,)
        )
        if not preserve_stage:
            database.execute(
                "DELETE FROM authority_content_stages WHERE stage_id=?", (stage,)
            )
            return
    else:
        raise ArtifactIntegrityError(
            "Managed content digest already has a different length."
        )
    database.execute(
        "UPDATE authority_content_stages SET sealed_sha256=? WHERE stage_id=?",
        (exact, stage),
    )


def require_sealed_object(
    database: sqlite3.Connection, identity: ArtifactIdentity
) -> str:
    checked = _verified_identity(identity)
    stage = database.execute(
        "SELECT stage_id,byte_length FROM authority_objects WHERE sha256=?",
        (checked.sha256,),
    ).fetchone()
    if stage is None or stage[1] != checked.byte_length:
        raise ArtifactIntegrityError(
            "Managed content is missing or differs from its committed length."
        )
    token = stage[0]
    if not isinstance(token, str):
        raise ArtifactIntegrityError("Managed content has an invalid stage identity.")
    return token


def copy_verified(
    database: sqlite3.Connection,
    identity: ArtifactIdentity,
    destination: BinaryIO | None,
    *,
    max_bytes: int,
) -> str:
    checked = _verified_identity(identity)
    if checked.byte_length > max_bytes:
        raise ArtifactIntegrityError("Managed content exceeds its byte limit.")
    stage = require_sealed_object(database, checked)
    digest = hashlib.sha256()
    length = 0
    cursor = database.execute(
        "SELECT ordinal,body FROM authority_content_chunks WHERE stage_id=? ORDER BY ordinal",
        (stage,),
    )
    for ordinal, row in enumerate(cursor):
        index, part = row
        if (
            index != ordinal
            or type(part) is not bytes
            or len(part) != min(CONTENT_CHUNK_BYTES, checked.byte_length - length)
        ):
            raise ArtifactIntegrityError("Managed content chunk sequence changed.")
        length += len(part)
        if length > checked.byte_length:
            raise ArtifactIntegrityError(
                "Managed content exceeds its committed length."
            )
        digest.update(part)
        if destination is not None and destination.write(part) != len(part):
            raise OSError("Managed content destination performed a short write.")
    if length != checked.byte_length or digest.hexdigest() != checked.sha256:
        raise ArtifactIntegrityError("Managed content failed verification.")
    return stage


class _ChunkReader(io.RawIOBase):
    """Seek over one verified immutable object with at most one cached chunk."""

    def __init__(self, database: sqlite3.Connection, stage: str, length: int) -> None:
        self._database = database
        self._stage = stage
        self._length = length
        self._position = 0
        self._ordinal: int = -1
        self._chunk = b""
        super().__init__()

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._position

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        origins = {
            os.SEEK_SET: 0,
            os.SEEK_CUR: self._position,
            os.SEEK_END: self._length,
        }
        if whence not in origins or (position := origins[whence] + offset) < 0:
            raise ValueError("Invalid managed content offset.")
        self._position = position
        return self._position

    def readinto(self, buffer: Buffer) -> int:
        output = memoryview(buffer).cast("B")
        if self._position >= self._length or not output:
            return 0
        ordinal, offset = divmod(self._position, CONTENT_CHUNK_BYTES)
        if ordinal != self._ordinal:
            row = self._database.execute(
                "SELECT body FROM authority_content_chunks WHERE stage_id=? AND ordinal=?",
                (self._stage, ordinal),
            ).fetchone()
            if (
                row is None
                or type(row[0]) is not bytes
                or len(row[0])
                != min(
                    CONTENT_CHUNK_BYTES, self._length - ordinal * CONTENT_CHUNK_BYTES
                )
            ):
                raise ArtifactIntegrityError(
                    "Verified managed content chunk is unavailable."
                )
            self._chunk = row[0]
            self._ordinal = ordinal
        count = min(len(output), len(self._chunk) - offset)
        output[:count] = self._chunk[offset : offset + count]
        self._position += count
        return count


def bind_reference(
    database: sqlite3.Connection,
    run_id: str,
    name: str,
    artifact: ArtifactIdentity,
) -> None:
    """Bind a sealed object from the same checked transaction as its evidence."""
    ArtifactIdentity.safe_path(name)
    checked = _verified_identity(artifact)
    prior = database.execute(
        "SELECT sha256 FROM authority_references WHERE run_id=? AND relative_name=?",
        (run_id, name),
    ).fetchone()
    if prior is not None:
        if prior[0] != checked.sha256:
            raise ArtifactIntegrityError(
                "Managed reference already has a different identity."
            )
        return
    require_sealed_object(database, checked)
    database.execute(
        "INSERT INTO authority_references VALUES (?,?,?)",
        (run_id, name, checked.sha256),
    )


class ManagedReceiptStore:
    """Bounded typed receipt adapter for an already checked repository scope."""

    def __init__(self, database: sqlite3.Connection, run_id: str) -> None:
        self._database = database
        self._run_id = run_id
        self._verified: set[tuple[str, int, str]] = set()

    def put(
        self, data: bytes, media_type: str = "application/octet-stream"
    ) -> ArtifactIdentity:
        if type(data) is not bytes or len(data) > _METADATA_BOUND:
            raise ArtifactIntegrityError(
                "Managed receipt exceeds its safe metadata bound."
            )
        if not self._database.in_transaction:
            raise ArtifactIntegrityError(
                "Managed receipt requires a checked transaction."
            )
        sha256 = hashlib.sha256(data).hexdigest()
        result = ArtifactIdentity(
            sha256=sha256,
            byte_length=len(data),
            media_type=media_type,
            relative_path=f"objects/{sha256[:2]}/{sha256}",
        )
        prior = self._database.execute(
            "SELECT byte_length FROM authority_objects WHERE sha256=?", (sha256,)
        ).fetchone()
        if prior is not None:
            if prior[0] != len(data):
                raise ArtifactIntegrityError("Managed receipt identity conflicts.")
            return result
        stage = uuid.uuid4().hex
        self._database.execute(
            "INSERT INTO authority_content_stages(stage_id) VALUES (?)", (stage,)
        )
        self._database.executemany(
            "INSERT INTO authority_content_chunks VALUES (?,?,?)",
            (
                (stage, ordinal, data[offset : offset + CONTENT_CHUNK_BYTES])
                for ordinal, offset in enumerate(
                    range(0, len(data), CONTENT_CHUNK_BYTES)
                )
            ),
        )
        self._database.execute(
            "INSERT INTO authority_objects VALUES (?,?,?)", (sha256, len(data), stage)
        )
        return result

    def publish_reference(self, identity: ArtifactIdentity, relative_path: str) -> None:
        bind_reference(self._database, self._run_id, relative_path, identity)

    def read_reference(self, name: str, *, max_bytes: int) -> bytes:
        ArtifactIdentity.safe_path(name)
        row = self._database.execute(
            "SELECT o.sha256,o.byte_length FROM authority_references r "
            "JOIN authority_objects o USING(sha256) WHERE r.run_id=? AND r.relative_name=?",
            (self._run_id, name),
        ).fetchone()
        if row is None:
            raise FileNotFoundError("Managed receipt is absent.")
        digest, length = row
        if not isinstance(digest, str) or not isinstance(length, int):
            raise ArtifactIntegrityError("Managed receipt identity is invalid.")
        artifact = ArtifactIdentity(
            sha256=digest,
            byte_length=length,
            media_type="application/json",
            relative_path=f"objects/{digest[:2]}/{digest}",
        )
        return self.read(artifact, max_bytes=max_bytes)

    def read(
        self, identity: ArtifactIdentity, *, max_bytes: int | None = None
    ) -> bytes:
        output = BytesIO()
        stage = copy_verified(
            self._database,
            identity,
            output,
            max_bytes=identity.byte_length if max_bytes is None else max_bytes,
        )
        self._remember_verified((identity.sha256, identity.byte_length, stage))
        return output.getvalue()

    def open_verified(self, identity: ArtifactIdentity, *, max_bytes: int) -> BinaryIO:
        """Open a buffered immutable stream within the owning checked scope."""
        stage = copy_verified(self._database, identity, None, max_bytes=max_bytes)
        return cast(
            BinaryIO,
            io.BufferedReader(
                _ChunkReader(self._database, stage, identity.byte_length)
            ),
        )

    def verify(self, identity: ArtifactIdentity) -> None:
        if identity.relative_path is None:
            return
        stage = require_sealed_object(self._database, identity)
        key = (identity.sha256, identity.byte_length, stage)
        if key not in self._verified:
            copy_verified(
                self._database, identity, None, max_bytes=identity.byte_length
            )
            self._remember_verified(key)

    def _remember_verified(self, key: tuple[str, int, str]) -> None:
        if len(self._verified) == 32:
            self._verified.clear()
        self._verified.add(key)
