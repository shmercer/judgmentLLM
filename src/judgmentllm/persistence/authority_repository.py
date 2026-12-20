"""Checked managed repository scope using the existing typed write operations."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

from judgmentllm.persistence.authority import (
    ManagedCatalog,
    ManagedSession,
    ReservedEvidence,
)
from judgmentllm.persistence.authority_capacity import reserve_evidence_capacity
from judgmentllm.persistence.authority_content import (
    ManagedContent,
    ManagedReceiptStore,
    bind_reference,
    copy_verified,
    require_sealed_object,
)
from judgmentllm.persistence.models import (
    ArtifactIdentity,
    IntegrityError,
    PersistenceError,
    SubmissionRecord,
)
from judgmentllm.persistence.repository import Repository


class AuthorityRepository(Repository):
    """Registry operations borrowed from the owning connection scope."""

    def __init__(self, session: ManagedSession) -> None:
        self.root = session.root
        self.connection = session.connection
        self._session = session
        self._depth = 0
        self._execution_owner: tuple[str, str] | None = None

    def close(self) -> None:
        """The checked scope owns and closes the SQLite connection."""

    @contextmanager
    def transaction(self) -> Generator[None]:
        if self._depth:
            with super().transaction():
                yield
            return
        try:
            with self._session.transaction():
                self._depth = 1
                try:
                    yield
                finally:
                    self._depth = 0
        except sqlite3.IntegrityError:
            raise IntegrityError("database constraint rejected the operation") from None
        except sqlite3.Error:
            raise PersistenceError("managed database operation failed") from None

    def _commit_scoring_intent(
        self,
        prepared: SubmissionRecord,
        *,
        owner_token: str,
        evidence_bytes: int,
        admission_limit: int,
        free_space_floor: int,
    ) -> None:
        """Reserve and persist before the live owner may cross its send boundary.

        The caller supplies the original route-admitted prepared submission and
        still holds its lifetime executor lock. A recovered submitting row is
        never a new authorization.
        """
        if self._depth or self.connection.in_transaction:
            raise IntegrityError(
                "Managed dispatch requires its own checked outer transaction."
            )
        with self.execution_transaction(prepared.run_id, owner_token):
            current = self.get_submission(prepared.run_id, prepared.submission_id)
            if (
                current != prepared
                or current.state != "prepared"
                or current.attempt_id is None
            ):
                raise IntegrityError(
                    "Managed dispatch differs from the prepared submission."
                )
            reserve_evidence_capacity(
                self.connection,
                self.root,
                current.run_id,
                current.submission_id,
                byte_limit=evidence_bytes,
                admission_limit=admission_limit,
                free_space_floor=free_space_floor,
            )
            self.transition("attempt", current.run_id, current.attempt_id, "submitting")
            self.transition(
                "submission", current.run_id, current.submission_id, "submitting"
            )

    def record_reserved_fact(
        self,
        evidence: ReservedEvidence,
        owner_token: str,
        record: Callable[[], None],
    ) -> bool:
        """Record an exact already-authorized fact using its reserved capacity."""
        if self._depth or self.connection.in_transaction:
            raise IntegrityError(
                "Reserved evidence requires an outer managed transaction."
            )

        def commit(_connection: sqlite3.Connection) -> None:
            self._depth = 1
            try:
                with self.execution_transaction(evidence.run_id, owner_token):
                    record()
            finally:
                self._depth = 0

        return self._session.record_reserved_evidence(evidence, commit)

    @property
    def managed_authority(self) -> bool:
        return True

    @property
    def original_generation(self) -> bytes:
        return self._session.binding

    def receipt_store(self, run_id: str) -> ManagedReceiptStore:
        self.get_run(run_id)
        return ManagedReceiptStore(self.connection, run_id)

    def register_artifact(self, run_id: str, identity: ArtifactIdentity) -> None:
        identity = ArtifactIdentity.model_validate_json(identity.model_dump_json())
        with self.transaction():
            self._register_artifact(run_id, identity)

    def _register_artifact(
        self, run_id: str, identity: ArtifactIdentity, *, event_state: str | None = None
    ) -> None:
        if identity.relative_path is not None:
            require_sealed_object(self.connection, identity)
        super()._register_artifact(run_id, identity, event_state=event_state)

    def get_artifact(self, run_id: str, sha256: str) -> ArtifactIdentity:
        identity = self.get_registered_artifact(run_id, sha256)
        if identity.relative_path is not None:
            copy_verified(
                self.connection, identity, None, max_bytes=identity.byte_length
            )
        return identity

    def read_retained_artifact(
        self, run_id: str, artifact: ArtifactIdentity, *, max_bytes: int | None = None
    ) -> bytes:
        return self.receipt_store(run_id).read(artifact, max_bytes=max_bytes)

    def open_retained_artifact(
        self, run_id: str, artifact: ArtifactIdentity, *, max_bytes: int
    ) -> BinaryIO:
        return self.receipt_store(run_id).open_verified(artifact, max_bytes=max_bytes)

    def retain_prepared_content(
        self, run_id: str, artifact: ArtifactIdentity, stream: BinaryIO
    ) -> ArtifactIdentity:
        if self.get_run(run_id).state != "created":
            raise IntegrityError(
                "Content staging requires an unsealed managed preparation."
            )
        if artifact.byte_length <= 256 * 1024:
            data = stream.read(artifact.byte_length + 1)
            if len(data) != artifact.byte_length:
                raise IntegrityError(
                    "Prepared bytes differ from their committed length."
                )
            with self.transaction():
                if (
                    self.receipt_store(run_id).put(data, artifact.media_type)
                    != artifact
                ):
                    raise IntegrityError(
                        "Prepared bytes differ from their committed identity."
                    )
            return artifact
        if self._depth:
            raise IntegrityError(
                "Large preparation content requires bounded write scopes."
            )
        return ManagedContent(self._session).put_stream(
            iter(lambda: stream.read(256 * 1024), b""),
            artifact.media_type,
            max_bytes=artifact.byte_length,
            expected_sha256=artifact.sha256,
            expected_length=artifact.byte_length,
        )

    def bind_sealed_manifest(self, run_id: str, artifact: ArtifactIdentity) -> None:
        bind_reference(self.connection, run_id, "manifest.json", artifact)


@contextmanager
def authority_repository(
    root: str | Path, *, read_only: bool = False
) -> Generator[AuthorityRepository]:
    """Open one bounded authority scope. Complete it before remote interaction."""
    with ManagedCatalog(root).session(read_only=read_only) as session:
        yield AuthorityRepository(session)
