"""Checked managed repository scope using the existing typed write operations."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Generator, Iterable, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

from judgmentllm.batch_models import BatchOperationIntentV1
from judgmentllm.decisions.outcomes import DecisionsOutcomeVectorV1, publish_outcomes
from judgmentllm.decisions.transport import DecisionsCommitmentV1
from judgmentllm.io import Result
from judgmentllm.persistence.authority import (
    AuthorityBackpressure,
    ManagedCatalog,
    ManagedSession,
    ReservedCapacityExhausted,
    ReservedEvidence,
)
from judgmentllm.persistence.authority_batch import (
    ManagedBatchDispatchV1,
    register_batch_dispatch,
)
from judgmentllm.persistence.authority_capacity import (
    RECOVERY_OWNER_CHARGE,
    recovery_reservation_id,
    release_evidence_capacity,
    reserve_evidence_capacity,
)
from judgmentllm.persistence.authority_content import (
    CONTENT_CHUNK_BYTES,
    ManagedContent,
    ManagedReceiptStore,
    ReservedCapture,
    bind_reference,
    copy_verified,
    require_sealed_object,
)
from judgmentllm.persistence.bulk import BulkReservation, publish_reservation
from judgmentllm.persistence.evidence import (
    DecisionsEvidenceReceiptV2,
    EvidenceReceipt,
    commit_received_observation,
    evidence_digest,
    publish_evidence_receipt,
)
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import (
    ArtifactIdentity,
    IntegrityError,
    ManagedSchedulingStopped,
    NotFoundError,
    OwnerInfo,
    OwnershipError,
    PersistenceError,
    SubmissionRecord,
)
from judgmentllm.persistence.native_batch import put, record_operation_intent, stopped
from judgmentllm.persistence.receipts import (
    AcknowledgmentReceipt,
    apply_acknowledgment,
    publish_acknowledgment,
    publish_receipt,
)
from judgmentllm.persistence.repository import Repository
from judgmentllm.persistence.transport_receipts import read_transport_commitment


class AuthorityRepository(Repository):
    """Registry operations borrowed from the owning connection scope."""

    def __init__(self, session: ManagedSession) -> None:
        self.root = session.root
        self.connection = session.connection
        self._session = session
        self._depth = 0
        self._execution_owner: tuple[str, str] | None = None
        self._receipt_stores: dict[str, ManagedReceiptStore] = {}

    def close(self) -> None:
        """The checked scope owns and closes the SQLite connection."""

    def checkpoint_batch_collection(self) -> None:
        self._session.checkpoint_batch_collection()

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
        bulk_reservation: BulkReservation | None = None,
        check_budget: Callable[[], None] | None = None,
        stop_checked: bool = False,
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
            if stop_checked:
                self.require_scheduling(prepared.run_id)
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
                current.run_id,
                current.submission_id,
                byte_limit=evidence_bytes,
                admission_limit=admission_limit,
                recovery_ownership=True,
            )
            if bulk_reservation is not None:
                attempt = self.get_attempt(current.run_id, current.attempt_id)
                if (
                    bulk_reservation.run_id != current.run_id
                    or bulk_reservation.request_uid != attempt.request_uid
                    or bulk_reservation.attempt_id != current.attempt_id
                    or bulk_reservation.submission_id != current.submission_id
                    or bulk_reservation.payload_sha256 != current.payload_sha256
                    or bulk_reservation.manifest_sha256
                    != self.get_manifest(current.run_id).artifact.sha256
                ):
                    raise IntegrityError(
                        "Managed bulk debit differs from the scoring intent."
                    )
                artifact = publish_reservation(
                    self.receipt_store(current.run_id), bulk_reservation
                )
                self._register_artifact(current.run_id, artifact)
            self.transition("attempt", current.run_id, current.attempt_id, "submitting")
            self.transition(
                "submission", current.run_id, current.submission_id, "submitting"
            )
            if check_budget is not None:
                check_budget()

    def require_scheduling(self, run_id: str) -> None:
        """Use the checked catalog scope shared by stop and forward admission."""
        if self.get_run(run_id).state == "cancelled" or stopped(self, run_id):
            raise ManagedSchedulingStopped("Local scheduling has stopped.")

    def admit_managed_forward(
        self, run_id: str, operation_id: str, owner_token: str, *, batch: bool
    ) -> None:
        """Check durable stop and persist the forward decision in one checked write."""
        denied = False
        evidence = ReservedEvidence(
            run_id,
            operation_id,
            semantic_digest("managed-forward-boundary-v1", [run_id, operation_id]),
            16 * 1024,
        )

        def record() -> None:
            nonlocal denied
            try:
                self.require_scheduling(run_id)
            except ManagedSchedulingStopped:
                denied = True
            if denied and not batch:
                if not self.record_local_forwarding(run_id, operation_id, rearm=False):
                    raise IntegrityError(
                        "Managed live stop cannot prove the unsent intent."
                    )
            else:
                self._event(
                    run_id,
                    "transition",
                    "submission",
                    operation_id,
                    "submitting",
                    "local_forward_not_started" if denied else "local_forward_crossed",
                )
            if denied:
                self.release_operation_capacity(run_id, operation_id)

        if not self.record_reserved_fact(evidence, owner_token, record):
            raise OwnershipError(
                "The checked forward decision has already been recorded."
            )
        if denied:
            raise ManagedSchedulingStopped(
                "Local scheduling stopped before forwarding."
            )

    def record_reserved_fact(
        self,
        evidence: ReservedEvidence,
        owner_token: str,
        record: Callable[[], None],
    ) -> bool:
        """Record an exact already-authorized fact using its reserved capacity."""
        self.require_owner(evidence.run_id, owner_token)

        def commit() -> None:
            with self.execution_transaction(evidence.run_id, owner_token):
                record()

        return self._record_reserved_write(evidence, commit)

    def record_reserved_batch_members(
        self,
        entries: Sequence[tuple[ReservedEvidence, Callable[[], None]]],
        owner_token: str,
        *,
        deadline: float | None = None,
    ) -> tuple[int, IntegrityError | ReservedCapacityExhausted | None]:
        """Commit ordered member facts for a single accepted physical Batch job."""
        if not entries or self._depth or self.connection.in_transaction:
            raise IntegrityError(
                "Batch member facts require an idle managed repository."
            )
        first = entries[0][0]
        if any(
            (evidence.run_id, evidence.operation_id)
            != (first.run_id, first.operation_id)
            for evidence, _ in entries
        ):
            raise IntegrityError("Batch member facts span more than one job.")
        self.require_owner(first.run_id, owner_token)

        def checked(record: Callable[[], None]) -> Callable[[], None]:
            def commit() -> None:
                with self.execution_transaction(first.run_id, owner_token):
                    record()

            return commit

        self._depth = 1
        try:
            return self._session.record_reserved_batch_members(
                [(evidence, checked(record)) for evidence, record in entries],
                deadline=deadline,
            )
        finally:
            self._depth = 0

    def _commit_batch_intent(
        self,
        intent: BatchOperationIntentV1,
        body: ArtifactIdentity,
        *,
        owner_token: str,
        evidence_bytes: int,
        admission_limit: int,
        bind: Callable[[AuthorityRepository, BatchOperationIntentV1], None],
        dispatch: ManagedBatchDispatchV1 | None = None,
    ) -> None:
        """Commit a previously admitted Batch mutation before provider contact."""
        if self._depth or self.connection.in_transaction:
            raise IntegrityError(
                "Managed Batch dispatch requires its own checked outer transaction."
            )
        with self.execution_transaction(intent.run_id, owner_token):
            if dispatch is None and self.get_run(intent.run_id).provider != "mock":
                raise IntegrityError(
                    "Managed production Batch requires checked dispatch approval."
                )
            if dispatch is not None and dispatch.action != "cancel":
                self.require_scheduling(intent.run_id)
            reserve_evidence_capacity(
                self.connection,
                intent.run_id,
                intent.instance_id,
                byte_limit=evidence_bytes,
                admission_limit=admission_limit,
                recovery_ownership=True,
            )
            metadata = put(self, intent.run_id, intent)
            record_operation_intent(
                self,
                intent,
                metadata,
                body,
                owner_token=owner_token,
                bind=lambda admitted: bind(self, admitted),
            )
            if dispatch is not None:
                register_batch_dispatch(self, intent, dispatch)

    def record_recovery_owner(
        self, run_id: str, operation_id: str, owner: OwnerInfo
    ) -> None:
        """Claim an existing physical operation for recovery under its run lock."""
        fact = ReservedEvidence(
            run_id,
            recovery_reservation_id(operation_id),
            semantic_digest("managed-recovery-epoch-v1", owner.token),
            RECOVERY_OWNER_CHARGE,
        )

        def claim() -> None:
            try:
                submission = self.get_submission(run_id, operation_id)
            except NotFoundError:
                unsettled = (
                    self.connection.execute(
                        """
                    SELECT 1 FROM batch_operations AS operation
                    WHERE operation.run_id=? AND operation.instance_id=?
                      AND NOT EXISTS (
                        SELECT 1 FROM batch_facts AS fact WHERE fact.run_id=operation.run_id
                          AND fact.entity_id=operation.instance_id AND fact.kind='operation'
                          AND json_extract(fact.record_json, '$.outcome') IN ('accepted','not_accepted')
                      )
                    """,
                        (run_id, operation_id),
                    ).fetchone()
                    is not None
                )
            else:
                unsettled = submission.state in {
                    "submitting",
                    "uncertain",
                    "acknowledged",
                } or (
                    submission.batch_uid is not None
                    and submission.state == "resolved"
                    and submission.certainty == "accepted"
                )
            if not unsettled:
                raise IntegrityError(
                    "Recovery requires an unsettled provider operation."
                )
            reservation = self.connection.execute(
                "SELECT 1 FROM authority_reservations WHERE run_id=? AND operation_id=?",
                (run_id, fact.operation_id),
            ).fetchone()
            if reservation is None:
                raise IntegrityError(
                    "Recovery requires its checked ownership reservation."
                )
            self.set_owner(run_id, owner)

        try:
            with self.transaction():
                claim()
        except AuthorityBackpressure:
            try:
                recorded = self._record_reserved_write(fact, claim)
            except ReservedCapacityExhausted as exc:
                raise AuthorityBackpressure(
                    "Managed recovery ownership capacity is held. Let the saved-result "
                    "reader finish, then reopen the original run to continue recovery."
                ) from exc
            if not recorded:
                raise IntegrityError(
                    "Recovery ownership epoch is already recorded."
                ) from None

    def _record_reserved_write(
        self, evidence: ReservedEvidence, record: Callable[[], None]
    ) -> bool:
        if self._depth or self.connection.in_transaction:
            raise IntegrityError(
                "Reserved evidence requires an outer managed transaction."
            )

        def commit(_connection: sqlite3.Connection) -> None:
            self._depth = 1
            try:
                record()
            finally:
                self._depth = 0

        return self._session.record_reserved_evidence(evidence, commit)

    def commit_received_evidence(
        self,
        receipt: EvidenceReceipt,
        *,
        owner_token: str,
        capacity_charge: int,
        retained_bytes: bytes | None = None,
        acknowledgment: AcknowledgmentReceipt | None = None,
        decisions: tuple[DecisionsOutcomeVectorV1, Sequence[Result]] | None = None,
        generative: tuple[Sequence[Result], int, int] | None = None,
    ) -> bool:
        """Admit a retained, already accepted response and its once-only usage."""
        response = receipt.response_receipt
        if response is None:
            raise IntegrityError("Received evidence requires its response receipt.")
        run_id, operation = receipt.identity.run_id, receipt.identity.submission_id
        if retained_bytes is not None:
            retained = receipt.retained
            if (
                retained is None
                or retained.relative_path is None
                or len(retained_bytes) > CONTENT_CHUNK_BYTES
                or (bytes_digest(retained_bytes), len(retained_bytes))
                != (retained.sha256, retained.byte_length)
            ):
                raise IntegrityError("Received bytes differ from the admitted capture.")
            capacity_charge += 4096 + 2 * len(retained_bytes)
        fact_id = evidence_digest(receipt)
        if acknowledgment is not None:
            encoded = canonical_bytes(acknowledgment)
            if (acknowledgment.run_id, acknowledgment.submission_id) != (
                run_id,
                operation,
            ) or getattr(receipt, "acknowledgment_sha256", None) != bytes_digest(
                encoded
            ):
                raise IntegrityError("Managed response differs from its acceptance.")
            capacity_charge += 64 * 1024 + 4 * len(encoded)
        if decisions is not None:
            vector, results = decisions
            if (vector.identity.run_id, vector.identity.submission_id) != (
                run_id,
                operation,
            ):
                raise IntegrityError("Managed results belong to another response.")
            self._validate_decisions_group(vector, results, receipt)
            fact_id = semantic_digest(
                "managed-decisions-received-group-v1", [fact_id, vector]
            )
            capacity_charge += self._decisions_group_charge(vector, results)
        if generative is not None:
            rows, unexpected, unattributable = generative
            manifest = self.get_manifest(run_id).artifact.sha256
            if (
                decisions is not None
                or receipt.identity.observation_id is None
                or any(row.manifest_sha256 != manifest for row in rows)
            ):
                raise IntegrityError("Managed live results differ from their response.")
            fact_id = semantic_digest(
                "managed-live-received-group-v1",
                [
                    fact_id,
                    [semantic_digest("normalized-result", row) for row in rows],
                    unexpected,
                    unattributable,
                ],
            )
            capacity_charge += 32 * 1024 * (1 + len(rows)) + 4 * sum(
                len(canonical_bytes(row)) for row in rows
            )
        fact = ReservedEvidence(run_id, operation, fact_id, capacity_charge)

        def admit() -> None:
            store = self.receipt_store(run_id)
            if acknowledgment is not None:
                publish_acknowledgment(store, acknowledgment)
                apply_acknowledgment(self, acknowledgment, owner_token=owner_token)
            if retained_bytes is not None:
                assert receipt.retained is not None
                if (
                    store.put(retained_bytes, receipt.retained.media_type)
                    != receipt.retained
                ):
                    raise IntegrityError(
                        "Managed response capture differs from its receipt."
                    )
            publish_receipt(store, response)
            publish_evidence_receipt(store, receipt)
            commit_received_observation(
                self, response, owner_token=owner_token, evidence=receipt
            )
            if decisions is not None:
                self._admit_decisions_group(*decisions)
            if generative is not None:
                rows, unexpected, unattributable = generative
                self.commit_results(
                    run_id,
                    receipt.identity.attempt_id,
                    rows,
                    observation_id=response.observation_id,
                    unexpected_members=unexpected,
                    unattributable_members=unattributable,
                )

        return self.record_reserved_fact(fact, owner_token, admit)

    def stage_reserved_content(
        self,
        run_id: str,
        operation_id: str,
        component: str,
        identity: ArtifactIdentity,
        pieces: Iterable[bytes],
        *,
        owner_token: str,
    ) -> ArtifactIdentity:
        """Stage exact approved bytes while the calling executor holds ownership."""
        if not component or len(component) > 128:
            raise ValueError("Managed evidence requires a bounded component name.")
        if self._depth or self.connection.in_transaction:
            raise IntegrityError("Managed evidence staging requires an idle writer.")
        self.require_owner(run_id, owner_token)
        if identity.relative_path != f"objects/{identity.sha256[:2]}/{identity.sha256}":
            raise IntegrityError("Managed evidence requires a retained identity.")
        return ManagedContent(self._session).put_stream(
            pieces,
            identity.media_type,
            max_bytes=identity.byte_length,
            expected_length=identity.byte_length,
            expected_sha256=identity.sha256,
            reserved=ReservedCapture(run_id, operation_id, component),
        )

    def commit_decisions_group(
        self,
        vector: DecisionsOutcomeVectorV1,
        results: Sequence[Result],
        *,
        owner_token: str,
    ) -> bool:
        """Bind attribution to a committed observation and admit its exact group."""
        identity = vector.identity
        run_id = identity.run_id
        evidence = self.get_evidence_for_observation(run_id, vector.observation_id)
        self._validate_decisions_group(vector, results, evidence)
        reserved = ReservedEvidence(
            run_id,
            identity.submission_id,
            semantic_digest("managed-decisions-result-vector-v1", vector),
            self._decisions_group_charge(vector, results),
        )
        return self.record_reserved_fact(
            reserved, owner_token, lambda: self._admit_decisions_group(vector, results)
        )

    def _validate_decisions_group(
        self,
        vector: DecisionsOutcomeVectorV1,
        results: Sequence[Result],
        evidence: EvidenceReceipt | None,
    ) -> None:
        identity = vector.identity
        run_id = identity.run_id
        manifest = self.get_manifest(run_id).artifact.sha256
        commitment = read_transport_commitment(
            self.receipt_store(run_id), identity.attempt_id
        )
        if (
            not isinstance(commitment, DecisionsCommitmentV1)
            or commitment.identity != identity
            or vector.commitment_sha256 != commitment.commitment_sha256
            or tuple(answer.key for answer in vector.answers)
            != tuple(question.key for question in commitment.questions)
            or not isinstance(evidence, DecisionsEvidenceReceiptV2)
            or evidence.identity.observation_id != vector.observation_id
            or evidence.identity.submission_id != identity.submission_id
            or evidence.identity.attempt_id != identity.attempt_id
            or evidence.correlation_id != identity.correlation_id
            or evidence.original is None
            or evidence.original.sha256 != vector.response_sha256
            or vector.result_sha256
            != tuple(semantic_digest("normalized-result", row) for row in results)
            or any(row.manifest_sha256 != manifest for row in results)
        ):
            raise IntegrityError(
                "Managed Decisions results differ from accepted evidence."
            )

    @staticmethod
    def _decisions_group_charge(
        vector: DecisionsOutcomeVectorV1, results: Sequence[Result]
    ) -> int:
        encoded_size = len(canonical_bytes(vector)) + sum(
            len(canonical_bytes(row)) for row in results
        )
        return 32 * 1024 * (1 + len(results)) + 4 * encoded_size

    def _admit_decisions_group(
        self, vector: DecisionsOutcomeVectorV1, results: Sequence[Result]
    ) -> None:
        identity = vector.identity
        run_id = identity.run_id
        artifact = publish_outcomes(self.receipt_store(run_id), vector)
        self.register_artifact(run_id, artifact)
        self.commit_results(
            run_id,
            identity.attempt_id,
            results,
            observation_id=vector.observation_id,
            unexpected_members=vector.unexpected_members,
            unattributable_members=vector.unattributable_members,
        )

    def commit_accepted_acknowledgment(
        self,
        receipt: AcknowledgmentReceipt,
        *,
        owner_token: str,
        capacity_charge: int,
    ) -> bool:
        """Retain a validated provider acknowledgment with its accepted state."""
        fact = ReservedEvidence(
            receipt.run_id,
            receipt.submission_id,
            bytes_digest(canonical_bytes(receipt)),
            capacity_charge,
        )

        def admit() -> None:
            publish_acknowledgment(self.receipt_store(receipt.run_id), receipt)
            apply_acknowledgment(self, receipt, owner_token=owner_token)

        return self.record_reserved_fact(fact, owner_token, admit)

    @property
    def managed_authority(self) -> bool:
        return True

    @property
    def original_generation(self) -> bytes:
        return self._session.binding

    def receipt_store(self, run_id: str) -> ManagedReceiptStore:
        # Verify that the owning scope is still active before returning a reader.
        connection = self._session.connection
        if run_id not in self._receipt_stores:
            self.get_run(run_id)
            self._receipt_stores[run_id] = ManagedReceiptStore(connection, run_id)
        return self._receipt_stores[run_id]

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

    def stage_batch_retry_content(
        self,
        run_id: str,
        pieces: Iterable[bytes],
        media_type: str,
        byte_length: int,
        *,
        owner_token: str,
    ) -> ArtifactIdentity:
        """Stage exact locally compiled bytes before committing a retry plan."""
        self.require_owner(run_id, owner_token)
        if self.connection.in_transaction:
            raise IntegrityError(
                "Batch retry content staging requires a bounded writer."
            )
        return ManagedContent(self._session).put_stream(
            pieces, media_type, max_bytes=byte_length, expected_length=byte_length
        )

    def bind_sealed_manifest(self, run_id: str, artifact: ArtifactIdentity) -> None:
        bind_reference(self.connection, run_id, "manifest.json", artifact)

    def release_result_capacity(self, submission: SubmissionRecord) -> None:
        if submission.batch_uid is not None:
            # A normalized member can leave other accepted job members and
            # source cursors outstanding. Job settlement owns that reservation.
            return
        self.release_operation_capacity(submission.run_id, submission.submission_id)

    def release_operation_capacity(self, run_id: str, operation_id: str) -> None:
        """Release the operation's headroom within its checked disposition."""
        release_evidence_capacity(self.connection, run_id, operation_id)
        release_evidence_capacity(
            self.connection, run_id, recovery_reservation_id(operation_id)
        )


@contextmanager
def authority_repository(
    root: str | Path | ManagedCatalog, *, read_only: bool = False
) -> Generator[AuthorityRepository]:
    """Open one bounded authority scope. Complete it before remote interaction."""
    catalog = root if isinstance(root, ManagedCatalog) else ManagedCatalog(root)
    with catalog.session(read_only=read_only) as session:
        yield AuthorityRepository(session)
