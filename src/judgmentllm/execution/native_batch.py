"""Owned native batch control: immutable intent, receipt-first recovery, no blind sends."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeVar, cast

from judgmentllm._gemini_batch_wire import drain_controlled_close
from judgmentllm.batch_models import (
    BatchControlOptionsV1,
    BatchCursorV1,
    BatchDiagnosticV1,
    BatchMemberReceiptV1,
    BatchMemberV1,
    BatchOperationIntentV1,
    BatchOperationReceiptV1,
    BatchShardV1,
    BatchSourceCommitmentV1,
    BatchSourceIndexV1,
    BatchStatusEvidenceV1,
    BatchStopV1,
    member_receipt_model,
    operation_receipt_model,
    shard_model,
)
from judgmentllm.config import RunSpecification
from judgmentllm.evidence._base import EvidenceIdentity
from judgmentllm.evidence.usage import ProviderUsage, ReportedUsageInput
from judgmentllm.execution.processing import interpret
from judgmentllm.gemini_batch_models import ScreenedBatchRow
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.output_contracts import AssessmentOutputContract
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.authority import ReservedEvidence
from judgmentllm.persistence.authority_batch import (
    ManagedBatchDispatchV1,
    read_batch_dispatch,
)
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import (
    ArtifactIdentity,
    IntegrityError,
    ObservationRecord,
    PersistenceError,
    SubmissionRecord,
)
from judgmentllm.persistence.native_batch import (
    fact,
    latest,
    put,
    read_reference,
    read_registered_metadata,
    record_operation_intent,
    record_stop,
    register,
    require_storage,
    restore_stops,
    rows,
    stopped,
)
from judgmentllm.persistence.ownership import ExecutorOwnership
from judgmentllm.persistence.repository import ReadOnlyRepository, Repository
from judgmentllm.preparation import (
    _load_manifest,  # pyright: ignore[reportPrivateUsage]
    open_prepared_run,
    preflight_run_write,
)
from judgmentllm.preparation.batch import (
    encode_row,
    frame_shard,
    members_for,
    reconstruct,
)
from judgmentllm.preparation.manifest import (
    ExecutableRunManifestV16,
    ExecutableRunManifestV21,
    NativeBatchManifest,
)
from judgmentllm.preparation.session import PreparedRun, RequestDependency
from judgmentllm.providers.batch_protocol import (
    BatchAdapter,
    BatchCreateBody,
    BatchEvidenceWithheld,
    BatchReceiptDecoder,
    BatchUpload,
    DirectCreateBatchAdapter,
    FileUploadBatchAdapter,
    NativeBatchAdapter,
    result_index_scope,
)
from judgmentllm.providers.protocol import ProviderResponse
from judgmentllm.storage import storage_write

if TYPE_CHECKING:
    from judgmentllm.persistence.authority_execution import ManagedExecutor
    from judgmentllm.persistence.authority_repository import AuthorityRepository

T = TypeVar("T")
Fault = Callable[[str, str], None]
_PAYLOAD_CHUNK_BYTES = 65_536


class BudgetExhausted(Exception):
    """Invocation admission ended; accepted or ambiguous work remains recoverable."""


@dataclass(frozen=True)
class CollectWaitScope:
    manifest_sha256: str
    receipts: dict[str, str]


@dataclass
class CollectWaitPass:
    """Scheduling feedback from one owned pass of an explicitly extended wait."""

    deadline: float
    scope: CollectWaitScope | None = None
    approval_expires_at: datetime | None = None
    pending: bool = False
    interrupted: bool = False
    advance_waves: bool = False
    advance_retry: bool = False
    local_progress: bool = False
    original_next_poll_at: float | None = None
    owned_original_anthropic: bool = False

    @property
    def advances_jobs(self) -> bool:
        return self.advance_waves or self.advance_retry


class InvocationBudget:
    def __init__(self, options: BatchControlOptionsV1, *, waiting: bool = False):
        entered = asyncio.get_running_loop().time() if waiting else None
        if waiting:
            if options.poll_interval_seconds <= 0 or options.max_polls > 30:
                raise LifecycleError(
                    "validation",
                    "batch wait requires a positive poll interval and at most 30 rounds",
                )
            if "max_polls" not in options.model_fields_set:
                options = BatchControlOptionsV1.model_validate(
                    {**options.model_dump(exclude_unset=True), "max_polls": 30}
                )
        self.options = BatchControlOptionsV1.model_validate_json(
            options.model_dump_json(exclude_unset=True)
        )
        self.waiting = waiting
        self.scheduled: CollectWaitPass | None = None
        self.resume_existing_retry = False
        self.original_jobs_only = False
        self.deadline = (
            asyncio.get_running_loop().time() if entered is None else entered
        ) + self.options.deadline_seconds
        self.steps: int = 0
        self.result_rows: int = 0
        self.bytes: int = 0
        self.closed = False
        invocation = asyncio.current_task()
        assert invocation is not None
        self._invocation = invocation
        self._initial_cancels = invocation.cancelling()
        self._external_cancel = False
        self._wait_cancellation: asyncio.CancelledError | None = None

    def schedule_pass(self, scheduled: CollectWaitPass) -> None:
        self.scheduled = scheduled
        self.deadline = min(self.deadline, scheduled.deadline)

    @property
    def advances_original_waves(self) -> bool:
        return self.scheduled is not None and self.scheduled.advance_waves

    @property
    def advances_retry_jobs(self) -> bool:
        return self.scheduled is not None and self.scheduled.advance_retry

    def latch_wait_cancellation(self, error: asyncio.CancelledError) -> None:
        if (
            self.waiting
            and self._wait_cancellation is None
            and asyncio.current_task() is self._invocation
            and self.external_cancelled()
        ):
            self._wait_cancellation = error

    async def drain_wait_close(self, close: Awaitable[object]) -> None:
        """Drain the close before giving verified owner cancellation precedence."""
        owner = asyncio.current_task() is self._invocation
        interruption = None
        pending = asyncio.ensure_future(close)
        try:
            while not pending.done():
                try:
                    await asyncio.shield(pending)
                except asyncio.CancelledError as error:
                    self.latch_wait_cancellation(error)
                    if interruption is None:
                        interruption = error
            pending.result()
        except (Exception, asyncio.CancelledError):
            if not owner or self._wait_cancellation is None:
                raise
        if owner and self._wait_cancellation is not None:
            raise self._wait_cancellation from None
        if interruption is not None:
            raise interruption from None

    async def close_reader(self, reader: Any) -> None:
        from judgmentllm.lifecycle import _close_adapter  # pyright: ignore[reportPrivateUsage]

        if self.waiting:
            await self.drain_wait_close(_close_adapter(reader))
        else:
            await _close_adapter(reader)

    def external_cancelled(self) -> bool:
        # Sample only after the invocation's wait_for/timeout context unwinds.
        if asyncio.current_task() is self._invocation:
            self._external_cancel |= (
                self._invocation.cancelling() > self._initial_cancels
            )
        return self._external_cancel

    def remaining(self) -> float:
        remaining = self.deadline - asyncio.get_running_loop().time()
        # Pending requests close admission; only settled sampling authorizes stop.
        if (
            self.closed
            or remaining <= 0
            or self.steps >= self.options.max_io_steps
            or self._invocation.cancelling() > self._initial_cancels
        ):
            self.closed = True
            raise BudgetExhausted
        return remaining

    def read_ready(self) -> None:
        # An admitted read can deliver proof on the last step.
        if not self.waiting:
            self.remaining()
            return
        if self._invocation.cancelling() > self._initial_cancels:
            self.closed = True
            raise asyncio.CancelledError
        if asyncio.get_running_loop().time() >= self.deadline:
            self.closed = True
            raise BudgetExhausted

    async def call(self, function: Callable[[], Awaitable[T]]) -> T:
        timeout = self.remaining()
        self.steps += 1

        async def read() -> T:
            self.read_ready()
            return await function()

        task = asyncio.ensure_future(read() if self.waiting else function())
        try:
            if self.waiting:
                async with asyncio.timeout_at(self.deadline):
                    result = await asyncio.shield(task)
            else:
                result = await asyncio.wait_for(task, timeout)
        except (
            TimeoutError,
            asyncio.CancelledError,
            OSError,
            StopAsyncIteration,
        ) as error:
            external = self.external_cancelled()
            if isinstance(error, asyncio.CancelledError):
                self.latch_wait_cancellation(error)
            if asyncio.get_running_loop().time() >= self.deadline:
                self.closed = True
            if (
                not isinstance(error, (TimeoutError, asyncio.CancelledError))
                and not external
            ):
                if self.waiting:
                    self.read_ready()
                raise
            self.closed = True
            task.cancel()
            # Never detach a sender while releasing the lifetime run lock.
            while not task.done():
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError as interrupted:
                    if self.waiting:
                        self.latch_wait_cancellation(interrupted)
                    else:
                        self.external_cancelled()
                except Exception:
                    if not task.done():
                        raise
            terminal = None if task.cancelled() else task.exception()
            if (
                self._wait_cancellation is not None
                and asyncio.current_task() is self._invocation
            ):
                raise self._wait_cancellation from None
            if terminal is not None and not isinstance(
                terminal, (OSError, StopAsyncIteration)
            ):
                raise terminal from None
            if self.external_cancelled():
                raise asyncio.CancelledError from None
            if self.waiting:
                self.read_ready()
            if terminal is not None and terminal is not error:
                raise terminal from None
            raise
        except BatchEvidenceWithheld:
            if self.waiting:
                self.read_ready()
            raise
        if self.waiting:
            self.read_ready()
        elif asyncio.get_running_loop().time() >= self.deadline:
            self.closed = True
        if self.external_cancelled():
            self.closed = True
            raise asyncio.CancelledError
        return result

    def reconcile_step(self) -> None:
        self.remaining()
        self.steps += 1

    @property
    def byte_limit(self) -> int:
        return self.options.max_io_steps * 65_536

    def receive_bytes(self, size: int) -> None:
        """Charge physical reads before SDK buffering or row processing."""
        self.bytes += size
        if self.bytes > self.byte_limit:
            self.closed = True
            raise BudgetExhausted

    @staticmethod
    def payload_steps(byte_length: int) -> int:
        return (byte_length + _PAYLOAD_CHUNK_BYTES - 1) // _PAYLOAD_CHUNK_BYTES

    async def payload(self, raw: bytes) -> AsyncIterator[bytes]:
        for position in range(0, len(raw), _PAYLOAD_CHUNK_BYTES):

            async def block(position: int = position) -> bytes:
                await asyncio.sleep(0)
                return raw[position : position + _PAYLOAD_CHUNK_BYTES]

            yield await self.call(block)


class GeminiInvocationBudget(InvocationBudget):
    """Physical-step accounting shared by every Gemini control verb."""

    def __init__(
        self, options: BatchControlOptionsV1, *, waiting: bool, entered: float
    ) -> None:
        super().__init__(options, waiting=waiting)
        self.deadline = entered + self.options.deadline_seconds

    def cancellation_requested(self) -> bool:
        return self._invocation.cancelling() > self._initial_cancels

    def read_ready(self) -> None:
        if self.cancellation_requested():
            self.closed = True
            raise asyncio.CancelledError
        if self.closed or asyncio.get_running_loop().time() >= self.deadline:
            self.closed = True
            raise BudgetExhausted

    def physical_step(self) -> None:
        self.remaining()
        self.steps += 1

    def remaining(self) -> float:
        self.read_ready()
        return super().remaining()

    async def close_reader(self, reader: Any) -> None:
        from judgmentllm.lifecycle import _close_adapter  # pyright: ignore[reportPrivateUsage]

        await drain_controlled_close(
            _close_adapter(reader), self.cancellation_requested
        )

    async def uncharged(self, function: Callable[[], Awaitable[T]]) -> T:
        self.read_ready()
        try:
            async with asyncio.timeout_at(self.deadline):
                result = await function()
        except TimeoutError:
            self.closed = True
            raise BudgetExhausted from None
        self.read_ready()
        return result

    async def call(self, function: Callable[[], Awaitable[T]]) -> T:
        self.physical_step()
        return await self.uncharged(function)


class BatchSession(AbstractContextManager["BatchSession"]):
    gemini_execution = False

    def __init__(
        self,
        run_id: str,
        root: Path,
        adapter: BatchAdapter,
        budget: InvocationBudget,
        fault: Fault | None = None,
        *,
        admit: Callable[[Repository], None] | None = None,
    ):
        if admit is None:
            with ReadOnlyRepository(root) as inspection:
                preflight_run_write(
                    inspection, run_id, gemini_execution=self.gemini_execution
                )
            self.repository = Repository(root)
            self.ownership = ExecutorOwnership(self.repository, run_id)
        else:
            self.ownership = ExecutorOwnership.acquire_guarded(root, run_id, admit)
            self.repository = self.ownership.repository
        self.prepared: PreparedRun | None = None
        self.run_id, self.root, self.budget, self.fault = run_id, root, budget, fault
        self.block_mutations = False
        self.blocked_logicals: set[str] = set()
        try:
            require_storage(self.repository)
            manifest = _load_manifest(self.repository, run_id, unsealed=False)
            if not isinstance(manifest, NativeBatchManifest) or (
                isinstance(
                    manifest, (ExecutableRunManifestV16, ExecutableRunManifestV21)
                )
                != self.gemini_execution
            ):
                raise IntegrityError("run is not a native batch preparation")
            owner = self.ownership.owner or self.ownership.acquire()
            self.token = owner.token
            if not self.budget.waiting or self.budget.advances_original_waves:
                restore_stops(self.repository, run_id, self.token)
            self.manifest = manifest
            self.shard_model = shard_model(manifest.batch_context)
            self.status_model: type[BatchStatusEvidenceV1] = BatchStatusEvidenceV1
            self.store = ArtifactStore(
                self.repository.run_directory(run_id), create=False
            )
            self.manifest_sha256 = self.repository.get_manifest(run_id).artifact.sha256
            self.adapter = adapter
            actual_context = self.adapter.context()
            if (
                actual_context.service_id,
                actual_context.protocol,
                actual_context.limits,
            ) != (
                manifest.batch_context.service_id,
                manifest.batch_context.protocol,
                manifest.batch_context.limits,
            ):
                raise IntegrityError(
                    "batch service, fixture or limits differ from preparation"
                )
        except BaseException:
            self.close()
            raise

    def __enter__(self) -> BatchSession:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        if self.prepared is not None:
            self.prepared.close()
        self.ownership.release()
        self.repository.close()

    def checkpoint(self, stage: str, identity: str = "") -> None:
        if self.fault is not None:
            self.fault(stage, identity)

    def open_sources(
        self, spec: RunSpecification | None, use_frozen_snapshot: bool
    ) -> None:
        self.prepared = open_prepared_run(
            self.run_id,
            store=self.root,
            spec=spec,
            capabilities=self.adapter.capabilities_for(
                self.manifest.generation.provider,
                self.manifest.generation.endpoint,
                self.manifest.generation.model,
            ).model_copy(update={"modes": ("batch_native",)}),
            owner_token=self.token,
            use_frozen_snapshot=use_frozen_snapshot,
        )

    def write_fact(
        self,
        kind: str,
        entity: str,
        model: BatchDiagnosticV1 | BatchStopV1 | BatchCursorV1 | BatchStatusEvidenceV1,
    ) -> None:
        fact(self.repository, self.run_id, self.token, kind, entity, model)

    def stop(self, *, remote: bool) -> None:
        record_stop(self.repository, self.run_id, self.token, remote=remote)
        self.checkpoint("after_batch_cancel_all" if remote else "after_batch_stop")

    @staticmethod
    def receipt_reference(instance_id: str) -> str:
        return f"batch/operations/{instance_id}.json"

    def operation_receipt(
        self, intent: BatchOperationIntentV1
    ) -> BatchOperationReceiptV1 | None:
        model = operation_receipt_model(self.manifest.batch_context, intent.kind)
        receipt = latest(
            self.repository,
            self.run_id,
            "operation",
            intent.instance_id,
            model,
            require_retained=self.budget.waiting,
        )
        if receipt is None and not self.budget.waiting:
            receipt = read_reference(
                self.repository,
                self.run_id,
                self.receipt_reference(intent.instance_id),
                model,
            )
        if receipt is not None:
            self.adapter.decode_receipt(canonical_bytes(receipt), intent)
        return receipt

    def create_intent(self, submission: SubmissionRecord) -> BatchOperationIntentV1:
        row = self.repository.connection.execute(
            "SELECT record_json,intent_sha256 FROM batch_operations "
            "WHERE run_id=? AND instance_id=? AND kind='create'",
            (self.run_id, submission.submission_id),
        ).fetchone()
        if row is None:
            raise IntegrityError("accepted job lacks its original create intent")
        intent = BatchOperationIntentV1.model_validate_json(row[0])
        if bytes_digest(canonical_bytes(intent)) != row[1]:
            raise IntegrityError("accepted job create intent differs")
        retained = self.store.verify(self.repository.get_artifact(self.run_id, row[1]))
        if self.budget.waiting and (
            retained is None
            or (intent.run_id, intent.shard_id, intent.instance_id, intent.kind)
            != (self.run_id, submission.batch_uid, submission.submission_id, "create")
            or (intent.manifest_sha256, intent.service_id)
            != (self.manifest_sha256, self.manifest.batch_context.service_id)
        ):
            raise IntegrityError("accepted job create intent differs")
        return intent

    def accepted_create(
        self, submission: SubmissionRecord
    ) -> tuple[BatchOperationIntentV1, BatchOperationReceiptV1]:
        intent = self.create_intent(submission)
        receipt = self.operation_receipt(intent)
        if (
            receipt is None
            or receipt.remote_id != submission.remote_id
            or (self.budget.waiting and receipt.outcome != "accepted")
        ):
            raise IntegrityError("accepted job lacks its original receipt")
        return intent, receipt

    def verify_create_binding(self, intent: BatchOperationIntentV1) -> None:
        """Verify any route-specific prerequisites to an accepted create."""

    def assert_create_projection_consistent(
        self, intent: BatchOperationIntentV1, receipt: BatchOperationReceiptV1
    ) -> None:
        conflict = self.repository.connection.execute(
            "SELECT 1 FROM batches WHERE run_id=? AND remote_id IS NOT NULL AND "
            "((batch_uid=? AND remote_id<>?) OR (batch_uid<>? AND remote_id=?))",
            (
                self.run_id,
                intent.shard_id,
                receipt.remote_id,
                intent.shard_id,
                receipt.remote_id,
            ),
        ).fetchone()
        if conflict is not None:
            raise IntegrityError(
                "saved create receipt conflicts with durable job evidence"
            )

    def recover_create_receipts(self) -> None:
        """Project saved create acknowledgments locally before reading jobs."""
        for row in self.repository.connection.execute(
            "SELECT s.submission_id FROM submissions s JOIN batch_operations o "
            "ON o.run_id=s.run_id AND o.instance_id=s.submission_id "
            "WHERE s.run_id=? AND o.kind='create' AND s.state IN ('submitting','uncertain') "
            "ORDER BY o.rowid",
            (self.run_id,),
        ):
            self.budget.read_ready()
            submission = self.repository.get_submission(self.run_id, row[0])
            intent = self.create_intent(submission)
            model = operation_receipt_model(self.manifest.batch_context, intent.kind)
            receipt = read_reference(
                self.repository,
                self.run_id,
                self.receipt_reference(intent.instance_id),
                model,
            )
            if receipt is None:
                continue
            receipt = self.adapter.decode_receipt(canonical_bytes(receipt), intent)
            if receipt.outcome != "accepted":
                continue
            self._project_recovered_create(submission, intent, receipt)

    def _project_recovered_create(
        self,
        submission: SubmissionRecord,
        intent: BatchOperationIntentV1,
        receipt: BatchOperationReceiptV1,
    ) -> None:
        # The receipt reference can survive a crash before its database fact.
        projected = latest(
            self.repository,
            self.run_id,
            "operation",
            intent.instance_id,
            operation_receipt_model(self.manifest.batch_context, intent.kind),
            require_retained=True,
        )
        if (
            projected is not None
            or (submission.correlation_id, submission.payload_sha256)
            != (intent.instance_id, intent.payload_sha256)
            or (
                submission.remote_id is not None
                and submission.remote_id != receipt.remote_id
            )
            or self.accepted_submission(intent.shard_id) is not None
        ):
            raise IntegrityError(
                "saved create receipt conflicts with durable job evidence"
            )
        self.assert_create_projection_consistent(intent, receipt)
        self.verify_create_binding(intent)
        self.budget.reconcile_step()
        artifact = put(self.repository, self.run_id, receipt)
        self.project_receipt(intent, receipt, artifact)

    def accept_receipt(
        self, intent: BatchOperationIntentV1, receipt: BatchOperationReceiptV1
    ) -> None:
        receipt = verify_operation_receipt(self.adapter, intent, receipt)
        if receipt.outcome == "unresolved":
            return
        artifact = self.publish_receipt(intent, receipt)
        self.project_receipt(intent, receipt, artifact)

    def publish_receipt(
        self, intent: BatchOperationIntentV1, receipt: BatchOperationReceiptV1
    ) -> ArtifactIdentity:
        try:
            artifact = put(
                self.repository,
                self.run_id,
                receipt,
                reference=self.receipt_reference(intent.instance_id),
            )
        except OSError:
            raise PersistenceError(
                "batch receipt could not be durably published"
            ) from None
        self.checkpoint("after_batch_operation_receipt", intent.instance_id)
        return artifact

    def project_receipt(
        self,
        intent: BatchOperationIntentV1,
        receipt: BatchOperationReceiptV1,
        artifact: ArtifactIdentity,
    ) -> None:
        project_operation_receipt(
            self.repository, intent, receipt, artifact, owner_token=self.token
        )
        self.checkpoint("after_batch_operation_commit", intent.instance_id)

    async def recover_operations(self) -> None:
        for row in self.repository.connection.execute(
            "SELECT record_json,intent_sha256 FROM batch_operations WHERE run_id=? ORDER BY rowid",
            (self.run_id,),
        ):
            self.budget.remaining()
            intent = BatchOperationIntentV1.model_validate_json(row[0])
            if bytes_digest(canonical_bytes(intent)) != row[1]:
                raise IntegrityError("batch operation differs from its durable intent")
            self.store.verify(self.repository.get_artifact(self.run_id, row[1]))
            receipt = self.operation_receipt(intent)
            if receipt is not None:
                if self.repository.connection.execute(
                    "SELECT 1 FROM batch_facts WHERE run_id=? AND kind='operation' AND entity_id=?",
                    (self.run_id, intent.instance_id),
                ).fetchone():
                    continue
                self.budget.reconcile_step()
                self.accept_receipt(intent, receipt)
                if receipt.outcome != "accepted":
                    self.blocked_logicals.add(intent.logical_id)
                continue

            async def reconcile_and_record(
                intent: BatchOperationIntentV1 = intent,
            ) -> BatchOperationReceiptV1 | None:
                raw = await self.reconcile_operation(intent)
                if raw is None:
                    return None
                receipt = self.adapter.decode_receipt(raw, intent)
                self.accept_receipt(intent, receipt)
                return receipt

            receipt = await self.budget.call(reconcile_and_record)
            if receipt is None:
                self.block_mutations = True
                continue
            # Newly learned nonacceptance is not an automatic successor grant.
            if receipt.outcome != "accepted":
                self.block_mutations = True
                self.blocked_logicals.add(intent.logical_id)

    async def reconcile_operation(self, intent: BatchOperationIntentV1) -> bytes | None:
        return await cast(NativeBatchAdapter, self.adapter).reconcile_operation(intent)

    def forward_guard(self, intent: BatchOperationIntentV1) -> None:
        self.budget.remaining()
        self.repository.require_owner(self.run_id, self.token)
        if intent.owner_token != self.token or (
            intent.kind != "cancel" and stopped(self.repository, self.run_id)
        ):
            raise IntegrityError("batch sender is stopped or stale")
        self.checkpoint("before_batch_forward", intent.instance_id)

    async def mutate(
        self,
        shard: BatchShardV1,
        kind: str,
        payload: bytes | BatchUpload | BatchCreateBody,
        remote_id: str | None = None,
    ) -> BatchOperationReceiptV1 | None:
        if (self.block_mutations and kind != "cancel") or (
            kind != "cancel" and stopped(self.repository, self.run_id)
        ):
            return None
        self.budget.remaining()
        logical = semantic_digest(
            "batch-logical-operation-v1", [self.run_id, shard.shard_id, kind, remote_id]
        )
        if logical in self.blocked_logicals:
            return None
        previous = self.repository.connection.execute(
            "SELECT record_json FROM batch_operations WHERE run_id=? AND logical_id=? ORDER BY sequence DESC LIMIT 1",
            (self.run_id, logical),
        ).fetchone()
        predecessor = None
        sequence = 1
        if previous is not None:
            prior = BatchOperationIntentV1.model_validate_json(previous[0])
            receipt = self.operation_receipt(prior)
            if receipt is None or receipt.outcome == "unresolved":
                self.block_mutations = True
                return None
            if receipt.outcome == "accepted":
                return receipt
            if prior.sequence >= 3:
                return None
            # The independent service reasserts the exact durable fence.
            proof = await self.budget.call(lambda: self.reconcile_operation(prior))
            if proof is None or self.adapter.decode_receipt(proof, prior) != receipt:
                self.block_mutations = True
                return None
            predecessor, sequence = (
                bytes_digest(canonical_bytes(receipt)),
                prior.sequence + 1,
            )
        if isinstance(payload, (BatchUpload, BatchCreateBody)) and (
            kind != ("upload" if isinstance(payload, BatchUpload) else "create")
            or (isinstance(payload, BatchUpload) and self.manifest.capture != "full")
            or (payload.identity.relative_path is not None)
            != (self.manifest.capture == "full")
            or payload.identity != shard.input
            or (
                isinstance(payload, BatchCreateBody)
                and payload.member_count != shard.member_count
            )
        ):
            raise IntegrityError(
                "Verified Batch body differs from its sealed operation"
            )
        intent = self.register_intent(
            shard, kind, payload, remote_id, logical, sequence, predecessor
        )
        instance = intent.instance_id

        async def invoke_and_record() -> BatchOperationReceiptV1:
            def guard() -> None:
                self.forward_guard(intent)

            raw = await invoke_prepared_operation(
                self.adapter, intent, payload, self.budget, guard
            )
            self.checkpoint("after_batch_forward", instance)
            receipt = self.adapter.decode_receipt(raw, intent)
            self.accept_receipt(intent, receipt)
            return receipt

        try:
            receipt = await self.budget.call(invoke_and_record)
        except (TimeoutError, OSError):
            self.block_mutations = True
            return None
        if receipt.outcome != "accepted":
            self.block_mutations = True
        return receipt

    def register_intent(
        self,
        shard: BatchShardV1,
        kind: str,
        payload: bytes | BatchUpload | BatchCreateBody,
        remote_id: str | None,
        logical: str,
        sequence: int,
        predecessor: str | None,
    ) -> BatchOperationIntentV1:
        instance = semantic_digest("batch-operation-instance-v1", [logical, sequence])
        intent = BatchOperationIntentV1(
            run_id=self.run_id,
            shard_id=shard.shard_id,
            logical_id=logical,
            instance_id=instance,
            sequence=sequence,
            kind=kind,  # type: ignore[arg-type]
            service_id=self.adapter.identity,
            manifest_sha256=self.manifest_sha256,
            payload_sha256=(
                payload.identity.sha256
                if isinstance(payload, (BatchUpload, BatchCreateBody))
                else bytes_digest(payload)
            ),
            owner_token=self.token,
            remote_id=remote_id,
            predecessor_sha256=predecessor,
        )
        # Only SQL registration makes this immutable artifact a sender journal.
        artifact = put(self.repository, self.run_id, intent)
        if isinstance(payload, (BatchUpload, BatchCreateBody)):
            body = payload.identity
        elif self.manifest.capture == "full":
            body = self.store.put(payload, "application/json")
        else:
            body = self.store.hash_only(
                intent.payload_sha256, len(payload), "application/json"
            )
        record_operation_intent(
            self.repository,
            intent,
            artifact,
            body,
            owner_token=self.token,
            bind=self.bind_intent,
        )
        self.checkpoint("after_batch_intent", instance)
        return intent

    def bind_intent(self, intent: BatchOperationIntentV1) -> None:
        """Register any route-specific binding in the intent transaction."""

    async def submit(self) -> None:
        if stopped(self.repository, self.run_id):
            return
        assert self.prepared is not None
        for shard in rows(
            self.repository, "batch_preparations", self.run_id, self.shard_model
        ):
            accepted = self.repository.connection.execute(
                "SELECT 1 FROM submissions WHERE run_id=? AND batch_uid=? AND certainty='accepted'",
                (self.run_id, shard.shard_id),
            ).fetchone()
            if accepted:
                continue
            created = await self.submit_shard(shard, self.shard_payload(shard))
            if created is None or created.outcome != "accepted":
                return

    def shard_payload(self, shard: BatchShardV1) -> bytes:
        assert self.prepared is not None
        return verified_batch_payload(self.prepared, self.adapter, shard)

    async def submit_shard(
        self, shard: BatchShardV1, payload: bytes
    ) -> BatchOperationReceiptV1 | None:
        return await self.submit_payload(shard, payload)

    async def submit_payload(
        self, shard: BatchShardV1, payload: bytes | BatchUpload
    ) -> BatchOperationReceiptV1 | None:
        uploaded = await self.mutate(shard, "upload", payload)
        if uploaded is None or uploaded.outcome != "accepted":
            return None
        adapter = cast(NativeBatchAdapter, self.adapter)
        return await self.mutate(
            shard,
            "create",
            adapter.create_payload(self.manifest_sha256, shard, uploaded),
            uploaded.remote_id,
        )

    async def cancel_known(self) -> None:
        if not stopped(self.repository, self.run_id, "cancel_all"):
            return
        for shard in rows(
            self.repository, "batch_preparations", self.run_id, self.shard_model
        ):
            submission = self.accepted_submission(shard.shard_id)
            if submission is None:
                continue
            status = latest(
                self.repository,
                self.run_id,
                "status",
                submission.submission_id,
                self.status_model,
            )
            if status is not None and status.state in (
                "completed",
                "failed",
                "cancelled",
            ):
                continue
            await self.mutate(
                shard,
                "cancel",
                self.adapter.cancel_payload(
                    self.manifest_sha256, submission.submission_id, submission.remote_id
                ),
                submission.remote_id,
            )

    def accepted_submission(self, shard_id: str) -> SubmissionRecord | None:
        row = self.repository.connection.execute(
            "SELECT submission_id FROM submissions WHERE run_id=? AND batch_uid=? AND certainty='accepted'",
            (self.run_id, shard_id),
        ).fetchone()
        return self.repository.get_submission(self.run_id, row[0]) if row else None

    def accepted_jobs(self) -> Iterator[tuple[BatchShardV1, SubmissionRecord]]:
        for shard in rows(
            self.repository,
            "batch_preparations",
            self.run_id,
            self.shard_model,
            accepted_only=self.budget.waiting,
        ):
            submission = self.accepted_submission(shard.shard_id)
            if submission is not None and self.includes_wait_job(
                submission.submission_id
            ):
                yield shard, submission

    def includes_wait_job(self, submission_id: str) -> bool:
        scheduled = self.budget.scheduled
        return (
            scheduled is None
            or scheduled.scope is None
            or submission_id in scheduled.scope.receipts
        )

    def wait_create_receipt(
        self, shard: BatchShardV1, submission: SubmissionRecord
    ) -> BatchOperationReceiptV1:
        intent, receipt = self.accepted_create(submission)
        self.verify_create_binding(intent)
        return receipt

    def freeze_wait_jobs(self) -> None:
        scheduled = self.budget.scheduled
        if scheduled is None:
            return
        receipts: dict[str, str] = {}
        for shard, submission in self.accepted_jobs():
            self.budget.read_ready()
            receipt = self.wait_create_receipt(shard, submission)
            receipts[submission.submission_id] = bytes_digest(canonical_bytes(receipt))
        scope = CollectWaitScope(self.manifest_sha256, receipts)
        if scheduled.scope is not None and scheduled.scope != scope:
            raise IntegrityError("extended wait acceptance scope changed")
        scheduled.scope = scope

    async def poll(self) -> None:
        for poll_number in range(self.budget.options.max_polls):
            for shard, submission in self.accepted_jobs():
                await self.poll_job(shard, submission)
            if poll_number + 1 < self.budget.options.max_polls:
                await self.budget.call(
                    lambda: asyncio.sleep(self.budget.options.poll_interval_seconds)
                )

    async def poll_job(self, shard: BatchShardV1, submission: SubmissionRecord) -> bool:
        """Refresh an accepted job and report new terminal or source evidence."""
        remote_id = submission.remote_id
        assert remote_id is not None
        adapter = cast(NativeBatchAdapter, self.adapter)
        status = await self.budget.call(
            lambda: adapter.status(submission.submission_id, remote_id)
        )
        status = BatchStatusEvidenceV1.model_validate_json(canonical_bytes(status))
        if self.budget.waiting:
            self.budget.read_ready()
        if (status.submission_id, status.remote_id) != (
            submission.submission_id,
            remote_id,
        ):
            self.write_fact(
                "withheld",
                submission.submission_id,
                BatchDiagnosticV1(code="unsafe_evidence"),
            )
            return False
        previous = latest(
            self.repository,
            self.run_id,
            "status",
            submission.submission_id,
            BatchStatusEvidenceV1,
        )
        if (
            previous is not None
            and previous.state != "running"
            and status.state != previous.state
        ):
            self.write_fact(
                "conflict",
                submission.submission_id,
                BatchDiagnosticV1(code="conflicting_terminal"),
            )
            return False
        if self.budget.waiting:
            self.budget.read_ready()
        self.write_fact("status", submission.submission_id, status)
        return status.state != "running" and (
            previous is None or previous.state == "running"
        )

    def wait_status(self, submission: SubmissionRecord) -> BatchStatusEvidenceV1 | None:
        status = latest(
            self.repository,
            self.run_id,
            "status",
            submission.submission_id,
            self.status_model,
            require_retained=True,
        )
        if status is not None and (status.submission_id, status.remote_id) != (
            submission.submission_id,
            submission.remote_id,
        ):
            raise IntegrityError("status differs from its accepted job")
        return status

    def wait_sources(
        self,
        shard: BatchShardV1,
        submission: SubmissionRecord,
        status: BatchStatusEvidenceV1,
    ) -> Literal["ready", "pending", "settled", "failed"]:
        pending = False
        for source in ("output", "error"):
            _, cursor = self.result_cursor(shard, submission, source)
            if cursor is None or not cursor.exhausted:
                pending = True
            elif cursor.index_sha256 is None:
                raise IntegrityError("indexed source EOF lacks its index commitment")
        return "ready" if pending else "settled"

    async def collect_wait_ready(
        self, spec: RunSpecification | None, use_frozen_snapshot: bool
    ) -> None:
        """Finish at most one present source of an already accepted job."""
        self.open_sources(spec, use_frozen_snapshot)
        await self.collect()

    async def wait_collect(
        self, spec: RunSpecification | None, use_frozen_snapshot: bool
    ) -> Literal["ok", "partial", "error"]:
        self.freeze_wait_jobs()
        scheduled = self.budget.scheduled
        rounds = 0
        collected = terminal_progress = False
        self.budget.read_ready()
        while True:
            poll: list[tuple[BatchShardV1, SubmissionRecord]] = []
            ready = failed = False
            for shard, submission in self.accepted_jobs():
                self.accepted_create(submission)
                status = self.wait_status(submission)
                if status is None or status.state == "running":
                    poll.append((shard, submission))
                else:
                    if (
                        scheduled is not None
                        and not scheduled.advances_jobs
                        and status.state in ("failed", "cancelled")
                    ):
                        scheduled.interrupted = True
                    sources = self.wait_sources(shard, submission, status)
                    if sources == "pending":
                        poll.append((shard, submission))
                    ready |= sources == "ready"
                    failed |= sources == "failed"
            if failed:
                return "error"
            if ready and not collected:
                self.budget.read_ready()
                await self.collect_wait_ready(spec, use_frozen_snapshot)
                collected = True
                continue
            if not ready and not poll:
                return "ok"
            if (
                collected
                or terminal_progress
                or rounds == self.budget.options.max_polls
            ):
                if self.budget.scheduled is not None:
                    self.budget.scheduled.pending = True
                return "partial"
            if self.budget.scheduled is not None and self.budget.scheduled.interrupted:
                return "partial"
            if rounds:
                await self.budget.call(
                    lambda: asyncio.sleep(self.budget.options.poll_interval_seconds)
                )
            rounds += 1
            for shard, submission in poll:
                try:
                    terminal_progress = await self.poll_job(shard, submission)
                except OSError:
                    if self.budget.closed or self.budget.scheduled is not None:
                        raise
                if terminal_progress:
                    if scheduled is not None and scheduled.advances_jobs:
                        scheduled.local_progress = True
                    break

    def _withheld_result_digest(self, source_id: str, position: int) -> str:
        return semantic_digest("batch-withheld-v1", [source_id, position])

    def save_member(
        self,
        member: BatchMemberV1,
        submission: SubmissionRecord,
        source_id: str,
        position: int,
        raw: bytes,
        *,
        replay: bool = False,
    ) -> str:
        assert self.prepared is not None
        dependency, wire = reconstruct(self.prepared, self.adapter, member)
        screen = self.adapter.screen_replay if replay else self.adapter.screen_result
        screened = screen(raw, {member.member_key: wire})
        if screened is None:
            self.write_fact(
                "withheld",
                source_id + ":" + str(position),
                BatchDiagnosticV1(code="unsafe_evidence"),
            )
            return self._withheld_result_digest(source_id, position)
        return self.save_screened_member(
            member,
            submission,
            source_id,
            position,
            raw,
            screened,
            dependency,
            wire.output_commitment.contract,
        )

    def save_screened_member(
        self,
        member: BatchMemberV1,
        submission: SubmissionRecord,
        source_id: str,
        position: int,
        raw: bytes,
        screened: ScreenedBatchRow,
        dependency: RequestDependency,
        contract: AssessmentOutputContract,
        settle: Callable[[], None] | None = None,
    ) -> str:
        assert self.prepared is not None
        _, response, reported, safe, exact = screened
        identity, usage = screened_batch_facts(
            self.manifest, member, submission, response, reported
        )
        observation_id = identity.observation_id
        assert observation_id is not None
        prior = read_reference(
            self.repository,
            self.run_id,
            f"batch/members/{member.member_key}.json",
            member_receipt_model(self.manifest.batch_context),
        )
        safe_sha = bytes_digest(safe)
        if settle is not None:
            settle()
        if prior is not None:
            if (
                prior.retained.sha256 != safe_sha
                or prior.usage != usage
                or prior.identity != identity
            ):
                self.write_fact(
                    "conflict",
                    member.member_key,
                    BatchDiagnosticV1(code="conflicting_member"),
                )
                return safe_sha
            receipt = prior
        else:
            retained = (
                self.store.put(safe, "application/json")
                if self.manifest.capture == "full"
                else self.store.hash_only(safe_sha, len(safe), "application/json")
            )
            receipt = self.build_member_receipt(
                response,
                identity=identity,
                member_key=member.member_key,
                source_id=source_id,
                source_position=position,
                observation_key=response.observation_key,
                kind=response.kind,
                capture=self.manifest.capture,
                original=self.store.hash_only(
                    bytes_digest(raw), len(raw), "application/json"
                )
                if exact
                else None,
                retained=retained,
                disposition="exact" if exact else "redacted",
                usage=usage,
            )
        if settle is not None:
            settle()
        artifact = put(
            self.repository,
            self.run_id,
            receipt,
            reference=f"batch/members/{member.member_key}.json",
        )
        self.checkpoint("after_batch_member_receipt", member.member_key)
        if settle is not None:
            settle()
        with self.repository.execution_transaction(self.run_id, self.token):
            if settle is not None:
                settle()
            register(self.repository, self.run_id, receipt.retained)
            register(self.repository, self.run_id, artifact)
            existing = self.repository.connection.execute(
                "SELECT receipt_sha256 FROM batch_member_receipts WHERE run_id=? AND attempt_id=?",
                (self.run_id, member.attempt_id),
            ).fetchone()
            if existing is not None and existing[0] != artifact.sha256:
                raise IntegrityError("member receipt differs from its durable bridge")
            if existing is None:
                if settle is not None:
                    settle()
                self.repository.connection.execute(
                    "INSERT INTO batch_member_receipts VALUES (?,?,?,?,?,?,?,?,?)",
                    (
                        self.run_id,
                        submission.submission_id,
                        member.shard_id,
                        member.member_key,
                        member.attempt_id,
                        observation_id,
                        receipt.observation_key,
                        artifact.sha256,
                        canonical_bytes(receipt).decode(),
                    ),
                )
                self._record_member_observation(
                    ObservationRecord(
                        run_id=self.run_id,
                        observation_id=observation_id,
                        submission_id=submission.submission_id,
                        attempt_id=member.attempt_id,
                        observation_key=receipt.observation_key,
                        kind=receipt.kind,
                        raw_sha256=receipt.retained.sha256,
                    ),
                    receipt,
                    response,
                    fresh_receipt=prior is None,
                )
                self.repository.transition(
                    "attempt", self.run_id, member.attempt_id, "response_saved"
                )
        self.checkpoint("after_batch_member_observation", member.member_key)
        interpreted = interpret(
            self.adapter.parse(response, strict_output=True),
            self.prepared.spec,
            dependency,
            self.run_id,
            member.attempt_id,
            contract=contract,
        )
        results = tuple(
            result.model_copy(
                update={
                    "mode": "batch_native",
                    "manifest_sha256": self.manifest_sha256,
                    "prompt_path": member.prompt.relative_path,
                    "raw_response_path": receipt.retained.relative_path,
                }
            )
            for result in interpreted.results
        )
        if settle is not None:
            settle()
        with self.repository.execution_transaction(self.run_id, self.token):
            if settle is not None:
                settle()
            self.repository.commit_results(
                self.run_id,
                member.attempt_id,
                results,
                observation_id=observation_id,
                checkpoint=lambda: self.checkpoint(
                    "during_batch_results", member.member_key
                ),
            )
            if settle is not None:
                settle()
        self.checkpoint("after_batch_member_results", member.member_key)
        return safe_sha

    def _record_member_observation(
        self,
        observation: ObservationRecord,
        receipt: BatchMemberReceiptV1,
        response: ProviderResponse,
        *,
        fresh_receipt: bool,
    ) -> None:
        self.repository.record_observation(observation)

    def build_member_receipt(
        self, response: ProviderResponse, **fields: Any
    ) -> BatchMemberReceiptV1:
        return BatchMemberReceiptV1.model_validate(fields)

    def result_cursor(
        self, shard: BatchShardV1, submission: SubmissionRecord, source: str
    ) -> tuple[str, BatchCursorV1 | None]:
        source_id = semantic_digest(
            "batch-result-source-v1",
            [submission.submission_id, source, shard.context.fixture_sha256],
        )
        cursor = latest(
            self.repository,
            self.run_id,
            "cursor",
            source_id,
            BatchCursorV1,
            require_retained=self.budget.waiting,
        )
        if cursor is not None and (
            cursor.run_id,
            cursor.submission_id,
            cursor.source_id,
        ) != (self.run_id, submission.submission_id, source_id):
            raise IntegrityError("batch cursor differs from its accepted source")
        return source_id, cursor

    async def collect(self) -> None:
        adapter = cast(NativeBatchAdapter, self.adapter)
        assert self.prepared is not None
        for shard, submission in self.accepted_jobs():
            if self.budget.waiting:
                status = self.wait_status(submission)
                if status is None or status.state == "running":
                    continue
            members = list(members_for(self.prepared, shard.shard_id))
            complete = all(
                self.repository.get_results_for_attempt(self.run_id, m.attempt_id)
                for m in members
            )
            if complete:
                for member in members:
                    self.budget.read_ready()
                    prior = read_reference(
                        self.repository,
                        self.run_id,
                        f"batch/members/{member.member_key}.json",
                        BatchMemberReceiptV1,
                    )
                    if prior is None or (
                        prior.identity.attempt_id,
                        prior.identity.submission_id,
                        prior.member_key,
                    ) != (
                        member.attempt_id,
                        submission.submission_id,
                        member.member_key,
                    ):
                        raise IntegrityError(
                            "completed batch member lacks matching evidence"
                        )
                    self.store.verify(prior.retained)
                source_cursors = (
                    self.result_cursor(shard, submission, source)[1]
                    for source in ("output", "error")
                )
                if all(
                    cursor is not None and cursor.exhausted for cursor in source_cursors
                ):
                    continue
            if shard.context != self.adapter.context():
                raise IntegrityError("unfinished shard requires its original fixture")
            by_key = {m.member_key: m for m in members}
            compiled = [
                (
                    m.member_key,
                    m.position,
                    reconstruct(self.prepared, self.adapter, m)[1],
                )
                for m in members
            ]
            expected_wires = {key: wire for key, _, wire in compiled}
            # Full receipts recover without any service read or new invocation.
            for member in members:
                self.budget.read_ready()
                prior = read_reference(
                    self.repository,
                    self.run_id,
                    f"batch/members/{member.member_key}.json",
                    BatchMemberReceiptV1,
                )
                if prior is not None:
                    self.store.verify(prior.retained)
                    if (
                        prior.retained.relative_path is not None
                        and not self.repository.get_results_for_attempt(
                            self.run_id, member.attempt_id
                        )
                    ):
                        self.budget.reconcile_step()
                        self.save_member(
                            member,
                            submission,
                            prior.source_id,
                            prior.source_position,
                            self.store.read(prior.retained),
                        )
            for source in ("output", "error"):
                source_id, cursor = self.result_cursor(shard, submission, source)
                if cursor is not None and cursor.exhausted:
                    continue
                assert submission.remote_id is not None
                remote_id = submission.remote_id
                try:
                    returned_source = await self.budget.call(
                        lambda submission=submission, source=source: (
                            adapter.result_source(submission.submission_id, source)
                        )
                    )
                    if returned_source != source_id:
                        raise BatchEvidenceWithheld(
                            "result source differs from immutable scope"
                        )
                    commitment, raw_index = await self.budget.call(
                        lambda submission=submission, remote_id=remote_id, source=source, compiled=compiled: (
                            adapter.result_index(
                                submission.submission_id,
                                remote_id,
                                source,
                                compiled,
                            )
                        )
                    )
                    commitment = BatchSourceCommitmentV1.model_validate(commitment)
                    self.budget.bytes += len(raw_index) + len(
                        canonical_bytes(commitment)
                    )
                    if self.budget.bytes > (
                        self.budget.options.max_result_rows
                        * self.manifest.batch_context.limits.max_record_bytes
                    ):
                        raise BudgetExhausted
                    if (
                        len(raw_index)
                        > self.manifest.batch_context.limits.max_record_bytes
                    ):
                        raise IntegrityError("result index exceeds its metadata bound")
                    index = BatchSourceIndexV1.model_validate_json(raw_index)
                    scope = result_index_scope(
                        shard.context.service_id,
                        submission.submission_id,
                        submission.remote_id,
                        source_id,
                        compiled,
                    )
                    # Only typed, scoped metadata may be hashed; the root is service-owned.
                    if (
                        commitment.source_id != source_id
                        or commitment.scope_sha256 != scope
                        or index.scope_sha256 != scope
                        or canonical_bytes(index) != raw_index
                        or bytes_digest(raw_index) != commitment.index_sha256
                        or (
                            cursor is not None
                            and cursor.index_sha256 is not None
                            and cursor.index_sha256 != commitment.index_sha256
                        )
                    ):
                        raise IntegrityError(
                            "batch result index differs from original commitment"
                        )
                except BatchEvidenceWithheld:
                    self.write_fact(
                        "withheld", source_id, BatchDiagnosticV1(code="unsafe_evidence")
                    )
                    if self.budget.waiting:
                        if self.budget.scheduled is not None:
                            self.budget.scheduled.interrupted = True
                        return
                    continue
                prefix = bytes_digest(b"judgmentllm.batch-result-prefix.v1\n")
                position = cursor.position if cursor is not None else 0
                if index.prefix_sha256[0] != prefix or (
                    position >= len(index.prefix_sha256)
                    or (
                        cursor is not None
                        and cursor.prefix_sha256 != index.prefix_sha256[position]
                    )
                ):
                    raise IntegrityError("batch result prefix differs from its cursor")
                prefix = index.prefix_sha256[position]
                verified_cursor = BatchCursorV1(
                    run_id=self.run_id,
                    submission_id=submission.submission_id,
                    source_id=source_id,
                    position=position,
                    prefix_sha256=prefix,
                    index_sha256=commitment.index_sha256,
                )
                buffer = bytearray()
                stream = adapter.results(
                    submission.submission_id,
                    submission.remote_id,
                    source,
                    compiled,
                    verified_cursor,
                )
                try:
                    while True:
                        try:
                            chunk = await self.budget.call(
                                lambda stream=stream: anext(stream)
                            )
                        except StopAsyncIteration:
                            if buffer:
                                raise IntegrityError(
                                    "batch result source ended within a record"
                                ) from None
                            if position != len(index.prefix_sha256) - 1:
                                raise IntegrityError(
                                    "batch source EOF differs from its immutable index"
                                ) from None
                            if self.budget.waiting:
                                self.budget.read_ready()
                            self.write_fact(
                                "cursor",
                                source_id,
                                BatchCursorV1(
                                    run_id=self.run_id,
                                    submission_id=submission.submission_id,
                                    source_id=source_id,
                                    position=position,
                                    prefix_sha256=prefix,
                                    index_sha256=commitment.index_sha256,
                                    exhausted=True,
                                ),
                            )
                            break
                        self.budget.bytes += len(chunk)
                        if len(chunk) > 65_536:
                            raise IntegrityError(
                                "batch result chunk exceeds the protocol bound"
                            )
                        maximum = (
                            self.budget.options.max_result_rows
                            * self.manifest.batch_context.limits.max_record_bytes
                        )
                        if self.budget.bytes > maximum:
                            raise BudgetExhausted
                        buffer.extend(chunk)
                        if (
                            len(buffer)
                            > self.manifest.batch_context.limits.max_record_bytes
                            and b"\n" not in buffer
                        ):
                            raise IntegrityError(
                                "batch result record exceeds its sealed limit"
                            )
                        while b"\n" in buffer:
                            self.budget.read_ready()
                            if (
                                self.budget.result_rows
                                >= self.budget.options.max_result_rows
                            ):
                                if self.budget.scheduled is not None:
                                    return
                                raise BudgetExhausted
                            self.budget.result_rows += 1
                            raw, _, rest = buffer.partition(b"\n")
                            buffer = bytearray(rest)
                            if (
                                len(raw)
                                > self.manifest.batch_context.limits.max_record_bytes
                            ):
                                raise IntegrityError(
                                    "batch result record exceeds its sealed limit"
                                )
                            screened = self.adapter.screen_result(
                                bytes(raw), expected_wires
                            )
                            if screened is None:
                                digest = self._withheld_result_digest(
                                    source_id, position
                                )
                            else:
                                digest = bytes_digest(screened[3])
                            next_prefix = semantic_digest(
                                "batch-result-prefix-step-v1",
                                [prefix, position, digest],
                            )
                            if (
                                position + 1 >= len(index.prefix_sha256)
                                or next_prefix != index.prefix_sha256[position + 1]
                            ):
                                if (
                                    screened is not None
                                    and read_reference(
                                        self.repository,
                                        self.run_id,
                                        f"batch/members/{screened[0]}.json",
                                        BatchMemberReceiptV1,
                                    )
                                    is not None
                                ):
                                    self.write_fact(
                                        "conflict",
                                        screened[0],
                                        BatchDiagnosticV1(code="conflicting_member"),
                                    )
                                    return
                                raise IntegrityError(
                                    "batch result row differs from immutable index"
                                )
                            if screened is None:
                                self.write_fact(
                                    "withheld",
                                    source_id + ":" + str(position),
                                    BatchDiagnosticV1(code="unsafe_evidence"),
                                )
                            else:
                                self.save_member(
                                    by_key[screened[0]],
                                    submission,
                                    source_id,
                                    position,
                                    bytes(raw),
                                )
                            prefix = next_prefix
                            position += 1
                            self.write_fact(
                                "cursor",
                                source_id,
                                BatchCursorV1(
                                    run_id=self.run_id,
                                    submission_id=submission.submission_id,
                                    source_id=source_id,
                                    position=position,
                                    prefix_sha256=prefix,
                                    index_sha256=commitment.index_sha256,
                                ),
                            )
                            self.checkpoint("after_batch_cursor", source_id)
                            if (
                                self.budget.result_rows
                                >= self.budget.options.max_result_rows
                            ):
                                if self.budget.scheduled is not None:
                                    return
                                raise BudgetExhausted
                finally:
                    if self.budget.waiting:
                        await self.budget.close_reader(stream)
                    else:
                        await stream.aclose()
                if self.budget.waiting:
                    return

    def finish(self) -> None:
        project_batch_finish(self.repository, self.run_id, self.token)


def project_batch_finish(repository: Repository, run_id: str, owner_token: str) -> None:
    if stopped(repository, run_id):
        return
    summary = repository.summary(run_id)
    if summary.results:
        target = (
            "completed"
            if summary.logical_completed_tasks == summary.tasks
            else "partial"
        )
        with repository.execution_transaction(run_id, owner_token):
            state = repository.get_run(run_id).state
            if state in ("submitted", "partial", "failed"):
                repository.transition("run", run_id, run_id, "running")
                state = "running"
            if state == "running":
                repository.transition("run", run_id, run_id, target)


def members_for_manifest(
    repository: Repository, run_id: str, shard_id: str
) -> Iterator[BatchMemberV1]:
    for row in repository.connection.execute(
        "SELECT record_json FROM batch_prepared_members WHERE run_id=? AND shard_id=? ORDER BY position",
        (run_id, shard_id),
    ):
        yield BatchMemberV1.model_validate_json(row[0])


def screened_batch_facts(
    manifest: NativeBatchManifest,
    member: BatchMemberV1,
    submission: SubmissionRecord,
    response: ProviderResponse,
    reported: ReportedUsageInput,
) -> tuple[EvidenceIdentity, ProviderUsage]:
    """Bind screened usage and observation to the original scientific member."""
    expected_key = semantic_digest(
        "batch-observation-v1",
        [member.member_key, "error" if response.kind != "response" else "output"],
    )
    if response.observation_key != expected_key:
        raise IntegrityError("batch observation key differs from sealed attribution")
    observation_id = semantic_digest(
        "batch-observation-id-v1", [submission.submission_id, member.member_key]
    )
    identity = EvidenceIdentity(
        run_id=member.run_id,
        request_uid=member.request_uid,
        attempt_id=member.attempt_id,
        submission_id=submission.submission_id,
        observation_id=observation_id,
    )
    usage = ProviderUsage.model_validate(
        {
            **identity.model_dump(exclude={"schema_version"}),
            **reported.model_dump(exclude={"schema_version"}),
            "provider": manifest.generation.provider,
            "endpoint": manifest.generation.endpoint,
            "requested_model": manifest.generation.model,
            "observation_kind": response.kind,
            "invocation_kind": "native_batch",
            **(
                response.evidence.observation_context.model_dump(
                    exclude={"schema_version"}
                )
                if response.evidence is not None
                and response.evidence.observation_context is not None
                else {}
            ),
        }
    )
    return identity, usage


def project_operation_receipt(
    repository: Repository,
    intent: BatchOperationIntentV1,
    receipt: BatchOperationReceiptV1,
    artifact: ArtifactIdentity,
    *,
    owner_token: str,
) -> None:
    """Project an independently validated provider disposition under ownership."""
    run_id = intent.run_id
    with repository.execution_transaction(run_id, owner_token):
        register(repository, run_id, artifact)
        if (
            repository.connection.execute(
                "SELECT 1 FROM batch_facts WHERE run_id=? AND kind='operation' AND entity_id=? AND receipt_sha256=?",
                (run_id, intent.instance_id, artifact.sha256),
            ).fetchone()
            is None
        ):
            repository.connection.execute(
                "INSERT INTO batch_facts(run_id,kind,entity_id,receipt_sha256,record_json) VALUES (?,'operation',?,?,?)",
                (
                    run_id,
                    intent.instance_id,
                    artifact.sha256,
                    canonical_bytes(receipt).decode(),
                ),
            )
        if intent.kind == "create":
            submission = repository.get_submission(run_id, intent.instance_id)
            target = (
                "acknowledged"
                if receipt.outcome == "accepted"
                else "confirmed_not_submitted"
            )
            if submission.state in ("submitting", "uncertain"):
                repository.transition(
                    "submission",
                    run_id,
                    intent.instance_id,
                    target,
                    remote_id=receipt.remote_id,
                )
            if receipt.outcome == "accepted":
                repository.connection.execute(
                    "UPDATE batches SET remote_id=?,state='submitted' WHERE run_id=? AND batch_uid=? AND (remote_id IS NULL OR remote_id=?)",
                    (
                        receipt.remote_id,
                        run_id,
                        intent.shard_id,
                        receipt.remote_id,
                    ),
                )
                for member in members_for_manifest(repository, run_id, intent.shard_id):
                    attempt = repository.get_attempt(run_id, member.attempt_id)
                    if attempt.state == "prepared":
                        for state in ("claimed", "submitting", "acknowledged"):
                            repository.transition(
                                "attempt", run_id, member.attempt_id, state
                            )
                        request = repository.get_request(run_id, member.request_uid)
                        if request.state != "active":
                            repository.transition(
                                "request",
                                run_id,
                                member.request_uid,
                                "active",
                                authorization_id=attempt.authorization_id,
                            )
                        for task in repository.attempt_task_ids(
                            run_id, member.attempt_id
                        ):
                            if repository.get_task(run_id, task).state != "active":
                                repository.transition(
                                    "task",
                                    run_id,
                                    task,
                                    "active",
                                    authorization_id=attempt.authorization_id,
                                )


def verify_operation_receipt(
    adapter: BatchReceiptDecoder,
    intent: BatchOperationIntentV1,
    receipt: BatchOperationReceiptV1,
) -> BatchOperationReceiptV1:
    """Apply the provider's receipt validator and original nonacceptance fence."""
    checked = adapter.decode_receipt(canonical_bytes(receipt), intent)
    fence = checked.fence
    if (
        checked.outcome != "unresolved"
        and fence is not None
        and (
            fence.instance_id != intent.instance_id
            or fence.service_id != intent.service_id
            or fence.intent_sha256 != bytes_digest(canonical_bytes(intent))
            or fence.sender_token != intent.owner_token
        )
    ):
        raise IntegrityError("nonacceptance fence differs from earlier sender")
    return checked


def original_operation_id(
    run_id: str, shard_id: str, kind: str, remote_id: str | None
) -> tuple[str, str]:
    logical = semantic_digest(
        "batch-logical-operation-v1", [run_id, shard_id, kind, remote_id]
    )
    return logical, semantic_digest("batch-operation-instance-v1", [logical, 1])


def verified_batch_payload(
    prepared: PreparedRun, adapter: BatchAdapter, shard: BatchShardV1
) -> bytes:
    """Reconstruct sealed outbound bytes under the owning local read scope."""
    manifest = prepared.manifest
    if (
        not isinstance(manifest, NativeBatchManifest)
        or shard.context != adapter.context()
    ):
        raise IntegrityError("unfinished shard requires its original fixture")
    payload, media = frame_shard(
        manifest.batch_context,
        (
            encode_row(member.member_key, reconstruct(prepared, adapter, member)[1])
            for member in members_for(prepared, shard.shard_id)
        ),
    )
    if (bytes_digest(payload), len(payload), media) != (
        shard.input.sha256,
        shard.input.byte_length,
        shard.input.media_type,
    ):
        raise IntegrityError("batch shard bytes differ from seal")
    return payload


async def invoke_prepared_operation(
    adapter: BatchAdapter,
    intent: BatchOperationIntentV1,
    payload: bytes | BatchUpload | BatchCreateBody,
    budget: InvocationBudget,
    guard: Callable[[], None],
) -> bytes:
    """Use the existing provider-specific forwarding boundary."""
    if isinstance(payload, BatchCreateBody):
        if not isinstance(adapter, DirectCreateBatchAdapter):
            raise IntegrityError("Batch adapter cannot send a verified create body")
        return await adapter.invoke_direct_create(intent, payload, guard)
    if isinstance(payload, BatchUpload):
        if not isinstance(adapter, FileUploadBatchAdapter):
            raise IntegrityError("Batch adapter cannot send a verified upload")
        return await adapter.invoke_file_upload(intent, payload, guard)
    return await adapter.invoke(intent, budget.payload(payload), guard)


async def invoke_managed_batch_operation(
    executor: ManagedExecutor,
    adapter: BatchAdapter,
    budget: InvocationBudget,
    intent: BatchOperationIntentV1,
    body: ArtifactIdentity,
    payload: bytes | BatchUpload | BatchCreateBody,
    *,
    evidence_bytes: int,
    admission_limit: int,
    bind: Callable[[AuthorityRepository, BatchOperationIntentV1], None],
    fault: Fault | None = None,
    dispatch: ManagedBatchDispatchV1 | None = None,
    bind_receipt: Callable[[AuthorityRepository, BatchOperationReceiptV1], None]
    | None = None,
) -> BatchOperationReceiptV1 | None:
    """Forward a route-admitted operation using its checked, one-use authority."""
    from judgmentllm.providers.anthropic_batch import AnthropicBatchAdapter
    from judgmentllm.providers.batch_mock import MockBatchAdapter
    from judgmentllm.providers.openai_batch import OpenAIBatchAdapter

    if not (
        isinstance(adapter, MockBatchAdapter)
        or isinstance(adapter, OpenAIBatchAdapter)
        and dispatch is not None
        and dispatch.action in ("submit", "advance", "retry")
        and intent.kind in ("upload", "create")
        or isinstance(adapter, AnthropicBatchAdapter)
        and dispatch is not None
        and dispatch.action in ("submit", "advance", "retry")
        and intent.kind == "create"
        and isinstance(payload, BatchCreateBody)
    ):
        raise LifecycleError(
            "unsupported_capability",
            "Managed production Batch operations require their qualified provider controller.",
        )
    if intent.service_id != adapter.identity or (
        payload.identity != body
        if isinstance(payload, (BatchUpload, BatchCreateBody))
        else (bytes_digest(payload), len(payload)) != (body.sha256, body.byte_length)
    ):
        raise IntegrityError(
            "Managed Batch transport differs from the admitted intent."
        )
    permit = executor.commit_batch_intent(
        intent,
        body,
        evidence_bytes=evidence_bytes,
        admission_limit=admission_limit,
        bind=bind,
        dispatch=dispatch,
    )

    async def record() -> BatchOperationReceiptV1:
        raw = await invoke_prepared_operation(
            adapter, intent, payload, budget, lambda: permit.consume(intent.instance_id)
        )
        if fault is not None:
            fault("after_batch_forward", intent.instance_id)
        receipt = adapter.decode_receipt(raw, intent)
        commit_managed_operation_receipt(
            executor, adapter, intent, receipt, bind=bind_receipt
        )
        return receipt

    try:
        return await budget.call(record)
    except (TimeoutError, OSError):
        return None


def commit_managed_operation_receipt(
    executor: ManagedExecutor,
    adapter: BatchReceiptDecoder,
    intent: BatchOperationIntentV1,
    receipt: BatchOperationReceiptV1,
    *,
    bind: Callable[[AuthorityRepository, BatchOperationReceiptV1], None] | None = None,
) -> bool:
    """Bind a terminal Batch receipt and its projection in one reserved commit."""
    if intent.run_id != executor.run_id or adapter.identity != intent.service_id:
        raise IntegrityError(
            "Managed Batch receipt differs from its original operation."
        )
    receipt = verify_operation_receipt(adapter, intent, receipt)
    if receipt.outcome == "unresolved":
        return False
    run_id = executor.run_id
    raw = canonical_bytes(receipt)
    with (
        storage_write("recording a Batch provider receipt", executor.root),
        executor.repository() as repository,
    ):
        if repository.get_run(run_id).provider != "mock":
            read_batch_dispatch(repository, intent)
        record = repository.connection.execute(
            "SELECT intent_sha256, record_json FROM batch_operations WHERE run_id=? AND instance_id=?",
            (run_id, intent.instance_id),
        ).fetchone()
        encoded = canonical_bytes(intent)
        if record is None or tuple(record) != (bytes_digest(encoded), encoded.decode()):
            raise IntegrityError(
                "Managed Batch receipt lacks its exact checked intent."
            )
        if read_registered_metadata(repository, run_id, record[0]) != encoded:
            raise IntegrityError(
                "Managed Batch receipt differs from its retained intent."
            )
        members = 0
        if intent.kind == "create" and receipt.outcome == "accepted":
            existing = repository.connection.execute(
                "SELECT 1 FROM submissions WHERE run_id=? AND remote_id=? "
                "AND certainty='accepted' AND submission_id<>? LIMIT 1",
                (run_id, receipt.remote_id, intent.instance_id),
            ).fetchone()
            if existing is not None:
                raise IntegrityError(
                    "Managed Batch job belongs to another accepted submission."
                )
            (members,) = repository.connection.execute(
                "SELECT count(*) FROM batch_prepared_members WHERE run_id=? AND shard_id=?",
                (run_id, intent.shard_id),
            ).fetchone()
        charged = ReservedEvidence(
            run_id,
            intent.instance_id,
            semantic_digest("managed-batch-operation-receipt-v1", receipt),
            64 * 1024 + 32 * 1024 * members + 4 * len(raw),
        )

        def project() -> None:
            artifact = put(
                repository,
                run_id,
                receipt,
                reference=BatchSession.receipt_reference(intent.instance_id),
            )
            if bind is not None:
                register(repository, run_id, artifact)
                bind(repository, receipt)
            project_operation_receipt(
                repository, intent, receipt, artifact, owner_token=executor.owner.token
            )
            if intent.kind != "create" or receipt.outcome == "not_accepted":
                repository.release_operation_capacity(run_id, intent.instance_id)

        return repository.record_reserved_fact(charged, executor.owner.token, project)
