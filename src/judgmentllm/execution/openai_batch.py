"""Bounded ready-first collection for immutable OpenAI Files sources.

The append-only selection/admission facts reuse schema 4's cursor namespace;
scientific attempts and submission operation allowances are never reused here.
"""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Callable, Generator, Iterator, Mapping
from contextlib import contextmanager
from datetime import datetime
from hashlib import sha256
from math import ceil
from tempfile import TemporaryFile
from typing import Any, Literal, cast

from judgmentllm.batch_models import (
    OPENAI_BATCH_ROLES,
    OPENAI_ORDINARY_RESULT_RECORD_BYTES,
    OPENAI_ORDINARY_RETRY_SOURCE_BYTES,
    BatchCursorV1,
    BatchDiagnosticV1,
    BatchMemberReceiptV1,
    BatchMemberV1,
    BatchOperationIntentV1,
    BatchOperationReceiptV1,
    BatchShardV1,
    BatchStatusEvidenceV1,
    OpenAIBatchAbsentV1,
    OpenAIBatchAdmissionV1,
    OpenAIBatchCollectionV1,
    OpenAIBatchProjectionV1,
    OpenAIBatchReadyV1,
    OpenAIBatchRole,
    OpenAIBatchSelectionV1,
    OpenAIBatchShardV1,
    OpenAIBatchSourceBindingV1,
    OpenAIBatchStatusV1,
)
from judgmentllm.config import RunSpecification
from judgmentllm.execution import _openai_batch_failure
from judgmentllm.execution._openai_batch_admission import (
    require_current,
    requires_study_approval,
)
from judgmentllm.execution.native_batch import (
    BatchSession,
    BudgetExhausted,
    InvocationBudget,
)
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.openai_batch_transport import (
    ROUTES,
    PreparedOpenAIBatchRequest,
    require_sdk,
)
from judgmentllm.output_contracts import decode_assessment_output
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import (
    IntegrityError,
    ObservationRecord,
    PersistenceError,
    SubmissionRecord,
)
from judgmentllm.persistence.native_batch import fact as durable_fact
from judgmentllm.persistence.native_batch import (
    latest,
    put,
    read_reference,
    read_registered_metadata,
)
from judgmentllm.persistence.repository import Repository
from judgmentllm.planning import CapabilityProfile, stable_id
from judgmentllm.preparation import open_prepared_run
from judgmentllm.preparation.batch import (
    encode_row,
    initial_batch_member_ids,
    members_for,
    reconstruct,
)
from judgmentllm.preparation.manifest import ExecutableRunManifestV13
from judgmentllm.preparation.session import PreparedRun, RequestDependency
from judgmentllm.providers.batch_protocol import (
    BatchCreateBody,
    BatchEvidenceWithheld,
    BatchSourceOverrun,
    BatchUpload,
)
from judgmentllm.providers.openai_batch import CONTROL_MAX_BYTES, OpenAIBatchAdapter
from judgmentllm.providers.openai_batch_diagnostics import (
    PREFIX,
    RESULT_SCREEN_PREFIX,
    OpenAIBatchDiagnosticV1,
    OpenAIBatchResultScreenV1,
)
from judgmentllm.providers.openai_batch_response import (
    OpenAIBatchResponse,
    ScreenedResult,
    uses_responses_request_uuid,
)
from judgmentllm.providers.protocol import ProviderResponse

_ORIGINAL_OUTPUT_REPLAY_EXTRA_SECONDS = 30
_ORIGINAL_OUTPUT_COLLECT_ONLY_REPLAY_EXTRA_SECONDS = 60
_SOURCE_IDLE_SECONDS = 30
# Bound one progressing source even when the caller authorizes a 24-hour wait.
# The byte allowance covers transport and replay; the member allowance covers
# bounded local scientific verification and commits.
_SOURCE_BYTES_PER_SECOND = 128 * 1024
_SOURCE_MEMBERS_PER_SECOND = 16

_TERMINAL_ERRORS = frozenset(
    {
        "collection_no_progress",
        "source_limit",
        "source_conflict",
        "source_overrun",
        "source_underrun",
        "source_framing",
        "unsafe_metadata",
    }
)


def fact(*args: Any, **kwargs: Any) -> str:
    try:
        return durable_fact(*args, **kwargs)
    except OSError:
        raise PersistenceError(
            "OpenAI Batch evidence could not be durably published"
        ) from None


def source_id(
    manifest_sha256: str, shard_id: str, submission_id: str, role: str
) -> str:
    return semantic_digest(
        "openai-batch-source-slot-v1", [manifest_sha256, shard_id, submission_id, role]
    )


def result_prefix(source: str) -> str:
    return semantic_digest("openai-batch-prefix-v1", [source])


def responses_withheld_digest(source: str, position: int) -> str:
    return semantic_digest("openai-batch-withheld-v2", [source, position])


def extend_result_prefix(prefix: str, position: int, digest: str) -> str:
    return semantic_digest("batch-result-prefix-step-v1", [prefix, position, digest])


def collector_eof_event(binding: OpenAIBatchSourceBindingV1) -> str:
    return "openai-collector-eof-v1:" + bytes_digest(canonical_bytes(binding))


def job_scope(status: OpenAIBatchStatusV1) -> tuple[str, ...]:
    return (
        status.submission_id,
        status.remote_id,
        status.input_file_id,
        status.endpoint,
        status.state,
        status.provider_state,
    )


def merge_terminal(
    previous: OpenAIBatchStatusV1, current: OpenAIBatchStatusV1
) -> OpenAIBatchStatusV1 | None:
    if job_scope(previous) != job_scope(current):
        return None
    for role in OPENAI_BATCH_ROLES:
        if previous.knows_role(role) and current.knows_role(role):
            if previous.file_for(role) != current.file_for(role):
                return None
    return current.model_copy(
        update={
            "output_file_id": current.output_file_id or previous.output_file_id,
            "error_file_id": current.error_file_id or previous.error_file_id,
            "absent_roles": tuple(
                role
                for role in OPENAI_BATCH_ROLES
                if role in previous.absent_roles or role in current.absent_roles
            ),
        }
    )


def verify_ready_role(
    ready: OpenAIBatchReadyV1,
    pinned: OpenAIBatchStatusV1,
    current: OpenAIBatchStatusV1,
    run_id: str,
    seal: str,
    shard_id: str,
    role: OpenAIBatchRole,
) -> None:
    if ready != OpenAIBatchReadyV1(
        run_id=run_id,
        manifest_sha256=seal,
        shard_id=shard_id,
        submission_id=current.submission_id,
        source_id=source_id(seal, shard_id, current.submission_id, role),
        role=role,
        status_sha256=ready.status_sha256,
    ):
        raise IntegrityError("ready source differs from its accepted job")
    if job_scope(pinned) != job_scope(current) or (
        pinned.knows_role(role)
        and (
            not current.knows_role(role)
            or pinned.file_for(role) != current.file_for(role)
        )
    ):
        raise IntegrityError("ready source terminal association changed")


def project_openai_status(
    repository: Repository,
    run_id: str,
    token: str,
    seal: str,
    shard_id: str,
    status: OpenAIBatchStatusV1,
    projected_role: Callable[
        [str, OpenAIBatchStatusV1, OpenAIBatchRole],
        tuple[OpenAIBatchReadyV1, OpenAIBatchStatusV1] | None,
    ],
) -> None:
    """Keep the first terminal association for each result-file role."""
    with repository.execution_transaction(run_id, token):
        digest = fact(repository, run_id, token, "status", status.submission_id, status)
        if status.state == "running":
            return
        for role in OPENAI_BATCH_ROLES:
            prior = projected_role(shard_id, status, role)
            if not status.knows_role(role) or (
                prior is not None and prior[1].knows_role(role)
            ):
                continue
            source = source_id(seal, shard_id, status.submission_id, role)
            ready = OpenAIBatchReadyV1(
                run_id=run_id,
                manifest_sha256=seal,
                shard_id=shard_id,
                submission_id=status.submission_id,
                source_id=source,
                role=role,
                status_sha256=digest,
            )
            fact(repository, run_id, token, "cursor", "openai-ready:" + source, ready)
            if role in status.absent_roles:
                fact(
                    repository,
                    run_id,
                    token,
                    "cursor",
                    "openai-absent:" + source,
                    OpenAIBatchAbsentV1(ready=ready),
                )


def ready_sources(repository: Repository, run_id: str) -> Iterator[OpenAIBatchReadyV1]:
    for row in repository.connection.execute(
        "SELECT r.record_json FROM batch_facts r WHERE r.run_id=? AND r.kind='cursor' "
        "AND r.entity_id LIKE 'openai-ready:%' AND NOT EXISTS(SELECT 1 FROM batch_facts n "
        "WHERE n.run_id=r.run_id AND n.kind=r.kind AND n.entity_id=r.entity_id AND n.fact_seq>r.fact_seq)",
        (run_id,),
    ):
        yield OpenAIBatchReadyV1.model_validate_json(row[0])


def source_state(
    repository: Repository, run_id: str, source: str
) -> OpenAIBatchAdmissionV1 | None:
    return latest(
        repository,
        run_id,
        "cursor",
        "openai-admission:" + source,
        OpenAIBatchAdmissionV1,
    )


def collection_summary(repository: Repository, run_id: str) -> OpenAIBatchCollectionV1:
    from judgmentllm.batch_models import OpenAIBatchCollectionV1

    failed = pending = 0
    codes: set[str] = set()
    for ready in ready_sources(repository, run_id):
        state = source_state(repository, run_id, ready.source_id)
        if state is not None and state.code in _TERMINAL_ERRORS:
            failed += 1
            codes.add(state.code)
        elif not source_done(repository, run_id, ready):
            pending += 1
    return OpenAIBatchCollectionV1(
        failed_sources=failed,
        pending_sources=pending,
        codes=tuple(sorted(codes)),
    )


def source_done(repository: Repository, run_id: str, ready: OpenAIBatchReadyV1) -> bool:
    source = ready.source_id
    cursor = latest(repository, run_id, "cursor", source, BatchCursorV1)
    if cursor is not None and cursor.exhausted:
        return True
    absent = latest(
        repository, run_id, "cursor", "openai-absent:" + source, OpenAIBatchAbsentV1
    )
    if absent is None or absent.ready != ready:
        return False
    # A legacy null could have come from an omitted field.
    if repository.managed_authority:
        raw = read_registered_metadata(repository, run_id, ready.status_sha256)
    else:
        store = ArtifactStore(repository.run_directory(run_id), create=False)
        raw = store.read(repository.get_artifact(run_id, ready.status_sha256))
    status = OpenAIBatchStatusV1.model_validate_json(raw)
    return ready.role in status.absent_roles


def original_source_read_steps(size: int) -> int:
    """Replay, unread content and EOF verification with 16 KiB transport fragments."""
    return 66 + 4 * ceil(size / 16_384)


def original_upload_read_steps(size: int, *, reconciling: bool) -> int:
    """Account for both send reads or a fragmented reconciliation download."""
    return (
        ceil(size / 16_384) if reconciling else 2 * InvocationBudget.payload_steps(size)
    )


class _IndexedCollectionMembers(Mapping[str, PreparedOpenAIBatchRequest]):
    """Resolve verified request commitments by member key, one row at a time."""

    def __init__(
        self,
        prepared: PreparedRun,
        adapter: OpenAIBatchAdapter,
        shard: OpenAIBatchShardV1,
    ) -> None:
        self.prepared = prepared
        self.adapter = adapter
        self.shard = shard
        manifest = prepared.manifest
        if not isinstance(manifest, ExecutableRunManifestV13):
            raise IntegrityError("OpenAI Batch result lacks its original manifest")
        self._original = shard.ordinal < manifest.batch_shard_count
        self._member: BatchMemberV1 | None = None
        self._compiled: tuple[RequestDependency, PreparedOpenAIBatchRequest] | None = (
            None
        )

    def verify_roster(self, check: Callable[[], None]) -> None:
        # Stream the canonical batch-shard-members-v1 hash committed by prepare.
        # Check both ordered indexes before any member can reach normalization.
        digest = sha256(canonical_bytes([1, "batch-shard-members-v1"])[:-1] + b",[")
        count = 0
        start = None
        for offset, position, key in self.prepared.repository.connection.execute(
            "SELECT b.position,m.position,m.member_key FROM batch_members b "
            "LEFT JOIN batch_prepared_members m ON m.run_id=b.run_id "
            "AND m.shard_id=b.batch_uid AND m.attempt_id=b.attempt_id "
            "WHERE b.run_id=? AND b.batch_uid=? ORDER BY b.position",
            (self.shard.run_id, self.shard.shard_id),
        ):
            check()
            if position is None or key is None or offset != count:
                raise IntegrityError(
                    "OpenAI Batch collection member index is incomplete"
                )
            if start is None:
                start = position
            if position != start + count:
                raise IntegrityError("OpenAI Batch collection members changed order")
            if count:
                digest.update(b",")
            digest.update(canonical_bytes(key))
            count += 1
        digest.update(b"]]")
        if (count, digest.hexdigest()) != (
            self.shard.member_count,
            self.shard.membership_sha256,
        ):
            raise IntegrityError(
                "OpenAI Batch collection membership differs from its seal"
            )

    def member(self, key: str) -> BatchMemberV1:
        if self._member is not None and self._member.member_key == key:
            return self._member
        repository = self.prepared.repository
        row = repository.connection.execute(
            "SELECT receipt_sha256,record_json,attempt_id,position FROM batch_prepared_members "
            "WHERE run_id=? AND shard_id=? AND member_key=?",
            (self.shard.run_id, self.shard.shard_id, key),
        ).fetchone()
        if row is None:
            raise KeyError(key)
        raw = read_registered_metadata(repository, self.shard.run_id, row[0])
        member = BatchMemberV1.model_validate_json(raw)
        if (
            raw != row[1].encode()
            or canonical_bytes(member) != raw
            or (
                member.run_id,
                member.shard_id,
                member.member_key,
                member.attempt_id,
                member.position,
            )
            != (self.shard.run_id, self.shard.shard_id, key, row[2], row[3])
        ):
            raise IntegrityError("OpenAI Batch member differs from its sealed index")
        if self._original and (
            member.parent_receipt_sha256 is not None
            or (member.attempt_id, member.member_key)
            != initial_batch_member_ids(member.run_id, member.request_uid)
        ):
            raise IntegrityError(
                "OpenAI Batch original member identity differs from its seal"
            )
        self._member = member
        self._compiled = None
        return member

    def compiled(
        self, key: str
    ) -> tuple[RequestDependency, PreparedOpenAIBatchRequest]:
        member = self.member(key)
        if self._compiled is None:
            dependency, wire = reconstruct(self.prepared, self.adapter, member)
            if not isinstance(wire, PreparedOpenAIBatchRequest):
                raise IntegrityError("OpenAI Batch compilation differs from its route")
            self._compiled = dependency, wire
        return self._compiled

    def __getitem__(self, key: str) -> PreparedOpenAIBatchRequest:
        return self.compiled(key)[1]

    def __iter__(self) -> Iterator[str]:
        for row in self.prepared.repository.connection.execute(
            "SELECT member_key FROM batch_prepared_members WHERE run_id=? AND shard_id=?",
            (self.shard.run_id, self.shard.shard_id),
        ):
            yield row[0]

    def __len__(self) -> int:
        return self.shard.member_count


class OpenAIBatchSession(BatchSession):
    adapter: OpenAIBatchAdapter  # pyright: ignore[reportIncompatibleVariableOverride]
    manifest: ExecutableRunManifestV13  # pyright: ignore[reportIncompatibleVariableOverride]

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        try:
            assert isinstance(self.manifest, ExecutableRunManifestV13)
            assert isinstance(self.adapter, OpenAIBatchAdapter)
            if self.adapter.context() != self.manifest.batch_context:
                raise IntegrityError(
                    "OpenAI Batch context differs from the sealed route"
                )
            self.status_model = OpenAIBatchStatusV1
            self.adapter.budget = self.budget
            partition = self.manifest.ordinary_partition
            if partition is not None and partition.envelope_version == 3:
                self.adapter.upload_file_resolver = self.upload_payload_for_intent
            elif not self.budget.waiting:
                self.adapter.upload_resolver = self.upload_bytes
            self.adapter.publish_diagnostic = self.publish_diagnostic
            self.adapter.before_forward = self.check_forward
            self.retry_forward: (
                tuple[str, Callable[[BatchOperationIntentV1], None]] | None
            ) = None
            self.adapter.capture_ack = self.manifest.capture == "full"
            self.diagnostic_storage_failed = False
            self.selection_pending = False
            self.selection_progress = False
            self.collection_budget_unfit = False
            self.study_can_send = False
            self.ordinary_can_send = False
            self.original_account_guard: Callable[[], None] | None = None
            self.original_wave_guard: (
                Callable[[BatchOperationIntentV1], None] | None
            ) = None
            self.wave_creates: dict[
                str, tuple[BatchOperationIntentV1, BatchOperationReceiptV1]
            ] = {}
            self.study_expires_at: datetime | None = None
            self.verified_direct_create: (
                tuple[BatchOperationIntentV1, BatchOperationReceiptV1] | None
            ) = None
        except BaseException:
            self.close()
            raise

    def open_sources(
        self, spec: RunSpecification | None, use_frozen_snapshot: bool
    ) -> None:
        def capabilities(current: RunSpecification) -> CapabilityProfile:
            # Check restored study requests against the same facts as preparation.
            if requires_study_approval(self.manifest, current):
                return self.adapter.capabilities(current)
            return self.adapter.capabilities_for(
                current.provider, current.endpoint, current.model
            )

        self.prepared = open_prepared_run(
            self.run_id,
            store=self.root,
            spec=spec,
            capability_resolver=capabilities,
            owner_token=self.token,
            use_frozen_snapshot=use_frozen_snapshot,
            _indexed_openai_batch=(
                self.manifest.ordinary_partition is not None
                and self.manifest.ordinary_partition.envelope_version == 3
            ),
        )

    def write_fact(self, kind: str, entity: str, model: Any) -> None:
        fact(self.repository, self.run_id, self.token, kind, entity, model)

    def publish_diagnostic(self, record: OpenAIBatchDiagnosticV1) -> None:
        if self.budget.waiting:
            try:
                self.budget.read_ready()
            except (BudgetExhausted, asyncio.CancelledError):
                return
        if not self.diagnostic_storage_failed:
            try:
                self.write_fact("cursor", record.entity, record)
            except (OSError, PersistenceError, sqlite3.Error):
                self.diagnostic_storage_failed = True

    def check_diagnostic_storage(self) -> None:
        if self.diagnostic_storage_failed:
            raise PersistenceError(
                "OpenAI Batch diagnostic evidence could not be published"
            ) from None

    def check_forward(self) -> None:
        self.check_diagnostic_storage()
        if self.study_expires_at is not None:
            require_current(self.study_expires_at)
        if self.verified_direct_create is not None:
            self._require_create_reference(*self.verified_direct_create)
        if self.manifest.ordinary_partition is not None:
            if self.original_account_guard is None:
                raise IntegrityError("OpenAI Batch forward lacks its original account")
            self.original_account_guard()
            for original in self.wave_creates.values():
                self._require_create_reference(*original)

    def _require_create_reference(
        self, intent: BatchOperationIntentV1, receipt: BatchOperationReceiptV1
    ) -> None:
        if (
            read_reference(
                self.repository,
                self.run_id,
                self.receipt_reference(intent.instance_id),
                BatchOperationReceiptV1,
                bounded_reads=True,
            )
            != receipt
        ):
            raise IntegrityError("OpenAI direct Batch create receipt changed")

    def recover_verified_create(
        self,
        intent: BatchOperationIntentV1,
        receipt: BatchOperationReceiptV1,
        *,
        recheck_scope: bool = True,
    ) -> None:
        """Project only the exact receipt verified by ordinary direct admission."""
        self.repository.require_owner(self.run_id, self.token)
        submission = self.repository.get_submission(self.run_id, intent.instance_id)
        if self.create_intent(submission) != intent:
            raise IntegrityError("OpenAI direct Batch create intent changed")
        self._require_create_reference(intent, receipt)
        if submission.state in ("submitting", "uncertain"):
            self._project_recovered_create(submission, intent, receipt)
        elif submission.certainty != "accepted":
            raise IntegrityError("OpenAI direct Batch create is not recoverable")
        if self.manifest.ordinary_partition is not None:
            self.wave_creates[intent.shard_id] = (intent, receipt)
        else:
            self.verified_direct_create = (intent, receipt)
        if recheck_scope:
            self.check_forward()

    @contextmanager
    def diagnostic_boundary(self) -> Generator[None]:
        from judgmentllm.lifecycle import LifecycleError

        try:
            yield
        except (OSError, BudgetExhausted, BatchEvidenceWithheld, LifecycleError):
            self.check_diagnostic_storage()
            raise
        else:
            self.check_diagnostic_storage()

    def forward_guard(self, intent: BatchOperationIntentV1) -> None:
        super().forward_guard(intent)
        if self.retry_forward is not None and self.retry_forward[0] == intent.shard_id:
            self.retry_forward[1](intent)
        elif self.manifest.ordinary_partition is not None:
            if self.original_wave_guard is None:
                raise IntegrityError(
                    "OpenAI Batch forward lacks its wave authorization"
                )
            self.original_wave_guard(intent)

    async def mutate(
        self,
        shard: BatchShardV1,
        kind: str,
        payload: bytes | BatchUpload | BatchCreateBody,
        remote_id: str | None = None,
    ) -> BatchOperationReceiptV1 | None:
        if isinstance(payload, BatchCreateBody):
            raise IntegrityError("Responses Batch has no direct create body")
        retry_send = (
            self.retry_forward is not None
            and self.retry_forward[0] == shard.shard_id
            and kind in ("upload", "create")
        )
        if (
            self.manifest.native_comparative
            and not retry_send
            and (
                kind not in ("upload", "create")
                or not (self.study_can_send or self.ordinary_can_send)
            )
        ):
            return None
        if self.study_expires_at is not None:
            if not self.study_can_send or kind not in ("upload", "create"):
                return None
            require_current(self.study_expires_at)
        with self.diagnostic_boundary():
            return await super().mutate(shard, kind, payload, remote_id)

    async def submit_shard(
        self, shard: BatchShardV1, payload: bytes | BatchUpload
    ) -> BatchOperationReceiptV1 | None:
        assert self.prepared is not None
        if shard.ordinal >= self.manifest.batch_shard_count:
            raise LifecycleError(
                "unsupported_capability",
                "OpenAI Batch retry requires a verified original account and new upload authority",
            )
        if (
            self.study_expires_at is None
            and not self.ordinary_can_send
            and requires_study_approval(self.manifest, self.prepared.spec)
        ):
            raise LifecycleError(
                "validation",
                "OpenAI study Batch requires its exact seal and owner approval",
            )
        return await super().submit_payload(shard, payload)

    async def recover_operations(self) -> None:
        with self.diagnostic_boundary():
            await super().recover_operations()

    def accept_receipt(
        self, intent: BatchOperationIntentV1, receipt: BatchOperationReceiptV1
    ) -> None:
        if (
            intent.kind == "create"
            and receipt.outcome == "accepted"
            and (
                self.manifest.ordinary_partition is not None
                or (
                    self.retry_forward is not None
                    and self.retry_forward[0] == intent.shard_id
                )
            )
        ):
            self.assert_create_projection_consistent(intent, receipt)
        super().accept_receipt(intent, receipt)
        self.adapter.publish_receipt_diagnostic(intent.instance_id)
        approved = self.adapter.approved_ack
        if approved is not None and approved[0] == intent.instance_id:
            self.adapter.approved_ack = None
            try:
                self.store.publish_reference(
                    self.store.put(approved[1], "application/json"),
                    f"batch/openai-ack/{intent.instance_id}/{bytes_digest(canonical_bytes(receipt))}.json",
                )
            except (OSError, PersistenceError):
                raise PersistenceError(
                    "OpenAI Batch private acknowledgment could not be published"
                ) from None

    def publish_row_diagnostic(
        self,
        raw: bytes,
        source: str,
        position: int,
        member: str | None,
        kind: str | None,
    ) -> None:
        if (
            latest(
                self.repository,
                self.run_id,
                "cursor",
                f"{PREFIX}row:{source}:{position}",
                OpenAIBatchDiagnosticV1,
            )
            is None
        ):
            self.publish_diagnostic(
                self.adapter.diagnose_row(raw, source, position, member, kind)
            )
        self.check_diagnostic_storage()
        self.checkpoint("after_openai_batch_row_diagnostic", source)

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
        try:
            if replay:
                prior = self._bound_member_receipt(member, submission)
                if prior is None or bytes_digest(raw) != prior.retained.sha256:
                    raise IntegrityError(
                        "OpenAI Batch replay lacks its original member receipt"
                    )
            return super().save_member(
                member, submission, source_id, position, raw, replay=replay
            )
        except OSError:
            raise PersistenceError(
                "OpenAI Batch member evidence could not be durably published"
            ) from None

    def _record_member_observation(
        self,
        observation: ObservationRecord,
        receipt: BatchMemberReceiptV1,
        response: ProviderResponse,
        *,
        fresh_receipt: bool,
    ) -> None:
        super()._record_member_observation(
            observation, receipt, response, fresh_receipt=fresh_receipt
        )
        if (
            fresh_receipt
            and isinstance(response, OpenAIBatchResponse)
            and response.failure_category is not None
        ):
            _openai_batch_failure.bind_initial(
                self.repository, receipt, response.failure_category
            )

    def _bound_member_receipt(
        self,
        member: BatchMemberV1,
        submission: SubmissionRecord,
    ) -> BatchMemberReceiptV1 | None:
        prior = read_reference(
            self.repository,
            self.run_id,
            f"batch/members/{member.member_key}.json",
            BatchMemberReceiptV1,
            bounded_reads=True,
        )
        if prior is None or (
            prior.member_key,
            prior.identity.run_id,
            prior.identity.submission_id,
            prior.identity.request_uid,
            prior.identity.attempt_id,
            prior.identity.observation_id,
        ) != (
            member.member_key,
            self.run_id,
            submission.submission_id,
            member.request_uid,
            member.attempt_id,
            semantic_digest(
                "batch-observation-id-v1", [submission.submission_id, member.member_key]
            ),
        ):
            return None
        return prior

    def _committed_row(
        self,
        raw: bytes,
        compiled: Any,
        member: BatchMemberV1,
        submission: SubmissionRecord,
    ) -> tuple[BatchMemberReceiptV1, ScreenedResult] | None:
        prior = self._bound_member_receipt(member, submission)
        if prior is None:
            return None
        previous = self.adapter.verify_result_prefix(raw, compiled)
        if (
            previous is not None
            and previous[0] == member.member_key
            and previous[1].kind == prior.kind
            and previous[1].observation_key == prior.observation_key
            and previous[4] == (prior.disposition == "exact")
            and bytes_digest(previous[3]) == prior.retained.sha256
        ):
            return prior, previous
        return None

    def _exact_prefix_digest(
        self,
        raw: bytes,
        submission: SubmissionRecord,
        source: str,
        position: int,
        members: _IndexedCollectionMembers,
    ) -> str | None:
        """Recognize an already screened exact frame without rebuilding its prompt."""
        try:
            decoded = decode_assessment_output(raw)
            if not isinstance(decoded, dict):
                return None
            row = cast(dict[str, object], decoded)
            key = row.get("custom_id")
            if not isinstance(key, str):
                return None
            canonical = canonical_bytes(row)
        except (UnicodeError, ValueError, TypeError):
            return None
        indexed = self.repository.connection.execute(
            "SELECT receipt_sha256,record_json FROM batch_member_receipts "
            "WHERE run_id=? AND submission_id=? AND member_key=?",
            (self.run_id, submission.submission_id, key),
        ).fetchone()
        if indexed is None:
            return None
        receipt = BatchMemberReceiptV1.model_validate_json(indexed[1])
        if receipt.disposition != "exact" or (
            receipt.source_id,
            receipt.source_position,
        ) != (source, position):
            return None
        try:
            member = members.member(key)
        except KeyError:
            raise IntegrityError(
                "OpenAI Batch prefix member is outside its job"
            ) from None
        evidence = read_registered_metadata(self.repository, self.run_id, indexed[0])
        if (
            evidence != indexed[1].encode()
            or canonical_bytes(receipt) != evidence
            or (
                receipt.identity.run_id,
                receipt.identity.submission_id,
                receipt.identity.request_uid,
                receipt.identity.attempt_id,
                receipt.member_key,
            )
            != (
                self.run_id,
                submission.submission_id,
                member.request_uid,
                member.attempt_id,
                key,
            )
        ):
            raise IntegrityError(
                "OpenAI Batch prefix receipt differs from registered evidence"
            )
        retained = self.repository.get_registered_artifact(
            self.run_id, receipt.retained.sha256
        )
        if retained != receipt.retained:
            raise IntegrityError(
                "OpenAI Batch prefix bytes differ from the retained receipt"
            )
        # Only hash registered evidence. Compare the untrusted replay bytes in
        # memory, and fall back to the existing screen for any difference.
        verified = ArtifactStore(
            self.store.root, create=False, bounded_reads=True
        ).read(retained, max_bytes=OPENAI_ORDINARY_RESULT_RECORD_BYTES)
        return retained.sha256 if canonical == verified else None

    def intent_for(
        self, submission: SubmissionRecord
    ) -> tuple[BatchOperationIntentV1, BatchOperationReceiptV1]:
        intent, receipt = self.accepted_create(submission)
        if (
            self.verified_direct_create is not None
            and intent.shard_id == self.verified_direct_create[0].shard_id
            and (intent, receipt) != self.verified_direct_create
        ):
            raise IntegrityError("OpenAI direct Batch accepted create changed")
        if self.manifest.ordinary_partition is not None and (
            self.wave_creates.get(intent.shard_id) != (intent, receipt)
        ):
            raise IntegrityError("OpenAI Batch read differs from its original create")
        self.verify_create_binding(intent)
        return intent, receipt

    def verify_create_binding(self, intent: BatchOperationIntentV1) -> None:
        retry = self.repository.connection.execute(
            "SELECT record_json FROM batch_preparations WHERE run_id=? AND shard_id=? AND ordinal>=?",
            (self.run_id, intent.shard_id, self.manifest.batch_shard_count),
        ).fetchone()
        if retry is not None:
            from judgmentllm.execution._openai_batch_retry_dispatch import (
                retry_receipt,
                verify_retry_create,
                verify_retry_members,
            )
            from judgmentllm.execution.native_batch import members_for_manifest

            shard = self.shard_model.model_validate_json(retry[0])
            plan = verify_retry_members(
                self.repository,
                self.manifest,
                shard,
                tuple(
                    members_for_manifest(self.repository, self.run_id, intent.shard_id)
                ),
            )
            verify_retry_create(self, plan, intent)
            if retry_receipt(self, intent) is None:
                raise IntegrityError(
                    "OpenAI Batch retry lacks its accepted create receipt"
                )
            return
        upload_row = self.repository.connection.execute(
            "SELECT record_json,intent_sha256 FROM batch_operations WHERE run_id=? AND shard_id=? AND kind='upload' ORDER BY sequence DESC LIMIT 1",
            (self.run_id, intent.shard_id),
        ).fetchone()
        if upload_row is None:
            raise IntegrityError("accepted create lacks its upload intent")
        upload = BatchOperationIntentV1.model_validate_json(upload_row[0])
        if bytes_digest(canonical_bytes(upload)) != upload_row[1]:
            raise IntegrityError("accepted upload intent differs")
        retained = self.store.verify(
            self.repository.get_artifact(self.run_id, upload_row[1])
        )
        if self.budget.waiting and (
            retained is None
            or (
                upload.run_id,
                upload.shard_id,
                upload.manifest_sha256,
                upload.service_id,
            )
            != (
                intent.run_id,
                intent.shard_id,
                intent.manifest_sha256,
                intent.service_id,
            )
            or upload.kind != "upload"
        ):
            raise IntegrityError("accepted upload intent differs")
        upload_receipt = self.operation_receipt(upload)
        if (
            upload_receipt is None
            or upload_receipt.remote_id != intent.remote_id
            or (self.budget.waiting and upload_receipt.outcome != "accepted")
        ):
            raise IntegrityError("accepted create differs from its upload receipt")

    def upload_shard(self, intent: BatchOperationIntentV1) -> BatchShardV1:
        row = self.repository.connection.execute(
            "SELECT record_json,receipt_sha256 FROM batch_preparations WHERE run_id=? AND shard_id=?",
            (self.run_id, intent.shard_id),
        ).fetchone()
        if row is None:
            raise IntegrityError("upload recovery lacks its original shard")
        shard = self.shard_model.model_validate_json(row[0])
        if bytes_digest(canonical_bytes(shard)) != row[1]:
            raise IntegrityError("upload recovery shard differs from seal")
        if shard.input.sha256 != intent.payload_sha256:
            raise IntegrityError("upload recovery intent differs from input seal")
        return shard

    @contextmanager
    def upload_payload_for_intent(
        self, intent: BatchOperationIntentV1
    ) -> Generator[bytes | BatchUpload]:
        with self.upload_payload(
            self.upload_shard(intent), reconciling=True
        ) as payload:
            yield payload

    @contextmanager
    def upload_payload(
        self, shard: BatchShardV1, *, reconciling: bool = False
    ) -> Generator[bytes | BatchUpload]:
        """Return an owned payload after verifying its sealed physical rows."""
        from judgmentllm.preparation.batch import verified_shard_rows

        partition = self.manifest.ordinary_partition
        if partition is None or partition.envelope_version != 3:
            yield self.shard_payload(shard)
            return
        assert self.prepared is not None
        if (
            not isinstance(shard, OpenAIBatchShardV1)
            or shard.context != self.adapter.context()
            or shard.input.byte_length > partition.max_input_bytes
            or self.store.root != self.prepared.store.root
        ):
            raise IntegrityError("OpenAI Batch upload differs from its sealed context")

        options = self.budget.options
        size = shard.input.byte_length
        # The SDK and verified send each read the staged input sequentially.
        # Reconciliation instead budgets for a fragmented Files response.
        read_steps = original_upload_read_steps(size, reconciling=reconciling)
        needed_steps = self.budget.steps + read_steps + 64
        if (
            "max_io_steps" in options.model_fields_set
            and options.max_io_steps < needed_steps
        ):
            raise LifecycleError(
                "validation", "OpenAI Batch needs more I/O steps to verify its upload"
            )
        if options.max_io_steps < needed_steps:
            self.budget.options = options.model_copy(
                update={"max_io_steps": needed_steps}
            )
        try:
            with TemporaryFile(dir=self.store.root) as stage:

                def copy_chunk(chunk: bytes) -> None:
                    self.budget.remaining()
                    stage.write(chunk)

                fingerprints = verified_shard_rows(
                    ArtifactStore(self.store.root, create=False, bounded_reads=True),
                    shard,
                    members_for(self.prepared, shard.shard_id),
                    copy_chunk=copy_chunk,
                )
                if len(fingerprints) != shard.member_count or stage.tell() != size:
                    raise IntegrityError("OpenAI Batch upload lacks its sealed members")
                stage.seek(0)
                yield BatchUpload(shard.input, stage)
        finally:
            self.budget.options = options

    def upload_bytes(self, intent: BatchOperationIntentV1) -> bytes | None:
        if self.prepared is None:
            return None
        shard = self.upload_shard(intent)
        data = bytearray()
        for member in members_for(self.prepared, shard.shard_id):
            self.budget.remaining()
            data.extend(
                encode_row(
                    member.member_key,
                    reconstruct(self.prepared, self.adapter, member)[1],
                )
            )
        raw = bytes(data)
        if (bytes_digest(raw), len(raw)) != (
            shard.input.sha256,
            shard.input.byte_length,
        ):
            raise IntegrityError("upload recovery payload differs from seal")
        return raw

    async def poll_job(self, shard: BatchShardV1, submission: SubmissionRecord) -> bool:
        intent, _ = self.intent_for(submission)
        with (
            self.diagnostic_boundary(),
            self.adapter.diagnose("job_get", submission.submission_id) as call,
        ):
            try:
                if (
                    self.study_expires_at is not None
                    or self.manifest.native_comparative
                    or self.verified_direct_create is not None
                    or self.manifest.ordinary_partition is not None
                ):
                    status = await self.budget.call(
                        lambda: self.adapter.status(
                            submission.submission_id,
                            submission.remote_id,
                            intent=intent,
                        )
                    )
                else:
                    status = await self.budget.call(
                        lambda: self.adapter.status(
                            submission.submission_id, submission.remote_id
                        )
                    )
            except BatchEvidenceWithheld:
                if self.budget.waiting:
                    self.budget.read_ready()
                if call.reason is None:
                    call.reason = "binding"
                self.check_diagnostic_storage()
                self.write_fact(
                    "withheld",
                    submission.submission_id,
                    BatchDiagnosticV1(code="unsafe_evidence"),
                )
                raise OSError("OpenAI Batch status evidence was withheld") from None
            self.check_diagnostic_storage()
            status = OpenAIBatchStatusV1.model_validate_json(canonical_bytes(status))
            previous = self.job_status(submission.submission_id)
            terminal = (
                previous
                if previous is not None and previous.state != "running"
                else None
            )
            merged = status if terminal is None else merge_terminal(terminal, status)
            if self.budget.waiting:
                self.budget.read_ready()
            if (
                status.submission_id != submission.submission_id
                or status.remote_id != submission.remote_id
                or status.input_file_id != intent.remote_id
                or status.endpoint != ROUTES[self.manifest.batch_context.endpoint]
                or merged is None
            ):
                call.reason = "binding"
                self.write_fact(
                    "conflict",
                    submission.submission_id,
                    BatchDiagnosticV1(code="conflicting_terminal"),
                )
                for role in OPENAI_BATCH_ROLES:
                    source = source_id(
                        self.manifest_sha256,
                        shard.shard_id,
                        submission.submission_id,
                        role,
                    )
                    self.fail_source(source, "source_conflict")
                return False
            self.adapter.diagnose_job(call, status)
        if self.budget.waiting:
            self.budget.read_ready()
        if merged.state != "running" and terminal is None:
            put(
                self.repository,
                self.run_id,
                merged,
                reference="batch/openai-status/" + submission.submission_id + ".json",
            )
        self.project_status(shard.shard_id, merged)
        self.checkpoint("after_openai_batch_ready", submission.submission_id)
        return merged.state != "running" and merged != previous

    def project_status(self, shard_id: str, status: OpenAIBatchStatusV1) -> None:
        project_openai_status(
            self.repository,
            self.run_id,
            self.token,
            self.manifest_sha256,
            shard_id,
            status,
            self.projected_role,
        )

    def recover_ready_projection(self) -> None:
        # Only screened immutable terminal receipts are replayed; this is local.
        state = latest(
            self.repository,
            self.run_id,
            "cursor",
            "openai-projection",
            OpenAIBatchProjectionV1,
        )
        high = self.repository.connection.execute(
            "SELECT coalesce(max(rowid),0) FROM submissions WHERE run_id=? AND certainty='accepted' AND batch_uid IS NOT NULL",
            (self.run_id,),
        ).fetchone()[0]
        after, cut = (
            (0, high)
            if state is None or state.after >= state.cut
            else (state.after, state.cut)
        )
        page = self.repository.connection.execute(
            "SELECT submission_id,batch_uid,rowid FROM submissions WHERE run_id=? AND certainty='accepted' AND batch_uid IS NOT NULL AND rowid>? AND rowid<=? ORDER BY rowid LIMIT 128",
            (self.run_id, after, cut),
        ).fetchall()
        for row in page:
            if not self.selection_step():
                return
            # Consideration is durable before this unrelated local receipt read.
            after = row[2]
            state = OpenAIBatchProjectionV1(
                run_id=self.run_id,
                sequence=1 if state is None else state.sequence + 1,
                after=after,
                cut=cut,
            )
            fact(
                self.repository,
                self.run_id,
                self.token,
                "cursor",
                "openai-projection",
                state,
            )
            self.selection_progress = True
            if not self.includes_wait_job(row[0]):
                continue
            original = self.terminal_reference(row[0])
            if original is None:
                continue
            status = self.status_fact(row[0])
            if status is None or status.state == "running":
                status = original
            elif merge_terminal(original, status) != status:
                raise IntegrityError(
                    "screened status reference conflicts with accepted job"
                )
            submission = self.accepted_submission(row[1])
            assert submission is not None
            intent, _ = self.intent_for(submission)
            if (
                status.submission_id,
                status.remote_id,
                status.input_file_id,
                status.endpoint,
            ) != (
                submission.submission_id,
                submission.remote_id,
                intent.remote_id,
                ROUTES[self.manifest.batch_context.endpoint],
            ):
                raise IntegrityError(
                    "screened status reference conflicts with accepted job"
                )
            self.project_status(row[1], status)

        self.selection_pending = after < cut

    def selection_step(self) -> bool:
        try:
            self.budget.reconcile_step()
        except BudgetExhausted:
            self.selection_pending = True
            return False
        return True

    def select_ready(self) -> OpenAIBatchReadyV1 | None:
        state = latest(
            self.repository,
            self.run_id,
            "cursor",
            "openai-selector",
            OpenAIBatchSelectionV1,
        )
        high = self.repository.connection.execute(
            "SELECT coalesce(max(fact_seq),0) FROM batch_facts WHERE run_id=? AND kind='cursor' AND entity_id LIKE 'openai-ready:%'",
            (self.run_id,),
        ).fetchone()[0]
        after, cut = (
            (0, high)
            if state is None or state.after >= state.cut
            else (state.after, state.cut)
        )

        def considered(position: int, *, selected: bool = False) -> None:
            nonlocal state
            changed = state is None or (state.after, state.cut) != (position, cut)
            if changed or selected:
                state = OpenAIBatchSelectionV1(
                    run_id=self.run_id,
                    sequence=1 if state is None else state.sequence + 1,
                    after=position,
                    cut=cut,
                )
                fact(
                    self.repository,
                    self.run_id,
                    self.token,
                    "cursor",
                    "openai-selector",
                    state,
                )
                self.selection_progress = True

        # Completed/failed sources cannot consume another invocation's scan budget.
        # Each exclusion uses the existing run/kind/entity index and immutable facts.
        errors = tuple(sorted(_TERMINAL_ERRORS))
        scheduled = self.budget.scheduled
        scope = (
            None
            if scheduled is None or scheduled.scope is None
            else canonical_bytes(list(scheduled.scope.receipts)).decode()
        )
        eligible = (
            "SELECT r.fact_seq,r.record_json,r.receipt_sha256 FROM batch_facts r "
            "WHERE r.run_id=? AND r.kind='cursor' AND r.entity_id LIKE 'openai-ready:%' "
            "AND r.fact_seq>? AND r.fact_seq<=? "
            "AND (? IS NULL OR json_extract(r.record_json,'$.submission_id') IN "
            "(SELECT value FROM json_each(?))) "
            "AND NOT EXISTS(SELECT 1 FROM batch_facts n WHERE n.run_id=r.run_id "
            "AND n.kind=r.kind AND n.entity_id=r.entity_id AND n.fact_seq>r.fact_seq) "
            "AND NOT EXISTS(SELECT 1 FROM batch_facts j WHERE j.run_id=r.run_id AND j.kind='status' "
            "AND j.entity_id=json_extract(r.record_json,'$.submission_id') "
            "AND j.receipt_sha256=json_extract(r.record_json,'$.status_sha256') "
            "AND json_type(j.record_json,'$.'||json_extract(r.record_json,'$.role')||'_file_id')='null') "
            "AND NOT EXISTS(SELECT 1 FROM batch_facts d WHERE d.run_id=r.run_id AND d.kind='cursor' "
            "AND d.entity_id=json_extract(r.record_json,'$.source_id') AND json_extract(d.record_json,'$.exhausted')=1) "
            "AND NOT EXISTS(SELECT 1 FROM batch_facts d WHERE d.run_id=r.run_id AND d.kind='cursor' "
            "AND d.entity_id='openai-admission:'||json_extract(r.record_json,'$.source_id') "
            "AND json_extract(d.record_json,'$.code') IN ("
            + ",".join("?" for _ in errors)
            + ")) "
            "ORDER BY r.fact_seq LIMIT 128"
        )
        # Tail, then bounded head: wrap before any unrelated local/remote prelude.
        for lower, upper in ((after, cut), (0, min(after, cut))):
            if lower >= upper:
                continue
            if not self.selection_step():
                return None
            page = self.repository.connection.execute(
                eligible, (self.run_id, lower, upper, scope, scope, *errors)
            ).fetchall()
            if page:
                if not self.selection_step():
                    return None
                row = page[0]
                ready = OpenAIBatchReadyV1.model_validate_json(row[1])
                if (
                    bytes_digest(canonical_bytes(ready)) != row[2]
                    or ready.manifest_sha256 != self.manifest_sha256
                ):
                    raise IntegrityError("ready-source projection differs")
                self.store.verify(self.repository.get_artifact(self.run_id, row[2]))
                considered(row[0], selected=True)
                return ready
            # Persist tail exhaustion before a bounded head lookup can yield.
            if upper == cut and after < cut:
                considered(cut)
        return None

    def cursor(
        self, source: str, *, bounded_reads: bool = False
    ) -> BatchCursorV1 | None:
        return latest(
            self.repository,
            self.run_id,
            "cursor",
            source,
            BatchCursorV1,
            require_retained=True,
            bounded_reads=bounded_reads,
        )

    def _withheld_result_digest(self, source_id: str, position: int) -> str:
        if self.adapter.endpoint == "responses":
            return responses_withheld_digest(source_id, position)
        return super()._withheld_result_digest(source_id, position)

    def _committed_withheld_digest(
        self, submission_id: str, source: str, position: int, prefix: str
    ) -> str | None:
        # A withheld marker alone can survive an interruption before cursor commit.
        for withheld in (
            super()._withheld_result_digest(source, position),
            responses_withheld_digest(source, position),
        ):
            cursor = BatchCursorV1(
                run_id=self.run_id,
                submission_id=submission_id,
                source_id=source,
                position=position + 1,
                prefix_sha256=extend_result_prefix(prefix, position, withheld),
            )
            record = canonical_bytes(cursor)
            receipt = bytes_digest(record)
            committed = self.repository.connection.execute(
                "SELECT 1 FROM batch_facts WHERE run_id=? AND kind='cursor' AND entity_id=? "
                "AND receipt_sha256=? AND record_json=?",
                (self.run_id, source, receipt, record.decode()),
            ).fetchone()
            if committed is not None:
                if (
                    self.store.verify(
                        self.repository.get_artifact(self.run_id, receipt)
                    )
                    is None
                ):
                    raise IntegrityError(
                        "OpenAI Batch cursor requires a retained artifact"
                    )
                return withheld
        return None

    def fail_source(
        self,
        source: str,
        code: Any,
        *,
        sequence: int | None = None,
        stalls: int | None = None,
    ) -> OpenAIBatchAdmissionV1:
        previous = source_state(self.repository, self.run_id, source)
        cursor = self.cursor(source)
        record = OpenAIBatchAdmissionV1(
            run_id=self.run_id,
            source_id=source,
            sequence=sequence or (previous.sequence if previous else 1),
            frontier=cursor.position if cursor else 0,
            stalls=stalls
            if stalls is not None
            else (previous.stalls if previous else 0),
            code=code,
        )
        fact(
            self.repository,
            self.run_id,
            self.token,
            "cursor",
            "openai-admission:" + source,
            record,
        )
        return record

    def admission_stalls(self, ready: OpenAIBatchReadyV1) -> int | None:
        source = ready.source_id
        previous = source_state(self.repository, self.run_id, source)
        cursor = self.cursor(source)
        frontier = cursor.position if cursor else 0
        advanced = previous is not None and (
            frontier > previous.frontier or (cursor is not None and cursor.exhausted)
        )
        stalls = 0 if previous is None or advanced else previous.stalls
        if stalls >= 3:
            self.fail_source(source, "collection_no_progress", stalls=3)
            return None
        return stalls

    def admit(self, ready: OpenAIBatchReadyV1) -> OpenAIBatchAdmissionV1 | None:
        stalls = self.admission_stalls(ready)
        if stalls is None:
            return None
        source = ready.source_id
        previous = source_state(self.repository, self.run_id, source)
        return self.fail_source(
            source,
            "admitted",
            sequence=1 if previous is None else previous.sequence + 1,
            stalls=stalls + 1,
        )

    def selected_job(
        self, ready: OpenAIBatchReadyV1
    ) -> tuple[SubmissionRecord, BatchOperationReceiptV1, OpenAIBatchStatusV1]:
        submission = self.accepted_submission(ready.shard_id)
        if submission is None or submission.submission_id != ready.submission_id:
            raise IntegrityError("ready source differs from its accepted submission")
        intent, receipt = self.intent_for(submission)
        pinned = self.read_pinned_status(ready)
        if (
            pinned.submission_id,
            pinned.remote_id,
            pinned.input_file_id,
            pinned.endpoint,
        ) != (
            submission.submission_id,
            submission.remote_id,
            intent.remote_id,
            ROUTES[self.manifest.batch_context.endpoint],
        ) or pinned.state == "running":
            raise IntegrityError("ready source job association differs")
        status = self.status_fact(submission.submission_id)
        if status is None:
            raise IntegrityError("ready source terminal association changed")
        self.verify_role(ready, pinned, status, ready.shard_id, ready.role)
        return submission, receipt, pinned

    def read_pinned_status(
        self, ready: OpenAIBatchReadyV1, *, bounded_reads: bool = False
    ) -> OpenAIBatchStatusV1:
        if bounded_reads:
            return OpenAIBatchStatusV1.model_validate_json(
                read_registered_metadata(
                    self.repository, self.run_id, ready.status_sha256
                )
            )
        artifact = self.repository.get_registered_artifact(
            self.run_id, ready.status_sha256
        )
        return OpenAIBatchStatusV1.model_validate_json(self.store.read(artifact))

    def verify_role(
        self,
        ready: OpenAIBatchReadyV1,
        pinned: OpenAIBatchStatusV1,
        current: OpenAIBatchStatusV1,
        shard_id: str,
        role: OpenAIBatchRole,
    ) -> None:
        verify_ready_role(
            ready, pinned, current, self.run_id, self.manifest_sha256, shard_id, role
        )

    def projected_role(
        self,
        shard_id: str,
        status: OpenAIBatchStatusV1,
        role: OpenAIBatchRole,
        *,
        require_retained: bool = False,
        bounded_reads: bool = False,
    ) -> tuple[OpenAIBatchReadyV1, OpenAIBatchStatusV1] | None:
        source = source_id(self.manifest_sha256, shard_id, status.submission_id, role)
        ready = latest(
            self.repository,
            self.run_id,
            "cursor",
            "openai-ready:" + source,
            OpenAIBatchReadyV1,
            require_retained=require_retained or self.budget.waiting,
            bounded_reads=bounded_reads,
        )
        if ready is None:
            return None
        pinned = self.read_pinned_status(ready, bounded_reads=bounded_reads)
        self.verify_role(ready, pinned, status, shard_id, role)
        return ready, pinned

    def status_fact(
        self,
        submission_id: str,
        *,
        require_retained: bool = False,
        bounded_reads: bool = False,
    ) -> OpenAIBatchStatusV1 | None:
        return latest(
            self.repository,
            self.run_id,
            "status",
            submission_id,
            OpenAIBatchStatusV1,
            require_retained=require_retained or self.budget.waiting,
            bounded_reads=bounded_reads,
        )

    def job_status(self, submission_id: str) -> OpenAIBatchStatusV1 | None:
        status = self.status_fact(submission_id)
        if status is None or status.state == "running":
            return self.terminal_reference(submission_id) or status
        return status

    def terminal_reference(self, submission_id: str) -> OpenAIBatchStatusV1 | None:
        reference = read_reference(
            self.repository,
            self.run_id,
            "batch/openai-status/" + submission_id + ".json",
            OpenAIBatchStatusV1,
            bounded_reads=True,
        )
        if reference is not None and reference.state == "running":
            raise IntegrityError("terminal status reference is not terminal")
        return reference

    def wait_status(self, submission: SubmissionRecord) -> OpenAIBatchStatusV1 | None:
        status = self.job_status(submission.submission_id)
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
        assert isinstance(status, OpenAIBatchStatusV1)
        intent, receipt = self.intent_for(submission)
        return self.source_settlement(shard, submission, status, intent, receipt)

    def source_settlement(
        self,
        shard: BatchShardV1,
        submission: SubmissionRecord,
        status: OpenAIBatchStatusV1,
        intent: BatchOperationIntentV1,
        receipt: BatchOperationReceiptV1,
        *,
        require_retained: bool = False,
        bounded_reads: bool = False,
    ) -> Literal["ready", "pending", "settled", "failed"]:
        """Verify source evidence against an already verified original create."""
        if (
            status.submission_id,
            status.remote_id,
            status.input_file_id,
            status.endpoint,
        ) != (
            submission.submission_id,
            submission.remote_id,
            intent.remote_id,
            ROUTES[self.manifest.batch_context.endpoint],
        ):
            raise IntegrityError("ready source job association differs")
        create_sha = bytes_digest(canonical_bytes(receipt))
        ready_pending = unknown = False
        for role in OPENAI_BATCH_ROLES:
            source = source_id(
                self.manifest_sha256, shard.shard_id, submission.submission_id, role
            )
            admission = latest(
                self.repository,
                self.run_id,
                "cursor",
                "openai-admission:" + source,
                OpenAIBatchAdmissionV1,
                require_retained=True,
                bounded_reads=bounded_reads,
            )
            if admission is not None and admission.code in _TERMINAL_ERRORS:
                if (admission.run_id, admission.source_id) != (self.run_id, source):
                    raise IntegrityError("failed source differs from its accepted job")
                return "failed"
            prior = self.projected_role(
                shard.shard_id,
                status,
                role,
                require_retained=require_retained,
                bounded_reads=bounded_reads,
            )
            if not status.knows_role(role):
                unknown = True
                continue
            if prior is None or not prior[1].knows_role(role):
                ready_pending = True
                continue
            ready, pinned = prior
            file_id = pinned.file_for(role)
            cursor = self.cursor(source, bounded_reads=bounded_reads)
            absent = latest(
                self.repository,
                self.run_id,
                "cursor",
                "openai-absent:" + source,
                OpenAIBatchAbsentV1,
                require_retained=True,
                bounded_reads=bounded_reads,
            )
            if file_id is None:
                if absent is None or absent.ready != ready or cursor is not None:
                    raise IntegrityError("absent source differs from its accepted job")
                continue
            if absent is not None:
                old_status = self.read_pinned_status(
                    absent.ready, bounded_reads=bounded_reads
                )
                self.verify_role(absent.ready, old_status, status, shard.shard_id, role)
                if old_status.knows_role(role):
                    raise IntegrityError("absent source differs from its accepted job")
            if cursor is not None:
                if (
                    cursor.run_id,
                    cursor.submission_id,
                    cursor.source_id,
                ) != (self.run_id, submission.submission_id, source):
                    raise IntegrityError("cursor differs from its accepted source")
                if cursor.exhausted:
                    binding = latest(
                        self.repository,
                        self.run_id,
                        "cursor",
                        "openai-binding:" + source,
                        OpenAIBatchSourceBindingV1,
                        require_retained=True,
                        bounded_reads=bounded_reads,
                    )
                    if (
                        binding is None
                        or binding.ready != ready
                        or binding.create_receipt_sha256 != create_sha
                    ):
                        raise IntegrityError("source EOF lacks its accepted binding")
                    continue
            ready_pending = True
        if ready_pending:
            return "ready"
        return "pending" if unknown else "settled"

    async def collect_wait_ready(
        self, spec: RunSpecification | None, use_frozen_snapshot: bool
    ) -> None:
        prior_rows = self.budget.result_rows
        await self.collect_ready(spec, use_frozen_snapshot)
        scheduled = self.budget.scheduled
        partition = self.manifest.ordinary_partition
        if (
            scheduled is not None
            and (
                scheduled.advances_jobs
                or (partition is not None and partition.envelope_version == 3)
            )
            and self.budget.result_rows > prior_rows
        ):
            scheduled.local_progress = True

    async def collect_ready(
        self, spec: RunSpecification | None, use_frozen_snapshot: bool
    ) -> bool:
        # First inspect the durable ready cut. No unrelated provider poll precedes it.
        while True:
            ready = self.select_ready()
            if ready is None:
                if self.selection_pending:
                    return True
                self.recover_ready_projection()
                ready = self.select_ready()
                if ready is None:
                    return self.selection_pending
            if self.admission_stalls(ready) is None:
                continue
            source = ready.source_id
            try:
                self.budget.remaining()
                try:
                    submission, receipt, status = self.selected_job(ready)
                except OSError:
                    raise PersistenceError(
                        "OpenAI Batch accepted source evidence is unavailable"
                    ) from None
                file_id = status.file_for(ready.role)
                if file_id is None:
                    raise IntegrityError(
                        "selected source lacks an accepted file binding"
                    )
                require_sdk()
                if self.prepared is None:
                    try:
                        self.open_sources(spec, use_frozen_snapshot)
                    except OSError:
                        raise PersistenceError(
                            "OpenAI Batch source reconstruction is unavailable"
                        ) from None
                self.budget.remaining()
                await self.collect_file(ready, submission, receipt, status, file_id)
                if self.budget.waiting:
                    state = source_state(self.repository, self.run_id, source)
                    if state is not None and state.code == "collection_partial":
                        self.selection_pending = True
            except BatchEvidenceWithheld:
                self.fail_source(source, "unsafe_metadata")
            except (BudgetExhausted, TimeoutError, OSError):
                self.selection_pending = True
                if self.budget.scheduled is not None:
                    self.budget.scheduled.interrupted = True
            return True

    async def collect_file(
        self,
        ready: OpenAIBatchReadyV1,
        submission: SubmissionRecord,
        receipt: BatchOperationReceiptV1,
        status: OpenAIBatchStatusV1,
        file_id: str,
    ) -> None:
        record_limit = self.manifest.batch_context.limits.max_record_bytes
        source_limit = self.manifest.batch_context.max_source_bytes
        partition = self.manifest.ordinary_partition
        if partition is not None:
            record_limit = min(record_limit, OPENAI_ORDINARY_RESULT_RECORD_BYTES)
            source_limit = partition.source_bytes
        source = ready.source_id
        binding = latest(
            self.repository,
            self.run_id,
            "cursor",
            "openai-binding:" + source,
            OpenAIBatchSourceBindingV1,
        )
        assert self.prepared is not None
        expanded = partition is not None and partition.envelope_version == 3
        indexed_members = None
        compiled: Mapping[str, Any]
        if expanded:
            shard_row = self.repository.connection.execute(
                "SELECT receipt_sha256,record_json FROM batch_preparations "
                "WHERE run_id=? AND shard_id=?",
                (self.run_id, ready.shard_id),
            ).fetchone()
            if shard_row is None:
                raise IntegrityError("OpenAI Batch result lacks its sealed shard")
            sealed = read_registered_metadata(
                self.repository, self.run_id, shard_row[0]
            )
            shard = OpenAIBatchShardV1.model_validate_json(sealed)
            if (
                sealed != shard_row[1].encode()
                or canonical_bytes(shard) != sealed
                or (shard.run_id, shard.shard_id, shard.context)
                != (self.run_id, ready.shard_id, self.manifest.batch_context)
            ):
                raise IntegrityError("OpenAI Batch result shard differs from its seal")
            indexed_members = _IndexedCollectionMembers(
                self.prepared, self.adapter, shard
            )
            indexed_members.verify_roster(self.budget.read_ready)
            lookup_member = indexed_members.member
            compiled = indexed_members
            member_count = shard.member_count
            bounded_rows = True
        else:
            members = list(members_for(self.prepared, ready.shard_id))
            by_key = {member.member_key: member for member in members}
            lookup_member = by_key.__getitem__
            retry = any(member.parent_receipt_sha256 is not None for member in members)
            if retry:
                source_limit = min(source_limit, OPENAI_ORDINARY_RETRY_SOURCE_BYTES)
            bounded_rows = (
                partition is not None and partition.envelope_version == 2 and not retry
            )
            member_count = len(members)
            legacy_compiled: dict[str, Any] = {}
            for member in members:
                if bounded_rows:
                    self.budget.read_ready()
                legacy_compiled[member.member_key] = reconstruct(
                    self.prepared, self.adapter, member
                )[1]
            compiled = legacy_compiled
            # Historical full receipts can finish interrupted normalization
            # without the provider row. Expanded cursors only commit a position
            # after publication and recover an incomplete member at the tail.
            if self.manifest.capture == "full":
                for member in members:
                    if bounded_rows:
                        self.budget.read_ready()
                    prior = read_reference(
                        self.repository,
                        self.run_id,
                        "batch/members/" + member.member_key + ".json",
                        BatchMemberReceiptV1,
                        bounded_reads=True,
                    )
                    if (
                        prior is not None
                        and not self.repository.get_results_for_attempt(
                            self.run_id, member.attempt_id
                        )
                    ):
                        self.save_member(
                            member,
                            submission,
                            prior.source_id,
                            prior.source_position,
                            self.store.read(prior.retained),
                            replay=True,
                        )
        if bounded_rows:
            source_limit = min(source_limit, member_count * record_limit)
        expanded_source = (
            bounded_rows or source_limit > OPENAI_ORDINARY_RETRY_SOURCE_BYTES
        )
        self.budget.remaining()
        try:
            with (
                self.diagnostic_boundary(),
                self.adapter.diagnose("file_metadata_initial", source) as call,
            ):
                metadata = await self.budget.call(
                    lambda: self.adapter.file_metadata(file_id)
                )
                self.check_diagnostic_storage()
                candidate = OpenAIBatchSourceBindingV1(
                    ready=ready,
                    create_receipt_sha256=bytes_digest(canonical_bytes(receipt)),
                    job=status,
                    file_id=metadata[0],
                    purpose=metadata[1],
                    byte_size=metadata[2],
                )
                if binding is not None and binding != candidate:
                    call.reason = "binding"
                    self.fail_source(source, "source_conflict")
                    return
                if candidate.byte_size > source_limit:
                    call.reason = "bounds"
        except BatchEvidenceWithheld:
            self.fail_source(
                source, "source_conflict" if binding is not None else "unsafe_metadata"
            )
            return
        if binding is None:
            fact(
                self.repository,
                self.run_id,
                self.token,
                "cursor",
                "openai-binding:" + source,
                candidate,
            )
            binding = candidate
        size = binding.byte_size
        if size > source_limit:
            self.fail_source(source, "source_limit")
            return
        # Reserve replay, unread tail, real EOF and post-EOF metadata.
        # Expanded jobs budget for physical advances of a more fragmented stream.
        required = (
            original_source_read_steps(size)
            if expanded_source
            else 66 + 4 * ceil(size / 65_536)
        )
        # The initial metadata is already charged; C bounds the final metadata.
        required_bytes = 2 * size + CONTROL_MAX_BYTES
        options = self.budget.options
        read_options = options
        if (
            expanded_source
            and "max_io_steps" not in options.model_fields_set
            and required + 128 > options.max_io_steps
        ):
            read_options = options.model_copy(update={"max_io_steps": required + 128})
        if bounded_rows and "max_result_rows" not in options.model_fields_set:
            read_options = read_options.model_copy(
                update={"max_result_rows": member_count}
            )
        # Measure the ceiling enforced by transport under the same read options.
        self.budget.options = read_options
        try:
            if (
                read_options.max_io_steps - self.budget.steps < required
                or self.budget.byte_limit - self.budget.bytes < required_bytes
            ):
                self.collection_budget_unfit = self.selection_pending = True
                return
        finally:
            self.budget.options = options
        self.budget.remaining()
        admission = self.admit(ready)
        if admission is None:
            return
        self.checkpoint("after_openai_batch_admission", source)
        cursor = self.cursor(source)
        position = received = 0
        prefix = result_prefix(source)
        target = cursor.position if cursor else 0
        if bounded_rows and target > member_count:
            raise IntegrityError("OpenAI Batch cursor exceeds its job")
        screening_id = RESULT_SCREEN_PREFIX + source
        screening = latest(
            self.repository,
            self.run_id,
            "cursor",
            screening_id,
            OpenAIBatchResultScreenV1,
        )
        legacy_positions = target if screening is None else screening.legacy_positions
        if screening is not None and (
            screening.source_id != source or legacy_positions > target + 1
        ):
            raise IntegrityError("OpenAI Batch result screen differs from its source")
        buffer = bytearray()
        stream = self.adapter.content(file_id, size)
        eof = False
        # Scope the additional I/O to this original file. A later mutation
        # still uses the original invocation limit and the same spent counters.
        self.budget.options = read_options
        pass_deadline = self.budget.deadline
        scheduled = self.budget.scheduled
        source_deadline: float | None = None
        extend_replay_deadline = (
            not expanded
            and bounded_rows
            and ready.role == "output"
            and target > 0
            and scheduled is not None
            and not scheduled.advance_retry
            and self.study_expires_at is None
            and "deadline_seconds" not in options.model_fields_set
        )
        if (
            expanded
            and scheduled is not None
            and "deadline_seconds" not in options.model_fields_set
        ):
            # A long authorized wait can consume a progressing source in one
            # connection. Scope this budget to reads within this file.
            now = asyncio.get_running_loop().time()
            source_deadline = min(
                scheduled.deadline,
                now
                + _SOURCE_IDLE_SECONDS
                + max(
                    _ORIGINAL_OUTPUT_COLLECT_ONLY_REPLAY_EXTRA_SECONDS,
                    size / _SOURCE_BYTES_PER_SECOND
                    + member_count / _SOURCE_MEMBERS_PER_SECOND,
                ),
            )
            self.budget.deadline = min(source_deadline, now + _SOURCE_IDLE_SECONDS)
        elif extend_replay_deadline:
            assert scheduled is not None
            # Only collect-only scheduled waits opt into the larger allowance.
            # They are scheduled by an explicit overall wait and cannot dispatch.
            extra_seconds = (
                _ORIGINAL_OUTPUT_REPLAY_EXTRA_SECONDS
                if scheduled.advance_waves
                else _ORIGINAL_OUTPUT_COLLECT_ONLY_REPLAY_EXTRA_SECONDS
            )
            self.budget.deadline = min(
                scheduled.deadline,
                pass_deadline + extra_seconds,
            )
        try:
            binding_id = bytes_digest(canonical_bytes(binding))
            with (
                self.diagnostic_boundary(),
                self.adapter.diagnose("file_content", binding_id) as call,
            ):
                try:
                    while True:
                        self.budget.read_ready()
                        while b"\n" in buffer or (eof and buffer):
                            if bounded_rows:
                                self.budget.read_ready()
                                if position >= member_count:
                                    call.reason = "body_decode"
                                    self.fail_source(source, "source_framing")
                                    return
                            if (
                                position >= target
                                and self.budget.result_rows
                                >= self.budget.options.max_result_rows
                            ):
                                self.fail_source(source, "collection_partial", stalls=0)
                                return
                            line, separator, tail = buffer.partition(b"\n")
                            if (
                                len(line) + len(separator) > record_limit
                                or not line.strip()
                            ):
                                call.reason = "body_decode"
                                self.fail_source(source, "source_framing")
                                return
                            raw = bytes(line)
                            if (
                                indexed_members is not None
                                and legacy_positions <= position < target
                            ):
                                exact = self._exact_prefix_digest(
                                    raw, submission, source, position, indexed_members
                                )
                                if exact is not None:
                                    prefix = extend_result_prefix(
                                        prefix, position, exact
                                    )
                                    position += 1
                                    if (
                                        position == target
                                        and cursor is not None
                                        and prefix != cursor.prefix_sha256
                                    ):
                                        self.fail_source(source, "source_conflict")
                                        return
                                    buffer = bytearray(tail)
                                    continue
                            screened = (
                                self.adapter.verify_result_prefix(raw, compiled)
                                if position < legacy_positions
                                else self.adapter.screen_result(raw, compiled)
                            )
                            committed = None
                            if position >= target:
                                if screened is not None and (
                                    position < legacy_positions or not screened[4]
                                ):
                                    committed = self._committed_row(
                                        raw,
                                        compiled,
                                        lookup_member(screened[0]),
                                        submission,
                                    )
                                if screening is None:
                                    # An older member receipt may precede its cursor.
                                    if (
                                        committed is not None
                                        and committed[1][4]
                                        and (
                                            committed[0].source_id,
                                            committed[0].source_position,
                                        )
                                        == (source, position)
                                    ):
                                        screened = committed[1]
                                        legacy_positions = position + 1
                                    screening = OpenAIBatchResultScreenV1(
                                        source_id=source,
                                        legacy_positions=legacy_positions,
                                    )
                                    self.write_fact("cursor", screening_id, screening)
                                elif position < legacy_positions:
                                    if (
                                        committed is None
                                        or (
                                            committed[0].source_id,
                                            committed[0].source_position,
                                        )
                                        != (source, position)
                                        or not committed[1][4]
                                    ):
                                        raise IntegrityError(
                                            "OpenAI Batch result screen lacks its historical receipt"
                                        )
                                if position >= legacy_positions:
                                    self.publish_row_diagnostic(
                                        raw,
                                        source,
                                        position,
                                        screened[0] if screened is not None else None,
                                        screened[1].kind
                                        if screened is not None
                                        else None,
                                    )
                            committed_withheld = (
                                self._committed_withheld_digest(
                                    submission.submission_id, source, position, prefix
                                )
                                if position < target
                                and self.adapter.endpoint == "responses"
                                and (
                                    screened is None or uses_responses_request_uuid(raw)
                                )
                                else None
                            )
                            response = screened[1] if screened is not None else None
                            if (
                                committed_withheld is None
                                and self.adapter.endpoint == "responses"
                                and isinstance(response, OpenAIBatchResponse)
                                and response.kind == "provider_error"
                            ):
                                assert screened is not None
                                prior = (
                                    committed[0]
                                    if committed is not None
                                    else (
                                        self._bound_member_receipt(
                                            lookup_member(screened[0]), submission
                                        )
                                        if position < target
                                        else None
                                    )
                                )
                                if prior is not None:
                                    _openai_batch_failure.compare_replay(
                                        self.repository,
                                        self.token,
                                        prior,
                                        response.failure_category,
                                    )
                            if committed_withheld is not None:
                                digest = committed_withheld
                            elif screened is None:
                                digest = self._withheld_result_digest(source, position)
                            elif position < target:
                                digest = bytes_digest(screened[3])
                            elif committed is not None:
                                # Historical equality permits receipt reuse only. The
                                # current screen still determines the new cursor hash.
                                prior, previous = committed
                                if not self.repository.get_results_for_attempt(
                                    self.run_id, prior.identity.attempt_id
                                ):
                                    self.save_member(
                                        lookup_member(screened[0]),
                                        submission,
                                        source,
                                        position,
                                        previous[3],
                                        replay=True,
                                    )
                                digest = bytes_digest(screened[3])
                            elif indexed_members is not None:
                                member = lookup_member(screened[0])
                                dependency, wire = indexed_members.compiled(screened[0])
                                try:
                                    digest = self.save_screened_member(
                                        member,
                                        submission,
                                        source,
                                        position,
                                        raw,
                                        screened,
                                        dependency,
                                        wire.output_commitment.contract,
                                        settle=self.budget.read_ready,
                                    )
                                except OSError:
                                    raise PersistenceError(
                                        "OpenAI Batch member evidence could not be durably published"
                                    ) from None
                            else:
                                digest = self.save_member(
                                    lookup_member(screened[0]),
                                    submission,
                                    source,
                                    position,
                                    raw,
                                )
                            next_prefix = extend_result_prefix(prefix, position, digest)
                            if position < target:
                                if (
                                    position + 1 == target
                                    and cursor is not None
                                    and next_prefix != cursor.prefix_sha256
                                ):
                                    self.fail_source(source, "source_conflict")
                                    return
                            else:
                                if screened is None:
                                    self.write_fact(
                                        "withheld",
                                        source + ":" + str(position),
                                        BatchDiagnosticV1(code="unsafe_evidence"),
                                    )
                                new_cursor = BatchCursorV1(
                                    run_id=self.run_id,
                                    submission_id=submission.submission_id,
                                    source_id=source,
                                    position=position + 1,
                                    prefix_sha256=next_prefix,
                                )
                                self.write_fact("cursor", source, new_cursor)
                                self.checkpoint("after_openai_batch_cursor", source)
                                self.budget.result_rows += 1
                            position += 1
                            prefix = next_prefix
                            buffer = bytearray(tail)
                        if eof:
                            if position < target:
                                self.fail_source(source, "source_conflict")
                                return
                            break
                        if (
                            position < target
                            and self.budget.options.max_io_steps - self.budget.steps
                            <= 32 + 2 * ceil(size / 65_536) + 2
                        ):
                            raise BudgetExhausted
                        try:
                            chunk = await self.budget.call(lambda: anext(stream))
                            self.check_diagnostic_storage()
                        except StopAsyncIteration:
                            self.check_diagnostic_storage()
                            if received != size:
                                call.reason = "body_read"
                                self.fail_source(source, "source_underrun")
                                return
                            eof = True
                            continue
                        received += len(chunk)
                        if source_deadline is not None and chunk:
                            self.budget.deadline = min(
                                source_deadline,
                                asyncio.get_running_loop().time()
                                + _SOURCE_IDLE_SECONDS,
                            )
                        if (
                            position >= target
                            and self.budget.result_rows
                            >= self.budget.options.max_result_rows
                            and chunk
                            and not (bounded_rows and position == member_count)
                        ):
                            self.fail_source(source, "collection_partial", stalls=0)
                            return
                        buffer.extend(chunk)
                        if len(buffer) > record_limit and b"\n" not in buffer:
                            call.reason = "body_decode"
                            self.fail_source(source, "source_framing")
                            return
                finally:
                    await self.budget.close_reader(stream)
            with (
                self.diagnostic_boundary(),
                self.adapter.diagnose("file_metadata_final", binding_id) as call,
            ):
                final_metadata = await self.budget.call(
                    lambda: self.adapter.file_metadata(file_id)
                )
                if final_metadata != metadata:
                    call.reason = "binding"
            if self.budget.waiting:
                self.budget.read_ready()
            if final_metadata != metadata:
                self.fail_source(source, "source_conflict")
                return
            # The wave release proof is registered only here, after stream
            # exhaustion at the bound byte count and matching final metadata.
            # Store it on the cursor's own registration event in the same
            # transaction. Historical cursors alone cannot acquire the proof.
            artifact_event_state = (
                collector_eof_event(binding)
                if self.manifest.ordinary_partition is not None
                else None
            )
            if (
                artifact_event_state is None
                and self.manifest.batch_shard_count == 2
                and self.manifest.capture == "full"
                and self.manifest.task_kind == "rubric"
                and self.adapter.endpoint == "responses"
                and ready.shard_id == stable_id("native-batch-shard", self.run_id, 0)
            ):
                from judgmentllm._batch_wave_reservation import (
                    read_initial_wave_reservation,
                )

                initial = read_initial_wave_reservation(self.repository, self.run_id)
                if (
                    initial is not None
                    and initial.job.members[0].source_shard_id == ready.shard_id
                ):
                    artifact_event_state = collector_eof_event(binding)
            exhausted = BatchCursorV1(
                run_id=self.run_id,
                submission_id=submission.submission_id,
                source_id=source,
                position=position,
                prefix_sha256=prefix,
                exhausted=True,
            )
            if artifact_event_state is None:
                self.write_fact("cursor", source, exhausted)
            else:
                artifact = put(self.repository, self.run_id, exhausted)
                with self.repository.execution_transaction(self.run_id, self.token):
                    self.repository._register_artifact(  # pyright: ignore[reportPrivateUsage]
                        self.run_id, artifact, event_state=artifact_event_state
                    )
                    self.write_fact("cursor", source, exhausted)
            self.fail_source(source, "source_exhausted", stalls=0)
            scheduled = self.budget.scheduled
            if scheduled is not None and (scheduled.advances_jobs or expanded):
                scheduled.local_progress = True
            if artifact_event_state is not None:
                self.checkpoint("after_openai_batch_eof", source)
        except BatchEvidenceWithheld:
            self.fail_source(source, "source_conflict")
        except BatchSourceOverrun:
            self.fail_source(source, "source_overrun")
        except (BudgetExhausted, TimeoutError, OSError) as error:
            if self.budget.waiting and (
                self.budget.closed or isinstance(error, (BudgetExhausted, TimeoutError))
            ):
                raise
            if self.budget.scheduled is not None:
                self.budget.scheduled.interrupted = True
            cursor = self.cursor(source)
            advanced = cursor is not None and (
                cursor.position > admission.frontier or cursor.exhausted
            )
            stalls = 0 if advanced else admission.stalls
            self.fail_source(
                source,
                "collection_partial" if stalls < 3 else "collection_no_progress",
                stalls=stalls,
            )
        finally:
            self.budget.options = options
            if extend_replay_deadline or source_deadline is not None:
                self.budget.deadline = pass_deadline
