"""Checked source and scientific admission for bounded managed Batch collection."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from time import monotonic, sleep
from types import TracebackType
from typing import Literal

from judgmentllm._batch_progress import managed_collection_progress
from judgmentllm.batch_models import (
    AnthropicBatchMemberReceiptV1,
    BatchCursorV1,
    BatchMemberReceiptV1,
    BatchMemberV1,
    BatchShardV1,
    BatchSourceCommitmentV1,
    BatchSourceIndexV1,
    BatchStatusEvidenceV1,
)
from judgmentllm.config import RunSpecification
from judgmentllm.execution import _anthropic_batch_failure, _openai_batch_failure
from judgmentllm.execution.native_batch import (
    BudgetExhausted,
    InvocationBudget,
    ScreenedBatchRow,
    project_batch_finish,
    screened_batch_facts,
)
from judgmentllm.execution.processing import interpret
from judgmentllm.output_contracts import AssessmentOutputContract
from judgmentllm.persistence._authority_io import CATALOG_LOCK_RETRY_SECONDS
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.authority import ReservedEvidence
from judgmentllm.persistence.authority_content import CONTENT_CHUNK_BYTES
from judgmentllm.persistence.authority_execution import ManagedExecutor
from judgmentllm.persistence.authority_repository import AuthorityRepository
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import (
    ArtifactIdentity,
    IntegrityError,
    ObservationRecord,
    SubmissionRecord,
)
from judgmentllm.persistence.native_batch import (
    BATCH_METADATA_MAX_BYTES,
    detail,
    fact,
    latest,
    put,
    read_reference,
    register,
)
from judgmentllm.preparation.manifest import (
    ExecutableRunManifestV12,
    NativeBatchManifest,
    configuration_digest,
)
from judgmentllm.preparation.session import RequestDependency
from judgmentllm.providers.anthropic_batch_response import (
    AnthropicBatchResponse,
    ScreenedAnthropicBatchRowV1,
)
from judgmentllm.providers.batch_protocol import BatchAdapter, BatchPreparedRequest
from judgmentllm.providers.openai_batch_response import OpenAIBatchResponse
from judgmentllm.providers.protocol import ParsedResponse, PreparedRequestV2

_EMPTY_PREFIX = bytes_digest(b"judgmentllm.batch-result-prefix.v1\n")
_BATCH_RESULT_TRANSACTION_ROWS = 16
_BATCH_RESULT_SCOPE_ROWS = 256
_BATCH_RESULT_BYTES = 1024 * 1024
_BATCH_RESULT_SECONDS = 0.05
_BATCH_RESPONSE_LOOKUP_ROWS = 128 * 1024
_BATCH_RESPONSE_LOOKUP_BYTES = 16 * 1024 * 1024
_RESPONSE_ID_QUERY = (
    "SELECT 1 FROM batch_member_receipts WHERE run_id=? "
    "AND json_extract(record_json,'$.usage.remote_response_id')=? LIMIT 1"
)


class BatchResultScope:
    """Process locally available rows and publish only after a checked commit."""

    def __init__(self, executor: ManagedExecutor, budget: InvocationBudget) -> None:
        self.executor = executor
        self.budget = budget
        self.progress = managed_collection_progress()
        self._transaction_rows: int = _BATCH_RESULT_TRANSACTION_ROWS
        self._stack = ExitStack()
        self._repository: AuthorityRepository | None = None
        self._pending: list[
            tuple[
                ReservedEvidence,
                Callable[[AuthorityRepository], None],
                Callable[[], tuple[int, int]] | None,
            ]
        ] = []
        self._pending_bytes = 0
        self._pending_deadline = 0.0
        self._source_deadline = 0.0
        self._draining_source = False
        self._rows = 0
        self._bytes = 0
        self._deadline = 0.0
        self._next_writer_yield = monotonic() + _BATCH_RESULT_SECONDS
        self._response_ids: set[str] | None = None
        self._response_id_bytes = 0

    def __enter__(self) -> BatchResultScope:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        try:
            if exc is None or isinstance(exc, (BudgetExhausted, IntegrityError)):
                self.flush()
        finally:
            self.discard()

    @property
    def at_limit(self) -> bool:
        return (
            self.budget.result_rows + len(self._pending)
            >= self.budget.options.max_result_rows
        )

    def source_rows_ready(self, buffer: bytearray, record_limit: int) -> bool:
        """Gather a bounded set of complete rows before opening a checked scope."""
        if b"\n" not in buffer:
            self._source_deadline = 0.0
            self._draining_source = False
            return False
        if not self._draining_source:
            now = monotonic()
            if not self._source_deadline:
                self._source_deadline = now + _BATCH_RESULT_SECONDS
            lines = buffer.count(b"\n")
            self._draining_source = (
                len(buffer) >= min(record_limit, _BATCH_RESULT_BYTES)
                or lines >= _BATCH_RESULT_TRANSACTION_ROWS
                or now >= self._source_deadline
                or self.budget.result_rows + lines
                >= self.budget.options.max_result_rows
            )
        return self._draining_source

    def start_row(self, size: int) -> None:
        if self.progress is not None:
            self.progress.transition("processing")
        now = monotonic()
        if self._pending and (
            self._pending_bytes + size > _BATCH_RESULT_BYTES
            or now >= self._pending_deadline
        ):
            self.close()
        elif self._repository is not None and (
            self._rows >= _BATCH_RESULT_SCOPE_ROWS
            or self._bytes + size > _BATCH_RESULT_BYTES
            or now >= self._deadline
        ):
            self.close()
        self._rows += 1
        self._bytes += size

    @property
    def repository(self) -> AuthorityRepository:
        if self._repository is None:
            self._repository = self._stack.enter_context(self.executor.repository())
            self._deadline = monotonic() + _BATCH_RESULT_SECONDS
        return self._repository

    def admit(
        self,
        evidence: ReservedEvidence,
        record: Callable[[AuthorityRepository], None],
        size: int,
        admitted: Callable[[], tuple[int, int]] | None = None,
    ) -> bool | None:
        if self._transaction_rows == 1 or size > _BATCH_RESULT_BYTES:
            repository = self.repository
            repository.checkpoint_batch_collection()
            committed = repository.record_reserved_fact(
                evidence, self.executor.owner.token, lambda: record(repository)
            )
            self.budget.result_rows += 1
            if committed and admitted is not None and self.progress is not None:
                self.progress.committed(*admitted())
            return committed
        if not self._pending:
            self._pending_deadline = monotonic() + _BATCH_RESULT_SECONDS
        self._pending.append((evidence, record, admitted))
        self._pending_bytes += size
        if len(self._pending) >= self._transaction_rows:
            self.flush()
        return None

    def flush(self) -> None:
        if not self._pending:
            return
        entries, self._pending = self._pending, []
        self._pending_bytes = 0
        while entries:
            self.executor.require_live()
            repository = self.repository
            count, failure = repository.record_reserved_batch_members(
                [
                    (
                        evidence,
                        lambda record=record, repository=repository: record(repository),
                    )
                    for evidence, record, _ in entries
                ],
                self.executor.owner.token,
                deadline=self._deadline,
            )
            self.budget.result_rows += count
            if self.progress is not None:
                added = failed = 0
                for _, _, admitted in entries[:count]:
                    if admitted is not None:
                        results, unsuccessful = admitted()
                        added += results
                        failed += unsuccessful
                self.progress.committed(added, failed)
            if failure is not None:
                raise failure
            entries = entries[count:]
            if entries:
                self._release()

    def close(self) -> None:
        try:
            self.flush()
        finally:
            self.discard()

    def discard(self) -> None:
        self._pending.clear()
        self._pending_bytes = 0
        self._release()

    def before_source_read(self) -> None:
        """Release all repository handles while a provider read can block."""
        try:
            if self._pending and monotonic() >= self._pending_deadline:
                self.flush()
        finally:
            self._release()

    def _release(self) -> None:
        was_open = self._repository is not None
        self._repository = None
        self._rows = self._bytes = 0
        self._deadline = 0.0
        self._stack.close()
        if self.progress is not None:
            self.progress.update()
        if was_open and monotonic() >= self._next_writer_yield:
            # Give existing lock waiters one retry interval between local scopes.
            sleep(CATALOG_LOCK_RETRY_SECONDS)
            self._next_writer_yield = monotonic() + _BATCH_RESULT_SECONDS

    def load_response_ids(self) -> None:
        """Index receipt IDs in one read snapshot while this collector owns the run."""
        self._response_ids = set()
        self._response_id_bytes = 0
        with self.executor.snapshot_repository() as repository:
            rows = repository.connection.execute(
                "SELECT json_extract(record_json,'$.usage.remote_response_id') "
                "FROM batch_member_receipts WHERE run_id=?",
                (self.executor.run_id,),
            )
            for index, (value,) in enumerate(rows):
                if index % 256 == 0:
                    self.budget.read_ready()
                if isinstance(value, str) and not self.note_response_id(value):
                    break

    def response_id_seen(self, repository: AuthorityRepository, message: str) -> bool:
        if self._response_ids is not None:
            return message in self._response_ids
        return (
            repository.connection.execute(
                _RESPONSE_ID_QUERY, (self.executor.run_id, message)
            ).fetchone()
            is not None
        )

    def note_response_id(self, message: str) -> bool:
        identities = self._response_ids
        if identities is None:
            return False
        if message in identities:
            return True
        self._response_id_bytes += len(message.encode())
        if (
            len(identities) >= _BATCH_RESPONSE_LOOKUP_ROWS
            or self._response_id_bytes > _BATCH_RESPONSE_LOOKUP_BYTES
        ):
            self._response_ids = None
            return False
        identities.add(message)
        return True


def _source_id(job: str, label: str, shard: BatchShardV1) -> str:
    return semantic_digest(
        "batch-result-source-v1", [job, label, shard.context.fixture_sha256]
    )


@dataclass(frozen=True)
class ManagedBatchSource:
    submission: SubmissionRecord
    label: Literal["output", "error"]
    commitment: BatchSourceCommitmentV1
    index: BatchSourceIndexV1

    def __post_init__(self) -> None:
        if (
            self.index.scope_sha256 != self.commitment.scope_sha256
            or bytes_digest(canonical_bytes(self.index)) != self.commitment.index_sha256
        ):
            raise IntegrityError(
                "Managed Batch source index differs from its commitment."
            )

    @property
    def job(self) -> str:
        return self.submission.submission_id


def retain_managed_batch_source(
    executor: ManagedExecutor,
    shard: BatchShardV1,
    status: BatchStatusEvidenceV1,
    label: Literal["output", "error"],
    commitment: BatchSourceCommitmentV1,
    raw_index: bytes,
) -> ManagedBatchSource:
    """Retain terminal status, the source proof and its initial cursor together."""
    if label not in {"output", "error"} or len(raw_index) > min(
        shard.context.limits.max_record_bytes, BATCH_METADATA_MAX_BYTES
    ):
        raise IntegrityError("Managed Batch source exceeds its sealed bounds.")
    run_id, job = executor.run_id, status.submission_id
    index = BatchSourceIndexV1.model_validate_json(raw_index)
    if (
        status.state == "running"
        or commitment.source_id != _source_id(job, label, shard)
        or commitment.scope_sha256 != index.scope_sha256
        or commitment.index_sha256 != bytes_digest(raw_index)
        or raw_index != canonical_bytes(index)
        or index.prefix_sha256[0] != _EMPTY_PREFIX
    ):
        raise IntegrityError(
            "Managed Batch source differs from its terminal commitment."
        )
    reference = f"batch/sources/{commitment.source_id}"
    with executor.repository() as repository:
        submission = repository.get_submission(run_id, job)
        previous = latest(repository, run_id, "status", job, BatchStatusEvidenceV1)
        registered = repository.connection.execute(
            "SELECT record_json FROM batch_preparations WHERE run_id=? AND shard_id=?",
            (run_id, shard.shard_id),
        ).fetchone()
        if (
            registered is None
            or registered[0] != canonical_bytes(shard).decode()
            or shard.run_id != run_id
            or submission.certainty != "accepted"
            or submission.batch_uid != shard.shard_id
            or submission.remote_id != status.remote_id
            or (previous is not None and previous.state != status.state)
        ):
            raise IntegrityError("Managed Batch source differs from its accepted job.")

        def register_source() -> None:
            fact(repository, run_id, executor.owner.token, "status", job, status)
            put(repository, run_id, commitment, reference=f"{reference}/proof.json")
            put(repository, run_id, index, reference=f"{reference}/index.json")
            fact(
                repository,
                run_id,
                executor.owner.token,
                "cursor",
                commitment.source_id,
                BatchCursorV1(
                    run_id=run_id,
                    submission_id=job,
                    source_id=commitment.source_id,
                    position=0,
                    prefix_sha256=_EMPTY_PREFIX,
                    index_sha256=commitment.index_sha256,
                ),
            )

        repository.record_reserved_fact(
            ReservedEvidence(
                run_id,
                job,
                semantic_digest("managed-batch-source-v1", [status, commitment]),
                64 * 1024 + 4 * len(raw_index),
            ),
            executor.owner.token,
            register_source,
        )
    return ManagedBatchSource(submission, label, commitment, index)


def reopen_managed_batch_source(
    executor: ManagedExecutor,
    shard: BatchShardV1,
    job: str,
    label: Literal["output", "error"],
) -> tuple[ManagedBatchSource, BatchCursorV1] | None:
    """Recover a checked source and its exact cursor without reacquiring its index."""
    run_id = executor.run_id
    if shard.run_id != run_id or label not in {"output", "error"}:
        raise IntegrityError("Managed Batch source requires its original job.")
    source_id = _source_id(job, label, shard)
    reference = f"batch/sources/{source_id}"
    with executor.repository(read_only=True) as repository:
        submission = repository.get_submission(run_id, job)
        commitment = read_reference(
            repository, run_id, f"{reference}/proof.json", BatchSourceCommitmentV1
        )
        index = read_reference(
            repository, run_id, f"{reference}/index.json", BatchSourceIndexV1
        )
        cursor = latest(repository, run_id, "cursor", source_id, BatchCursorV1)
        if commitment is None and index is None and cursor is None:
            return None
        if (
            commitment is None
            or index is None
            or cursor is None
            or submission.batch_uid != shard.shard_id
            or submission.certainty != "accepted"
            or commitment.source_id != source_id
            or cursor.source_id != source_id
            or cursor.submission_id != job
            or cursor.index_sha256 != commitment.index_sha256
            or not 0 <= cursor.position < len(index.prefix_sha256)
            or cursor.prefix_sha256 != index.prefix_sha256[cursor.position]
            or (cursor.exhausted and cursor.position != len(index.prefix_sha256) - 1)
        ):
            raise IntegrityError(
                "Managed Batch source differs from its checked cursor."
            )
        return ManagedBatchSource(submission, label, commitment, index), cursor


def commit_managed_batch_member(
    executor: ManagedExecutor,
    manifest: ExecutableRunManifestV12,
    spec: RunSpecification,
    adapter: BatchAdapter,
    member: BatchMemberV1,
    dependency: RequestDependency,
    wire: PreparedRequestV2,
    source: ManagedBatchSource,
    position: int,
    original: bytes,
) -> bool:
    """Advance a verified source cursor with the exact member receipt and results."""
    run_id, commitment = executor.run_id, source.commitment
    if len(original) > manifest.batch_context.limits.max_record_bytes:
        raise IntegrityError("Managed Batch member exceeds its sealed record bound.")
    screened = adapter.screen_result(original, {member.member_key: wire})
    if screened is None:
        raise IntegrityError("Managed Batch member lacks approved screened evidence.")
    key, _, _, safe, _ = screened
    if (
        type(manifest) is not ExecutableRunManifestV12
        or (spec.provider, spec.execution.mode) != ("mock", "batch_native")
        or adapter.identity != manifest.batch_context.service_id
        or configuration_digest(spec) != manifest.configuration_sha256
        or (wire.request_uid, wire.payload_sha256, wire.prompt_sha256)
        != (member.request_uid, member.payload.sha256, member.prompt.sha256)
        or dependency.dependency_sha256 != member.dependency_sha256
        or (member.run_id, manifest.run_id, key) != (run_id, run_id, member.member_key)
        or not 0 <= position < len(source.index.prefix_sha256) - 1
        or source.index.prefix_sha256[position + 1]
        != semantic_digest(
            "batch-result-prefix-step-v1",
            [source.index.prefix_sha256[position], position, bytes_digest(safe)],
        )
    ):
        raise IntegrityError("Managed Batch member differs from its original source.")
    cursor = BatchCursorV1(
        run_id=run_id,
        submission_id=source.job,
        source_id=commitment.source_id,
        position=position,
        prefix_sha256=source.index.prefix_sha256[position],
        index_sha256=commitment.index_sha256,
    )
    committed = commit_managed_batch_row(
        executor,
        manifest,
        spec,
        adapter,
        member,
        dependency,
        wire,
        source.submission,
        cursor,
        source.index.prefix_sha256[position + 1],
        original,
        screened,
    )
    assert committed is not None
    return committed


def commit_managed_batch_row(
    executor: ManagedExecutor,
    manifest: NativeBatchManifest,
    spec: RunSpecification,
    adapter: BatchAdapter,
    member: BatchMemberV1,
    dependency: RequestDependency,
    wire: BatchPreparedRequest,
    submission: SubmissionRecord,
    expected_cursor: BatchCursorV1,
    next_prefix: str,
    original: bytes,
    screened: ScreenedBatchRow,
    *,
    anthropic_bind_responses: bool = False,
    scope: BatchResultScope | None = None,
) -> bool | None:
    """Atomically advance a provider-verified cursor with screened scientific evidence."""
    if (wire.request_uid, wire.payload_sha256, wire.prompt_sha256) != (
        member.request_uid,
        member.payload.sha256,
        member.prompt.sha256,
    ) or adapter.identity != manifest.batch_context.service_id:
        raise IntegrityError(
            "Managed Batch member differs from its original committed request."
        )
    return commit_screened_batch_row(
        executor,
        manifest,
        spec,
        member,
        dependency,
        adapter.parse(screened[1], strict_output=True),
        wire.output_commitment.contract,
        submission,
        expected_cursor,
        expected_cursor.model_copy(
            update={
                "position": expected_cursor.position + 1,
                "prefix_sha256": next_prefix,
            }
        ),
        expected_cursor.source_id,
        original,
        screened,
        anthropic_bind_responses=anthropic_bind_responses,
        scope=scope,
    )


def commit_screened_batch_row(
    executor: ManagedExecutor,
    manifest: NativeBatchManifest,
    spec: RunSpecification,
    member: BatchMemberV1,
    dependency: RequestDependency,
    parsed: ParsedResponse,
    contract: AssessmentOutputContract,
    submission: SubmissionRecord,
    expected_cursor: BatchCursorV1,
    next_cursor: BatchCursorV1,
    cursor_entity: str,
    original: bytes,
    screened: ScreenedBatchRow,
    *,
    anthropic_bind_responses: bool = False,
    scope: BatchResultScope | None = None,
) -> bool | None:
    """Commit a screened member, physical usage, science and its source cursor."""
    run_id = executor.run_id
    job = submission.submission_id
    key, response, reported, safe, exact = screened
    if (
        (expected_cursor.run_id, expected_cursor.submission_id) != (run_id, job)
        or expected_cursor.exhausted
        or type(next_cursor) is not type(expected_cursor)
        or (
            next_cursor.run_id,
            next_cursor.submission_id,
            next_cursor.source_id,
            next_cursor.index_sha256,
        )
        != (run_id, job, expected_cursor.source_id, expected_cursor.index_sha256)
        or next_cursor.position != expected_cursor.position + 1
        or configuration_digest(spec) != manifest.configuration_sha256
        or dependency.dependency_sha256 != member.dependency_sha256
        or (member.run_id, manifest.run_id, key) != (run_id, run_id, member.member_key)
    ):
        raise IntegrityError(
            "Managed Batch member differs from its original committed request."
        )
    manifest_sha256 = bytes_digest(canonical_bytes(manifest))
    identity, usage = screened_batch_facts(
        manifest, member, submission, response, reported
    )
    assert identity.observation_id is not None
    digest = bytes_digest(safe)
    retained = (
        ArtifactIdentity(
            sha256=digest,
            byte_length=len(safe),
            media_type="application/json",
            relative_path=f"objects/{digest[:2]}/{digest}",
        )
        if manifest.capture == "full"
        else ArtifactStore.hash_only(digest, len(safe), "application/json")
    )
    receipt = BatchMemberReceiptV1(
        identity=identity,
        member_key=key,
        source_id=expected_cursor.source_id,
        source_position=expected_cursor.position,
        observation_key=response.observation_key,
        kind=response.kind,
        capture=manifest.capture,
        original=ArtifactStore.hash_only(
            bytes_digest(original), len(original), "application/json"
        )
        if exact
        else None,
        retained=retained,
        disposition="exact" if exact else "redacted",
        usage=usage,
    )
    if isinstance(response, AnthropicBatchResponse):
        receipt = AnthropicBatchMemberReceiptV1.model_validate(
            receipt.model_dump()
            | {
                "provider_result": ScreenedAnthropicBatchRowV1.model_validate_json(
                    response.raw
                ).provider_result
            }
        )
    inline = retained.relative_path is not None and len(safe) <= CONTENT_CHUNK_BYTES
    admission_scope = scope
    if retained.relative_path is not None and not inline:
        if scope is not None:
            scope.close()
            admission_scope = None
        executor.stage_retained_evidence(job, f"member/{key}", retained, (safe,))
    interpreted = interpret(
        parsed,
        spec,
        dependency,
        run_id,
        member.attempt_id,
        contract=contract,
    )
    results = tuple(
        row.model_copy(
            update={
                "mode": "batch_native",
                "manifest_sha256": manifest_sha256,
                "prompt_path": member.prompt.relative_path,
                "raw_response_path": retained.relative_path,
            }
        )
        for row in interpreted.results
    )
    observation = ObservationRecord(
        run_id=run_id,
        observation_id=identity.observation_id,
        submission_id=submission.submission_id,
        attempt_id=member.attempt_id,
        observation_key=receipt.observation_key,
        kind=receipt.kind,
        raw_sha256=retained.sha256,
    )
    charged = ReservedEvidence(
        run_id,
        job,
        semantic_digest("managed-batch-member-v1", [receipt, list(results)]),
        64 * 1024
        + 32 * 1024 * len(results)
        + 4
        * (
            len(canonical_bytes(receipt))
            + sum(len(canonical_bytes(row)) for row in results)
        )
        + (4096 + 2 * len(safe) if inline else 0),
    )
    if admission_scope is not None:
        if admission_scope.executor is not executor:
            raise IntegrityError(
                "Managed Batch result scope belongs to another execution."
            )
        executor.require_live()
    progress = scope.progress if scope is not None else managed_collection_progress()
    unsuccessful = progress is not None and (
        not results or any(row.status != "complete" for row in results)
    )
    inserted = False

    def admitted() -> tuple[int, int]:
        return int(inserted), int(inserted and unsuccessful)

    with (
        executor.repository()
        if admission_scope is None
        else nullcontext(admission_scope.repository)
    ) as repository:
        current = repository.get_submission(run_id, job)
        registered = repository.connection.execute(
            "SELECT record_json FROM batch_prepared_members WHERE run_id=? AND shard_id=? AND member_key=?",
            (run_id, member.shard_id, member.member_key),
        ).fetchone()
        if (
            current.certainty != "accepted"
            or current.batch_uid != member.shard_id
            or current.remote_id != submission.remote_id
            or repository.get_manifest(run_id).artifact.sha256 != manifest_sha256
            or registered is None
            or registered[0] != canonical_bytes(member).decode()
        ):
            raise IntegrityError("Managed Batch member differs from its checked job.")

        def admit(repository: AuthorityRepository) -> None:
            nonlocal inserted
            cursor = latest(
                repository,
                run_id,
                "cursor",
                cursor_entity,
                type(expected_cursor),
                require_retained=True,
            )
            if cursor != expected_cursor:
                raise IntegrityError(
                    "Managed Batch member differs from its checked cursor."
                )
            prior = read_reference(
                repository,
                run_id,
                f"batch/members/{key}.json",
                type(receipt),
                registered=True,
            )
            if prior is None:
                commit_member(repository)
            else:
                if (prior.identity, prior.retained, prior.usage, prior.kind) != (
                    receipt.identity,
                    receipt.retained,
                    receipt.usage,
                    receipt.kind,
                ):
                    raise IntegrityError(
                        "Managed Batch duplicate member evidence conflicts."
                    )
                if isinstance(response, OpenAIBatchResponse):
                    _openai_batch_failure.compare_replay(
                        repository,
                        executor.owner.token,
                        prior,
                        response.failure_category,
                    )
                if isinstance(prior, AnthropicBatchMemberReceiptV1) and isinstance(
                    response, AnthropicBatchResponse
                ):
                    binding = _anthropic_batch_failure.read_binding(repository, prior)
                    if (
                        binding is not None
                        and binding.category != response.failure_category
                    ):
                        _anthropic_batch_failure.dispute(
                            repository, executor.owner.token, binding
                        )
            fact(
                repository,
                run_id,
                executor.owner.token,
                "cursor",
                cursor_entity,
                next_cursor,
            )
            inserted = prior is None

        def commit_member(repository: AuthorityRepository) -> None:
            message = None
            if (
                anthropic_bind_responses
                and isinstance(receipt, AnthropicBatchMemberReceiptV1)
                and receipt.provider_result == "succeeded"
            ):
                message = receipt.usage.remote_response_id
                if (
                    message is None
                    or receipt.usage.reported_model != manifest.generation.model
                    or (
                        scope.response_id_seen(repository, message)
                        if scope is not None
                        else repository.connection.execute(
                            _RESPONSE_ID_QUERY, (run_id, message)
                        ).fetchone()
                        is not None
                    )
                ):
                    raise IntegrityError(
                        "Managed Anthropic Batch response differs from its original member."
                    )
            if (
                inline
                and repository.receipt_store(run_id).put(safe, retained.media_type)
                != retained
            ):
                raise IntegrityError(
                    "Managed Batch member bytes differ from their receipt."
                )
            artifact = put(
                repository, run_id, receipt, reference=f"batch/members/{key}.json"
            )
            register(repository, run_id, retained)
            register(repository, run_id, artifact)
            repository.connection.execute(
                "INSERT INTO batch_member_receipts VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    run_id,
                    submission.submission_id,
                    member.shard_id,
                    key,
                    member.attempt_id,
                    observation.observation_id,
                    observation.observation_key,
                    artifact.sha256,
                    canonical_bytes(receipt).decode(),
                ),
            )
            repository.record_observation(observation)
            if (
                isinstance(response, OpenAIBatchResponse)
                and response.failure_category is not None
            ):
                _openai_batch_failure.bind_initial(
                    repository, receipt, response.failure_category
                )
            if (
                isinstance(receipt, AnthropicBatchMemberReceiptV1)
                and isinstance(response, AnthropicBatchResponse)
                and response.failure_category is not None
            ):
                _anthropic_batch_failure.bind_initial(
                    repository, receipt, response.failure_category
                )
            repository.transition(
                "attempt", run_id, member.attempt_id, "response_saved"
            )
            repository.commit_results(
                run_id,
                member.attempt_id,
                results,
                observation_id=observation.observation_id,
            )
            if scope is not None and message is not None:
                scope.note_response_id(message)

        if admission_scope is not None:
            return admission_scope.admit(
                charged,
                admit,
                len(original),
                admitted if progress is not None else None,
            )
        if scope is not None:
            repository.checkpoint_batch_collection()
        committed = repository.record_reserved_fact(
            charged, executor.owner.token, lambda: admit(repository)
        )
        if scope is not None:
            scope.budget.result_rows += 1
    if committed and progress is not None:
        progress.committed(*admitted())
        progress.update()
    return committed


def finish_managed_batch_source(
    executor: ManagedExecutor, shard: BatchShardV1, source: ManagedBatchSource
) -> bool:
    """Record verified EOF and release capacity only after the entire job settles."""
    run_id, commitment = executor.run_id, source.commitment
    if commitment.source_id != _source_id(source.job, source.label, shard):
        raise IntegrityError(
            "Managed Batch end of source differs from its checked job."
        )
    with executor.repository() as repository:
        submission = repository.get_submission(run_id, source.job)
        cursor = latest(
            repository, run_id, "cursor", commitment.source_id, BatchCursorV1
        )
        if (
            submission.batch_uid != shard.shard_id
            or submission.certainty != "accepted"
            or cursor is None
            or cursor.submission_id != source.job
            or cursor.index_sha256 != commitment.index_sha256
            or cursor.position != len(source.index.prefix_sha256) - 1
            or cursor.prefix_sha256 != source.index.prefix_sha256[-1]
        ):
            raise IntegrityError(
                "Managed Batch end of source lacks its checked cursor."
            )
        if cursor.exhausted:
            return False

        def finish() -> None:
            fact(
                repository,
                run_id,
                executor.owner.token,
                "cursor",
                commitment.source_id,
                cursor.model_copy(update={"exhausted": True}),
            )
            for label in ("output", "error"):
                terminal = latest(
                    repository,
                    run_id,
                    "cursor",
                    _source_id(source.job, label, shard),
                    BatchCursorV1,
                )
                if (
                    terminal is None
                    or not terminal.exhausted
                    or terminal.submission_id != source.job
                ):
                    return
            missing = repository.connection.execute(
                "SELECT 1 FROM batch_members m WHERE m.run_id=? AND m.batch_uid=? "
                "AND NOT EXISTS (SELECT 1 FROM results r WHERE r.run_id=m.run_id "
                "AND r.attempt_id=m.attempt_id) LIMIT 1",
                (run_id, shard.shard_id),
            ).fetchone()
            if missing is None:
                repository.release_operation_capacity(run_id, source.job)
                if not detail(repository, run_id, 0).recovery_required:
                    project_batch_finish(repository, run_id, executor.owner.token)

        return repository.record_reserved_fact(
            ReservedEvidence(
                run_id,
                source.job,
                semantic_digest("managed-batch-source-eof-v1", cursor),
                40 * 1024,
            ),
            executor.owner.token,
            finish,
        )
