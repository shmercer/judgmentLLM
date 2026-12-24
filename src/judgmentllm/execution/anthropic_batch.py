"""Owned collection and recovery for an accepted Anthropic Message Batch."""

from __future__ import annotations

import asyncio
import errno
import hmac
import os
import secrets
import socket
import stat
import sys
import uuid
from collections import Counter
from collections.abc import Callable, Generator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from functools import partial
from hashlib import sha256
from itertools import islice
from pathlib import Path
from tempfile import TemporaryFile
from typing import TYPE_CHECKING, Annotated, Any, BinaryIO, Literal, Protocol, TypeVar

from pydantic import Field, ValidationError

from judgmentllm._auth import _resolve_credentials  # pyright: ignore[reportPrivateUsage]
from judgmentllm.anthropic_batch_transport import (
    BATCH_ORIGIN,
    BATCH_PATH,
    HAIKU_SENDER,
    ORDINARY_COMPARATIVE_MAX_MEMBERS,
    ORDINARY_MAX_INPUT_BYTES,
    ORDINARY_RUBRIC_MAX_MEMBERS,
    SONNET_SENDER,
    batch_capabilities,
    batch_source_id,
    is_native_comparative,
    ordinary_result_limits,
    require_anthropic_batch,
    require_sdk,
)
from judgmentllm.batch_models import (
    ANTHROPIC_BATCH_ADMISSION_PREFIX,
    AnthropicBatchAdmissionV1,
    AnthropicBatchCancelObservedV1,
    AnthropicBatchCreateIdentityV1,
    AnthropicBatchCreateProofV1,
    AnthropicBatchCreateReceiptV1,
    AnthropicBatchHTTPDiagnosticV1,
    AnthropicBatchInterruption,
    AnthropicBatchMemberReceiptV1,
    AnthropicBatchReadyV1,
    AnthropicBatchSelectionV1,
    AnthropicBatchShardV1,
    AnthropicBatchStatusV1,
    BatchControlOptionsV1,
    BatchCredentialSenderV1,
    BatchCursorV1,
    BatchDiagnosticV1,
    BatchMemberReceiptV1,
    BatchOperationIntentV1,
    BatchOperationReceiptV1,
    BatchRunStatusV1,
    BatchShardV1,
    BatchStatusEvidenceV1,
    BatchStopV1,
    OpenAIBatchCollectionV1,
)
from judgmentllm.config import RunSpecification
from judgmentllm.evidence._base import EvidenceModel
from judgmentllm.execution import _anthropic_batch_failure
from judgmentllm.execution._anthropic_batch_admission import (
    APPROVAL_REFERENCE,
    StudyBatchApprovalV1,
    StudyBatchFixtureAdmission,
    prior_approval,
    study_seconds_remaining,
)
from judgmentllm.execution.native_batch import (
    BatchSession,
    BudgetExhausted,
    CollectWaitScope,
    Fault,
    InvocationBudget,
)
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.models import ID
from judgmentllm.persistence.artifacts import ArtifactStore, open_regular_file
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import (
    SHA256,
    ArtifactIdentity,
    IntegrityError,
    NotFoundError,
    ObservationRecord,
    OwnerInfo,
    OwnershipError,
    PersistenceError,
    SubmissionRecord,
    utc_now,
)
from judgmentllm.persistence.native_batch import (
    BATCH_METADATA_MAX_BYTES,
    detail,
    fact,
    latest,
    put,
    read_reference,
    read_registered_metadata,
    register,
    require_storage,
    restore_stops,
    rows,
    stopped,
)
from judgmentllm.persistence.ownership import (
    ExecutorOwnership,
    _lock,  # pyright: ignore[reportPrivateUsage]
)
from judgmentllm.persistence.repository import ReadOnlyRepository, Repository
from judgmentllm.preparation import (
    _load_manifest,  # pyright: ignore[reportPrivateUsage]
    _restore_context,  # pyright: ignore[reportPrivateUsage]
    _source_discrepancies,  # pyright: ignore[reportPrivateUsage]
    _verify_metadata,  # pyright: ignore[reportPrivateUsage]
    open_prepared_run,
    preflight_run_write,
)
from judgmentllm.preparation.batch import (
    encode_row,
    members_for,
    reconstruct,
    shard_framing,
)
from judgmentllm.preparation.manifest import (
    ExecutableRunManifestV14,
    NativeBatchManifest,
)
from judgmentllm.providers.anthropic_batch import (
    CHUNK_BYTES,
    CONTROL_BYTES,
    AcceptedJob,
    AnthropicBatchAdapter,
    SourceError,
    _CredentialGrant,  # pyright: ignore[reportPrivateUsage]
    _FixtureWorkspace,  # pyright: ignore[reportPrivateUsage]
)
from judgmentllm.providers.anthropic_batch_response import (
    AnthropicBatchResponse,
    AnthropicFailureCategory,
    ScreenedAnthropicBatchRowV1,
)
from judgmentllm.providers.batch_protocol import (
    BatchAdapter,
    BatchCreateBody,
    BatchEvidenceWithheld,
)
from judgmentllm.providers.protocol import ProviderResponse

if TYPE_CHECKING:
    from httpx2 import Request, Response

    from judgmentllm.execution.anthropic_batch_retry import (
        AnthropicBatchRetrySelectionV1,
        OriginalCreates,
        RetryAuthorizationPlan,
        RetryCommand,
    )

_READY = "anthropic-ready:"
_FIXTURE_BINDING = "batch/carrier-binding.json"
_STUDY_CREATE_BINDING = "batch/anthropic-study-create.json"
_Receipt = TypeVar("_Receipt", bound=EvidenceModel)
_FAILED = {
    "collection_no_progress",
    "source_limit",
    "source_framing",
    "source_conflict",
    "source_unavailable",
    "unsafe_metadata",
}


@dataclass(frozen=True, slots=True)
class OrdinaryBatchScope:
    name: str
    sender_entity: str
    create_binding: str
    bind_responses: bool


_HAIKU = OrdinaryBatchScope(
    "Haiku", HAIKU_SENDER, "batch/anthropic-ordinary-haiku-create.json", False
)
_HAIKU_DIRECT = replace(_HAIKU, bind_responses=True)
_SONNET = OrdinaryBatchScope(
    "Sonnet", SONNET_SENDER, "batch/anthropic-ordinary-sonnet-create.json", True
)
_MESSAGES = OrdinaryBatchScope(
    "Messages",
    "anthropic-ordinary-messages-sender",
    "batch/anthropic-ordinary-messages-create.json",
    True,
)


def _read_screened_reference(
    repository: Repository,
    run_id: str,
    reference: str,
    model: type[_Receipt],
    *,
    screen: Callable[[bytes], None],
) -> _Receipt | None:
    """Screen the exact named receipt bytes before hashing or decoding them."""
    if repository.managed_authority:
        try:
            raw = repository.receipt_store(run_id).read_reference(
                reference, max_bytes=BATCH_METADATA_MAX_BYTES
            )
        except FileNotFoundError:
            return None
        screen(raw)
        value = model.model_validate_json(raw)
        if (
            canonical_bytes(value) != raw
            or read_registered_metadata(repository, run_id, bytes_digest(raw)) != raw
        ):
            raise IntegrityError("Anthropic Batch managed receipt encoding conflicts")
        return value
    store = ArtifactStore(
        repository.run_directory(run_id), create=False, bounded_reads=True
    )
    path = store.reference_path(reference)
    try:
        with open_regular_file(path, max_bytes=BATCH_METADATA_MAX_BYTES) as stream:
            raw = stream.read(BATCH_METADATA_MAX_BYTES + 1)
    except FileNotFoundError:
        return None
    if len(raw) > BATCH_METADATA_MAX_BYTES:
        raise IntegrityError("batch metadata receipt exceeds its bound")
    screen(raw)
    value = model.model_validate_json(raw)
    if canonical_bytes(value) != raw:
        raise IntegrityError("batch receipt encoding conflicts")
    digest = bytes_digest(raw)
    store.verify(
        ArtifactIdentity(
            sha256=digest,
            byte_length=len(raw),
            media_type="application/json",
            relative_path=f"objects/{digest[:2]}/{digest}",
        )
    )
    return value


def _admission(
    repository: Repository, run_id: str, source: str, *, require_retained: bool = False
) -> AnthropicBatchAdmissionV1 | None:
    return latest(
        repository,
        run_id,
        "cursor",
        ANTHROPIC_BATCH_ADMISSION_PREFIX + source,
        AnthropicBatchAdmissionV1,
        require_retained=require_retained,
    )


def collection_summary(repository: Repository, run_id: str) -> OpenAIBatchCollectionV1:
    pending = failed = 0
    codes: set[str] = set()
    for row in repository.connection.execute(
        "SELECT record_json FROM batch_facts WHERE run_id=? AND kind='cursor' AND entity_id LIKE 'anthropic-ready:%' ORDER BY fact_seq",
        (run_id,),
    ):
        ready = AnthropicBatchReadyV1.model_validate_json(row[0])
        cursor = latest(repository, run_id, "cursor", ready.source_id, BatchCursorV1)
        admission = _admission(repository, run_id, ready.source_id)
        if (admission is None or admission.code not in _FAILED) and (
            cursor is None or not cursor.exhausted
        ):
            pending += 1
    for row in repository.connection.execute(
        "SELECT f.record_json FROM batch_facts f WHERE f.run_id=? AND f.kind='cursor' AND f.entity_id LIKE 'anthropic-admission:%' "
        "AND NOT EXISTS(SELECT 1 FROM batch_facts n WHERE n.run_id=f.run_id AND n.kind=f.kind AND n.entity_id=f.entity_id AND n.fact_seq>f.fact_seq)",
        (run_id,),
    ):
        admission = AnthropicBatchAdmissionV1.model_validate_json(row[0])
        if admission.code in _FAILED:
            failed += 1
            codes.add(admission.code)
    return OpenAIBatchCollectionV1(
        failed_sources=failed, pending_sources=pending, codes=tuple(sorted(codes))
    )


def _terminal(status: AnthropicBatchStatusV1) -> tuple[object, ...]:
    return status.created_at, status.expires_at, status.ended_at, status.counts


def collector_eof_event(ready: AnthropicBatchReadyV1) -> str:
    return "anthropic-collector-eof-v1:" + bytes_digest(canonical_bytes(ready))


def withheld_result_digest(source: str, position: int, *, over_limit: bool) -> str:
    """Return the collector's prefix contribution for a withheld position."""
    return semantic_digest(
        "anthropic-batch-record-limit-v1" if over_limit else "batch-withheld-v1",
        [source, position],
    )


def _verify_ready_identity(
    ready: AnthropicBatchReadyV1,
    seal: str,
    shard_id: str,
    job: AcceptedJob,
    receipt_sha256: str,
) -> None:
    if (
        (ready.manifest_sha256, ready.shard_id, ready.receipt_sha256)
        != (seal, shard_id, receipt_sha256)
        or ready.source_id != batch_source_id(seal, shard_id, job.submission_id)
        or (ready.status.submission_id, ready.status.remote_id)
        != (job.submission_id, job.job_id)
        or (ready.status.created_at, ready.status.expires_at) != job.timestamps
        or ready.status.provider_state != "ended"
        or ready.status.counts.total != job.member_count
        or ready.status.results_url
        != f"{BATCH_ORIGIN}{BATCH_PATH}/{job.job_id}/results"
    ):
        raise IntegrityError(
            "Anthropic Batch ready source differs from the accepted job"
        )


class AnthropicBatchSession(BatchSession):
    adapter: AnthropicBatchAdapter  # pyright: ignore[reportIncompatibleVariableOverride]

    def __init__(
        self,
        run_id: str,
        root: Path,
        adapter: BatchAdapter,
        budget: InvocationBudget,
        fault: Fault | None = None,
        *,
        _reserved_ownership: _FixtureOwnership | None = None,
        _study_submit_carrier: str | None = None,
        _ordinary_scope: OrdinaryBatchScope | None = None,
        _expected_create: AnthropicBatchCreateIdentityV1 | None = None,
        original_waves: bool = False,
        admit: Callable[[Repository], None] | None = None,
    ):
        if not isinstance(adapter, AnthropicBatchAdapter):
            raise IntegrityError("Anthropic Batch session requires its route adapter")
        if _reserved_ownership is None:
            super().__init__(run_id, root, adapter, budget, fault, admit=admit)
        else:
            self._open_reserved_fixture(
                run_id, root, adapter, budget, fault, _reserved_ownership
            )
        try:
            if (
                _reserved_ownership is None
                and isinstance(self.manifest, ExecutableRunManifestV14)
                and ordinary_batch_scope(self.manifest) == _HAIKU_DIRECT
                and _has_ordinary_binding(
                    self.repository, run_id, self.store, _HAIKU_DIRECT
                )
            ):
                raise IntegrityError("Ordinary Haiku Batch owns this run")
            self.status_model = AnthropicBatchStatusV1
            self.use_adapter(adapter)
            self._study_submit_carrier = _study_submit_carrier
            self._ordinary_scope = _ordinary_scope
            self._expected_create = _expected_create
            self.original_waves = original_waves
            self.wave_forward_guard: Callable[[BatchOperationIntentV1], None] | None = (
                None
            )
            self.ordinary_sender: BatchCredentialSenderV1 | None = None
            self.retry_binding: tuple[BatchCredentialSenderV1, str, str] | None = None
            self.selection_pending = False
            self.collection_budget_unfit = False
        except BaseException:
            self.close()
            raise

    def use_adapter(self, adapter: AnthropicBatchAdapter) -> None:
        if (
            not isinstance(self.manifest, ExecutableRunManifestV14)
            or self.manifest.batch_context != adapter.context()
        ):
            raise IntegrityError("Anthropic Batch session differs from seal")
        adapter.budget = self.budget
        adapter.publish_diagnostic = self.publish_diagnostic
        adapter.cancel_job = self.cancel_job
        self.adapter = adapter

    def open_sources(
        self, spec: RunSpecification | None, use_frozen_snapshot: bool
    ) -> None:
        self.prepared = open_prepared_run(
            self.run_id,
            store=self.root,
            spec=spec,
            capability_resolver=batch_capabilities,
            owner_token=self.token,
            use_frozen_snapshot=use_frozen_snapshot,
        )

    def _open_reserved_fixture(
        self,
        run_id: str,
        root: Path,
        adapter: AnthropicBatchAdapter,
        budget: InvocationBudget,
        fault: Fault | None,
        ownership: _FixtureOwnership,
    ) -> None:
        # Main's BatchSession acquires its own lock. The private fixture must
        # keep the lock it already holds across admission and writer opening.
        ownership.require_reservation(root, run_id)
        self.repository = Repository(root)
        self.ownership: ExecutorOwnership = ownership
        self.prepared = None
        self.run_id, self.root, self.budget, self.fault = run_id, root, budget, fault
        self.block_mutations = False
        self.blocked_logicals = set()
        try:
            require_storage(self.repository)
            manifest = _load_manifest(self.repository, run_id, unsealed=False)
            if not isinstance(manifest, ExecutableRunManifestV14):
                raise IntegrityError(
                    "Anthropic Batch session requires a sealed V14 run"
                )
            self.token = ownership.publish(self.repository).token
            if not budget.waiting:
                restore_stops(self.repository, run_id, self.token)
            self.manifest: NativeBatchManifest = manifest
            self.shard_model = AnthropicBatchShardV1
            self.store = ArtifactStore(
                self.repository.run_directory(run_id), create=False
            )
            self.manifest_sha256 = self.repository.get_manifest(run_id).artifact.sha256
            self.adapter = adapter
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        if not isinstance(self.ownership, _FixtureOwnership):
            super().close()
            return

        pending = sys.exception()
        try:
            with ExitStack() as cleanup:
                cleanup.callback(self.repository.close)
                cleanup.callback(self.ownership.release)
                if self.prepared is not None:
                    cleanup.callback(self.prepared.close)
        except (Exception, asyncio.CancelledError):
            if not (
                isinstance(pending, asyncio.CancelledError)
                and self.budget.external_cancelled()
            ):
                raise

    def write_fact(self, kind: str, entity: str, model: EvidenceModel) -> None:
        try:
            fact(self.repository, self.run_id, self.token, kind, entity, model)
        except OSError:
            raise PersistenceError(
                "Anthropic Batch evidence could not be durably published"
            ) from None

    def publish_diagnostic(
        self, fields: dict[str, object], retained: bytes | None
    ) -> str:
        try:
            body = None
            if retained is not None:
                if self.manifest.capture == "full":
                    body = self.store.put(retained, "application/json")
                else:
                    body = self.store.hash_only(
                        bytes_digest(retained), len(retained), "application/json"
                    )
            diagnostic = AnthropicBatchHTTPDiagnosticV1.model_validate(
                {**fields, "body": body}
            )
            with self.repository.execution_transaction(self.run_id, self.token):
                if diagnostic.body is not None:
                    register(self.repository, self.run_id, diagnostic.body)
                digest = fact(
                    self.repository,
                    self.run_id,
                    self.token,
                    "status",
                    "anthropic-http:" + diagnostic.call_id,
                    diagnostic,
                )
        except OSError:
            raise PersistenceError(
                "Anthropic Batch HTTP diagnostic could not be durably published"
            ) from None
        if diagnostic.phase == "headers":
            self.checkpoint("after_anthropic_batch_headers", diagnostic.stage)
        return digest

    @contextmanager
    def wave_payload(
        self, shard: AnthropicBatchShardV1
    ) -> Generator[bytes | BatchCreateBody]:
        assert self.prepared is not None
        assert isinstance(self.manifest, ExecutableRunManifestV14)
        partition = self.manifest.ordinary_partition
        if partition is None or partition.envelope_version == 1:
            payload = self.shard_payload(shard)
            self.adapter._screen_control_evidence(payload)  # pyright: ignore[reportPrivateUsage]
            yield payload
            return
        if shard.context != self.adapter.context() or (
            self.store.verify(shard.input) is not None
        ) != (self.manifest.capture == "full"):
            raise IntegrityError("Anthropic Batch create lacks its sealed input")
        prefix, separator, suffix, media = shard_framing(shard.context)
        with TemporaryFile(dir=self.store.root) as body:
            digest = sha256()

            def append(data: bytes) -> None:
                digest.update(data)
                body.write(data)

            append(prefix)
            for count, member in enumerate(
                members_for(self.prepared, shard.shard_id), 1
            ):
                self.budget.remaining()
                _, wire = reconstruct(self.prepared, self.adapter, member)
                row = encode_row(member.member_key, wire)
                self.adapter._screen_control_evidence(row)  # pyright: ignore[reportPrivateUsage]
                if count > 1:
                    append(separator)
                append(row)
            append(suffix)
            if (digest.hexdigest(), body.tell(), media) != (
                shard.input.sha256,
                shard.input.byte_length,
                shard.input.media_type,
            ):
                raise IntegrityError(
                    "Anthropic Batch create body differs from its seal"
                )
            body.seek(0)
            yield BatchCreateBody(shard.input, body, shard.member_count)

    async def submit_shard(
        self, shard: BatchShardV1, payload: bytes | BatchCreateBody
    ) -> BatchOperationReceiptV1 | None:
        disputed = self.repository.connection.execute(
            "SELECT 1 FROM batch_prepared_members m "
            "JOIN attempts a ON a.run_id=m.run_id AND a.attempt_id=m.attempt_id "
            "JOIN attempts p ON p.run_id=a.run_id AND p.request_uid=a.request_uid "
            "AND p.attempt_number<a.attempt_number "
            "JOIN batch_prepared_members prior ON prior.run_id=p.run_id AND prior.attempt_id=p.attempt_id "
            "JOIN batch_facts f ON f.run_id=prior.run_id AND f.entity_id=prior.member_key "
            "AND f.kind='conflict' "
            "WHERE m.run_id=? AND m.shard_id=? LIMIT 1",
            (self.run_id, shard.shard_id),
        ).fetchone()
        if disputed is not None:
            raise IntegrityError(
                "Anthropic Batch retry would replace disputed evidence"
            )
        return await self.mutate(shard, "create", payload)

    def _job_is_shared(self, shard_id: str, job_id: str) -> bool:
        return (
            self.repository.connection.execute(
                "SELECT 1 FROM submissions WHERE run_id=? AND batch_uid<>? AND remote_id=? AND certainty='accepted' LIMIT 1",
                (self.run_id, shard_id, job_id),
            ).fetchone()
            is not None
        )

    def accept_receipt(
        self, intent: BatchOperationIntentV1, receipt: BatchOperationReceiptV1
    ) -> None:
        if isinstance(receipt, AnthropicBatchCreateReceiptV1) and self._job_is_shared(
            intent.shard_id, receipt.remote_id
        ):
            self.adapter._finish_create_diagnostic(intent.instance_id)  # pyright: ignore[reportPrivateUsage]
            raise BatchEvidenceWithheld(
                "Anthropic Batch job is already bound to another shard"
            )
        super().accept_receipt(intent, receipt)

    def forward_guard(self, intent: BatchOperationIntentV1) -> None:
        super().forward_guard(intent)
        if self.wave_forward_guard is not None:
            self.wave_forward_guard(intent)

    def bind_intent(self, intent: BatchOperationIntentV1) -> None:
        if self.retry_binding is not None:
            sender, sender_ref, _ = self.retry_binding
            if intent.kind != "create" or intent.owner_token != sender.owner_token:
                raise IntegrityError(
                    "Anthropic Batch retry intent differs from its sender"
                )
            artifact = put(self.repository, self.run_id, sender, reference=sender_ref)
            register(self.repository, self.run_id, artifact)
            self.checkpoint("before_anthropic_retry_create_commit", intent.instance_id)
        elif self.ordinary_sender is not None:
            scope = self._ordinary_scope
            assert scope is not None
            if (
                intent.kind != "create"
                or intent.owner_token != self.ordinary_sender.owner_token
            ):
                raise IntegrityError(
                    f"{scope.name} Batch create differs from its sender"
                )
            self.write_fact("cursor", scope.sender_entity, self.ordinary_sender)
            self.checkpoint("before_ordinary_create_commit", intent.instance_id)

    def publish_receipt(
        self, intent: BatchOperationIntentV1, receipt: BatchOperationReceiptV1
    ) -> ArtifactIdentity:
        sender = self.retry_binding[0] if self.retry_binding else self.ordinary_sender
        if sender is not None:
            scope = self._ordinary_scope
            assert scope is not None
            if self.retry_binding is not None:
                _, sender_ref, reference = self.retry_binding
                saved_sender = read_reference(
                    self.repository,
                    self.run_id,
                    sender_ref,
                    BatchCredentialSenderV1,
                    registered=True,
                )
            else:
                reference = scope.create_binding
                saved_sender = _ordinary_sender(self.repository, self.run_id, scope)
            if (
                not isinstance(receipt, AnthropicBatchCreateReceiptV1)
                or intent.kind != "create"
                or intent.owner_token != sender.owner_token
                or sender != saved_sender
            ):
                raise IntegrityError(
                    f"{scope.name} Batch acknowledgment differs from its sender"
                )
            proof = _CreateBinding.for_create(
                bytes_digest(canonical_bytes(sender)), intent, receipt
            )
            with self.repository.execution_transaction(self.run_id, self.token):
                receipt_artifact = put(self.repository, self.run_id, receipt)
                binding_artifact = put(
                    self.repository, self.run_id, proof, reference=reference
                )
                register(self.repository, self.run_id, receipt_artifact)
                register(self.repository, self.run_id, binding_artifact)
                self.checkpoint(
                    "before_ordinary_create_binding_commit", intent.instance_id
                )
            self.checkpoint("after_ordinary_create_binding", intent.instance_id)
        if self._study_submit_carrier is not None:
            if (
                not isinstance(receipt, AnthropicBatchCreateReceiptV1)
                or intent.kind != "create"
                or intent.owner_token != self.token
            ):
                raise IntegrityError(
                    "Anthropic study Batch requires its owned create acknowledgment"
                )
            # Commit the acknowledgment's carrier before the ordinary named
            # receipt can become recoverable. Waiters never issue this proof.
            proof = _CreateBinding.for_create(
                self._study_submit_carrier, intent, receipt
            )
            with self.repository.execution_transaction(self.run_id, self.token):
                artifact = put(
                    self.repository, self.run_id, proof, reference=_STUDY_CREATE_BINDING
                )
                register(self.repository, self.run_id, artifact)
        artifact = super().publish_receipt(intent, receipt)
        if isinstance(receipt, AnthropicBatchCreateReceiptV1):
            self.adapter._finish_create_diagnostic(intent.instance_id)  # pyright: ignore[reportPrivateUsage]
        return artifact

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
            and isinstance(response, AnthropicBatchResponse)
            and response.failure_category is not None
        ):
            assert isinstance(receipt, AnthropicBatchMemberReceiptV1)
            _anthropic_batch_failure.bind_initial(
                self.repository, receipt, response.failure_category
            )

    def build_member_receipt(
        self, response: ProviderResponse, **fields: Any
    ) -> AnthropicBatchMemberReceiptV1:
        return AnthropicBatchMemberReceiptV1.model_validate(
            {
                **fields,
                "provider_result": ScreenedAnthropicBatchRowV1.model_validate_json(
                    response.raw
                ).provider_result,
            }
        )

    def _shard(self, shard_id: str) -> BatchShardV1:
        row = self.repository.connection.execute(
            "SELECT record_json,receipt_sha256 FROM batch_preparations WHERE run_id=? AND shard_id=?",
            (self.run_id, shard_id),
        ).fetchone()
        if row is None or bytes_digest(row[0].encode()) != row[1]:
            raise IntegrityError("Anthropic Batch shard proof is unavailable")
        self.store.verify(self.repository.get_artifact(self.run_id, row[1]))
        shard = AnthropicBatchShardV1.model_validate_json(row[0])
        if (
            shard.run_id != self.run_id
            or shard.shard_id != shard_id
            or shard.context != self.manifest.batch_context
        ):
            raise IntegrityError("Anthropic Batch shard context differs")
        return shard

    def _job(
        self, shard: BatchShardV1, submission: SubmissionRecord
    ) -> tuple[AcceptedJob, str]:
        row = self.repository.connection.execute(
            "SELECT record_json,intent_sha256 FROM batch_operations WHERE run_id=? AND instance_id=? AND kind='create'",
            (self.run_id, submission.submission_id),
        ).fetchone()
        if row is None or bytes_digest(row[0].encode()) != row[1]:
            raise IntegrityError("Anthropic Batch create intent is unavailable")
        self.store.verify(self.repository.get_artifact(self.run_id, row[1]))
        intent = BatchOperationIntentV1.model_validate_json(row[0])
        receipt = self.operation_receipt(intent)
        if (
            not isinstance(receipt, AnthropicBatchCreateReceiptV1)
            or receipt.remote_id != submission.remote_id
            or submission.remote_id is None
            or intent.shard_id != shard.shard_id
            or intent.manifest_sha256 != self.manifest_sha256
            or intent.instance_id != submission.submission_id
            or intent.payload_sha256 != shard.input.sha256
            or intent.service_id != self.adapter.identity
            or intent.remote_id is not None
            or submission.payload_sha256 != shard.input.sha256
            or self._job_is_shared(shard.shard_id, receipt.remote_id)
        ):
            raise IntegrityError("Anthropic Batch job differs from the accepted create")
        if (
            self._expected_create is not None
            and shard.ordinal == 0
            and self._expected_create
            != (
                AnthropicBatchCreateIdentityV1(
                    run_id=self.run_id,
                    source_manifest_sha256=self.manifest_sha256,
                    shard_id=shard.shard_id,
                    submission_id=submission.submission_id,
                    create_receipt=receipt,
                )
            )
        ):
            raise _create_proof_mismatch()
        return AcceptedJob(
            submission.submission_id,
            receipt.remote_id,
            shard.member_count,
            (receipt.created_at, receipt.expires_at),
        ), bytes_digest(canonical_bytes(receipt))

    def cancel_job(self, intent: BatchOperationIntentV1) -> AcceptedJob:
        submission = self.accepted_submission(intent.shard_id)
        if submission is None or submission.remote_id != intent.remote_id:
            raise IntegrityError("Anthropic Batch cancel differs from accepted job")
        return self._job(self._shard(intent.shard_id), submission)[0]

    def verify_projected_create(self, shard: BatchShardV1) -> None:
        submission = self.accepted_submission(shard.shard_id)
        if submission is None:
            raise _create_proof_mismatch()
        self._job(shard, submission)

    def pin_expected_create(
        self, sender: BatchCredentialSenderV1
    ) -> tuple[AnthropicBatchShardV1, _FixtureCreate, AnthropicBatchCreateReceiptV1]:
        """Verify the effective job on this owned session before authenticating it."""
        expected, scope = self._expected_create, self._ordinary_scope
        manifest = self.manifest
        assert expected is not None and scope is not None
        assert isinstance(manifest, ExecutableRunManifestV14)
        if (
            self.manifest_sha256 != expected.source_manifest_sha256
            or ordinary_batch_scope(manifest) != scope
            or _has_other_carrier(self.store)
        ):
            raise _create_proof_mismatch()
        try:
            shard, current_sender, create, receipt = _read_ordinary_create(
                self.repository, manifest, self.manifest_sha256, scope, self.adapter
            )
            if (
                current_sender != sender
                or create is None
                or receipt is None
                or shard.shard_id != expected.shard_id
                or create.intent.instance_id != expected.submission_id
                or receipt != expected.create_receipt
            ):
                raise _create_proof_mismatch()
            if create.projected:
                self.verify_projected_create(shard)
            elif self._job_is_shared(shard.shard_id, receipt.remote_id):
                raise _create_proof_mismatch()
        except (IntegrityError, NotFoundError, ValidationError, BatchEvidenceWithheld):
            raise _create_proof_mismatch() from None
        return shard, create, receipt

    async def reconcile_operation(self, intent: BatchOperationIntentV1) -> None:
        if intent.kind != "cancel":
            return
        job = self.cancel_job(intent)
        entity = "anthropic-cancel:" + intent.instance_id
        observed = latest(
            self.repository,
            self.run_id,
            "cursor",
            entity,
            AnthropicBatchCancelObservedV1,
        )
        if observed is not None:
            if (
                observed.intent_id,
                observed.status.submission_id,
                observed.status.remote_id,
            ) != (intent.instance_id, job.submission_id, job.job_id) or (
                observed.status.created_at,
                observed.status.expires_at,
            ) != job.timestamps:
                raise IntegrityError("Anthropic Batch cancel observation differs")
            return
        try:
            status = await self.adapter.retrieve(
                job, stage="cancel_reconciliation", intent_id=intent.instance_id
            )
        except (OSError, BatchEvidenceWithheld):
            return
        if (
            status.provider_state == "canceling"
            or status.cancel_initiated_at is not None
        ):
            self.write_fact(
                "cursor",
                entity,
                AnthropicBatchCancelObservedV1(
                    intent_id=intent.instance_id, status=status
                ),
            )

    def _status(self, job: AcceptedJob) -> AnthropicBatchStatusV1 | None:
        return latest(
            self.repository,
            self.run_id,
            "status",
            job.submission_id,
            AnthropicBatchStatusV1,
        )

    def _cursor(self, source: str) -> BatchCursorV1 | None:
        return latest(
            self.repository,
            self.run_id,
            "cursor",
            source,
            BatchCursorV1,
            require_retained=self.budget.waiting,
        )

    def _admission(self, source: str) -> AnthropicBatchAdmissionV1 | None:
        return _admission(
            self.repository, self.run_id, source, require_retained=self.budget.waiting
        )

    def _fail(self, source: str, code: Any) -> None:
        prior = self._admission(source)
        if prior is not None and prior.code in _FAILED:
            return
        cursor = self._cursor(source)
        self.write_fact(
            "cursor",
            ANTHROPIC_BATCH_ADMISSION_PREFIX + source,
            AnthropicBatchAdmissionV1(
                sequence=prior.sequence if prior else 1,
                frontier=cursor.position if cursor else 0,
                stalls=prior.stalls if prior else 0,
                code=code,
            ),
        )

    def _ready_projection(self, submission_id: str) -> AnthropicBatchReadyV1 | None:
        return latest(
            self.repository,
            self.run_id,
            "cursor",
            _READY + submission_id,
            AnthropicBatchReadyV1,
            require_retained=self.budget.waiting,
        )

    def _project_ready(self, ready: AnthropicBatchReadyV1) -> None:
        with self.repository.execution_transaction(self.run_id, self.token):
            self.write_fact("status", ready.status.submission_id, ready.status)
            self.write_fact("cursor", _READY + ready.status.submission_id, ready)

    def _recover_ready(
        self,
        submission_id: str,
        *,
        terminal_status: AnthropicBatchStatusV1 | None = None,
    ) -> AnthropicBatchReadyV1 | None:
        ready = _read_screened_reference(
            self.repository,
            self.run_id,
            f"batch/anthropic-terminal/{submission_id}.json",
            AnthropicBatchReadyV1,
            screen=self.adapter._screen_control_evidence,  # pyright: ignore[reportPrivateUsage]
        )
        if ready is not None:
            if ready.status.submission_id != submission_id:
                raise IntegrityError("Anthropic Batch ready reference differs")
            self._verify_ready(ready, terminal_status=terminal_status)
            if self.budget.waiting:
                self.budget.read_ready()
            self._project_ready(ready)
        return ready

    def _observe_status(
        self,
        shard: BatchShardV1,
        job: AcceptedJob,
        receipt_sha256: str,
        status: AnthropicBatchStatusV1,
    ) -> bool:
        source = batch_source_id(
            self.manifest_sha256, shard.shard_id, job.submission_id
        )
        ready = self._ready_projection(job.submission_id)
        recovered_ready = False
        if ready is None:
            ready = self._recover_ready(job.submission_id)
            recovered_ready = ready is not None
        previous = self._status(job)
        if previous is not None:
            if (previous.created_at, previous.expires_at) != (
                status.created_at,
                status.expires_at,
            ) or (
                previous.provider_state == "ended"
                and status.provider_state == "ended"
                and _terminal(previous) != _terminal(status)
            ):
                self.write_fact(
                    "conflict",
                    job.submission_id,
                    BatchDiagnosticV1(code="conflicting_terminal"),
                )
                self._fail(source, "source_conflict")
                return True
            if previous.provider_state == "ended" and (
                status.provider_state != "ended"
                or ready is not None
                and status.results_url is None
                and status.archived_at is None
            ):
                return recovered_ready
        if status.archived_at is not None:
            cursor = self._cursor(source)
            unavailable = cursor is None or not cursor.exhausted
            if unavailable:
                self._fail(source, "source_unavailable")
            self.write_fact("status", job.submission_id, status)
            if unavailable:
                return True
        elif (
            status.provider_state == "ended"
            and status.results_url is not None
            and ready is None
        ):
            ready = AnthropicBatchReadyV1(
                shard_id=shard.shard_id,
                source_id=source,
                manifest_sha256=self.manifest_sha256,
                receipt_sha256=receipt_sha256,
                status=status,
            )
            put(
                self.repository,
                self.run_id,
                ready,
                reference=f"batch/anthropic-terminal/{job.submission_id}.json",
            )
            self.checkpoint("after_anthropic_terminal_receipt", job.submission_id)
            self._project_ready(ready)
            return True
        else:
            self.write_fact("status", job.submission_id, status)
        return recovered_ready or (
            status.state != "running"
            and (previous is None or previous.state == "running")
        )

    async def poll(self) -> None:
        for round_number in range(self.budget.options.max_polls):
            for shard in rows(
                self.repository, "batch_preparations", self.run_id, self.shard_model
            ):
                self.budget.remaining()
                submission = self.accepted_submission(shard.shard_id)
                if submission is None:
                    continue
                await self.poll_job(shard, submission)
            if round_number + 1 < self.budget.options.max_polls:
                await self.budget.call(
                    lambda: asyncio.sleep(self.budget.options.poll_interval_seconds)
                )

    async def poll_job(self, shard: BatchShardV1, submission: SubmissionRecord) -> bool:
        """Refresh a job and signal new terminal, ready, or conflicting evidence."""
        job, receipt = self._job(shard, submission)
        try:
            status = await self.budget.call(lambda: self.adapter.retrieve(job))
        except SourceError as error:
            if error.code != "source_conflict":
                raise
            self.write_fact(
                "conflict",
                job.submission_id,
                BatchDiagnosticV1(code="conflicting_terminal"),
            )
            self._fail(
                batch_source_id(
                    self.manifest_sha256, shard.shard_id, job.submission_id
                ),
                "source_conflict",
            )
            return True
        return self._observe_status(shard, job, receipt, status)

    def _verify_ready(
        self,
        ready: AnthropicBatchReadyV1,
        *,
        terminal_status: AnthropicBatchStatusV1 | None = None,
    ) -> tuple[BatchShardV1, SubmissionRecord, AcceptedJob]:
        shard = self._shard(ready.shard_id)
        submission = self.accepted_submission(shard.shard_id)
        if submission is None:
            raise IntegrityError("Anthropic Batch ready source lacks acceptance")
        job, receipt = self._job(shard, submission)
        _verify_ready_identity(
            ready, self.manifest_sha256, shard.shard_id, job, receipt
        )
        if terminal_status is not None and (
            _terminal(ready.status) != _terminal(terminal_status)
            or terminal_status.results_url is not None
            and terminal_status.results_url != ready.status.results_url
        ):
            raise IntegrityError("Anthropic Batch ready source differs from its status")
        return shard, submission, job

    def wait_status(
        self, submission: SubmissionRecord
    ) -> AnthropicBatchStatusV1 | None:
        shard_id = submission.batch_uid
        if shard_id is None:
            raise IntegrityError("Anthropic Batch wait requires an accepted shard")
        submission_id = submission.submission_id
        source = batch_source_id(self.manifest_sha256, shard_id, submission_id)
        conflict = latest(
            self.repository,
            self.run_id,
            "conflict",
            submission_id,
            BatchDiagnosticV1,
            require_retained=True,
        )
        admission = self._admission(source)
        if (
            conflict is not None
            and conflict.code == "conflicting_terminal"
            or admission is not None
            and admission.code == "source_conflict"
        ):
            raise IntegrityError("Anthropic Batch wait found a durable source conflict")

        status = super().wait_status(submission)
        assert status is None or isinstance(status, AnthropicBatchStatusV1)
        terminal = status if status is not None and status.state != "running" else None
        if admission is not None and admission.code in _FAILED:
            if terminal is None:
                raise IntegrityError(
                    "Anthropic Batch wait found a durable source failure"
                )
            return terminal
        if terminal is not None and (
            terminal.archived_at is not None
            or self._ready_projection(submission_id) is not None
        ):
            return terminal
        ready = self._recover_ready(submission_id, terminal_status=terminal)
        return ready.status if ready is not None else status

    def wait_sources(
        self,
        shard: BatchShardV1,
        submission: SubmissionRecord,
        status: BatchStatusEvidenceV1,
    ) -> Literal["ready", "pending", "settled", "failed"]:
        assert isinstance(status, AnthropicBatchStatusV1)
        source = batch_source_id(
            self.manifest_sha256, shard.shard_id, submission.submission_id
        )
        admission = self._admission(source)
        if admission is not None and admission.code in _FAILED:
            return "failed"
        ready = self._ready_projection(submission.submission_id)
        if ready is None:
            return "pending"
        if ready.source_id != source:
            raise IntegrityError("Anthropic Batch ready source differs from its status")
        self._verify_ready(ready, terminal_status=status)
        cursor = self._cursor(source)
        if cursor is None:
            return "ready"
        if (cursor.run_id, cursor.submission_id, cursor.source_id) != (
            self.run_id,
            submission.submission_id,
            source,
        ):
            raise IntegrityError("Anthropic Batch cursor differs from its source")
        return "settled" if cursor.exhausted else "ready"

    async def collect_wait_ready(
        self, spec: RunSpecification | None, use_frozen_snapshot: bool
    ) -> None:
        await self.collect_ready(spec, use_frozen_snapshot)

    def _select(self) -> AnthropicBatchReadyV1 | None:
        selector = latest(
            self.repository,
            self.run_id,
            "cursor",
            "anthropic-selection",
            AnthropicBatchSelectionV1,
        )
        after = selector.after if selector else 0
        errors = tuple(sorted(_FAILED))
        for boundary in (after, 0) if after else (0,):
            self.budget.reconcile_step()
            row = self.repository.connection.execute(
                "SELECT r.fact_seq,r.record_json,r.receipt_sha256 FROM batch_facts r "
                "WHERE r.run_id=? AND r.kind='cursor' AND r.entity_id LIKE 'anthropic-ready:%' AND r.fact_seq>? "
                "AND NOT EXISTS(SELECT 1 FROM batch_facts d WHERE d.run_id=r.run_id AND d.kind='cursor' "
                "AND d.entity_id=json_extract(r.record_json,'$.source_id') AND json_extract(d.record_json,'$.exhausted')=1) "
                "AND NOT EXISTS(SELECT 1 FROM batch_facts d WHERE d.run_id=r.run_id AND d.kind='cursor' "
                "AND d.entity_id='anthropic-admission:'||json_extract(r.record_json,'$.source_id') "
                "AND json_extract(d.record_json,'$.code') IN ("
                + ",".join("?" for _ in errors)
                + ")) "
                "ORDER BY r.fact_seq LIMIT 1",
                (self.run_id, boundary, *errors),
            ).fetchone()
            if row is not None:
                if bytes_digest(row[1].encode()) != row[2]:
                    raise IntegrityError("Anthropic Batch ready projection differs")
                self.store.verify(self.repository.get_artifact(self.run_id, row[2]))
                ready = AnthropicBatchReadyV1.model_validate_json(row[1])
                self.write_fact(
                    "cursor",
                    "anthropic-selection",
                    AnthropicBatchSelectionV1(
                        sequence=selector.sequence + 1 if selector else 1, after=row[0]
                    ),
                )
                return ready
        return None

    def _restore_ready(self) -> bool:
        marker = latest(
            self.repository,
            self.run_id,
            "cursor",
            "anthropic-projection",
            AnthropicBatchSelectionV1,
        )
        after = marker.after if marker else 0
        page = self.repository.connection.execute(
            "SELECT s.rowid,s.submission_id FROM submissions s WHERE s.run_id=? AND s.certainty='accepted' AND s.batch_uid IS NOT NULL AND s.rowid>? "
            "AND NOT EXISTS(SELECT 1 FROM batch_facts f WHERE f.run_id=s.run_id AND f.kind='cursor' AND f.entity_id='anthropic-ready:'||s.submission_id) "
            "ORDER BY s.rowid LIMIT 129",
            (self.run_id, after),
        ).fetchall()
        for row in page[:128]:
            self.budget.reconcile_step()
            if self._recover_ready(row[1]) is not None:
                return True
        if len(page) > 128:
            self.write_fact(
                "cursor",
                "anthropic-projection",
                AnthropicBatchSelectionV1(
                    sequence=marker.sequence + 1 if marker else 1, after=page[127][0]
                ),
            )
            self.selection_pending = True
        elif marker is not None and after:
            # Revisit the head after a later poll can publish new references.
            self.write_fact(
                "cursor",
                "anthropic-projection",
                AnthropicBatchSelectionV1(sequence=marker.sequence + 1, after=0),
            )
        return False

    async def collect_ready(
        self, spec: RunSpecification | None, use_frozen_snapshot: bool
    ) -> bool:
        ready = self._select()
        if ready is None and self._restore_ready():
            ready = self._select()
        if ready is None:
            return self.selection_pending
        if self.prepared is None:
            self.open_sources(spec, use_frozen_snapshot)
        shard, submission, job = self._verify_ready(ready)
        try:
            await self._collect(ready, shard, submission, job)
        except SourceError as error:
            self._fail(ready.source_id, error.code)
        except BatchEvidenceWithheld:
            self._fail(ready.source_id, "unsafe_metadata")
        except (BudgetExhausted, TimeoutError, OSError) as error:
            self.selection_pending = True
            if self.budget.scheduled is not None:
                self.budget.scheduled.interrupted = True
            partition = (
                self.manifest.ordinary_partition
                if isinstance(self.manifest, ExecutableRunManifestV14)
                else None
            )
            if (
                partition is not None
                and partition.envelope_version == 2
                and isinstance(error, (BudgetExhausted, TimeoutError))
            ):
                return True
            admission = self._admission(ready.source_id)
            cursor = self._cursor(ready.source_id)
            if (
                admission is not None
                and admission.stalls >= 3
                and (cursor is None or cursor.position <= admission.frontier)
            ):
                self._fail(ready.source_id, "collection_no_progress")
        return True

    async def _collect(
        self,
        ready: AnthropicBatchReadyV1,
        shard: BatchShardV1,
        submission: SubmissionRecord,
        job: AcceptedJob,
    ) -> None:
        assert self.prepared is not None
        assert isinstance(self.manifest, ExecutableRunManifestV14)
        source = ready.source_id
        saved = self._cursor(source)
        target = saved.position if saved else 0
        if saved is not None and (
            saved.run_id,
            saved.submission_id,
            saved.source_id,
        ) != (self.run_id, job.submission_id, source):
            raise IntegrityError("Anthropic Batch cursor differs from its source")
        by_key = {
            member.member_key: member
            for member in members_for(self.prepared, shard.shard_id)
        }
        if len(by_key) != job.member_count:
            raise IntegrityError("Anthropic Batch member count differs from the seal")
        comparative = self.manifest.native_comparative
        bind_responses = comparative or (
            self._ordinary_scope is not None and self._ordinary_scope.bind_responses
        )
        message_members: dict[str, str] = {}

        prior_message_ids: set[str] = (
            {
                str(row[0])
                for row in self.repository.connection.execute(
                    "SELECT json_extract(record_json,'$.usage.remote_response_id') "
                    "FROM batch_member_receipts WHERE run_id=? AND shard_id<>?",
                    (self.run_id, shard.shard_id),
                )
                if row[0] is not None
            }
            if self.original_waves
            else set()
        )

        def bind_message(
            member_key: str, model: str | None, message_id: str | None
        ) -> bool:
            # Reopening the same member is valid. A second member cannot claim
            # the same physical Messages response or its usage.
            return (
                model == self.manifest.generation.model
                and message_id is not None
                and message_id not in prior_message_ids
                and message_members.setdefault(message_id, member_key) == member_key
            )

        def load_receipt(member_key: str) -> AnthropicBatchMemberReceiptV1 | None:
            return _read_screened_reference(
                self.repository,
                self.run_id,
                f"batch/members/{member_key}.json",
                AnthropicBatchMemberReceiptV1,
                screen=self.adapter._screen_control_evidence,  # pyright: ignore[reportPrivateUsage]
            )

        receipts: dict[str, AnthropicBatchMemberReceiptV1] = {}
        ahead: AnthropicBatchMemberReceiptV1 | None = None
        partition = self.manifest.ordinary_partition
        study = partition is not None and partition.envelope_version == 2
        receipt_keys = by_key
        if study:
            receipt_keys = {
                key: by_key[key]
                for (key,) in self.repository.connection.execute(
                    "SELECT member_key FROM batch_member_receipts WHERE run_id=? AND shard_id=?",
                    (self.run_id, shard.shard_id),
                )
            }
        for member in receipt_keys.values():
            self.budget.remaining()
            receipt = load_receipt(member.member_key)
            if receipt is None:
                continue
            if (receipt.member_key, receipt.source_id) != (
                member.member_key,
                source,
            ) or (
                receipt.identity.run_id,
                receipt.identity.submission_id,
                receipt.identity.attempt_id,
                receipt.identity.request_uid,
            ) != (
                self.run_id,
                job.submission_id,
                member.attempt_id,
                member.request_uid,
            ):
                raise IntegrityError(
                    "Anthropic Batch member receipt differs from its source"
                )
            if (
                bind_responses
                and receipt.provider_result == "succeeded"
                and not bind_message(
                    member.member_key,
                    receipt.usage.reported_model,
                    receipt.usage.remote_response_id,
                )
            ):
                raise IntegrityError(
                    "Anthropic Batch member receipt conflicts with the sealed model or response identity"
                )
            receipts[member.member_key] = receipt
            if receipt.source_position >= target:
                if receipt.source_position != target or ahead is not None:
                    raise IntegrityError(
                        "Anthropic Batch receipt is outside its cursor frontier"
                    )
                ahead = receipt
            # A receipt ahead of a nonempty model-bound cursor needs replay
            # to verify the preceding response ID claims before projection.
            if (
                receipt.capture == "full"
                and (
                    not bind_responses
                    or target == 0
                    or receipt.source_position < target
                )
                and not self.repository.get_results_for_attempt(
                    self.run_id, member.attempt_id
                )
            ):
                self.save_member(
                    member,
                    submission,
                    source,
                    receipt.source_position,
                    self.store.read(receipt.retained),
                    replay=True,
                )

        previous = self._admission(source)
        stalls = (
            0 if previous is None or target > previous.frontier else previous.stalls
        )
        if stalls >= 3 and not study:
            self._fail(source, "collection_no_progress")
            return

        def validate_status(status: AnthropicBatchStatusV1) -> None:
            if status.provider_state != "ended":
                raise OSError("Anthropic Batch terminal metadata is pending")
            if _terminal(status) != _terminal(ready.status):
                raise SourceError("source_conflict")
            if status.archived_at is not None:
                raise SourceError("source_unavailable")
            if status.results_url is None:
                raise OSError("Anthropic Batch result URL is pending")
            if status.results_url != ready.status.results_url:
                raise SourceError("source_conflict")

        def admit() -> None:
            source_limit = (
                self.adapter.max_source_bytes
                if self._ordinary_scope is not None
                else self.adapter.context().max_source_bytes
            )
            source_blocks = (source_limit + CHUNK_BYTES - 1) // CHUNK_BYTES
            if (
                self.budget.options.max_io_steps - self.budget.steps
                < 64 + 4 * source_blocks + 2
                or self.budget.byte_limit - self.budget.bytes
                < 2 * source_limit + CONTROL_BYTES
            ):
                self.selection_pending = self.collection_budget_unfit = True
                raise BudgetExhausted
            self.repository.require_owner(self.run_id, self.token)
            self.write_fact(
                "cursor",
                ANTHROPIC_BATCH_ADMISSION_PREFIX + source,
                AnthropicBatchAdmissionV1(
                    sequence=previous.sequence + 1 if previous else 1,
                    frontier=target,
                    stalls=min(3, stalls + 1),
                    code="admitted",
                ),
            )
            self.checkpoint("after_anthropic_batch_admission", source)

        prefix = semantic_digest("anthropic-batch-prefix-v1", [source])
        position = 0
        buffer = bytearray()
        record_limit = self.adapter.max_record_bytes
        oversized = False
        seen: dict[str, tuple[str, str]] = {}
        counts: Counter[str] = Counter()
        close_code: AnthropicBatchInterruption | None = None
        stream = self.adapter.content(
            job, source, validate_status, admit, lambda: close_code
        )

        failures: dict[str, _anthropic_batch_failure.MemberFailureBinding | None] = {}

        def compare_failure(
            member: str,
            prior: AnthropicBatchMemberReceiptV1 | None,
            category: AnthropicFailureCategory | None,
        ) -> None:
            if member not in failures:
                original = prior if prior is not None else load_receipt(member)
                if original is None:
                    raise IntegrityError("Anthropic Batch duplicate lacks its receipt")
                failures[member] = _anthropic_batch_failure.read_binding(
                    self.repository, original
                )
            binding = failures[member]
            if binding is not None and binding.category != category:
                _anthropic_batch_failure.dispute(self.repository, self.token, binding)
                failures[member] = None

        def process(line: bytes | None, *, terminated: bool) -> None:
            nonlocal prefix, position
            self.budget.remaining()
            screened = None
            if line is not None:
                try:
                    screened = self.adapter.screen_result(line, by_key)
                except SourceError as error:
                    # A newline isolates a malformed record. A malformed EOF tail
                    # can be a truncated source and must still fail.
                    if not terminated or error.code != "source_framing":
                        raise
            digest = withheld_result_digest(source, position, over_limit=line is None)
            first = False
            disputed = False
            if screened is not None:
                member, response, _, safe, _ = screened
                row = ScreenedAnthropicBatchRowV1.model_validate_json(response.raw)
                outcome = row.provider_result
                first = member not in seen
                digest = bytes_digest(safe)
                prior = receipts.get(member)
                if prior is not None and prior.provider_result == "errored":
                    same_receipt = prior.retained.sha256 == digest and (
                        not first or prior.source_position == position
                    )
                    compare_failure(
                        member,
                        prior,
                        response.failure_category if same_receipt else None,
                    )
                elif not first and seen[member][1] == "errored":
                    compare_failure(
                        member,
                        None,
                        response.failure_category
                        if seen[member][0] == digest
                        else None,
                    )
                if (
                    bind_responses
                    and outcome == "succeeded"
                    and not bind_message(
                        member, row.reported_model, row.remote_response_id
                    )
                ):
                    raise SourceError("source_conflict")
                if first:
                    if prior is not None and (
                        prior.retained.sha256 != digest
                        or prior.provider_result != outcome
                        or prior.source_position != position
                    ):
                        self.write_fact(
                            "conflict",
                            member,
                            BatchDiagnosticV1(code="conflicting_member"),
                        )
                        raise SourceError("source_conflict")
                    if position < target and prior is None:
                        raise SourceError("source_conflict")
                    counts[outcome] += 1
                    if counts[outcome] > getattr(ready.status.counts, outcome):
                        raise SourceError("source_conflict")
                    seen[member] = digest, outcome
                elif seen[member] != (digest, outcome):
                    disputed = True
                    if bind_responses:
                        # Rebuild the same ID reservations before admitting
                        # rows beyond the saved cursor, even for disputed rows.
                        digest = semantic_digest(
                            "anthropic-comparative-disputed-row-v1"
                            if comparative
                            else "anthropic-sonnet-disputed-row-v1",
                            [source, position, member, outcome, row.remote_response_id],
                        )
                    else:
                        digest = semantic_digest(
                            "anthropic-disputed-row-v1", [source, position, member]
                        )
            if (
                ahead is not None
                and position == target
                and (
                    screened is None
                    or screened[0] != ahead.member_key
                    or digest != ahead.retained.sha256
                )
            ):
                raise SourceError("source_conflict")
            next_prefix = semantic_digest(
                "batch-result-prefix-step-v1", [prefix, position, digest]
            )
            if position < target:
                if disputed:
                    assert screened is not None
                    conflict = latest(
                        self.repository,
                        self.run_id,
                        "conflict",
                        screened[0],
                        BatchDiagnosticV1,
                        require_retained=True,
                    )
                    if conflict is None or conflict.code != "conflicting_member":
                        raise IntegrityError(
                            "Anthropic Batch replay lacks its member dispute"
                        )
                if (
                    position + 1 == target
                    and saved is not None
                    and next_prefix != saved.prefix_sha256
                ):
                    raise SourceError("source_conflict")
            else:
                self.budget.remaining()
                if screened is None:
                    self.write_fact(
                        "withheld",
                        f"{source}:{position}",
                        BatchDiagnosticV1(
                            code="limit_exhausted"
                            if line is None
                            else "unsafe_evidence"
                        ),
                    )
                elif disputed:
                    self.write_fact(
                        "conflict",
                        screened[0],
                        BatchDiagnosticV1(code="conflicting_member"),
                    )
                elif first:
                    assert line is not None
                    self.save_member(
                        by_key[screened[0]], submission, source, position, line
                    )
                self.write_fact(
                    "cursor",
                    source,
                    BatchCursorV1(
                        run_id=self.run_id,
                        submission_id=job.submission_id,
                        source_id=source,
                        position=position + 1,
                        prefix_sha256=next_prefix,
                    ),
                )
                self.checkpoint("after_batch_cursor", source)
                if self.original_waves and self.budget.scheduled is not None:
                    self.budget.scheduled.local_progress = True
                self.budget.result_rows += 1
            position += 1
            prefix = next_prefix

        try:
            while True:
                try:
                    chunk = await self.budget.call(lambda: anext(stream))
                except StopAsyncIteration:
                    if oversized:
                        raise SourceError("source_framing") from None
                    if buffer:
                        process(bytes(buffer), terminated=False)
                    break
                for index, part in enumerate(chunk.split(b"\n")):
                    if index:
                        # The delimiter also counts toward the framed record bound.
                        over_limit = oversized or len(buffer) == record_limit
                        if over_limit and self._ordinary_scope is None:
                            raise SourceError("source_framing")
                        process(None if over_limit else bytes(buffer), terminated=True)
                        buffer.clear()
                        oversized = False
                        if (
                            position >= target
                            and self.budget.result_rows
                            >= self.budget.options.max_result_rows
                        ):
                            close_code = "row_quota"
                            return
                    if oversized:
                        continue
                    if len(buffer) + len(part) > record_limit:
                        if self._ordinary_scope is None:
                            raise SourceError("source_framing")
                        # Discard through the next delimiter under the same I/O
                        # budget, without attributing or retaining any row bytes.
                        oversized = True
                        buffer.clear()
                        continue
                    buffer.extend(part)
        except SourceError:
            close_code = "unsafe_response"
            raise
        except BudgetExhausted:
            close_code = "budget"
            raise
        except TimeoutError:
            close_code = "deadline"
            raise
        except asyncio.CancelledError:
            close_code = "cancelled"
            raise
        finally:
            await self.budget.close_reader(stream)
        if position < target or ahead is not None and target >= position:
            raise SourceError("source_conflict")
        await self.budget.call(
            lambda: self.adapter.retrieve(
                job,
                stage="results_confirmation",
                source_id=source,
                check=validate_status,
            )
        )
        cursor = BatchCursorV1(
            run_id=self.run_id,
            submission_id=job.submission_id,
            source_id=source,
            position=position,
            prefix_sha256=prefix,
            exhausted=True,
        )
        if self.original_waves:
            self.budget.read_ready()
            artifact = put(self.repository, self.run_id, cursor)
            with self.repository.execution_transaction(self.run_id, self.token):
                self.repository._register_artifact(  # pyright: ignore[reportPrivateUsage]
                    self.run_id, artifact, event_state=collector_eof_event(ready)
                )
                self.write_fact("cursor", source, cursor)
            if self.budget.scheduled is not None:
                self.budget.scheduled.local_progress = True
        else:
            self.write_fact("cursor", source, cursor)


class _FixtureBinding(EvidenceModel):
    run_id: ID
    manifest_sha256: SHA256
    tag: Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]


class _CredentialBinding(_FixtureBinding):
    carrier: Literal["anthropic-credential"] = "anthropic-credential"


class _StudyCredentialBinding(_FixtureBinding):
    carrier: Literal["anthropic-study-fixture"] = "anthropic-study-fixture"
    tag: SHA256


class _CreateBinding(EvidenceModel):
    carrier_sha256: SHA256
    intent_sha256: SHA256
    receipt_sha256: SHA256

    @classmethod
    def for_create(
        cls,
        carrier_sha256: str,
        intent: BatchOperationIntentV1,
        receipt: AnthropicBatchCreateReceiptV1,
    ) -> _CreateBinding:
        return cls(
            carrier_sha256=carrier_sha256,
            intent_sha256=bytes_digest(canonical_bytes(intent)),
            receipt_sha256=bytes_digest(canonical_bytes(receipt)),
        )


# The issuer must bind the opaque tag to the run, seal and credential scope.
_CredentialAdmission = Callable[[str, str], _CredentialGrant | None]


class FixtureService(Protocol):
    def enrollment(
        self, run_id: str, manifest_sha256: str
    ) -> tuple[_FixtureWorkspace, str] | None: ...

    async def request(
        self, request: Request, *, grant: tuple[str, _FixtureWorkspace, str]
    ) -> Response: ...


@dataclass(frozen=True, slots=True)
class FixtureServiceGrant:
    """Read admission and dispatch from the same synthetic service."""

    service: FixtureService
    run_id: str
    workspace: _FixtureWorkspace

    def enrollment(self, run_id: str, manifest_sha256: str) -> str | None:
        if run_id != self.run_id:
            return None
        enrolled = self.service.enrollment(run_id, manifest_sha256)
        if enrolled is None or enrolled[0] != self.workspace:
            return None
        return enrolled[1]

    async def forward(self, tag: str, request: Request) -> Response:
        return await self.service.request(
            request, grant=(self.run_id, self.workspace, tag)
        )


class _FixtureOwnership(ExecutorOwnership):
    """Hold the executor lock across read-only Anthropic admission."""

    def __init__(self, inspection: ReadOnlyRepository, run_id: str) -> None:
        super().__init__(inspection, run_id)
        name = inspection.run_directory(run_id).relative_to(inspection.root)
        store = ArtifactStore(inspection.root, create=False)
        self._path = store.reference_path((name / "executor.lock").as_posix())
        self._reserved: BinaryIO | None = None
        self._reserving_pid = os.getpid()

    def reserve(self) -> None:
        try:
            fd = os.open(self._path, os.O_RDWR | getattr(os, "O_NOFOLLOW", 0))
            try:
                stream = os.fdopen(fd, "r+b", buffering=0)
            except BaseException:
                os.close(fd)
                raise
        except OSError:
            raise OwnershipError("executor lock file is unavailable") from None
        try:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size == 0:
                raise OwnershipError("executor lock file is invalid or uninitialized")
            try:
                _lock(stream)
            except OSError as error:
                if error.errno in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                    raise OwnershipError("another executor owns this run") from None
                raise OwnershipError("executor lock could not be acquired") from None
        except BaseException:
            stream.close()
            raise
        self._reserved = stream

    def require_reservation(self, root: Path, run_id: str) -> BinaryIO:
        stream = self._reserved
        if (
            stream is None
            or self._reserving_pid != os.getpid()
            or self.run_id != run_id
            or self.repository.root != root.resolve()
        ):
            raise OwnershipError("executor lock reservation differs from the run")
        try:
            if self._path.resolve(strict=True) != self._path or not os.path.samestat(
                self._path.stat(follow_symlinks=False), os.fstat(stream.fileno())
            ):
                raise OwnershipError("reserved executor lock file changed")
        except OSError:
            raise OwnershipError("reserved executor lock file is unavailable") from None
        return stream

    def publish(self, repository: Repository) -> OwnerInfo:
        stream = self.require_reservation(repository.root, self.run_id)
        now = utc_now()
        owner = OwnerInfo(
            token=uuid.uuid4().hex,
            pid=self._reserving_pid,
            host=socket.gethostname(),
            acquired_at=now,
            heartbeat_at=now,
        )
        repository.set_owner(self.run_id, owner)
        self.repository, self.owner = repository, owner
        self._file, self._pid = stream, owner.pid
        self._reserved = None
        return owner

    def release(self) -> None:
        reserved, self._reserved = self._reserved, None
        if reserved is not None:
            reserved.close()
        super().release()


def _carrier_binding(
    repository: ReadOnlyRepository,
    run_id: str,
    grant: FixtureServiceGrant | _CredentialAdmission,
    *,
    waiting: bool,
) -> tuple[ExecutableRunManifestV14, _FixtureBinding, bool, _CredentialGrant | None]:
    manifest = _carrier_manifest(repository, run_id)
    store = ArtifactStore(repository.run_directory(run_id), create=False)
    if manifest.native_comparative or store.reference_path(APPROVAL_REFERENCE).exists():
        raise IntegrityError("Anthropic study Batch requires its approved carrier")
    settings = manifest.generation.settings
    if settings is not None and settings.reasoning is not None:
        raise IntegrityError(
            "Anthropic Batch study reasoning is limited to offline preparation"
        )
    if (
        not waiting
        and manifest.task_kind == "rubric"
        and manifest.execution.explanations
    ):
        spec, _ = _restore_context(repository, manifest, None)
        require_anthropic_batch(spec, for_dispatch=True)
    digest = repository.get_manifest(run_id).artifact.sha256
    credential = None
    if isinstance(grant, FixtureServiceGrant):
        tag = grant.enrollment(run_id, digest)
        if tag is None:
            raise IntegrityError("Anthropic fixture enrollment differs")
        expected = _FixtureBinding(run_id=run_id, manifest_sha256=digest, tag=tag)
    else:
        try:
            credential = grant(run_id, digest)
        except Exception:
            raise IntegrityError(
                "Anthropic Batch credential admission failed"
            ) from None
        if type(credential) is not _CredentialGrant:
            raise IntegrityError("Anthropic Batch credential admission differs")
        expected = _CredentialBinding(
            run_id=run_id, manifest_sha256=digest, tag=credential.tag
        )
    return manifest, expected, _retained_binding(repository, expected), credential


def _carrier_manifest(
    repository: ReadOnlyRepository, run_id: str
) -> ExecutableRunManifestV14:
    require_storage(repository)
    preflight_run_write(repository, run_id)
    manifest = _load_manifest(repository, run_id, unsealed=False)
    if not isinstance(manifest, ExecutableRunManifestV14):
        raise IntegrityError("Anthropic fixture requires a sealed V14 run")
    return manifest


def _retained_binding(
    repository: ReadOnlyRepository, expected: _FixtureBinding
) -> bool:
    encoded = canonical_bytes(expected)

    def screen_binding(raw: bytes) -> None:
        if raw != encoded:
            raise IntegrityError("Anthropic fixture binding differs")

    retained = _read_screened_reference(
        repository,
        expected.run_id,
        _FIXTURE_BINDING,
        type(expected),
        screen=screen_binding,
    )
    return retained is not None


def _study_binding(
    run_id: str, seal: str, approval: StudyBatchApprovalV1
) -> _StudyCredentialBinding:
    return _StudyCredentialBinding(
        run_id=run_id,
        manifest_sha256=seal,
        tag=bytes_digest(canonical_bytes(approval)),
    )


def _registered_evidence(
    repository: Repository, run_id: str, model: EvidenceModel
) -> bool:
    raw = canonical_bytes(model)
    try:
        artifact = repository.get_registered_artifact(run_id, bytes_digest(raw))
    except NotFoundError:
        return False
    if repository.managed_authority:
        return (
            repository.read_retained_artifact(run_id, artifact, max_bytes=len(raw))
            == raw
        )
    store = ArtifactStore(
        repository.run_directory(run_id), create=False, bounded_reads=True
    )
    return store.read(artifact, max_bytes=len(raw)) == raw


def _ordinary_sender(
    repository: Repository, run_id: str, scope: OrdinaryBatchScope
) -> BatchCredentialSenderV1 | None:
    senders = repository.connection.execute(
        "SELECT entity_id,receipt_sha256,record_json FROM batch_facts "
        "WHERE run_id=? AND kind='cursor' AND entity_id IN (?,?) LIMIT 2",
        (run_id, scope.sender_entity, scope.sender_entity)
        if scope.sender_entity.startswith("anthropic-wave-sender:")
        else (run_id, HAIKU_SENDER, SONNET_SENDER),
    ).fetchall()
    if not senders:
        return None
    if len(senders) != 1 or senders[0]["entity_id"] != scope.sender_entity:
        raise IntegrityError("ordinary Anthropic Batch has conflicting senders")
    (row,) = senders
    sender = BatchCredentialSenderV1.model_validate_json(row["record_json"])
    raw = canonical_bytes(sender)
    if tuple(row[1:]) != (bytes_digest(raw), raw.decode()) or not _registered_evidence(
        repository, run_id, sender
    ):
        raise IntegrityError("ordinary Anthropic Batch lacks its original sender")
    return sender


def _has_ordinary_binding(
    repository: Repository, run_id: str, store: ArtifactStore, scope: OrdinaryBatchScope
) -> bool:
    return (
        store.reference_path(scope.create_binding).exists()
        or store.reference_path(f"batch/{scope.sender_entity}.json").exists()
        or _ordinary_sender(repository, run_id, scope) is not None
    )


def _bound_ordinary_receipt(
    repository: Repository,
    run_id: str,
    sender: BatchCredentialSenderV1 | None,
    create: _FixtureCreate | None,
    adapter: AnthropicBatchAdapter,
    scope: OrdinaryBatchScope,
    *,
    binding_reference: str | None = None,
    acknowledged_event: int | None = None,
) -> AnthropicBatchCreateReceiptV1 | None:
    proof = read_reference(
        repository,
        run_id,
        binding_reference or scope.create_binding,
        _CreateBinding,
        bounded_reads=True,
    )
    if create is None:
        if sender is not None or proof is not None:
            raise IntegrityError(
                f"{scope.name} Batch binding lacks its original intent"
            )
        return None
    if sender is None or create.intent.owner_token != sender.owner_token:
        raise IntegrityError(
            f"{scope.name} Batch create differs from its original sender"
        )
    if proof is None and create.receipt is None:
        return None
    if (
        proof is None
        or proof.carrier_sha256 != bytes_digest(canonical_bytes(sender))
        or proof.intent_sha256 != bytes_digest(canonical_bytes(create.intent))
        or (
            create.receipt is not None
            and proof.receipt_sha256 != bytes_digest(canonical_bytes(create.receipt))
        )
    ):
        raise IntegrityError(
            f"{scope.name} Batch acknowledgment lacks its committed create binding"
        )
    if not _registered_evidence(repository, run_id, proof):
        # The reference can survive a rollback of the registration transaction.
        if create.receipt is None and not create.projected:
            return None
        raise IntegrityError(
            f"{scope.name} Batch acknowledgment has an unregistered create binding"
        )
    if acknowledged_event is not None and (
        not create.projected
        or create.receipt is None
        or repository.connection.execute(
            "SELECT count(DISTINCT entity_id) FROM events WHERE run_id=? "
            "AND entity_kind='artifact' AND kind='artifact_registered' AND owner_token IS NOT NULL "
            "AND event_seq<? AND entity_id IN (?,?,?,?)",
            (
                run_id,
                acknowledged_event,
                bytes_digest(canonical_bytes(proof)),
                proof.carrier_sha256,
                proof.intent_sha256,
                proof.receipt_sha256,
            ),
        ).fetchone()[0]
        != 4
    ):
        raise IntegrityError(
            "Anthropic Batch create binding was unavailable at acknowledgment"
        )
    if create.receipt is not None:
        return create.receipt
    try:
        artifact = repository.get_registered_artifact(run_id, proof.receipt_sha256)
    except NotFoundError:
        # Earlier digest-only bindings provide no original acknowledgment bytes.
        return None
    store = ArtifactStore(
        repository.run_directory(run_id), create=False, bounded_reads=True
    )
    raw = store.read(artifact, max_bytes=CONTROL_BYTES)
    receipt = adapter.decode_receipt(raw, create.intent)
    if (
        not isinstance(receipt, AnthropicBatchCreateReceiptV1)
        or canonical_bytes(receipt) != raw
    ):
        raise IntegrityError(f"{scope.name} Batch acknowledgment encoding differs")
    return receipt


def _study_stopped(repository: Repository, run_id: str) -> bool:
    if stopped(repository, run_id):
        return True
    # A durable stop can precede its registry projection.
    for kind in ("cancel_all", "stop"):
        command = read_reference(repository, run_id, f"batch/{kind}.json", BatchStopV1)
        if command is not None:
            if (command.run_id, command.kind) != (run_id, kind):
                raise IntegrityError("batch stop reference conflicts with its run")
            return True
    return False


def _fixture_shard(
    repository: Repository,
    manifest: ExecutableRunManifestV14,
    *,
    has_retry: bool = False,
) -> tuple[AnthropicBatchShardV1, str | None]:
    run_id = manifest.run_id
    prepared = tuple(
        islice(
            rows(
                repository,
                "batch_preparations",
                run_id,
                AnthropicBatchShardV1,
                bounded_reads=True,
            ),
            2,
        )
    )
    batches = repository.connection.execute(
        "SELECT b.batch_uid,b.provider,b.membership_sha256,b.remote_id,"
        "p.shard_id,p.ordinal FROM batches b LEFT JOIN batch_preparations p "
        "ON p.run_id=b.run_id AND p.shard_id=b.batch_uid WHERE b.run_id=? ORDER BY p.ordinal LIMIT 2",
        (run_id,),
    ).fetchall()
    if has_retry:
        prepared = tuple(shard for shard in prepared if shard.ordinal == 0)
        batches = [batch for batch in batches if batch["ordinal"] == 0]
    if manifest.batch_shard_count != 1 or len(prepared) != 1 or len(batches) != 1:
        raise IntegrityError("Anthropic fixture requires exactly one sealed shard")
    (shard,) = prepared
    (batch,) = batches
    if (batch["shard_id"], batch["ordinal"]) != (shard.shard_id, shard.ordinal):
        raise IntegrityError("Anthropic fixture shard index differs from its receipt")
    if (
        (shard.run_id, shard.ordinal, shard.context, shard.member_count)
        != (run_id, 0, manifest.batch_context, manifest.batch_member_count)
        or tuple(batch[:3]) != (shard.shard_id, "anthropic", shard.membership_sha256)
        or bytes_digest(
            b"judgmentllm.batch-index.v1\n" + canonical_bytes(shard) + b"\n"
        )
        != manifest.batch_index_sha256
    ):
        raise IntegrityError("Anthropic fixture shard differs from the seal")
    return shard, batch["remote_id"]


@dataclass(frozen=True, slots=True)
class _FixtureCreate:
    intent: BatchOperationIntentV1
    receipt: AnthropicBatchCreateReceiptV1 | None
    projected: bool


def _fixture_create(
    repository: Repository,
    manifest_sha256: str,
    shard: AnthropicBatchShardV1,
    batch_remote_id: str | None,
    adapter: AnthropicBatchAdapter,
    *,
    waiting: bool,
    bound: bool,
    scoped: bool = False,
) -> _FixtureCreate | None:
    run_id = shard.run_id
    logical = semantic_digest(
        "batch-logical-operation-v1", [run_id, shard.shard_id, "create", None]
    )
    instance = semantic_digest("batch-operation-instance-v1", [logical, 1])
    scope_id = shard.shard_id if scoped else None
    operations = repository.connection.execute(
        "SELECT shard_id,kind,sequence,logical_id,instance_id,intent_sha256,record_json "
        "FROM batch_operations WHERE run_id=? AND (? IS NULL OR shard_id=?) LIMIT 2",
        (run_id, scope_id, scope_id),
    ).fetchall()
    submissions = repository.connection.execute(
        "SELECT submission_id FROM submissions WHERE run_id=? AND (? IS NULL OR batch_uid=?) LIMIT 2",
        (run_id, scope_id, scope_id),
    ).fetchall()
    facts = repository.connection.execute(
        "SELECT entity_id,receipt_sha256,record_json FROM batch_facts "
        "WHERE run_id=? AND kind='operation' AND (? IS NULL OR entity_id=?) LIMIT 2",
        (run_id, scope_id, instance),
    ).fetchall()
    reference = AnthropicBatchSession.receipt_reference(instance)
    if not waiting:
        if operations or submissions or facts or batch_remote_id is not None:
            raise IntegrityError("Anthropic fixture create requires an unused shard")
        store = ArtifactStore(repository.run_directory(run_id), create=False)
        try:
            store.reference_path(reference).stat()
        except FileNotFoundError:
            return None
        raise IntegrityError("Anthropic fixture create already has a named receipt")
    if not bound or len(operations) != 1 or len(submissions) != 1 or len(facts) > 1:
        raise IntegrityError("Anthropic fixture requires one bound original create")

    (operation,) = operations
    (submission_row,) = submissions
    submission = repository.get_submission(run_id, submission_row["submission_id"])
    raw = operation["record_json"].encode()
    adapter._screen_control_evidence(raw)  # pyright: ignore[reportPrivateUsage]
    intent = BatchOperationIntentV1.model_validate_json(raw)
    digest = bytes_digest(raw)
    if (
        (
            intent.run_id,
            intent.shard_id,
            intent.kind,
            intent.sequence,
            intent.logical_id,
            intent.instance_id,
        )
        != (run_id, shard.shard_id, "create", 1, logical, instance)
        or tuple(operation[:6])
        != (shard.shard_id, "create", 1, logical, instance, digest)
        or intent.service_id != adapter.identity
        or intent.manifest_sha256 != manifest_sha256
        or intent.remote_id is not None
        or (submission.submission_id, submission.correlation_id, submission.batch_uid)
        != (instance, instance, shard.shard_id)
        or intent.payload_sha256 != submission.payload_sha256
        or intent.payload_sha256 != shard.input.sha256
        or canonical_bytes(intent) != raw
        or not _registered_evidence(repository, run_id, intent)
    ):
        raise IntegrityError("Anthropic fixture create differs from the sealed shard")
    receipt = _read_screened_reference(
        repository,
        run_id,
        reference,
        AnthropicBatchCreateReceiptV1,
        screen=adapter._screen_control_evidence,  # pyright: ignore[reportPrivateUsage]
    )
    if receipt is not None:
        adapter.decode_receipt(canonical_bytes(receipt), intent)

    if not facts:
        if (
            submission.state not in ("submitting", "uncertain")
            or submission.certainty != "unknown"
            or submission.remote_id is not None
            or batch_remote_id is not None
        ):
            raise IntegrityError(
                "Anthropic fixture has an incomplete create projection"
            )
        return _FixtureCreate(intent, receipt, projected=False)

    if receipt is None:
        raise IntegrityError("Anthropic fixture projection lacks its original receipt")
    (fact_row,) = facts
    encoded = canonical_bytes(receipt)
    receipt_sha = bytes_digest(encoded)
    if (
        tuple(fact_row) != (instance, receipt_sha, encoded.decode())
        or submission.certainty != "accepted"
        or submission.remote_id != receipt.remote_id
        or batch_remote_id != receipt.remote_id
        or not _registered_evidence(repository, run_id, receipt)
    ):
        raise IntegrityError(
            "Anthropic fixture projection differs from the original receipt"
        )
    return _FixtureCreate(intent, receipt, projected=True)


async def _close_fixture_adapter(session: AnthropicBatchSession) -> None:
    budget = session.budget
    pending = sys.exception()
    failure: Exception | asyncio.CancelledError | None = None

    async def close() -> None:
        nonlocal failure
        try:
            await budget.close_reader(session.adapter)
        except (Exception, asyncio.CancelledError) as error:
            failure = error

    # Keep an ordinary cleanup failure from masking cancellation in the owner.
    await budget.drain_wait_close(close())
    if failure is not None and not (
        isinstance(pending, asyncio.CancelledError) and budget.external_cancelled()
    ):
        raise failure


async def run_bound_fixture(
    run_id: str,
    root: Path,
    grant: FixtureServiceGrant,
    options: BatchControlOptionsV1,
    *,
    waiting: bool,
    fault: Fault | None = None,
) -> Literal["ok", "partial", "error"]:
    """Exercise one synthetic workspace's create or receipt-first private wait."""
    if type(grant) is not FixtureServiceGrant or grant.workspace not in (
        "alpha",
        "beta",
    ):
        raise IntegrityError("Anthropic carrier requires a synthetic workspace grant")
    return await _run_bound_batch(
        run_id, root, grant, options, waiting=waiting, fault=fault
    )


async def _run_bound_batch(
    run_id: str,
    root: Path,
    grant: FixtureServiceGrant | _CredentialAdmission | StudyBatchFixtureAdmission,
    options: BatchControlOptionsV1,
    *,
    waiting: bool,
    approving: bool = False,
    fault: Fault | None = None,
) -> Literal["ok", "partial", "error"]:
    result = await _run_bound_control(
        run_id,
        root,
        grant,
        InvocationBudget(options, waiting=waiting),
        approving=approving,
        fault=fault,
    )
    return result.outcome


@dataclass(frozen=True, slots=True)
class BoundBatchOutcome:
    outcome: Literal["ok", "partial", "error"]
    selection_pending: bool = False
    collection_budget_unfit: bool = False
    create_receipt: AnthropicBatchCreateReceiptV1 | None = None
    create_proof_sha256: str | None = None
    collection_codes: tuple[str, ...] = ()
    owned_status: BatchRunStatusV1 | None = None


def ordinary_batch_scope(
    manifest: ExecutableRunManifestV14,
) -> OrdinaryBatchScope | None:
    settings = manifest.generation.settings
    managed = (
        manifest.ordinary_partition is not None
        and manifest.ordinary_partition.original_admission == "provider_capacity"
    )
    if (
        (
            manifest.execution.cache_policy != "off"
            and not (managed and manifest.cache_policy_version == 3)
        )
        or (manifest.batch_shard_count != 1 and manifest.ordinary_partition is None)
        or settings is None
        or settings.max_output_tokens is None
    ):
        return None
    model = manifest.batch_context.model
    if manifest.native_comparative:
        # The original #39 witness covers 13 criteria in both orientations
        # and one repeat. Keep this envelope separate from direct rubric.
        if (
            manifest.ordinary_partition is not None
            or 1 <= manifest.batch_member_count <= ORDINARY_COMPARATIVE_MAX_MEMBERS
        ) and settings.max_output_tokens <= 2048:
            return {"claude-haiku-5-5": _HAIKU, "claude-sonnet-5-5": _SONNET}.get(
                model, _MESSAGES if managed else None
            )
        return None
    if manifest.task_kind != "rubric":
        return None
    if (
        model == "claude-haiku-5-5"
        and manifest.ordinary_partition is None
        and manifest.execution.grouping == "independent"
        and not manifest.execution.explanations
        and manifest.batch_member_count == 1
        and settings.reasoning is None
        and settings.max_output_tokens <= 2048
    ):
        # Keep historical single-member runs on their original receipt/replay path.
        return _HAIKU
    if (
        manifest.ordinary_partition is not None
        or 1 <= manifest.batch_member_count <= ORDINARY_RUBRIC_MAX_MEMBERS
    ) and settings.max_output_tokens <= 8192:
        if model == "claude-haiku-5-5" and manifest.execution.grouping in (
            "independent",
            "grouped",
        ):
            return _HAIKU_DIRECT
        if model == "claude-sonnet-5-5":
            return _SONNET
        if managed:
            return _MESSAGES
    return None


def _has_other_carrier(store: ArtifactStore) -> bool:
    return any(
        store.reference_path(name).exists()
        for name in (APPROVAL_REFERENCE, _FIXTURE_BINDING, _STUDY_CREATE_BINDING)
    )


def _ordinary_retry_plan(
    repository: Repository, manifest: ExecutableRunManifestV14
) -> RetryAuthorizationPlan | None:
    from judgmentllm.execution.anthropic_batch_retry import (
        RETRY_CREATE_REFERENCE,
        RETRY_SENDER_REFERENCE,
        read_plans,
    )

    run_id = manifest.run_id
    plans = read_plans(repository, run_id)
    plan = plans[-1] if plans else None
    store = ArtifactStore(
        repository.run_directory(run_id), create=False, bounded_reads=True
    )
    if plan is None:
        if any(
            store.reference_path(reference).exists()
            for reference in (RETRY_SENDER_REFERENCE, RETRY_CREATE_REFERENCE)
        ):
            raise IntegrityError(
                "Anthropic Batch retry has evidence without a registered slot"
            )
        if manifest.ordinary_partition is None:
            return None
    first_child = manifest.batch_shard_count
    children = tuple(shard for registered in plans for shard in registered.shards)
    shards = tuple(
        islice(
            rows(
                repository,
                "batch_preparations",
                run_id,
                AnthropicBatchShardV1,
                bounded_reads=True,
            ),
            first_child + len(children) + 1,
        )
    )
    if (
        len(shards) != first_child + len(children)
        or shards[first_child:] != children
        or (
            plan is not None
            and (
                tuple(shard.shard_id for shard in shards[:first_child])
                != tuple(job.shard_id for job in plan.originals)
                or (manifest.ordinary_partition is not None)
                != isinstance(plan.original, tuple)
            )
        )
    ):
        raise IntegrityError("Anthropic Batch retry differs from the registered shards")
    extra = repository.connection.execute(
        "SELECT 1 FROM batches b LEFT JOIN batch_preparations p ON p.run_id=b.run_id "
        "AND p.shard_id=b.batch_uid WHERE b.run_id=? AND p.shard_id IS NULL "
        "UNION ALL SELECT 1 FROM batch_operations o LEFT JOIN batch_preparations p "
        "ON p.run_id=o.run_id AND p.shard_id=o.shard_id WHERE o.run_id=? AND p.shard_id IS NULL "
        "UNION ALL SELECT 1 FROM submissions s LEFT JOIN batch_preparations p "
        "ON p.run_id=s.run_id AND p.shard_id=s.batch_uid WHERE s.run_id=? AND p.shard_id IS NULL LIMIT 1",
        (run_id,) * 3,
    ).fetchone()
    if extra is not None:
        raise IntegrityError("Anthropic Batch contains an unregistered retry job")
    return plan


def _read_retry_create(
    repository: Repository,
    plan: RetryAuthorizationPlan,
    shard: AnthropicBatchShardV1,
    original_sender: BatchCredentialSenderV1,
    scope: OrdinaryBatchScope,
    adapter: AnthropicBatchAdapter,
    seal: str,
    *,
    acknowledged_event: int | None = None,
) -> _FixtureCreate | None:
    from judgmentllm.execution.anthropic_batch_retry import retry_references

    run_id = shard.run_id
    sender_ref, create_ref = retry_references(shard, len(plan.originals))
    store = ArtifactStore(
        repository.run_directory(run_id), create=False, bounded_reads=True
    )
    reference = store.reference_path(sender_ref)
    sender = read_reference(
        repository,
        run_id,
        sender_ref,
        BatchCredentialSenderV1,
        bounded_reads=True,
    )
    row = repository.connection.execute(
        "SELECT remote_id,provider,membership_sha256,state FROM batches WHERE run_id=? AND batch_uid=?",
        (run_id, shard.shard_id),
    ).fetchone()
    if row is None or tuple(row[1:3]) != ("anthropic", shard.membership_sha256):
        raise IntegrityError("Anthropic Batch retry lacks its prepared job")
    has_intent = (
        repository.connection.execute(
            "SELECT 1 FROM batch_operations WHERE run_id=? AND shard_id=? LIMIT 1",
            (run_id, shard.shard_id),
        ).fetchone()
        is not None
    )
    if not has_intent:
        if row["state"] != "prepared":
            raise IntegrityError("Anthropic Batch retry job changed before create")
        logical = semantic_digest(
            "batch-logical-operation-v1", [run_id, shard.shard_id, "create", None]
        )
        instance = semantic_digest("batch-operation-instance-v1", [logical, 1])
        if (
            sender is not None
            or reference.is_symlink()
            or repository.connection.execute(
                "SELECT 1 FROM events WHERE run_id=? AND entity_kind='submission' AND entity_id=? "
                "UNION ALL SELECT 1 FROM batch_facts WHERE run_id=? AND kind='status' "
                "AND entity_id LIKE 'anthropic-http:%' AND json_extract(record_json,'$.intent_id')=? LIMIT 1",
                (run_id, instance, run_id, instance),
            ).fetchone()
            is not None
        ):
            # An interrupted or missing journal cannot prove nonacceptance.
            raise BatchEvidenceWithheld(
                "Anthropic Batch retry acceptance is unresolved"
            )
    if has_intent and (
        sender is None
        or not _registered_evidence(repository, run_id, sender)
        or (sender.nonce, sender.key_mac)
        != (original_sender.nonce, original_sender.key_mac)
    ):
        raise IntegrityError(
            "Anthropic Batch retry requires its original credential binding"
        )
    create = _fixture_create(
        repository,
        seal,
        shard,
        row[0],
        adapter,
        waiting=has_intent,
        bound=sender is not None,
        scoped=True,
    )
    receipt = _bound_ordinary_receipt(
        repository,
        run_id,
        sender,
        create,
        adapter,
        scope,
        binding_reference=create_ref,
        acknowledged_event=acknowledged_event,
    )
    if create is not None and receipt is not None:
        return _FixtureCreate(create.intent, receipt, projected=create.projected)
    return create


def _read_retry_creates(
    repository: Repository,
    plan: RetryAuthorizationPlan,
    sender: BatchCredentialSenderV1,
    scope: OrdinaryBatchScope,
    adapter: AnthropicBatchAdapter,
    seal: str,
) -> tuple[_FixtureCreate | None, ...]:
    creates: list[_FixtureCreate | None] = []
    remote_ids = {job.create_receipt.remote_id for job in plan.originals}
    has_unprojected_predecessor = False
    for shard in plan.shards:
        create = _read_retry_create(
            repository, plan, shard, sender, scope, adapter, seal
        )
        if create is not None:
            if has_unprojected_predecessor:
                raise IntegrityError("Anthropic Batch retry creates are out of order")
            if create.receipt is not None:
                if create.receipt.remote_id in remote_ids:
                    raise IntegrityError(
                        "Anthropic Batch retry receipt belongs to another job"
                    )
                remote_ids.add(create.receipt.remote_id)
        has_unprojected_predecessor = create is None or not create.projected
        creates.append(create)
    return tuple(creates)


def _project_retry_create(
    session: AnthropicBatchSession, create: _FixtureCreate
) -> None:
    if create.receipt is not None and not create.projected:
        session.budget.reconcile_step()
        session.accept_receipt(create.intent, create.receipt)


def _inspect_retry_authorization(
    session: AnthropicBatchSession,
    manifest: ExecutableRunManifestV14,
    command: RetryCommand,
    scratch: Path,
    plan: RetryAuthorizationPlan | None,
) -> tuple[AnthropicBatchRetrySelectionV1, OriginalCreates]:
    from judgmentllm.execution.anthropic_batch_retry import inspect

    inspection = ReadOnlyRepository(
        session.root,
        preserve_files=True,
        allow_wal_appends=True,
        scratch_directory=scratch,
    )
    with inspection:
        selection, original = inspect(
            inspection,
            manifest,
            root=session.root,
            scratch=scratch,
            bundle_id=command.bundle_id,
            expected_create_proof_sha256=command.create_proof_sha256,
            retry_id=command.retry_id,
        )
    if plan is not None:
        wanted = set(plan.request_uids)
        eligible = tuple(row.request_uid for row in selection.requests if row.eligible)
        if (
            original != plan.original
            or selection.audit_manifest_sha256 != plan.audit_manifest_sha256
            or len(eligible) != plan.eligible_requests
            or tuple(uid for uid in eligible if uid in wanted) != plan.request_uids
        ):
            raise LifecycleError(
                "validation",
                "Anthropic Batch retry authorization no longer matches the saved evidence",
            )
    return selection, original


async def _dispatch_ordinary_retry(
    session: AnthropicBatchSession,
    manifest: ExecutableRunManifestV14,
    scope: OrdinaryBatchScope,
    command: RetryCommand,
    sender: BatchCredentialSenderV1,
    scratch: Path,
    spec: RunSpecification | None,
    *,
    require_originals: Callable[[], tuple[AnthropicBatchCreateIdentityV1, ...]]
    | None = None,
    require_previous: Callable[
        [AnthropicBatchShardV1, AnthropicBatchCreateReceiptV1], bool
    ]
    | None = None,
    saved_plan: RetryAuthorizationPlan | None = None,
) -> BoundBatchOutcome:
    from judgmentllm.execution.anthropic_batch_retry import (
        prepare,
        retry_references,
    )

    plan = _ordinary_retry_plan(session.repository, manifest)
    if saved_plan is not None and plan != saved_plan:
        raise IntegrityError("Anthropic Batch retry authorization changed")
    if plan is not None and plan.command != command:
        raise LifecycleError(
            "validation",
            "Anthropic Batch retry slot already belongs to a different retry command",
        )
    index = 0
    previous = None
    creates: tuple[_FixtureCreate | None, ...] = ()
    if plan is not None:
        creates = _read_retry_creates(
            session.repository,
            plan,
            sender,
            scope,
            session.adapter,
            session.manifest_sha256,
        )
        for index, create in enumerate(creates):
            if create is None:
                break
            if not create.projected:
                _project_retry_create(session, create)
                return BoundBatchOutcome(
                    "ok"
                    if create.receipt is not None and index == len(creates) - 1
                    else "partial",
                    create_receipt=create.receipt,
                )
            previous = create.receipt
        else:
            return BoundBatchOutcome("ok", create_receipt=previous)
        if index:
            assert previous is not None and require_previous is not None
            if not require_previous(plan.shards[index - 1], previous):
                return BoundBatchOutcome("partial", create_receipt=previous)
    selection, original = _inspect_retry_authorization(
        session, manifest, command, scratch, plan
    )
    if require_originals is not None and require_originals() != original:
        raise IntegrityError("Anthropic Batch originals changed under ownership")
    if session.prepared is None:
        session.open_sources(spec, False)
    if plan is None:
        plan = prepare(session, command, selection, original)
    shard = plan.shards[index]
    minimum_steps = session.budget.payload_steps(shard.input.byte_length) + 5
    if session.budget.options.max_io_steps - session.budget.steps < minimum_steps:
        return BoundBatchOutcome("partial")
    await session.adapter._execution_client()  # pyright: ignore[reportPrivateUsage]
    session.retry_binding = (
        BatchCredentialSenderV1(
            owner_token=session.token, nonce=sender.nonce, key_mac=sender.key_mac
        ),
        *retry_references(shard, len(plan.originals)),
    )
    if require_originals is not None:
        registered = plan

        def guard(intent: BatchOperationIntentV1) -> None:
            if (
                intent.shard_id != shard.shard_id
                or _ordinary_retry_plan(session.repository, manifest) != registered
                or require_originals() != registered.originals
                or (
                    saved_plan is None
                    and index > 0
                    and (
                        previous is None
                        or require_previous is None
                        or not require_previous(registered.shards[index - 1], previous)
                    )
                )
            ):
                raise IntegrityError(
                    "Anthropic Batch retry authority changed before create"
                )
            if saved_plan is not None:
                _inspect_retry_authorization(
                    session, manifest, command, scratch, registered
                )
                current = _read_retry_creates(
                    session.repository,
                    registered,
                    sender,
                    scope,
                    session.adapter,
                    session.manifest_sha256,
                )
                pending = current[index]
                if (
                    pending is None
                    or pending.intent != intent
                    or pending.receipt is not None
                    or current[:index] != creates[:index]
                ):
                    raise IntegrityError("Anthropic Batch retry create journal changed")
                assert require_previous is not None
                for predecessor, create in zip(
                    registered.shards[:index], current[:index], strict=True
                ):
                    if (
                        create is None
                        or not create.projected
                        or create.receipt is None
                        or not require_previous(predecessor, create.receipt)
                    ):
                        raise IntegrityError(
                            "Anthropic Batch retry predecessor release changed"
                        )
            session.budget.remaining()

        session.wave_forward_guard = guard
    with session.wave_payload(shard) as payload:
        receipt = await session.submit_shard(shard, payload)
    if not isinstance(receipt, AnthropicBatchCreateReceiptV1):
        return BoundBatchOutcome("partial")
    return BoundBatchOutcome(
        "ok" if index == len(plan.shards) - 1 else "partial",
        create_receipt=receipt,
    )


def _read_ordinary_create(
    repository: Repository,
    manifest: ExecutableRunManifestV14,
    seal: str,
    scope: OrdinaryBatchScope,
    adapter: AnthropicBatchAdapter,
) -> tuple[
    AnthropicBatchShardV1,
    BatchCredentialSenderV1 | None,
    _FixtureCreate | None,
    AnthropicBatchCreateReceiptV1 | None,
]:
    run_id = manifest.run_id
    if manifest.ordinary_partition is not None:
        raise LifecycleError(
            "unsupported_capability",
            "The single-job Anthropic create proof requires a single original job",
        )
    plan = _ordinary_retry_plan(repository, manifest)
    shard, remote_id = _fixture_shard(repository, manifest, has_retry=plan is not None)
    if shard.input.byte_length > ORDINARY_MAX_INPUT_BYTES:
        raise ValueError(f"ordinary {scope.name} Batch exceeds its request byte bound")
    store = ArtifactStore(repository.run_directory(run_id), create=False)
    if store.reference_path(f"batch/{scope.sender_entity}.json").exists():
        raise IntegrityError(
            f"{scope.name} Batch sender predates atomic create binding"
        )
    sender = _ordinary_sender(repository, run_id, scope)
    has_intent = (
        repository.connection.execute(
            "SELECT 1 FROM batch_operations WHERE run_id=? LIMIT 1", (run_id,)
        ).fetchone()
        is not None
    )
    create = _fixture_create(
        repository,
        seal,
        shard,
        remote_id,
        adapter,
        waiting=has_intent,
        bound=sender is not None,
        scoped=plan is not None,
    )
    receipt = _bound_ordinary_receipt(
        repository, run_id, sender, create, adapter, scope
    )
    if plan is not None and (
        create is None
        or receipt is None
        or not create.projected
        or plan.original
        != AnthropicBatchCreateIdentityV1(
            run_id=run_id,
            source_manifest_sha256=seal,
            shard_id=shard.shard_id,
            submission_id=create.intent.instance_id,
            create_receipt=receipt,
        )
    ):
        raise IntegrityError("Anthropic Batch retry differs from its original create")
    return shard, sender, create, receipt


def _create_proof_mismatch() -> LifecycleError:
    return LifecycleError(
        "validation",
        "Original Anthropic Batch create proof does not match",
        reason="batch_create_proof_mismatch",
    )


def read_ordinary_create_proof(
    repository: Repository,
    run_id: str,
    seal: str,
    expected_sha256: str | None,
) -> AnthropicBatchCreateProofV1:
    """Reuse ordinary create verification without reserving ownership or recovering."""
    unresolved = AnthropicBatchCreateProofV1(
        run_id=run_id, source_manifest_sha256=seal, state="unresolved"
    )
    mismatch = unresolved.model_copy(update={"state": "mismatch"})
    require_storage(repository)
    run = repository.get_run(run_id)
    if run.provider != "anthropic":
        raise LifecycleError(
            "unsupported_capability", "Create proof requires ordinary Anthropic Batch"
        )
    if run.manifest_sha256 != seal:
        return mismatch
    try:
        manifest = _load_manifest(
            repository, run_id, unsealed=False, registered_manifest=True
        )
        scope = (
            ordinary_batch_scope(manifest)
            if isinstance(manifest, ExecutableRunManifestV14)
            else None
        )
        store = ArtifactStore(repository.run_directory(run_id), create=False)
        if (
            not isinstance(manifest, ExecutableRunManifestV14)
            or scope is None
            or _has_other_carrier(store)
        ):
            raise LifecycleError(
                "unsupported_capability",
                "Create proof requires ordinary Anthropic Batch",
            )
        shard, _, create, receipt = _read_ordinary_create(
            repository,
            manifest,
            seal,
            scope,
            AnthropicBatchAdapter(manifest.batch_context),
        )
    except (IntegrityError, NotFoundError, ValidationError, BatchEvidenceWithheld):
        return mismatch
    if receipt is None:
        return unresolved
    assert create is not None
    acceptance = AnthropicBatchCreateIdentityV1(
        run_id=run_id,
        source_manifest_sha256=seal,
        shard_id=shard.shard_id,
        submission_id=create.intent.instance_id,
        create_receipt=receipt,
    )
    commitment = acceptance.sha256
    if expected_sha256 is not None and commitment != expected_sha256:
        return mismatch
    return AnthropicBatchCreateProofV1(
        run_id=run_id,
        source_manifest_sha256=seal,
        state="accepted",
        acceptance=acceptance,
        create_proof_sha256=commitment,
    )


def verify_ordinary_ready_source(
    repository: Repository,
    manifest: ExecutableRunManifestV14,
    seal: str,
    submission: SubmissionRecord,
    source_id: str,
) -> None:
    """Verify the original committed create and ready source without recovery."""
    run_id = manifest.run_id
    acceptance = read_ordinary_create_proof(repository, run_id, seal, None).acceptance
    if acceptance is None or (
        acceptance.shard_id,
        acceptance.submission_id,
        acceptance.create_receipt.remote_id,
    ) != (submission.batch_uid, submission.submission_id, submission.remote_id):
        raise IntegrityError("Anthropic Batch ready source lacks original create proof")
    receipt = acceptance.create_receipt
    ready = latest(
        repository,
        run_id,
        "cursor",
        _READY + acceptance.submission_id,
        AnthropicBatchReadyV1,
        require_retained=True,
        bounded_reads=True,
    )
    if (
        ready is None
        or ready.source_id != source_id
        or ready
        != read_reference(
            repository,
            run_id,
            f"batch/anthropic-terminal/{acceptance.submission_id}.json",
            AnthropicBatchReadyV1,
            registered=True,
        )
    ):
        raise IntegrityError(
            "Anthropic Batch ready source lacks its committed reference"
        )
    _verify_ready_identity(
        ready,
        seal,
        acceptance.shard_id,
        AcceptedJob(
            acceptance.submission_id,
            receipt.remote_id,
            manifest.batch_member_count,
            (receipt.created_at, receipt.expires_at),
        ),
        bytes_digest(canonical_bytes(receipt)),
    )


def _authenticate_ordinary_batch(
    scope: OrdinaryBatchScope,
    budget: InvocationBudget,
    seal: str,
    shard: AnthropicBatchShardV1,
    nonce: str,
    sender: BatchCredentialSenderV1 | None,
    create: _FixtureCreate | None,
    receipt: AnthropicBatchCreateReceiptV1 | None,
    *,
    native_comparative: bool,
    result_limits: tuple[int, int] | None = None,
) -> tuple[AnthropicBatchAdapter, str]:
    require_sdk()
    budget.read_ready()
    key = _resolve_credentials("anthropic")._api_key()  # pyright: ignore[reportPrivateUsage]
    key_mac = hmac.digest(
        key.encode("ascii"),
        canonical_bytes(
            [scope.sender_entity, shard.run_id, seal, shard.shard_id, nonce]
        ),
        "sha256",
    ).hex()
    if sender is not None and not hmac.compare_digest(sender.key_mac, key_mac):
        raise LifecycleError(
            "validation", f"{scope.name} Batch requires its original ANTHROPIC_API_KEY"
        )
    adapter = AnthropicBatchAdapter(
        shard.context,
        _credential_grant=_CredentialGrant(nonce[:32], key),
        _result_limits=result_limits
        or ordinary_result_limits(native_comparative=native_comparative),
    )
    if create is not None and receipt is not None:
        adapter._screen_control_evidence(canonical_bytes(create.intent))  # pyright: ignore[reportPrivateUsage]
        adapter.decode_receipt(canonical_bytes(receipt), create.intent)
    return adapter, key_mac


async def control_ordinary_batch(
    action: Literal[
        "submit", "poll", "collect", "wait", "resume", "cancel", "stop", "retry"
    ],
    run_id: str,
    root: Path,
    budget: InvocationBudget,
    *,
    scope: OrdinaryBatchScope,
    spec: RunSpecification | None,
    unsupported_controls: bool,
    fault: Fault | None,
    expected_create_proof_sha256: str | None = None,
    retry: RetryCommand | None = None,
    retry_scratch: Path | None = None,
) -> BoundBatchOutcome | None:
    """Control original and explicitly registered ordinary Messages Batch jobs."""
    ownership = None
    verified_create_proof_sha256 = None
    submitting = action == "submit"
    try:
        inspection = ReadOnlyRepository(
            root, preserve_files=True, allow_wal_appends=True
        )
        with inspection:
            ownership = _FixtureOwnership(inspection, run_id)
            ownership.reserve()
            manifest = _carrier_manifest(inspection, run_id)
            seal = inspection.get_manifest(run_id).artifact.sha256
            store = ArtifactStore(inspection.run_directory(run_id), create=False)
            if _has_other_carrier(store):
                return None  # The existing carrier still owns this run.
            if ordinary_batch_scope(manifest) != scope:
                raise IntegrityError(f"ordinary {scope.name} Batch scope changed")
            if (
                scope == _HAIKU_DIRECT
                and expected_create_proof_sha256 is None
                and "ANTHROPIC_API_KEY" not in os.environ
                and not _has_ordinary_binding(inspection, run_id, store, scope)
            ):
                # A fresh or historical fixture run has no ordinary sender.
                # Only the private fixture admission can claim this fallback.
                return None
            if action in ("cancel", "stop") or unsupported_controls:
                raise LifecycleError(
                    "unsupported_capability",
                    f"unsupported ordinary {scope.name} Batch control",
                )
            options = budget.options
            if (
                options.deadline_seconds > 30
                or options.max_polls > 30
                or options.max_io_steps > 1024
                or options.max_result_rows > 128
            ):
                raise ValueError(
                    f"ordinary {scope.name} Batch exceeds its invocation bounds"
                )
            adapter = AnthropicBatchAdapter(manifest.batch_context)
            try:
                shard, sender, create, receipt = _read_ordinary_create(
                    inspection, manifest, seal, scope, adapter
                )
            except (
                IntegrityError,
                NotFoundError,
                ValidationError,
                BatchEvidenceWithheld,
            ):
                if expected_create_proof_sha256 is not None:
                    raise _create_proof_mismatch() from None
                raise
            expected_create = None
            if expected_create_proof_sha256 is not None:
                if receipt is None or create is None:
                    raise _create_proof_mismatch()
                expected_create = AnthropicBatchCreateIdentityV1(
                    run_id=run_id,
                    source_manifest_sha256=seal,
                    shard_id=shard.shard_id,
                    submission_id=create.intent.instance_id,
                    create_receipt=receipt,
                )
                if expected_create.sha256 != expected_create_proof_sha256:
                    raise _create_proof_mismatch()
            if action == "retry" and (
                sender is None
                or create is None
                or receipt is None
                or not create.projected
            ):
                raise LifecycleError(
                    "validation",
                    "Anthropic Batch retry requires its projected original create",
                )
            if sender is None:
                _verify_metadata(inspection, manifest)
                if _source_discrepancies(manifest):
                    raise IntegrityError(
                        f"{scope.name} Batch originals differ from the seal"
                    )
                frozen, _ = _restore_context(inspection, manifest, spec)
                frozen = require_anthropic_batch(
                    frozen,
                    for_dispatch=scope == _HAIKU and not manifest.native_comparative,
                )
                if (frozen.model, frozen.task_kind) != (
                    manifest.batch_context.model,
                    manifest.task_kind,
                ) or is_native_comparative(frozen) != manifest.native_comparative:
                    raise IntegrityError(
                        "ordinary Anthropic Batch specification differs from its seal"
                    )
                if (
                    frozen.prompt.structured_output != "native"
                    or frozen.prompt.native_mechanism
                    != "anthropic.messages.output_config.format"
                ):
                    raise LifecycleError(
                        "unsupported_capability",
                        f"ordinary {scope.name} Batch requires native output",
                    )
                if not submitting or _study_stopped(inspection, run_id):
                    return BoundBatchOutcome("partial")
                minimum_steps = budget.payload_steps(shard.input.byte_length) + 5
                if budget.options.max_io_steps - budget.steps < minimum_steps:
                    raise ValueError(
                        f"{scope.name} Batch I/O budget cannot fit the initial create"
                    )
            elif receipt is None:
                return BoundBatchOutcome("partial")

            nonce = sender.nonce if sender is not None else secrets.token_hex(32)
            key_mac = None
            if expected_create is None and (receipt is None or not submitting):
                adapter, key_mac = _authenticate_ordinary_batch(
                    scope,
                    budget,
                    seal,
                    shard,
                    nonce,
                    sender,
                    create,
                    receipt,
                    native_comparative=manifest.native_comparative,
                )

        session = AnthropicBatchSession(
            run_id,
            root,
            adapter,
            budget,
            fault,
            _reserved_ownership=ownership,
            _ordinary_scope=scope,
            _expected_create=expected_create,
        )
        with session:
            try:
                if expected_create is not None:
                    assert sender is not None
                    shard, create, receipt = session.pin_expected_create(sender)
                    adapter, _ = _authenticate_ordinary_batch(
                        scope,
                        budget,
                        seal,
                        shard,
                        nonce,
                        sender,
                        create,
                        receipt,
                        native_comparative=manifest.native_comparative,
                    )
                    session.use_adapter(adapter)
                elif session.manifest_sha256 != seal:
                    raise IntegrityError(
                        f"{scope.name} Batch seal changed under the run lock"
                    )
                if receipt is None or spec is not None:
                    session.open_sources(spec, False)
                if create is None:
                    assert key_mac is not None
                    payload = session.shard_payload(shard)
                    adapter._screen_control_evidence(payload)  # pyright: ignore[reportPrivateUsage]
                    await adapter._execution_client()  # pyright: ignore[reportPrivateUsage]
                    session.ordinary_sender = BatchCredentialSenderV1(
                        owner_token=session.token,
                        nonce=nonce,
                        key_mac=key_mac,
                    )
                    received = await session.submit_shard(shard, payload)
                    if not isinstance(received, AnthropicBatchCreateReceiptV1):
                        return BoundBatchOutcome("partial")
                    return BoundBatchOutcome("ok", create_receipt=received)
                assert receipt is not None
                if not create.projected:
                    budget.reconcile_step()
                    session.accept_receipt(create.intent, receipt)
                    if expected_create is not None:
                        session.verify_projected_create(shard)
                if submitting:
                    return BoundBatchOutcome("ok", create_receipt=receipt)
                assert sender is not None
                if action == "retry":
                    assert retry is not None and retry_scratch is not None
                    return await _dispatch_ordinary_retry(
                        session, manifest, scope, retry, sender, retry_scratch, spec
                    )
                plan = _ordinary_retry_plan(session.repository, manifest)
                child = None
                if plan is not None:
                    (child,) = _read_retry_creates(
                        session.repository, plan, sender, scope, session.adapter, seal
                    )
                    if child is None or child.receipt is None:
                        return BoundBatchOutcome(
                            "partial", create_proof_sha256=expected_create_proof_sha256
                        )
                    _project_retry_create(session, child)
                if budget.scheduled is not None and budget.scheduled.scope is not None:
                    receipts = {
                        receipt.instance_id: bytes_digest(canonical_bytes(receipt))
                    }
                    if plan is not None:
                        assert child is not None and child.receipt is not None
                        receipts[child.receipt.instance_id] = bytes_digest(
                            canonical_bytes(child.receipt)
                        )
                    if budget.scheduled.scope != CollectWaitScope(seal, receipts):
                        raise IntegrityError("extended wait acceptance scope changed")
                verified_create_proof_sha256 = expected_create_proof_sha256
                outcome: Literal["ok", "partial", "error"] = "ok"
                if action == "poll":
                    await session.poll()
                else:
                    outcome = await session.wait_collect(spec, False)
                    if (
                        outcome == "ok"
                        and detail(
                            session.repository, run_id, manifest.batch_shard_count
                        ).recovery_required
                    ):
                        outcome = "partial"
                if outcome != "partial":
                    session.finish()
                return BoundBatchOutcome(
                    outcome,
                    session.selection_pending,
                    session.collection_budget_unfit,
                    create_proof_sha256=verified_create_proof_sha256,
                )
            except asyncio.CancelledError as error:
                budget.latch_wait_cancellation(error)
                raise
            finally:
                await _close_fixture_adapter(session)
    except (BatchEvidenceWithheld, BudgetExhausted, TimeoutError, OSError):
        if budget.scheduled is not None:
            budget.scheduled.interrupted = True
        return BoundBatchOutcome(
            "partial", create_proof_sha256=verified_create_proof_sha256
        )
    finally:
        if ownership is not None:
            ownership.release()


async def _run_bound_control(
    run_id: str,
    root: Path,
    grant: FixtureServiceGrant | _CredentialAdmission | StudyBatchFixtureAdmission,
    budget: InvocationBudget,
    *,
    approving: bool,
    fault: Fault | None,
) -> BoundBatchOutcome:
    """Only an admitted, sealed single-shard create or receipt-first wait."""
    waiting = budget.waiting
    study = grant if isinstance(grant, StudyBatchFixtureAdmission) else None
    if approving and (study is None or waiting):
        raise IntegrityError("Anthropic Batch approval requires the study fixture")
    ownership: _FixtureOwnership | None = None
    approval: StudyBatchApprovalV1 | None = None
    try:
        inspection = ReadOnlyRepository(
            root, preserve_files=True, allow_wal_appends=True
        )
        with inspection:
            first = (
                None
                if isinstance(grant, StudyBatchFixtureAdmission)
                else _carrier_binding(inspection, run_id, grant, waiting=waiting)
            )
            ownership = _FixtureOwnership(inspection, run_id)
            ownership.reserve()
        inspection = ReadOnlyRepository(
            root, preserve_files=True, allow_wal_appends=True
        )
        with inspection:
            if isinstance(grant, StudyBatchFixtureAdmission):
                manifest = _carrier_manifest(inspection, run_id)
                shard, batch_remote_id = _fixture_shard(inspection, manifest)
                scope = grant.scope(
                    inspection, manifest, shard, verify_originals=not waiting
                )
                store = ArtifactStore(inspection.run_directory(run_id), create=False)
                if approving and store.reference_path(_FIXTURE_BINDING).exists():
                    raise IntegrityError(
                        "Anthropic study Batch approval requires an unused carrier"
                    )
                prior = prior_approval(
                    inspection,
                    run_id,
                    scope,
                    expires_at=grant.expires_at,
                    approving=approving,
                )
                retained = (
                    None if prior is None else _study_binding(run_id, grant.seal, prior)
                )
                if retained is not None and (
                    not _retained_binding(inspection, retained)
                    or not _registered_evidence(inspection, run_id, retained)
                ):
                    raise IntegrityError(
                        "Anthropic study Batch approval has no committed carrier"
                    )
                bound = retained is not None
                create = _fixture_create(
                    inspection,
                    grant.seal,
                    shard,
                    batch_remote_id,
                    AnthropicBatchAdapter(manifest.batch_context),
                    waiting=waiting,
                    bound=bound,
                )
                scheduled = budget.scheduled
                if create is not None:
                    if scheduled is not None and scheduled.scope is not None:
                        receipts = (
                            {}
                            if create.receipt is None
                            else {
                                create.intent.instance_id: bytes_digest(
                                    canonical_bytes(create.receipt)
                                )
                            }
                        )
                        if scheduled.scope != CollectWaitScope(grant.seal, receipts):
                            raise IntegrityError(
                                "extended wait acceptance scope changed"
                            )
                    if create.receipt is None:
                        return BoundBatchOutcome("partial")
                    assert retained is not None
                    expected = _CreateBinding.for_create(
                        bytes_digest(canonical_bytes(retained)),
                        create.intent,
                        create.receipt,
                    )
                    proof = read_reference(
                        inspection, run_id, _STUDY_CREATE_BINDING, _CreateBinding
                    )
                    if proof != expected or not _registered_evidence(
                        inspection, run_id, expected
                    ):
                        raise IntegrityError(
                            "Anthropic study Batch receipt lacks its committed create binding"
                        )
                else:
                    if store.reference_path(_STUDY_CREATE_BINDING).exists():
                        raise IntegrityError(
                            "Anthropic study Batch create already has a binding"
                        )
                    if _study_stopped(inspection, run_id):
                        if approving:
                            raise IntegrityError(
                                "Anthropic study Batch approval requires an active run"
                            )
                        return BoundBatchOutcome("partial")

                now = asyncio.get_running_loop().time()
                budget.deadline = min(
                    budget.deadline, now + study_seconds_remaining(grant.expires_at)
                )
                if scheduled is not None:
                    scheduled.approval_expires_at = grant.expires_at
                require_sdk()
                budget.read_ready()
                record, credential = grant.resolve_approval(
                    scope, prior, timeout_seconds=budget.remaining()
                )
                if (
                    grant.scope(inspection, manifest, shard, verify_originals=False)
                    != scope
                ):
                    raise IntegrityError(
                        "Anthropic study Batch approval scope changed under the run lock"
                    )
                if retained is None:
                    approval = record
                    binding = _study_binding(run_id, grant.seal, record)
                else:
                    binding = retained
                policy = grant.policy
                adapter = AnthropicBatchAdapter(
                    manifest.batch_context,
                    fixture_transport=grant.transport,
                    _credential_grant=credential,
                    _check_fixture_approval=grant.require_current,
                    _result_limits=(
                        (policy.max_result_record_bytes, policy.max_result_source_bytes)
                        if policy is not None
                        else None
                    ),
                )
                if create is not None:
                    assert create.receipt is not None
                    # Screen the exact canonical evidence with the selected
                    # credential before opening a writer or reading the job.
                    adapter._screen_control_evidence(canonical_bytes(create.intent))  # pyright: ignore[reportPrivateUsage]
                    adapter.decode_receipt(
                        canonical_bytes(create.receipt), create.intent
                    )
            else:
                locked = _carrier_binding(inspection, run_id, grant, waiting=waiting)
                if locked != first:
                    raise IntegrityError(
                        "Anthropic Batch binding changed under the run lock"
                    )
                manifest, binding, bound, credential = locked
                shard, batch_remote_id = _fixture_shard(inspection, manifest)
                if isinstance(grant, FixtureServiceGrant):
                    from httpx2 import MockTransport

                    adapter = AnthropicBatchAdapter(
                        manifest.batch_context,
                        fixture_transport=MockTransport(
                            partial(grant.forward, binding.tag)
                        ),
                        fixture_workspace=grant.workspace,
                    )
                else:
                    assert credential is not None
                    adapter = AnthropicBatchAdapter(
                        manifest.batch_context, _credential_grant=credential
                    )
                create = _fixture_create(
                    inspection,
                    binding.manifest_sha256,
                    shard,
                    batch_remote_id,
                    adapter,
                    waiting=waiting,
                    bound=bound,
                )

        if create is not None and create.receipt is None:
            return BoundBatchOutcome("partial")
        if study is None:
            require_sdk()
        budget.read_ready()
        session = AnthropicBatchSession(
            run_id,
            root,
            adapter,
            budget,
            fault,
            _reserved_ownership=ownership,
            _study_submit_carrier=(
                bytes_digest(canonical_bytes(binding))
                if study is not None and not approving and not waiting
                else None
            ),
        )
        with session:
            try:
                if study is not None and session.manifest_sha256 != study.seal:
                    raise IntegrityError(
                        "Anthropic study Batch seal changed under the run lock"
                    )
                if approval is not None:
                    if stopped(session.repository, run_id):
                        raise IntegrityError(
                            "Anthropic study Batch approval requires an active run"
                        )
                    put(
                        session.repository,
                        run_id,
                        approval,
                        reference=APPROVAL_REFERENCE,
                    )
                    anchor = put(
                        session.repository, run_id, binding, reference=_FIXTURE_BINDING
                    )
                    session.checkpoint(
                        "after_anthropic_study_carrier_reference", run_id
                    )
                    with session.repository.execution_transaction(
                        run_id, session.token
                    ):
                        register(session.repository, run_id, anchor)
                    return BoundBatchOutcome("ok")
                if create is None:
                    if not bound:
                        put(
                            session.repository,
                            run_id,
                            binding,
                            reference=_FIXTURE_BINDING,
                        )
                    session.open_sources(None, False)
                    if study is not None and not stopped(session.repository, run_id):
                        # Runtime setup can fail without consuming the create.
                        await adapter._execution_client()  # pyright: ignore[reportPrivateUsage]
                    await session.submit()
                    return BoundBatchOutcome(
                        "ok"
                        if session.accepted_submission(shard.shard_id)
                        else "partial"
                    )
                receipt = create.receipt
                assert receipt is not None
                if not create.projected:
                    budget.reconcile_step()
                    session.accept_receipt(create.intent, receipt)
                accepted = tuple(islice(session.accepted_jobs(), 2))
                if (
                    len(accepted) != 1
                    or accepted[0][0] != shard
                    or session.accepted_create(accepted[0][1])
                    != (create.intent, receipt)
                ):
                    raise IntegrityError(
                        "Anthropic fixture waiter requires the original accepted job"
                    )
                outcome = await session.wait_collect(None, False)
                if (
                    outcome == "ok"
                    and detail(
                        session.repository, run_id, manifest.batch_shard_count
                    ).recovery_required
                ):
                    outcome = "partial"
                if (
                    study is not None
                    and study.policy is not None
                    and outcome != "partial"
                ):
                    session.finish()
                return BoundBatchOutcome(
                    outcome, session.selection_pending, session.collection_budget_unfit
                )
            except BatchEvidenceWithheld:
                return BoundBatchOutcome("partial")
            except asyncio.CancelledError as error:
                if waiting:
                    budget.latch_wait_cancellation(error)
                elif budget.external_cancelled():
                    session.stop(remote=False)
                raise
            finally:
                await _close_fixture_adapter(session)
    except (BudgetExhausted, TimeoutError):
        if budget.scheduled is not None:
            budget.scheduled.interrupted = True
        return BoundBatchOutcome("partial")
    finally:
        if ownership is not None:
            ownership.release()
