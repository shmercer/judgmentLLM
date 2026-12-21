"""Receipt-only recovery and single-File settlement for Gemini Batch."""

from __future__ import annotations

import asyncio
import hmac
import os
import re
import secrets
import stat
import sys
from collections.abc import Iterator, Mapping
from contextlib import ExitStack
from itertools import chain
from pathlib import Path
from tempfile import TemporaryFile
from typing import Literal, TypeVar, cast
from uuid import uuid4

from judgmentllm._auth import _inspect_credentials  # pyright: ignore[reportPrivateUsage]
from judgmentllm._gemini_batch_wire import (
    MEDIA_LIMIT,
    BatchWireCleanupError,
    BatchWireError,
    BatchWirePending,
    FileWire,
    acknowledged_resource,
    checked_file,
    checked_generated_file,
    checked_job,
)
from judgmentllm.batch_models import (
    BatchCursorV1,
    BatchMemberReceiptV1,
    BatchMemberV1,
    BatchOperationIntentV1,
    BatchOperationReceiptV1,
    BatchShardV1,
    BatchStatusEvidenceV1,
    GeminiStudyOriginalJobV1,
    OpenAIBatchCollectionV1,
    operation_receipt_model,
    shard_model,
)
from judgmentllm.config import RunSpecification, RunSpecV3
from judgmentllm.evidence._base import EvidenceModel
from judgmentllm.execution._gemini_batch_file import (
    DEVELOPER_FILE_RECORD_LIMIT,
    DeveloperFileScan,
    StagedFrame,
    StreamedFile,
)
from judgmentllm.execution.native_batch import (
    BatchSession,
    BudgetExhausted,
    Fault,
    GeminiInvocationBudget,
    original_operation_id,
)
from judgmentllm.gemini_batch_models import (
    CONFIGURED_DEVELOPER_ROUTE,
    EOF_MODELS,
    FILE_MODELS,
    GEMINI_BATCH_CREDENTIAL_SELECTOR,
    FailureCode,
    GeminiBatchAdmissionV1,
    GeminiBatchCarrierV1,
    GeminiBatchCreateReceiptV1,
    GeminiBatchCredentialBindingV1,
    GeminiBatchEOFV1,
    GeminiBatchFailureV1,
    GeminiBatchFileV1,
    GeminiBatchHTTPV1,
    GeminiBatchInputV1,
    GeminiBatchJobV1,
    GeminiBatchKeyringGrantV1,
    GeminiBatchKeyringItemV1,
    GeminiBatchRowV1,
    GeminiBatchSelectionV1,
    GeminiCredentialSource,
    GeminiFileVersion,
    GeminiStudyBatchCreateReceiptV1,
    GeminiStudyBatchInputV1,
    GeminiStudyBatchJobV1,
    ScreenedBatchRow,
    first_result_positions,
)
from judgmentllm.gemini_batch_transport import has_study_controls
from judgmentllm.gemini_transport import model_path
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import (
    ArtifactIdentity,
    IntegrityError,
    SubmissionRecord,
)
from judgmentllm.persistence.native_batch import (
    fact,
    latest,
    put,
    read_reference,
    rows,
    stopped,
)
from judgmentllm.persistence.repository import Repository
from judgmentllm.preparation import open_prepared_run
from judgmentllm.preparation.batch import (
    members_for,
    owned_gemini_input,
    verified_gemini_study_members,
)
from judgmentllm.preparation.manifest import (
    ExecutableRunManifestV16,
    ExecutableRunManifestV17,
    ExecutableRunManifestV20,
    ExecutableRunManifestV21,
)
from judgmentllm.providers.batch_protocol import BatchAdapter, BatchUpload
from judgmentllm.providers.gemini_batch import (
    FIXTURE_KEY,
    MAX_RESPONSE_ADVANCES,
    MAX_STREAM_RESPONSE_ADVANCES,
    GeminiBatchAdapter,
    create_body,
)
from judgmentllm.providers.gemini_batch_response import (
    screen_row,
)
from judgmentllm.transport import _contract  # pyright: ignore[reportPrivateUsage]

FILE = "gemini-file:"
EOF = "gemini-eof:"
ADMISSION = "gemini-admission:"
FAILURE = "gemini-failure:"
HTTP = "gemini-http:"
SOURCE = "gemini-source:"
SELECTION = "gemini-selection:"
_Record = TypeVar("_Record", bound=EvidenceModel)
CARRIER = "gemini-carrier"
_MEDIA_STALL_LIMIT = 3
_KEYRING_GRANT = "batch/gemini-keyring-grant.json"
_CONFIGURED_BINDING = "batch/gemini-configured-credential.json"


def configured_credential_binding(
    run_id: str,
    seal: str,
    service_id: str,
    source: GeminiCredentialSource,
    key: str,
    prior: GeminiBatchCredentialBindingV1 | None,
) -> GeminiBatchCredentialBindingV1:
    scope = semantic_digest(
        "gemini-batch-configured-credential-scope-v1",
        [run_id, seal, CONFIGURED_DEVELOPER_ROUTE, service_id, source],
    )
    nonce = prior.nonce if prior is not None else secrets.token_hex(32)
    mac = hmac.digest(
        key.encode("ascii"), canonical_bytes([scope, nonce]), "sha256"
    ).hex()
    if prior is None:
        return GeminiBatchCredentialBindingV1(
            scope_sha256=scope, nonce=nonce, key_mac=mac
        )
    if prior.scope_sha256 != scope or not hmac.compare_digest(prior.key_mac, mac):
        raise LifecycleError(
            "validation",
            "Configured Gemini credential differs from the original submission",
        )
    return prior


def reject_unbound_developer_scope(store: ArtifactStore) -> None:
    if store.reference_path("batch/gemini-developer-scope.json").exists():
        raise IntegrityError(
            "Legacy Gemini Developer scope lacks owned carrier evidence"
        )


STUDY_JOB_PAGE_SIZE = 128


def study_original_jobs(
    repository: Repository,
    manifest: ExecutableRunManifestV20 | ExecutableRunManifestV21,
    offset: int,
) -> tuple[GeminiStudyOriginalJobV1, ...]:
    from judgmentllm.execution._gemini_study_file import (
        MEDIA,
        GeminiStudyCursorV1,
        GeminiStudyMediaV1,
    )
    from judgmentllm.execution._vertex_batch_results import SOURCE as VERTEX_SOURCE
    from judgmentllm.vertex_batch_models import VertexBatchStatusV1, vertex_job_state

    run_id = manifest.run_id
    vertex = isinstance(manifest, ExecutableRunManifestV21)
    status_model = VertexBatchStatusV1 if vertex else GeminiStudyBatchJobV1
    cursor_model = BatchCursorV1 if vertex else GeminiStudyCursorV1
    source_prefix = VERTEX_SOURCE if vertex else SOURCE
    output: list[GeminiStudyOriginalJobV1] = []
    for shard in rows(
        repository,
        "batch_preparations",
        run_id,
        shard_model(manifest.batch_context),
        after=offset - 1,
        through=min(offset + STUDY_JOB_PAGE_SIZE, manifest.batch_shard_count) - 1,
    ):
        operation = repository.connection.execute(
            "SELECT kind,instance_id FROM batch_operations "
            "WHERE run_id=? AND shard_id=? ORDER BY CASE kind WHEN 'create' THEN 0 ELSE 1 END LIMIT 1",
            (run_id, shard.shard_id),
        ).fetchone()
        state = "pending"
        provider_state = None
        submission_id = None
        if operation is not None:
            submission_id = operation["instance_id"]
            receipt_model = operation_receipt_model(
                manifest.batch_context, operation["kind"]
            )
            receipt = latest(
                repository, run_id, "operation", submission_id, receipt_model
            )
            if receipt is None:
                state = "unresolved"
            elif operation["kind"] == "upload":
                submission_id = None
                state = "admitted"
            else:
                status = latest(
                    repository, run_id, "status", submission_id, status_model
                )
                cursor = latest(
                    repository,
                    run_id,
                    "cursor",
                    source_prefix + submission_id,
                    cursor_model,
                )
                if isinstance(status, VertexBatchStatusV1):
                    provider_state = status.job.state
                    terminal_state = vertex_job_state(status.job)
                else:
                    terminal_state = status.state if status is not None else None
                if terminal_state in ("failed", "cancelled"):
                    state = terminal_state
                elif (
                    terminal_state == "completed"
                    and isinstance(status, VertexBatchStatusV1)
                    and status.job.output_sha256 is None
                ):
                    state = "withheld"
                elif cursor is not None and cursor.exhausted:
                    proof = (
                        latest(
                            repository,
                            run_id,
                            "cursor",
                            MEDIA + submission_id,
                            GeminiStudyMediaV1,
                        )
                        if not vertex
                        else None
                    )
                    state = (
                        "withheld"
                        if cursor.position != shard.member_count
                        or (proof is not None and proof.incomplete)
                        else "completed"
                    )
                else:
                    state = "submitted"
        output.append(
            GeminiStudyOriginalJobV1.model_validate(
                dict(
                    ordinal=shard.ordinal,
                    shard_id=shard.shard_id,
                    member_count=shard.member_count,
                    input_bytes=shard.input.byte_length,
                    state=state,
                    provider_state=provider_state,
                    submission_id=submission_id,
                )
            )
        )
    return tuple(output)


def collection_summary(
    repository: Repository,
    run_id: str,
    *,
    file_version: GeminiFileVersion = 1,
    study: bool = False,
) -> OpenAIBatchCollectionV1:
    failures = repository.connection.execute(
        "SELECT DISTINCT json_extract(record_json,'$.code') FROM batch_facts "
        "WHERE run_id=? AND kind='cursor' AND entity_id LIKE 'gemini-failure:%' "
        "AND (?=0 OR json_extract(record_json,'$.code') IS NOT 'collection_no_progress')",
        (run_id, file_version == 3),
    ).fetchall()
    failed, pending = repository.connection.execute(
        "SELECT coalesce(sum(failed),0),coalesce(sum(NOT failed AND NOT settled),0) FROM ("
        "SELECT EXISTS(SELECT 1 FROM batch_facts f WHERE f.run_id=s.run_id "
        "AND f.kind='cursor' AND f.entity_id='gemini-failure:'||s.submission_id "
        "AND (?=0 OR json_extract(f.record_json,'$.code') IS NOT 'collection_no_progress')) failed, "
        "(EXISTS(SELECT 1 FROM batch_facts f WHERE f.run_id=s.run_id AND f.kind='status' "
        "AND f.entity_id=s.submission_id AND json_extract(f.record_json,'$.state') "
        "IN ('failed','cancelled')) OR EXISTS(SELECT 1 FROM batch_facts f "
        "WHERE f.run_id=s.run_id AND f.kind='cursor' "
        "AND f.entity_id='gemini-source:'||s.submission_id "
        "AND json_extract(f.record_json,'$.exhausted')=1)) settled "
        "FROM submissions s WHERE s.run_id=? AND s.batch_uid IS NOT NULL "
        "AND s.certainty='accepted')",
        (file_version == 3, run_id),
    ).fetchone()
    codes = {row[0] for row in failures}
    if study:
        if (
            repository.connection.execute(
                "SELECT 1 FROM batch_facts WHERE run_id=? AND kind='cursor' "
                "AND entity_id LIKE 'gemini-study-media:%' "
                "AND json_extract(record_json,'$.incomplete')=1 LIMIT 1",
                (run_id,),
            ).fetchone()
            is not None
        ):
            codes.add("row_incomplete_source")
        if (
            repository.connection.execute(
                "SELECT 1 FROM batch_facts WHERE run_id=? AND kind='cursor' "
                "AND entity_id LIKE 'gemini-study-media:%' LIMIT 1",
                (run_id,),
            ).fetchone()
            is not None
        ):
            codes.update(_result_codes(repository, run_id))
        return OpenAIBatchCollectionV1(
            failed_sources=failed, pending_sources=pending, codes=tuple(sorted(codes))
        )
    if file_version == 3 and pending and not stopped(repository, run_id):
        (identity,) = repository.connection.execute(
            "SELECT submission_id FROM submissions WHERE run_id=? "
            "AND batch_uid IS NOT NULL AND certainty='accepted'",
            (run_id,),
        ).fetchone()
        admission = latest(
            repository, run_id, "cursor", ADMISSION + identity, GeminiBatchAdmissionV1
        )
        if admission is not None and admission.stalls == _MEDIA_STALL_LIMIT:
            cursor = latest(
                repository, run_id, "cursor", SOURCE + identity, BatchCursorV1
            )
            proof = latest(
                repository, run_id, "cursor", EOF + identity, EOF_MODELS[file_version]
            )
            if _stalls_at(admission, cursor, proof) == _MEDIA_STALL_LIMIT:
                codes.add("collection_retry_download_required")
    scans = repository.connection.execute(
        "SELECT record_json FROM batch_facts WHERE run_id=? AND kind='cursor' "
        "AND entity_id LIKE 'gemini-eof:%' AND json_type(record_json,'$.scan')='object'",
        (run_id,),
    )
    has_scan = False
    for (raw,) in scans:
        proof = EOF_MODELS[file_version].model_validate_json(raw)
        scan = proof.scan
        assert scan is not None
        has_scan = True
        codes.update(
            code
            for code, present in (
                ("file_size_omitted", proof.binding.size is None),
                ("file_digest_omitted", not scan.provider_checksum_verified),
                ("row_malformed", scan.malformed_rows),
                ("row_missing_key", scan.missing_key_rows),
                ("row_unknown_key", scan.unknown_key_rows),
                ("row_withheld", scan.withheld_rows),
                ("row_invalid_envelope", scan.invalid_keys),
                ("row_conflicting_key", scan.conflicting_keys),
                ("row_missing_member", scan.missing_keys),
            )
            if present
        )
    if has_scan:
        codes.update(_result_codes(repository, run_id))
    return OpenAIBatchCollectionV1(
        failed_sources=failed,
        pending_sources=pending,
        codes=tuple(sorted(codes)),
    )


def _result_codes(repository: Repository, run_id: str) -> set[str]:
    return {
        row[0]
        for row in repository.connection.execute(
            "SELECT DISTINCT CASE WHEN status='invalid' THEN 'row_invalid_output' "
            "ELSE 'row_provider_error' END FROM results WHERE run_id=? AND "
            "(status='invalid' OR json_extract(record_json,'$.error_kind')='provider_error')",
            (run_id,),
        )
    }


def _stalls_at(
    admission: GeminiBatchAdmissionV1,
    cursor: BatchCursorV1 | None,
    proof: GeminiBatchEOFV1 | None,
) -> int:
    frontier = cursor.position if cursor else 0
    if admission.frontier > frontier or admission.had_eof and proof is None:
        raise IntegrityError("Gemini Batch admission differs from its source")
    progressed = (
        frontier > admission.frontier or proof is not None and not admission.had_eof
    )
    return 0 if progressed else admission.stalls


def file_binding(
    status: GeminiBatchJobV1,
    receipt: GeminiBatchCreateReceiptV1,
    size: int | None,
    *,
    file_version: GeminiFileVersion = 1,
) -> GeminiBatchFileV1:
    created = bytes_digest(canonical_bytes(receipt))
    job = bytes_digest(canonical_bytes(status))
    return FILE_MODELS[file_version].model_validate(
        dict(
            submission_id=status.submission_id,
            create_sha256=created,
            status_sha256=job,
            source_id=semantic_digest("gemini-batch-source-v1", [created, job, size]),
            name=status.output_file,
            size=size,
        )
    )


def cursor_for(proof: GeminiBatchEOFV1, run_id: str, position: int) -> BatchCursorV1:
    binding = proof.binding
    return BatchCursorV1(
        run_id=run_id,
        submission_id=binding.submission_id,
        source_id=binding.source_id,
        position=position,
        index_sha256=bytes_digest(canonical_bytes(proof)),
        prefix_sha256=semantic_digest(
            "gemini-batch-screened-prefix-v1",
            [binding.source_id, list(proof.rows[:position])],
        ),
        exhausted=position == len(proof.rows),
    )


def read_retained_member(
    store: ArtifactStore,
    identity: ArtifactIdentity,
    key: str,
    *,
    transport: GeminiBatchAdapter | None = None,
    fixture: bool = True,
    record_limit: int = MEDIA_LIMIT,
    native_comparative: bool = False,
) -> tuple[bytes, ScreenedBatchRow]:
    path = f"objects/{identity.sha256[:2]}/{identity.sha256}"
    if identity.relative_path != path or not 0 < identity.byte_length <= record_limit:
        raise IntegrityError("Gemini Batch retained member identity is invalid")
    try:
        with store.reference_path(path).open("rb") as stream:
            raw = stream.read(identity.byte_length + 1)
    except OSError:
        raise IntegrityError("Gemini Batch retained member is unreadable") from None
    if len(raw) != identity.byte_length:
        raise IntegrityError("Gemini Batch retained member length differs")
    screened = (
        screen_row(
            raw,
            {key},
            credential=FIXTURE_KEY if fixture else None,
            replay=True,
            record_limit=record_limit,
            native_comparative=native_comparative,
        )
        if transport is None
        else transport.screen_member(
            raw, {key}, replay=True, native_comparative=native_comparative
        )
    )
    if screened[3] != raw or bytes_digest(raw) != identity.sha256:
        raise IntegrityError("Gemini Batch retained member digest differs")
    return raw, screened


async def read_gemini_job(
    transport: GeminiBatchAdapter,
    model: type[GeminiBatchJobV1],
    receipt: GeminiBatchCreateReceiptV1,
) -> GeminiBatchJobV1:
    job, code = await transport.metadata(
        "job",
        receipt.instance_id,
        receipt.remote_id,
        lambda raw: checked_job(
            raw,
            expected_name=receipt.remote_id,
            expected_model=receipt.model,
            expected_input=receipt.input.file,
            count=receipt.member_count,
        ),
    )
    assert job.state is not None
    state = job.state.removeprefix("BATCH_STATE_").lower()
    normalized = {
        "pending": "running",
        "running": "running",
        "succeeded": "completed",
        "failed": "failed",
        "cancelled": "cancelled",
        "expired": "failed",
    }
    return model.model_validate(
        dict(
            submission_id=receipt.instance_id,
            remote_id=receipt.remote_id,
            model=receipt.model,
            input_file=receipt.input.file,
            member_count=receipt.member_count,
            state=normalized[state],
            provider_state=state,
            output_file=job.output_file,
            error_code=code,
        )
    )


class GeminiBatchSession(BatchSession):
    gemini_execution = True

    def __init__(
        self,
        run_id: str,
        root: Path,
        adapter: GeminiBatchAdapter,
        budget: GeminiInvocationBudget,
        fault: Fault | None,
        *,
        retry_download: bool = False,
    ):
        self.transport = adapter
        self.retry_download = retry_download
        self.io = budget
        self._carrier_sha256: str | None = None
        # This session uses only the common receipt and interpretation methods
        # from the base adapter. It owns its submission and collection protocols.
        super().__init__(run_id, root, cast(BatchAdapter, adapter), budget, fault)
        try:
            if (
                not isinstance(self.manifest, ExecutableRunManifestV16)
                or self.manifest.batch_context != adapter.context()
                or (
                    self.manifest.native_comparative
                    and adapter.route == "developer_live"
                )
                or (
                    self.manifest.expanded_file_route is not None
                    and adapter.route != self.manifest.expanded_file_route
                )
            ):
                raise IntegrityError("Gemini Batch adapter differs from the seal")
            self.study = isinstance(self.manifest, ExecutableRunManifestV20)
            self.file_version: GeminiFileVersion = self.manifest.gemini_file_version
            self._file_model = FILE_MODELS[self.file_version]
            self._eof_model = EOF_MODELS[self.file_version]
            self._job_model = GeminiStudyBatchJobV1 if self.study else GeminiBatchJobV1
            self.status_model = self._job_model
            self._create_model = (
                GeminiStudyBatchCreateReceiptV1
                if self.study
                else GeminiBatchCreateReceiptV1
            )
            self._input_model = (
                GeminiStudyBatchInputV1 if self.study else GeminiBatchInputV1
            )
            self.created_study_job = False
            self.model = model_path(adapter.context().model)
            self.native_comparative = self.manifest.native_comparative
            reject_unbound_developer_scope(self.store)
        except BaseException:
            self.close()
            raise
        self.selection_pending = False
        self.collection_budget_unfit = False
        self.invocation_id = uuid4().hex
        self._rotation_start: int | None = None
        self._selection_sequence = 0
        self._marked = False
        self._considered: set[str] = set()
        self._claimed: str | None = None
        self._media_admitted = False

    def _fact(
        self,
        entity: str,
        record: EvidenceModel,
        *,
        kind: str = "cursor",
        diagnostic: bool = False,
    ) -> str:
        return fact(
            self.repository,
            self.run_id,
            self.token,
            kind,
            entity,
            record,
            settle=None if diagnostic else self.io.read_ready,
        )

    def _diagnostic(self, record: GeminiBatchHTTPV1) -> str:
        if self._carrier_sha256 is None:
            raise IntegrityError("Gemini Batch carrier is unbound")
        record = record.model_copy(update={"carrier_sha256": self._carrier_sha256})
        digest = self._fact(
            HTTP + record.call_id + ":" + record.phase, record, diagnostic=True
        )
        if record.phase == "headers":
            self.checkpoint("after_gemini_batch_headers", record.scope_id)
        return digest

    def open_sources(
        self, spec: RunSpecification | None, use_frozen_snapshot: bool
    ) -> None:
        self.io.read_ready()
        self.prepared = open_prepared_run(
            self.run_id,
            store=self.root,
            spec=spec,
            use_frozen_snapshot=use_frozen_snapshot,
            _gemini_owner_token=self.token,
        )
        checked = self.prepared.spec
        if self.prepared.manifest != self.manifest or not isinstance(
            checked, RunSpecV3
        ):
            raise IntegrityError("Gemini Batch seal changed during reopen")
        if (
            self.transport.live
            and self.transport.route != CONFIGURED_DEVELOPER_ROUTE
            or isinstance(self.manifest, ExecutableRunManifestV17)
        ) and has_study_controls(checked):
            raise LifecycleError(
                "unsupported_capability",
                "Gemini Batch explicit thinking and separate explanation orders are offline only on this route",
            )
        self.io.read_ready()

    def bind_carrier(
        self,
        *,
        store_sha256: str | None = None,
        grant_sha256: str | None = None,
        credential_binding_sha256: str | None = None,
    ) -> None:
        current = self._carrier(store_sha256, grant_sha256, credential_binding_sha256)
        prior = self._load(CARRIER, GeminiBatchCarrierV1)
        if (
            prior is not None
            and prior != current
            or (
                prior is None
                and (
                    current.route != "fixture"
                    and self.repository.connection.execute(
                        "SELECT 1 FROM batch_operations WHERE run_id=? LIMIT 1",
                        (self.run_id,),
                    ).fetchone()
                    is not None
                )
            )
        ):
            raise IntegrityError("Gemini Batch carrier differs from the run")
        self._carrier_sha256 = (
            self._fact(CARRIER, current)
            if prior is None
            else bytes_digest(canonical_bytes(prior))
        )
        self.transport.bind(self.io, self._diagnostic, file_version=self.file_version)

    def _carrier(
        self,
        store_sha256: str | None,
        grant_sha256: str | None,
        credential_binding_sha256: str | None = None,
    ) -> GeminiBatchCarrierV1:
        return GeminiBatchCarrierV1(
            run_id=self.run_id,
            manifest_sha256=self.manifest_sha256,
            route=self.transport.route,
            carrier=(
                "configured_credential"
                if self.transport.route == CONFIGURED_DEVELOPER_ROUTE
                else "local_keyring"
                if self.transport.live
                else "synthetic_fixture"
            ),
            store_sha256=store_sha256,
            grant_sha256=grant_sha256,
            credential_binding_sha256=credential_binding_sha256,
        )

    def admit_configured(self, seal: str, *, submitting: bool) -> bool:
        """Bind the configured Developer key under the same owner as the wire intent."""
        prepared = self.prepared
        if (
            self.transport.route != CONFIGURED_DEVELOPER_ROUTE
            or seal != self.manifest_sha256
            or (not self.study and self.manifest.batch_shard_count != 1)
            or prepared is None
            or not isinstance(prepared.spec, RunSpecV3)
            or prepared.spec.prompt.structured_output != "native"
        ):
            raise LifecycleError(
                "unsupported_capability",
                "Gemini Developer Batch requires the exact native JSON Schema seal and one job",
            )
        if stopped(self.repository, self.run_id) and submitting:
            return False

        def check_owner() -> None:
            self.ownership._require_owner()  # pyright: ignore[reportPrivateUsage]
            self.repository.require_owner(self.run_id, self.token)
            self.io.read_ready()

        check_owner()
        anchors = self.repository.connection.execute(
            "SELECT receipt_sha256 FROM batch_facts WHERE run_id=? AND kind='cursor' "
            "AND entity_id=? LIMIT 2",
            (self.run_id, CARRIER),
        ).fetchall()
        prior = self._load(CARRIER, GeminiBatchCarrierV1)
        if (
            len(anchors) > 1
            or (prior is not None and prior.route != CONFIGURED_DEVELOPER_ROUTE)
            or self.store.reference_path(_KEYRING_GRANT).exists()
        ):
            raise IntegrityError("Gemini Batch credential carrier differs from the run")
        binding = read_reference(
            self.repository,
            self.run_id,
            _CONFIGURED_BINDING,
            GeminiBatchCredentialBindingV1,
            bounded_reads=True,
        )
        if prior is None:
            if (
                self.repository.connection.execute(
                    "SELECT 1 FROM batch_operations WHERE run_id=? LIMIT 1",
                    (self.run_id,),
                ).fetchone()
                is not None
            ):
                raise IntegrityError(
                    "Gemini Batch operation lacks its original credential binding"
                )
            if not submitting:
                raise LifecycleError(
                    "validation", "Gemini Developer Batch has no configured submission"
                )
        elif binding is None or prior.credential_binding_sha256 != bytes_digest(
            canonical_bytes(binding)
        ):
            raise IntegrityError(
                "Gemini Batch original credential binding is unavailable"
            )

        source, key = self._configured_key()
        current = configured_credential_binding(
            self.run_id, seal, self.transport.identity, source, key, binding
        )
        if binding is None:
            check_owner()
            put(self.repository, self.run_id, current, reference=_CONFIGURED_BINDING)
        self.bind_carrier(
            credential_binding_sha256=bytes_digest(canonical_bytes(current))
        )

        def check_credential() -> None:
            check_owner()
            current_source, current_key = self._configured_key()
            if current_source != source or not hmac.compare_digest(current_key, key):
                raise LifecycleError(
                    "validation",
                    "Configured Gemini credential differs from the original submission",
                )

        self.transport._bind_live_key(key, check_credential)  # pyright: ignore[reportPrivateUsage]
        return True

    @staticmethod
    def _configured_key() -> tuple[GeminiCredentialSource, str]:
        resolved = _inspect_credentials("gemini")
        if resolved.status == "configured" and resolved.source in (
            "GOOGLE_API_KEY",
            "GEMINI_API_KEY",
        ):
            key = resolved._api_key()  # pyright: ignore[reportPrivateUsage]
            if key.isascii() and key != FIXTURE_KEY:
                return resolved.source, key
        raise LifecycleError(
            "validation",
            "Configure a valid GOOGLE_API_KEY or GEMINI_API_KEY for Gemini Batch",
        )

    def _keyring_store_identity(self) -> str:
        try:
            root = self.root.lstat()
            registry = (self.root / "registry.sqlite3").lstat()
        except OSError:
            raise LifecycleError(
                "validation", "Gemini Batch keyring store is unavailable"
            ) from None
        if (
            not stat.S_ISDIR(root.st_mode)
            or not stat.S_ISREG(registry.st_mode)
            or root.st_uid != os.geteuid()
            or registry.st_uid != os.geteuid()
            or root.st_mode & 0o077
            or registry.st_mode & 0o022
            or registry.st_nlink != 1
        ):
            raise LifecycleError(
                "validation", "Gemini keyring Batch requires a private owner-only store"
            )
        return semantic_digest(
            "gemini-batch-keyring-store-v1",
            [
                str(self.root),
                root.st_dev,
                root.st_ino,
                registry.st_dev,
                registry.st_ino,
            ],
        )

    async def admit_keyring(
        self, seal: str, *, submitting: bool, approval_selector: str | None = None
    ) -> bool:
        if (
            type(self.transport) is not GeminiBatchAdapter
            or self.transport.route != "developer_live"
            or sys.platform != "linux"
            or seal != self.manifest_sha256
            or self.manifest.batch_shard_count != 1
            or "GOOGLE_API_KEY" in os.environ
            or "GEMINI_API_KEY" in os.environ
        ):
            raise LifecycleError(
                "validation",
                "Gemini keyring Batch requires Linux, the exact seal, one shard and no ambient Gemini key",
            )
        store_identity = self._keyring_store_identity()

        def require_owner() -> None:
            self.ownership._require_owner()  # pyright: ignore[reportPrivateUsage]
            self.repository.require_owner(self.run_id, self.token)
            if self._keyring_store_identity() != store_identity:
                raise IntegrityError("Gemini Batch keyring store identity changed")

        def check_owner() -> None:
            require_owner()
            self.io.read_ready()

        check_owner()
        (shard,) = self._shards()
        upload, create = self._intent(shard, "upload"), self._intent(shard, "create")
        anchors = self.repository.connection.execute(
            "SELECT receipt_sha256 FROM batch_facts WHERE run_id=? AND kind='cursor' AND entity_id=? LIMIT 2",
            (self.run_id, CARRIER),
        ).fetchall()
        if len(anchors) > 1:
            raise IntegrityError("Gemini Batch has conflicting carrier anchors")
        prior = self._load(CARRIER, GeminiBatchCarrierV1)
        grant = read_reference(
            self.repository, self.run_id, _KEYRING_GRANT, GeminiBatchKeyringGrantV1
        )
        legacy_scope = semantic_digest(
            "gemini-batch-keyring-scope-v2",
            [self.run_id, seal, store_identity, self.transport.route],
        )
        unpinned_scope = semantic_digest(
            "gemini-batch-keyring-submit-v1",
            [legacy_scope, "submit", GEMINI_BATCH_CREDENTIAL_SELECTOR],
        )

        def submit_scope(item: GeminiBatchKeyringItemV1) -> str:
            return semantic_digest(
                "gemini-batch-keyring-submit-v2",
                [legacy_scope, "submit", GEMINI_BATCH_CREDENTIAL_SELECTOR, item],
            )

        def lookup_key(
            selected: GeminiBatchKeyringItemV1 | None,
        ) -> tuple[GeminiBatchKeyringItemV1, str]:
            check_owner()
            from judgmentllm._gemini_batch_keyring import (
                GeminiBatchKeyringError,
                _gemini_batch_key,  # pyright: ignore[reportPrivateUsage]
            )

            try:
                if self.io.scheduled is None:
                    item, key = _gemini_batch_key(selected)
                else:
                    item, key = _gemini_batch_key(
                        selected, timeout_seconds=self.io.remaining()
                    )
            except GeminiBatchKeyringError as error:
                if self.io.scheduled is not None:
                    self.io.read_ready()
                raise LifecycleError("validation", str(error)) from None
            check_owner()
            if not re.fullmatch(r"[A-Za-z0-9_.-]{20,512}", key) or key == FIXTURE_KEY:
                raise LifecycleError(
                    "validation", "Gemini keyring credential has invalid format"
                )
            if selected is not None and item != selected:
                raise IntegrityError(
                    "Gemini Batch keyring item differs from the original grant"
                )
            return item, key

        def key_mac(key: str, scope: str, nonce: str) -> str:
            return hmac.digest(
                key.encode("ascii"), canonical_bytes([scope, nonce]), "sha256"
            ).hex()

        if approval_selector is not None:
            if approval_selector != GEMINI_BATCH_CREDENTIAL_SELECTOR:
                raise LifecycleError(
                    "validation", "Gemini Batch approval requires provider=gemini"
                )
            if (
                prior is not None
                or grant is not None
                or stopped(self.repository, self.run_id)
                or self.repository.connection.execute(
                    "SELECT 1 FROM batch_operations WHERE run_id=? LIMIT 1",
                    (self.run_id,),
                ).fetchone()
                is not None
            ):
                raise LifecycleError(
                    "validation",
                    "Gemini Batch approval requires an active run with no prior grant or operation",
                )
            # The private nonce blinds the public ledger commitment to the grant.
            nonce = secrets.token_hex(32)
            item, key = lookup_key(None)
            scope = submit_scope(item)
            grant = GeminiBatchKeyringGrantV1(
                scope_sha256=scope,
                nonce=nonce,
                key_mac=key_mac(key, scope, nonce),
                item=item,
            )
            put(self.repository, self.run_id, grant, reference=_KEYRING_GRANT)
            carrier = self._carrier(
                store_identity, bytes_digest(canonical_bytes(grant))
            )
            self._fact(CARRIER, carrier)
            # Once committed, the durable pair determines success. A subsequent
            # deadline sample or unrelated status projection cannot undo it.
            require_owner()
            if (
                self._load(CARRIER, GeminiBatchCarrierV1) != carrier
                or read_reference(
                    self.repository,
                    self.run_id,
                    _KEYRING_GRANT,
                    GeminiBatchKeyringGrantV1,
                )
                != grant
            ):
                raise IntegrityError(
                    "Gemini Batch approval requires its committed grant and carrier"
                )
            return False
        if prior is None:
            if (
                submitting
                and grant is None
                and upload is None
                and create is None
                and stopped(self.repository, self.run_id)
            ):
                return False
            raise LifecycleError(
                "validation",
                "Gemini Batch requires original approval from the key-safe runner",
            )
        if grant is None or grant.scope_sha256 not in (
            (submit_scope(grant.item),)
            if grant.item is not None
            else (unpinned_scope, legacy_scope)
        ):
            raise LifecycleError(
                "validation", "Gemini Batch keyring grant differs from the owned scope"
            )
        commitment = bytes_digest(canonical_bytes(grant))
        if prior.grant_sha256 != commitment:
            raise LifecycleError(
                "validation",
                "Gemini Batch keyring grant differs from the original carrier",
            )
        self.bind_carrier(store_sha256=store_identity, grant_sha256=commitment)
        if self.io.scheduled is None or self.io.scheduled.scope is None:
            await self.recover_operations()
        self.freeze_wait_jobs()
        submission = self.accepted_submission(shard.shard_id)
        if submitting:
            if (
                # The durable upload intent consumes this approval, before any
                # wire call. Only this invocation may proceed to create.
                upload is not None
                or create is not None
                or grant.item is None
                or self.block_mutations
                or stopped(self.repository, self.run_id)
            ):
                return False
        elif submission is None:
            # An absent or ambiguous create acknowledgment grants no named reads.
            return False
        else:
            receipt = self._accepted(shard, submission)
            if (
                read_reference(
                    self.repository,
                    self.run_id,
                    self.receipt_reference(receipt.instance_id),
                    GeminiBatchCreateReceiptV1,
                )
                != receipt
            ):
                raise LifecycleError(
                    "validation",
                    "Gemini Batch requires its original named create receipt",
                )
        if grant.item is None:
            raise LifecycleError(
                "validation", "Gemini Batch original grant has no pinned keyring item"
            )
        _, key = lookup_key(grant.item)
        if not hmac.compare_digest(
            grant.key_mac, key_mac(key, grant.scope_sha256, grant.nonce)
        ):
            raise LifecycleError(
                "validation",
                "Gemini keyring credential differs from the original grant",
            )
        self.transport._bind_live_key(key, check_owner)  # pyright: ignore[reportPrivateUsage]
        if submission is not None:
            self._accepted(shard, submission)
        return True

    def _intent(self, shard: BatchShardV1, kind: str) -> BatchOperationIntentV1 | None:
        records = self.repository.connection.execute(
            "SELECT record_json,intent_sha256 FROM batch_operations "
            "WHERE run_id=? AND shard_id=? AND kind=? LIMIT 2",
            (self.run_id, shard.shard_id, kind),
        ).fetchall()
        if not records:
            return None
        record, digest = records[0]
        intent = BatchOperationIntentV1.model_validate_json(record)
        encoded = canonical_bytes(intent)
        logical, instance = original_operation_id(
            self.run_id, shard.shard_id, kind, intent.remote_id
        )
        if (
            len(records) != 1
            or digest != bytes_digest(encoded)
            or record.encode() != encoded
            or (intent.run_id, intent.shard_id, intent.kind, intent.sequence)
            != (self.run_id, shard.shard_id, kind, 1)
            or (intent.logical_id, intent.instance_id) != (logical, instance)
            or (intent.manifest_sha256, intent.service_id)
            != (self.manifest_sha256, self.transport.identity)
            or kind == "upload"
            and (
                intent.remote_id is not None
                or intent.payload_sha256 != shard.input.sha256
            )
            or kind == "create"
            and (
                intent.remote_id is None
                or intent.payload_sha256 != bytes_digest(create_body(intent.remote_id))
            )
            or self.store.read(self.repository.get_artifact(self.run_id, digest))
            != encoded
        ):
            raise IntegrityError(
                "Gemini Batch operation differs from its original intent"
            )
        return intent

    def _upload_binding(
        self,
        shard: BatchShardV1,
        intent: BatchOperationIntentV1,
        receipt: BatchOperationReceiptV1,
    ) -> GeminiBatchInputV1:
        return self._input_model.model_validate(
            dict(
                upload_intent=intent.instance_id,
                upload_receipt=bytes_digest(canonical_bytes(receipt)),
                file=receipt.remote_id,
                sha256=shard.input.sha256,
                size=shard.input.byte_length,
            )
        )

    def _check_create(
        self,
        shard: BatchShardV1,
        intent: BatchOperationIntentV1,
        receipt: BatchOperationReceiptV1,
    ) -> GeminiBatchCreateReceiptV1:
        upload = self._intent(shard, "upload")
        uploaded = self.operation_receipt(upload) if upload is not None else None
        if (
            not isinstance(receipt, GeminiBatchCreateReceiptV1)
            or upload is None
            or uploaded is None
            or self._load(upload.instance_id, BatchOperationReceiptV1, kind="operation")
            != uploaded
            or (receipt.input.file, receipt.model, receipt.member_count)
            != (intent.remote_id, self.model, shard.member_count)
            or receipt.carrier_sha256
            != (self._carrier_sha256 if self.transport.live else None)
            or receipt.input != self._upload_binding(shard, upload, uploaded)
        ):
            raise IntegrityError(
                "Gemini Batch create receipt lacks its original File binding"
            )
        other = self.repository.connection.execute(
            "SELECT 1 FROM submissions WHERE run_id=? AND remote_id=? "
            "AND certainty='accepted' AND submission_id<>?",
            (self.run_id, receipt.remote_id, intent.instance_id),
        ).fetchone()
        if other is not None:
            raise IntegrityError("Gemini Batch job belongs to another submission")
        return receipt

    def _shards(self) -> Iterator[BatchShardV1]:
        return rows(
            self.repository, "batch_preparations", self.run_id, self.shard_model
        )

    async def recover_operations(self) -> None:
        for shard in self._shards():
            for kind in ("upload", "create"):
                self.io.read_ready()
                intent = self._intent(shard, kind)
                if intent is None:
                    continue
                receipt = self.operation_receipt(intent)
                if receipt is None and self.io.waiting:
                    # Explicit resume owns receipt recovery even when its
                    # subsequent collection uses the waiter budget.
                    receipt = read_reference(
                        self.repository,
                        self.run_id,
                        self.receipt_reference(intent.instance_id),
                        self._create_model
                        if kind == "create"
                        else BatchOperationReceiptV1,
                    )
                if receipt is None:
                    self.block_mutations = True
                    continue
                if kind == "create":
                    create = self._check_create(shard, intent, receipt)
                    if self.transport.route == CONFIGURED_DEVELOPER_ROUTE:
                        self._require_named_create(create)
                projected = self.repository.connection.execute(
                    "SELECT 1 FROM batch_facts WHERE run_id=? AND kind='operation' AND entity_id=?",
                    (self.run_id, intent.instance_id),
                ).fetchone()
                if projected is None:
                    if self.study and kind == "create":
                        assert self.prepared is not None
                        verified_gemini_study_members(
                            self.prepared, shard, check=self.io.read_ready
                        )
                    self.io.physical_step()
                    self.io.read_ready()
                    self.accept_receipt(intent, receipt)

    def _initial_intent(
        self,
        shard: BatchShardV1,
        kind: Literal["upload", "create"],
        payload: bytes | BatchUpload,
        remote_id: str | None = None,
    ) -> BatchOperationIntentV1:
        self.io.remaining()
        if self._intent(shard, kind) is not None:
            raise IntegrityError("Gemini Batch cannot replay a registered mutation")
        logical, _ = original_operation_id(self.run_id, shard.shard_id, kind, remote_id)
        return self.register_intent(shard, kind, payload, remote_id, logical, 1, None)

    async def _send(
        self,
        shard: BatchShardV1,
        intent: BatchOperationIntentV1,
        payload: bytes | BatchUpload,
        binding: GeminiBatchInputV1 | None = None,
    ) -> BatchOperationReceiptV1:
        kept: tuple[BatchOperationReceiptV1, ArtifactIdentity] | None = None

        def guard() -> None:
            self.forward_guard(intent)
            if self._intent(shard, intent.kind) != intent:
                raise IntegrityError("Gemini Batch forward lacks its registered intent")

        def acknowledge(raw: bytes) -> None:
            nonlocal kept
            self.io.read_ready()
            self.repository.require_owner(self.run_id, self.token)
            name = (
                acknowledged_resource(
                    raw,
                    "files",
                    size=shard.input.byte_length,
                    digest=bytes.fromhex(shard.input.sha256),
                )
                if binding is None
                else acknowledged_resource(raw, "batches")
            )
            fields = dict(
                instance_id=intent.instance_id,
                intent_sha256=bytes_digest(canonical_bytes(intent)),
                outcome="accepted",
                remote_id=name,
            )
            if binding is None:
                receipt = BatchOperationReceiptV1.model_validate(fields)
            else:
                checked_job(
                    raw,
                    expected_name=name,
                    expected_model=self.model,
                    expected_input=binding.file,
                    count=shard.member_count,
                    acknowledgement=True,
                )
                receipt = self._check_create(
                    shard,
                    intent,
                    self._create_model.model_validate(
                        fields
                        | dict(
                            model=self.model,
                            input=binding,
                            member_count=shard.member_count,
                            carrier_sha256=self._carrier_sha256
                            if self.transport.live
                            else None,
                        )
                    ),
                )
            self.transport.decode_receipt(canonical_bytes(receipt), intent)
            self.io.read_ready()
            kept = receipt, self.publish_receipt(intent, receipt)

        if binding is None:
            await self.transport.upload(
                intent, payload, guard=guard, acknowledge=acknowledge
            )
        else:
            await self.transport.create(
                intent,
                self.model,
                binding.file,
                guard=guard,
                acknowledge=acknowledge,
            )
        if kept is None:
            raise IntegrityError("Gemini Batch forward returned without its receipt")
        self.project_receipt(intent, *kept)
        return kept[0]

    async def submit(self, *, retry_id: str | None = None) -> None:
        if self.block_mutations or stopped(self.repository, self.run_id):
            return
        prepared = self.prepared
        assert prepared is not None
        if self.study:
            from judgmentllm.execution._gemini_study_release import verified_release

            for shard, accepted in self.accepted_jobs():
                if not verified_release(
                    self, shard, accepted, self.wait_status(accepted), vertex=False
                ):
                    return
        manifest = self.manifest
        if isinstance(manifest, ExecutableRunManifestV20):
            from judgmentllm.execution._gemini_study_retry import dispatch_shards

            shards = dispatch_shards(self.repository, manifest, retry_id)
        else:
            if retry_id is not None:
                raise IntegrityError(
                    "Historical Gemini Batch does not accept study retry jobs"
                )
            shards = self._shards()
        for shard in shards:
            if self.accepted_submission(shard.shard_id) is not None:
                continue
            upload = self._intent(shard, "upload")
            if upload is None:
                members = (
                    verified_gemini_study_members(
                        prepared, shard, check=self.io.read_ready
                    )
                    if self.study
                    else members_for(prepared, shard.shard_id)
                )
                with owned_gemini_input(
                    prepared, shard, members, check=self.io.read_ready
                ) as payload:
                    if self.transport.live:
                        self.transport._prepare_upload()  # pyright: ignore[reportPrivateUsage]
                    upload = self._initial_intent(shard, "upload", payload)
                    uploaded = await self._send(shard, upload, payload)
            else:
                uploaded = self.operation_receipt(upload)
                if uploaded is None:
                    return
                if self.study:
                    verified_gemini_study_members(
                        prepared, shard, check=self.io.read_ready
                    )
            binding = self._upload_binding(shard, upload, uploaded)
            await self.transport.metadata(
                "input",
                upload.instance_id,
                binding.file,
                lambda raw, binding=binding: checked_file(
                    raw,
                    name=binding.file,
                    source="UPLOADED",
                    size=binding.size,
                    digest=bytes.fromhex(binding.sha256),
                ),
            )
            body = create_body(binding.file)
            intent = self._initial_intent(shard, "create", body, binding.file)
            await self._send(shard, intent, body, binding)
            if self.study:
                self.created_study_job = True
                return

    def _accepted(
        self, shard: BatchShardV1, submission: SubmissionRecord
    ) -> GeminiBatchCreateReceiptV1:
        intent, receipt = super().accepted_create(submission)
        if (
            self._intent(shard, "create") != intent
            or submission.payload_sha256 != intent.payload_sha256
            or self._load(intent.instance_id, self._create_model, kind="operation")
            != receipt
        ):
            raise IntegrityError(
                "Gemini Batch job differs from its original submission"
            )
        original = self._check_create(shard, intent, receipt)
        if self.transport.route == CONFIGURED_DEVELOPER_ROUTE:
            self._require_named_create(original)
        return original

    def _require_named_create(self, receipt: GeminiBatchCreateReceiptV1) -> None:
        if (
            read_reference(
                self.repository,
                self.run_id,
                self.receipt_reference(receipt.instance_id),
                self._create_model,
                bounded_reads=True,
            )
            != receipt
        ):
            raise IntegrityError("Gemini Batch lacks its original named create receipt")

    @staticmethod
    def _check_status(
        status: BatchStatusEvidenceV1, receipt: GeminiBatchCreateReceiptV1
    ) -> GeminiBatchJobV1:
        if not isinstance(status, GeminiBatchJobV1) or (
            status.submission_id,
            status.remote_id,
            status.model,
            status.input_file,
            status.member_count,
        ) != (
            receipt.instance_id,
            receipt.remote_id,
            receipt.model,
            receipt.input.file,
            receipt.member_count,
        ):
            raise IntegrityError(
                "Gemini Batch status differs from the accepted receipt"
            )
        return status

    def _load(
        self, entity: str, model: type[_Record], *, kind: str = "cursor"
    ) -> _Record | None:
        return latest(
            self.repository, self.run_id, kind, entity, model, require_retained=True
        )

    async def _read_job(self, receipt: GeminiBatchCreateReceiptV1) -> GeminiBatchJobV1:
        return await read_gemini_job(self.transport, self._job_model, receipt)

    def _fail(self, submission_id: str, code: FailureCode) -> None:
        self._fact(
            FAILURE + submission_id,
            GeminiBatchFailureV1(submission_id=submission_id, code=code),
        )

    async def poll_job(self, shard: BatchShardV1, submission: SubmissionRecord) -> bool:
        identity = submission.submission_id
        if self._load(FAILURE + identity, GeminiBatchFailureV1) is not None:
            return True
        receipt = self._accepted(shard, submission)
        previous = self.wait_status(submission)
        if previous is not None:
            self._check_status(previous, receipt)
        try:
            status = await self._read_job(receipt)
            if (
                previous is not None
                and previous.state != "running"
                and previous != status
            ):
                raise BatchWireError("Gemini Batch terminal evidence changed")
            self.io.read_ready()
        except BatchWirePending:
            self.selection_pending = True
            if self.io.scheduled is not None:
                self.io.scheduled.interrupted = True
            return False
        except BatchWireCleanupError:
            raise
        except BatchWireError:
            self._fail(identity, "source_integrity")
            return True
        self._fact(identity, status, kind="status")
        return status.state != "running" and (
            previous is None or previous.state == "running"
        )

    def _retained_source(
        self,
        status: GeminiBatchJobV1,
        receipt: GeminiBatchCreateReceiptV1,
    ) -> tuple[GeminiBatchFileV1 | None, GeminiBatchEOFV1 | None, BatchCursorV1 | None]:
        identity = status.submission_id
        binding = self._load(FILE + identity, self._file_model)
        proof = self._load(EOF + identity, self._eof_model)
        cursor = self._load(SOURCE + identity, BatchCursorV1)
        if (
            binding is not None
            and binding
            != file_binding(
                status, receipt, binding.size, file_version=self.file_version
            )
            or proof is not None
            and proof.binding != binding
            or cursor is not None
            and (
                proof is None
                or cursor.position > len(proof.rows)
                or cursor != cursor_for(proof, self.run_id, cursor.position)
            )
        ):
            raise IntegrityError(
                "Gemini Batch source evidence differs from its accepted File"
            )
        return binding, proof, cursor

    def _source_failed(self, identity: str) -> bool:
        failure = self._load(FAILURE + identity, GeminiBatchFailureV1)
        return failure is not None and (
            self.file_version != 3 or failure.code != "collection_no_progress"
        )

    def wait_sources(
        self,
        shard: BatchShardV1,
        submission: SubmissionRecord,
        status: BatchStatusEvidenceV1,
    ) -> Literal["ready", "pending", "settled", "failed"]:
        if self._source_failed(submission.submission_id):
            return "failed"
        receipt = self._accepted(shard, submission)
        verified = self._check_status(status, receipt)
        if verified.state != "completed":
            return "settled"
        if self.study:
            from judgmentllm.execution._gemini_study_file import GeminiStudyCursorV1

            progress = self._load(
                SOURCE + submission.submission_id, GeminiStudyCursorV1
            )
            return "settled" if progress is not None and progress.exhausted else "ready"
        _, proof, cursor = self._retained_source(verified, receipt)
        if cursor is not None and cursor.exhausted:
            return "settled"
        if (
            self.file_version == 3
            and not self.retry_download
            and self._stalls(submission.submission_id, cursor, proof)[1]
            == _MEDIA_STALL_LIMIT
        ):
            return "pending"
        return "ready"

    def wait_create_receipt(
        self, shard: BatchShardV1, submission: SubmissionRecord
    ) -> GeminiBatchCreateReceiptV1:
        return self._accepted(shard, submission)

    def _selection_start(self) -> int:
        if self._rotation_start is None:
            row = self.repository.connection.execute(
                "SELECT entity_id FROM batch_facts WHERE run_id=? AND kind='cursor' "
                "AND entity_id LIKE ? ORDER BY fact_seq DESC LIMIT 1",
                (self.run_id, SELECTION + "%"),
            ).fetchone()
            self._rotation_start = -1
            if row is not None:
                previous = self._load(row[0], GeminiBatchSelectionV1)
                assert previous is not None
                shard = self.repository.connection.execute(
                    "SELECT shard_id FROM batch_preparations WHERE run_id=? AND ordinal=?",
                    (self.run_id, previous.ordinal),
                ).fetchone()
                submission = self.accepted_submission(previous.shard_id)
                if (
                    row[0] != SELECTION + previous.invocation_id
                    or previous.manifest_sha256 != self.manifest_sha256
                    or not self.study
                    and previous.ordinal >= self.manifest.batch_shard_count
                    or shard is None
                    or shard[0] != previous.shard_id
                    or submission is None
                    or submission.submission_id != previous.submission_id
                ):
                    raise IntegrityError(
                        "Gemini Batch selection mark differs from its seal"
                    )
                self._rotation_start = previous.ordinal
                self._selection_sequence = previous.sequence
        return self._rotation_start

    def _candidates(self) -> Iterator[tuple[BatchShardV1, SubmissionRecord]]:
        start = self._selection_start()
        for after, through in ((start, None), (-1, start)):
            for shard in rows(
                self.repository,
                "batch_preparations",
                self.run_id,
                self.shard_model,
                accepted_only=True,
                after=after,
                through=through,
            ):
                self.io.read_ready()
                submission = self.accepted_submission(shard.shard_id)
                if (
                    submission is not None
                    and submission.submission_id not in self._considered
                    and self.includes_wait_job(submission.submission_id)
                ):
                    yield shard, submission

    def _mark_first(self, shard: BatchShardV1, submission: SubmissionRecord) -> None:
        if self._marked:
            return
        mark = GeminiBatchSelectionV1(
            invocation_id=self.invocation_id,
            sequence=self._selection_sequence + 1,
            manifest_sha256=self.manifest_sha256,
            ordinal=shard.ordinal,
            shard_id=shard.shard_id,
            submission_id=submission.submission_id,
        )
        entity = SELECTION + mark.invocation_id
        self.checkpoint("before_gemini_batch_selection", submission.submission_id)
        with self.repository.execution_transaction(self.run_id, self.token):
            if self._load(entity, GeminiBatchSelectionV1) is not None:
                raise IntegrityError(
                    "Gemini Batch invocation already has a selection mark"
                )
            self._fact(entity, mark)
        self._marked = True
        self.checkpoint("after_gemini_batch_selection", submission.submission_id)

    def _claim(self, submission_id: str) -> None:
        self.io.read_ready()
        if self._claimed not in (None, submission_id):
            raise IntegrityError(
                "Gemini Batch invocation already claimed another source"
            )
        self._claimed = submission_id

    async def collect_ready(self) -> bool:
        for shard, submission in self._candidates():
            status = self.wait_status(submission)
            if (
                self.io.scheduled is not None
                and status is not None
                and status.state in ("failed", "cancelled")
            ):
                self.io.scheduled.interrupted = True
            if (
                isinstance(status, GeminiBatchJobV1)
                and self.wait_sources(shard, submission, status) == "ready"
            ):
                self._considered.add(submission.submission_id)
                self._mark_first(shard, submission)
                try:
                    await self._collect(shard, submission, status)
                except BatchWirePending:
                    self.selection_pending = True
                    if self.io.scheduled is not None:
                        self.io.scheduled.interrupted = True
                except BatchWireCleanupError:
                    raise
                except BatchWireError:
                    self._fail(submission.submission_id, "source_integrity")
                if self._claimed is not None:
                    return True
        return False

    def _pending_jobs(self) -> Iterator[tuple[BatchShardV1, SubmissionRecord]]:
        for shard, submission in self.accepted_jobs():
            self.io.read_ready()
            status = self.wait_status(submission)
            if (status is None or status.state == "running") and self._load(
                FAILURE + submission.submission_id, GeminiBatchFailureV1
            ) is None:
                yield shard, submission

    def _has_wait_work(self) -> bool:
        for shard, submission in self.accepted_jobs():
            self.io.read_ready()
            status = self.wait_status(submission)
            if status is None or status.state == "running":
                if (
                    self._load(FAILURE + submission.submission_id, GeminiBatchFailureV1)
                    is None
                ):
                    return True
            elif self.wait_sources(shard, submission, status) == "ready":
                return True
        return False

    async def collect_pending(self) -> None:
        """Check ready work before bounded polling of already accepted jobs."""
        terminal = False
        round_number = 0
        while True:
            collected = await self.collect_ready()
            if collected or terminal or round_number == self.io.options.max_polls:
                if self.io.scheduled is not None:
                    self.io.scheduled.pending = (
                        not self.io.scheduled.interrupted and self._has_wait_work()
                    )
                return
            if self.io.scheduled is not None and self.io.scheduled.interrupted:
                return
            jobs = self._pending_jobs()
            first = next(jobs, None)
            if first is None:
                return
            if round_number:
                await self.io.call(
                    lambda: asyncio.sleep(self.io.options.poll_interval_seconds)
                )
            for shard, submission in chain((first,), jobs):
                terminal = await self.poll_job(shard, submission)
                if terminal or (
                    self.io.scheduled is not None and self.io.scheduled.interrupted
                ):
                    break
            round_number += 1

    def _stalls(
        self,
        identity: str,
        cursor: BatchCursorV1 | None,
        proof: GeminiBatchEOFV1 | None,
    ) -> tuple[GeminiBatchAdmissionV1 | None, int]:
        last = self._load(ADMISSION + identity, GeminiBatchAdmissionV1)
        if last is None:
            return None, 0
        binding = self._load(FILE + identity, self._file_model)
        if binding is None or last.source_id != binding.source_id:
            raise IntegrityError("Gemini Batch admission differs from its source")
        return last, _stalls_at(last, cursor, proof)

    async def _collect(
        self,
        shard: BatchShardV1,
        submission: SubmissionRecord,
        status: GeminiBatchJobV1,
    ) -> None:
        if self.study:
            from judgmentllm.execution._gemini_study_file import collect_study_file

            await collect_study_file(self, shard, submission, status)
            return
        prepared = self.prepared
        assert prepared is not None and status.output_file is not None
        identity = submission.submission_id
        receipt = self._accepted(shard, submission)
        binding, proof, cursor = self._retained_source(status, receipt)
        members = {m.member_key: m for m in members_for(prepared, shard.shard_id)}
        position = cursor.position if cursor is not None else 0
        if proof is not None and self.manifest.capture == "full":
            if not proof.rows:
                self._cursor(proof, 0)
                return
            position = self._repair_members(submission, proof, members, position)
            if (
                position == len(proof.rows)
                or self.io.result_rows == self.io.options.max_result_rows
            ):
                return
            cursor = self._load(SOURCE + identity, BatchCursorV1)
        last, stalls = self._stalls(identity, cursor, proof)
        retry_of = None
        if stalls == _MEDIA_STALL_LIMIT:
            if self.file_version != 3:
                self._fail(identity, "collection_no_progress")
                return
            if not self.retry_download:
                return
            assert last is not None
            retry_of = bytes_digest(canonical_bytes(last))

        if await self._read_job(receipt) != status:
            raise BatchWireError("Gemini Batch job binding changed")
        output_file = status.output_file
        developer = self.transport.developer_wire

        def project_file(raw: bytes) -> FileWire:
            if developer:
                return checked_generated_file(
                    raw, output_file, max_source_bytes=self.transport.max_source_bytes
                )
            return checked_file(raw, name=output_file, source="GENERATED")

        file = await self.transport.metadata(
            "file", identity, output_file, project_file
        )
        # A provider checksum is an in-memory transfer check until the original
        # is independently eligible. It is not part of the durable File identity.
        observed = file_binding(
            status, receipt, file.size, file_version=self.file_version
        )
        if binding is not None and binding != observed:
            raise BatchWireError("Gemini Batch File binding changed")
        self.io.read_ready()
        self._fact(FILE + identity, observed)
        control_bytes = self.transport.context().max_control_bytes

        def admit() -> None:
            scan_steps = (
                DEVELOPER_FILE_RECORD_LIMIT if developer else 2 * shard.member_count
            )
            media_steps = (
                MAX_STREAM_RESPONSE_ADVANCES
                if self.file_version == 3
                else MAX_RESPONSE_ADVANCES
            )
            needed = (
                2 * (1 + MAX_RESPONSE_ADVANCES) + (1 + media_steps) + 1 + scan_steps + 1
            )
            if self.file_version == 3:
                needed += min(
                    shard.member_count,
                    self.io.options.max_result_rows - self.io.result_rows,
                )
            if (
                self.io.options.max_io_steps - self.io.steps < needed
                or self.io.byte_limit - self.io.bytes
                < reserved_bytes + 2 * control_bytes
            ):
                self.collection_budget_unfit = True
                raise BatchWirePending("Gemini Batch media reserve does not fit")
            if self._media_admitted:
                raise IntegrityError("Gemini Batch invocation already admitted media")
            self._claim(identity)
            self._fact(
                ADMISSION + identity,
                GeminiBatchAdmissionV1(
                    source_id=observed.source_id,
                    sequence=last.sequence + 1 if last else 1,
                    frontier=position,
                    had_eof=proof is not None,
                    stalls=min(stalls + 1, _MEDIA_STALL_LIMIT),
                    retry_of=retry_of,
                ),
            )
            self._media_admitted = True
            self.checkpoint("after_gemini_batch_media_admission", identity)

        reserved_bytes = (
            observed.size
            if observed.size is not None
            else self.transport.max_source_bytes
        )
        committed_rows = (
            {row.key: row.screened_sha256 for row in proof.rows}
            if proof is not None and self.native_comparative
            else None
        )
        try:
            with ExitStack() as scratch:
                spool = None
                scanner: DeveloperFileScan[StagedFrame] | None = None
                if self.file_version == 3:
                    spool = StreamedFile(
                        scratch.enter_context(TemporaryFile("w+b", buffering=0)),
                        self.transport,
                        diagnostics=self.manifest.capture == "full",
                    )
                    scanner = DeveloperFileScan(
                        self.transport,
                        self.io,
                        members.keys(),
                        version=self.file_version,
                        native_comparative=self.native_comparative,
                        committed_rows=committed_rows,
                        stage=spool.stage,
                    )

                def consume(chunk: bytes) -> None:
                    assert spool is not None and scanner is not None
                    spool.receive(chunk, scanner.frame)

                raw = await self.transport.read(
                    "media",
                    identity,
                    observed.name,
                    size=observed.size,
                    provider_sha256=file.provider_sha256,
                    before=admit,
                    consume=consume if spool is not None else None,
                )
                if (
                    await self.transport.metadata(
                        "file", identity, observed.name, project_file
                    )
                    != file
                    or await self._read_job(receipt) != status
                ):
                    raise BatchWireError(
                        "Gemini Batch File or job confirmation changed"
                    )

                frames: list[StagedFrame] = []
                screened: list[tuple[bytes, ScreenedBatchRow]] = []
                if spool is not None and scanner is not None:
                    spool.finish(scanner.frame)
                    frames, candidate = scanner.finish(
                        observed,
                        spool.length,
                        spool.digest.hexdigest(),
                        checksum_verified=file.provider_sha256 is not None,
                    )
                elif developer:
                    screened, candidate = self._scan_developer_file(
                        raw,
                        observed,
                        members,
                        checksum_verified=file.provider_sha256 is not None,
                        committed_rows=committed_rows,
                    )
                else:
                    screened, candidate = self._screen_file(
                        raw, observed, members, committed_rows=committed_rows
                    )
                if proof is not None and proof != candidate:
                    raise BatchWireError("Gemini Batch screened source changed")
                self.io.read_ready()
                self._fact(EOF + identity, candidate)
                self.checkpoint("after_gemini_batch_eof", identity)
                if not candidate.rows:
                    self._cursor(candidate, 0)
                positions = first_result_positions(candidate)
                for index in range(position, len(candidate.rows)):
                    if self.io.result_rows == self.io.options.max_result_rows:
                        break
                    diagnostic = None
                    if spool is not None:
                        self.io.read_ready()
                        staged = frames[index]
                        line, projected = spool.read(
                            staged,
                            candidate.rows[index],
                            native_comparative=self.native_comparative,
                        )
                        diagnostic = staged.diagnostic
                    else:
                        line, projected = screened[index]
                    self._import_row(
                        submission,
                        candidate,
                        members,
                        index,
                        line,
                        projected,
                        first=positions[candidate.rows[index].key],
                        staged_diagnostic=diagnostic,
                    )
        except BudgetExhausted:
            if self.file_version == 3:
                self.collection_budget_unfit = True
            raise
        except BatchWirePending:
            if self._media_admitted and self.file_version != 3:
                self.io.read_ready()
                current = self._load(SOURCE + identity, BatchCursorV1)
                retained = self._load(EOF + identity, self._eof_model)
                if self._stalls(identity, current, retained)[1] == _MEDIA_STALL_LIMIT:
                    self._fail(identity, "collection_no_progress")
            raise

    def _screen_file(
        self,
        raw: bytes,
        binding: GeminiBatchFileV1,
        members: dict[str, BatchMemberV1],
        *,
        committed_rows: Mapping[str, str] | None,
    ) -> tuple[list[tuple[bytes, ScreenedBatchRow]], GeminiBatchEOFV1]:
        self.io.physical_step()
        lines = raw.removesuffix(b"\n").split(b"\n") if raw else []
        self.io.read_ready()
        if len(lines) > 2 * len(members):
            raise BatchWireError("Gemini Batch result has too many physical records")
        result: list[tuple[bytes, ScreenedBatchRow]] = []
        rows_proved: list[GeminiBatchRowV1] = []
        seen: dict[str, str] = {}
        for line in lines:
            self.io.physical_step()
            try:
                projected = self.transport.screen_member(
                    line,
                    members.keys(),
                    native_comparative=self.native_comparative,
                    committed_rows=committed_rows,
                )
            finally:
                self.io.read_ready()
            key, _, _, safe, exact = projected
            digest = bytes_digest(safe)
            if seen.setdefault(key, digest) != digest:
                raise BatchWireError(
                    "Gemini Batch result contains conflicting member records"
                )
            rows_proved.append(
                GeminiBatchRowV1(
                    key=key,
                    screened_sha256=digest,
                    original_sha256=bytes_digest(line) if exact else None,
                )
            )
            result.append((line, projected))
        return result, GeminiBatchEOFV1(binding=binding, rows=tuple(rows_proved))

    def _scan_developer_file(
        self,
        raw: bytes,
        binding: GeminiBatchFileV1,
        members: dict[str, BatchMemberV1],
        *,
        checksum_verified: bool,
        committed_rows: Mapping[str, str] | None,
    ) -> tuple[list[tuple[bytes, ScreenedBatchRow]], GeminiBatchEOFV1]:
        self.io.physical_step()
        lines = (
            raw.removesuffix(b"\n").split(b"\n", DEVELOPER_FILE_RECORD_LIMIT)
            if raw
            else []
        )
        if len(lines) > DEVELOPER_FILE_RECORD_LIMIT:
            raise BatchWireError("Gemini Batch result has too many physical records")
        scanner = DeveloperFileScan(
            self.transport,
            self.io,
            members.keys(),
            version=self.file_version,
            native_comparative=self.native_comparative,
            committed_rows=committed_rows,
            stage=lambda line, projected: (line, projected),
        )
        for line in lines:
            scanner.frame(line)
        self.io.read_ready()
        if not scanner.withheld and self.transport.unsafe_live_media(raw):
            raise BatchWireError(
                "Gemini Batch media privacy boundaries are unclassifiable"
            )
        return scanner.finish(
            binding, len(raw), bytes_digest(raw), checksum_verified=checksum_verified
        )

    def _member_receipt(
        self,
        proof: GeminiBatchEOFV1,
        member: BatchMemberV1,
        index: int,
    ) -> BatchMemberReceiptV1 | None:
        row = proof.rows[index]
        prior = read_reference(
            self.repository,
            self.run_id,
            f"batch/members/{member.member_key}.json",
            BatchMemberReceiptV1,
        )
        if prior is not None and (
            (
                prior.member_key,
                prior.source_id,
                prior.source_position,
                prior.retained.sha256,
            )
            != (row.key, proof.binding.source_id, index, row.screened_sha256)
            or (
                prior.identity.run_id,
                prior.identity.submission_id,
                prior.identity.request_uid,
                prior.identity.attempt_id,
                prior.capture,
            )
            != (
                self.run_id,
                proof.binding.submission_id,
                member.request_uid,
                member.attempt_id,
                self.manifest.capture,
            )
            or (prior.original.sha256 if prior.original else None)
            != row.original_sha256
        ):
            raise IntegrityError(
                "Gemini Batch member receipt differs from its screened position"
            )
        return prior

    def _repair_members(
        self,
        submission: SubmissionRecord,
        proof: GeminiBatchEOFV1,
        members: dict[str, BatchMemberV1],
        position: int,
    ) -> int:
        positions = first_result_positions(proof)
        while (
            position < len(proof.rows)
            and self.io.result_rows < self.io.options.max_result_rows
        ):
            row = proof.rows[position]
            first = positions[row.key]
            member = members.get(row.key)
            if member is None:
                raise IntegrityError("Gemini Batch proof contains a foreign member")
            prior = self._member_receipt(proof, member, first)
            if prior is None or prior.retained.relative_path is None:
                break
            try:
                raw, screened = read_retained_member(
                    self.store,
                    prior.retained,
                    row.key,
                    transport=self.transport,
                    record_limit=self.transport.max_record_bytes,
                    native_comparative=self.native_comparative
                    and self.file_version == 3,
                )
            finally:
                self.io.read_ready()
            self._import_row(
                submission, proof, members, position, raw, screened, first=first
            )
            position += 1
        return position

    def _import_row(
        self,
        submission: SubmissionRecord,
        proof: GeminiBatchEOFV1,
        members: dict[str, BatchMemberV1],
        position: int,
        raw: bytes,
        screened: ScreenedBatchRow,
        *,
        first: int,
        staged_diagnostic: bytes | None = None,
    ) -> None:
        row = proof.rows[position]
        member = members[row.key]
        prior = self._member_receipt(proof, member, first)
        self.io.physical_step()
        self.io.read_ready()
        if first == position:
            prepared = self.prepared
            assert prepared is not None and isinstance(prepared.spec, RunSpecV3)
            dependency = prepared.dependency_for_request(member.request_uid)
            contract = _contract(
                prepared.spec, dependency.request, presentation_version=2
            )
            self._claim(submission.submission_id)
            if self.manifest.capture == "full" and screened[1].kind == "provider_error":
                diagnostic = (
                    staged_diagnostic
                    if self.file_version == 3
                    else self.transport.member_diagnostic(raw, row.key)
                )
                if diagnostic is not None:
                    self.io.read_ready()
                    self.store.publish_reference(
                        self.store.put(diagnostic, "application/json"),
                        f"batch/gemini-row-diagnostics/{proof.binding.source_id}/{row.key}.json",
                    )
            self.save_screened_member(
                member,
                submission,
                proof.binding.source_id,
                position,
                raw,
                screened,
                dependency,
                contract,
                self.io.read_ready,
            )
        elif prior is None:
            raise IntegrityError(
                "Gemini Batch duplicate lacks its first member receipt"
            )
        self._cursor(proof, position + 1)
        self.io.result_rows += 1

    def _cursor(self, proof: GeminiBatchEOFV1, position: int) -> None:
        self.checkpoint("before_gemini_batch_cursor", proof.binding.submission_id)
        self._claim(proof.binding.submission_id)
        cursor = cursor_for(proof, self.run_id, position)
        self._fact(SOURCE + cursor.submission_id, cursor)
