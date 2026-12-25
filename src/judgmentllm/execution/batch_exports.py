"""Native batch audit bundle: all files originate in one immutable read cut."""

from __future__ import annotations

import csv
import tempfile
from collections.abc import Generator, Iterator
from contextlib import closing, nullcontext
from functools import lru_cache
from hashlib import file_digest, sha256
from itertools import chain, islice, zip_longest
from pathlib import Path
from typing import Literal, TypeVar, cast

from pydantic import Field, field_validator

from judgmentllm._gemini_batch_wire import BatchWireError
from judgmentllm.anthropic_batch_transport import (
    HAIKU_SENDER,
    SONNET_SENDER,
    batch_source_id,
)
from judgmentllm.batch_models import (
    AnthropicBatchAdmissionV1,
    AnthropicBatchCancelObservedV1,
    AnthropicBatchCreateReceiptV1,
    AnthropicBatchHTTPDiagnosticV1,
    AnthropicBatchMemberReceiptV1,
    AnthropicBatchReadyV1,
    AnthropicBatchSelectionV1,
    AnthropicBatchShardV1,
    AnthropicBatchStatusV1,
    BatchCredentialSenderV1,
    BatchCursorV1,
    BatchDiagnosticV1,
    BatchMemberReceiptV1,
    BatchMemberV1,
    BatchOperationIntentV1,
    BatchOperationReceiptV1,
    BatchResultExpiryV1,
    BatchSettledCutV1,
    BatchShardV1,
    BatchStatusEvidenceV1,
    BatchStopV1,
    GeminiBatchExecutionShardV1,
    GeminiStudyExecutionShardV1,
    OpenAIBatchAbsentV1,
    OpenAIBatchAdmissionV1,
    OpenAIBatchPreludeFailureV1,
    OpenAIBatchProjectionV1,
    OpenAIBatchReadyV1,
    OpenAIBatchSelectionV1,
    OpenAIBatchShardV1,
    OpenAIBatchSourceBindingV1,
    OpenAIBatchStatusV1,
    VertexStudyExecutionShardV1,
    member_receipt_model,
    operation_receipt_model,
    shard_model,
)
from judgmentllm.evidence._base import EvidenceModel
from judgmentllm.execution._gemini_batch_result_index import iter_result_index
from judgmentllm.execution._gemini_study_file import (
    MEDIA as DEVELOPER_STUDY_MEDIA,
)
from judgmentllm.execution._gemini_study_file import (
    GeminiStudyCursorV1,
    GeminiStudyMediaV1,
)
from judgmentllm.execution._gemini_study_retry import (
    RETRY_PLAN as GEMINI_RETRY_PLAN,
)
from judgmentllm.execution._gemini_study_retry import (
    RETRY_READY as GEMINI_RETRY_READY,
)
from judgmentllm.execution._gemini_study_retry import (
    RETRY_SHARD as GEMINI_RETRY_SHARD,
)
from judgmentllm.execution._gemini_study_retry import (
    GeminiRetryPlanV1,
    GeminiRetryReadyV1,
    GeminiRetryShardV1,
)
from judgmentllm.execution._gemini_study_retry import (
    retry_shards as gemini_retry_shards,
)
from judgmentllm.execution._openai_batch_admission import (
    APPROVAL,
    COMPARATIVE_SENDER,
    DIRECT_SENDER,
    SENDER,
    ComparativeSender,
    DirectSender,
    StudyAnchor,
    StudySender,
)
from judgmentllm.execution._vertex_batch_results import (
    PAGE as VERTEX_PAGE,
)
from judgmentllm.execution._vertex_batch_results import (
    SCAN as VERTEX_SCAN,
)
from judgmentllm.execution._vertex_batch_results import (
    SNAPSHOT as VERTEX_SNAPSHOT,
)
from judgmentllm.execution._vertex_batch_results import (
    VertexReadPageV1,
    VertexScanV1,
    vertex_source_id,
)
from judgmentllm.execution.batch_settled import (
    SETTLED_CUT_EVENT,
    read_settled_registration,
    require_create_at_cut,
    settled_store_sha256,
    verify_settled_create,
)
from judgmentllm.gemini_batch_models import (
    EOF_MODELS,
    FILE_MODELS,
    BatchRoute,
    GeminiBatchAdmissionV1,
    GeminiBatchCarrierV1,
    GeminiBatchCreateReceiptV1,
    GeminiBatchEOFV1,
    GeminiBatchEOFV2,
    GeminiBatchEOFV3,
    GeminiBatchFailureV1,
    GeminiBatchFileV1,
    GeminiBatchFileV2,
    GeminiBatchFileV3,
    GeminiBatchHTTPV1,
    GeminiBatchJobV1,
    GeminiBatchSelectionV1,
    GeminiFileVersion,
    GeminiStudyBatchCreateReceiptV1,
    GeminiStudyBatchJobV1,
    first_result_positions,
)
from judgmentllm.io import export_results_csv, write_results_jsonl
from judgmentllm.output_contracts import decode_assessment_output
from judgmentllm.persistence.artifacts import ArtifactStore, open_regular_file
from judgmentllm.persistence.authority_batch import read_batch_dispatch
from judgmentllm.persistence.authority_repository import AuthorityRepository
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import (
    ArtifactIdentity,
    IntegrityError,
    NotFoundError,
    RunState,
)
from judgmentllm.persistence.native_batch import (
    BATCH_METADATA_MAX_BYTES,
    detail,
    latest,
    read_reference,
    read_registered_metadata,
    register,
    rows,
)
from judgmentllm.persistence.repository import ReadOnlyRepository, Repository
from judgmentllm.preparation import (
    _load_manifest,  # pyright: ignore[reportPrivateUsage]
    preflight_run_write,  # pyright: ignore[reportPrivateUsage]
)
from judgmentllm.preparation.batch import (
    binds_gemini_member_outputs,
    iter_verified_gemini_study_shards,
    shard_membership_digest,
)
from judgmentllm.preparation.manifest import (
    ExecutableRunManifestV12,
    ExecutableRunManifestV13,
    ExecutableRunManifestV14,
    ExecutableRunManifestV16,
    ExecutableRunManifestV20,
    ExecutableRunManifestV21,
    NativeBatchManifest,
)
from judgmentllm.providers.openai_batch_diagnostics import (
    PREFIX,
    RESULT_SCREEN_PREFIX,
    OpenAIBatchDiagnosticV1,
    OpenAIBatchResultScreenV1,
)
from judgmentllm.r_exports import export_pairwise_r_csv, export_rubric_r_csv
from judgmentllm.results import PairwiseResult, RubricResult
from judgmentllm.storage import storage_write
from judgmentllm.vertex_batch_evidence import (
    VertexBatchAuthorityV1,
    VertexBatchOutputV1,
)
from judgmentllm.vertex_batch_models import (
    VertexBatchCreateReceiptV1,
    VertexBatchStatusV1,
    VertexBatchUploadReceiptV1,
)


class BatchAuditFileV1(EvidenceModel):
    name: str
    artifact: ArtifactIdentity
    rows: int = Field(ge=0)


def audit_lines(path: Path, file: BatchAuditFileV1) -> Generator[bytes]:
    """Read bounded companion records and verify the streamed bytes."""
    remaining = file.artifact.byte_length
    limit = BATCH_METADATA_MAX_BYTES
    if file.name.endswith(".csv"):
        # CSV quoting can double JSON cell quotes. Cells contain escaped newlines.
        limit = 2 * limit
    digest = sha256()
    with open_regular_file(path, byte_length=remaining) as source:
        while remaining:
            line = source.readline(min(remaining, limit) + 1)
            if not line.endswith(b"\n") or len(line) > min(remaining, limit):
                raise IntegrityError(
                    "Batch audit contains an incomplete or oversized record"
                )
            remaining -= len(line)
            digest.update(line)
            yield line
        if source.read(1) or digest.hexdigest() != file.artifact.sha256:
            raise IntegrityError("Batch audit bytes differ from the registered file")


_AuditRow = TypeVar("_AuditRow", bound=EvidenceModel)


def audit_records(
    directory: Path, file: BatchAuditFileV1, model: type[_AuditRow]
) -> Generator[_AuditRow]:
    """Parse retained typed audit records without materializing the companion."""
    relative = file.artifact.relative_path
    if relative is None:
        raise IntegrityError("Batch audit companion was not retained")
    with closing(audit_lines(directory / relative, file)) as lines:
        for line in lines:
            yield model.model_validate_json(line)


def _read_audit_metadata(
    repository: Repository, store: ArtifactStore, run_id: str, digest: str
) -> bytes:
    if repository.managed_authority:
        return read_registered_metadata(repository, run_id, digest)
    if not store.bounded_reads:
        return store.read(repository.get_artifact(run_id, digest))
    return store.read(
        repository.get_registered_artifact(run_id, digest),
        max_bytes=BATCH_METADATA_MAX_BYTES,
    )


class BatchAuditCutV1(EvidenceModel):
    source_manifest_sha256: str
    event_high_water_mark: int = Field(ge=0)
    result_high_water_mark: int = Field(ge=0)
    fact_high_water_mark: int = Field(ge=0)
    operation_count: int = Field(ge=0)
    member_receipt_count: int = Field(ge=0)


class BatchAuditManifestV1(EvidenceModel):
    kind: Literal["native_batch_audit"] = "native_batch_audit"
    run_id: str
    bundle_id: str
    cut: BatchAuditCutV1
    csv_encoding: Literal["json_cells_v1"] = "json_cells_v1"
    normalized_result_schema: Literal[1] = 1
    files: tuple[BatchAuditFileV1, ...]


class BatchAuditReportV1(EvidenceModel):
    run_id: str
    run_status: RunState
    manifest_path: str
    manifest: BatchAuditManifestV1
    artifacts: dict[str, str | None]
    settled_cut: BatchSettledCutV1 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class BatchJobProvenanceV1(EvidenceModel):
    preparation: BatchShardV1
    submission_id: str | None
    remote_id: str | None


class BatchMemberProvenanceV1(EvidenceModel):
    preparation: BatchMemberV1
    evidence: BatchMemberReceiptV1 | None
    result_ids: tuple[int, ...]


class BatchOperationProvenanceV1(EvidenceModel):
    intent: BatchOperationIntentV1
    receipt: BatchOperationReceiptV1 | None


class BatchControlProvenanceV1(EvidenceModel):
    fact_seq: int
    kind: Literal[
        "operation", "stop", "cancel_all", "status", "cursor", "conflict", "withheld"
    ]
    entity_id: str
    receipt_sha256: str
    record: (
        BatchOperationReceiptV1
        | BatchStopV1
        | BatchStatusEvidenceV1
        | BatchCursorV1
        | BatchDiagnosticV1
    )


class OpenAIBatchJobProvenanceV1(EvidenceModel):
    preparation: OpenAIBatchShardV1
    submission_id: str | None
    remote_id: str | None


class OpenAIBatchControlProvenanceV1(EvidenceModel):
    fact_seq: int
    kind: Literal[
        "operation", "stop", "cancel_all", "status", "cursor", "conflict", "withheld"
    ]
    entity_id: str
    receipt_sha256: str
    record: (
        BatchOperationReceiptV1
        | BatchStopV1
        | OpenAIBatchStatusV1
        | BatchCursorV1
        | BatchDiagnosticV1
        | OpenAIBatchReadyV1
        | OpenAIBatchSelectionV1
        | OpenAIBatchProjectionV1
        | OpenAIBatchPreludeFailureV1
        | OpenAIBatchAdmissionV1
        | OpenAIBatchSourceBindingV1
        | OpenAIBatchAbsentV1
        | OpenAIBatchDiagnosticV1
        | OpenAIBatchResultScreenV1
    )


class BatchAuditManifestV2(BatchAuditManifestV1):
    schema_version: Literal[2] = 2  # pyright: ignore[reportIncompatibleVariableOverride]

    @field_validator("schema_version", mode="before")
    @classmethod
    def strict_version(cls, value: object) -> object:
        if type(value) is not int or value != 2:
            raise ValueError("OpenAI audit version must be integer 2")
        return value


class BatchAuditReportV2(BatchAuditReportV1):
    schema_version: Literal[2] = 2  # pyright: ignore[reportIncompatibleVariableOverride]
    manifest: BatchAuditManifestV2  # pyright: ignore[reportIncompatibleVariableOverride]

    @field_validator("schema_version", mode="before")
    @classmethod
    def strict_version(cls, value: object) -> object:
        if type(value) is not int or value != 2:
            raise ValueError("OpenAI audit report version must be integer 2")
        return value


class AnthropicBatchJobProvenanceV1(BatchJobProvenanceV1):
    preparation: AnthropicBatchShardV1  # pyright: ignore[reportIncompatibleVariableOverride]


class AnthropicBatchMemberProvenanceV1(BatchMemberProvenanceV1):
    evidence: AnthropicBatchMemberReceiptV1 | None  # pyright: ignore[reportIncompatibleVariableOverride]


class AnthropicBatchOperationProvenanceV1(BatchOperationProvenanceV1):
    receipt: AnthropicBatchCreateReceiptV1 | BatchOperationReceiptV1 | None  # pyright: ignore[reportIncompatibleVariableOverride]


class AnthropicBatchControlProvenanceV1(BatchControlProvenanceV1):
    record: (  # pyright: ignore[reportIncompatibleVariableOverride]
        AnthropicBatchCreateReceiptV1
        | BatchOperationReceiptV1
        | BatchStopV1
        | BatchCursorV1
        | BatchDiagnosticV1
        | AnthropicBatchStatusV1
        | AnthropicBatchReadyV1
        | AnthropicBatchSelectionV1
        | AnthropicBatchAdmissionV1
        | AnthropicBatchCancelObservedV1
        | AnthropicBatchHTTPDiagnosticV1
    )


class BatchAuditManifestV3(BatchAuditManifestV1):
    schema_version: Literal[3] = 3  # pyright: ignore[reportIncompatibleVariableOverride]

    @field_validator("schema_version", mode="before")
    @classmethod
    def strict_version(cls, value: object) -> object:
        if type(value) is not int or value != 3:
            raise ValueError("Anthropic Batch audit version must be integer 3")
        return value


class BatchAuditReportV3(BatchAuditReportV1):
    schema_version: Literal[3] = 3  # pyright: ignore[reportIncompatibleVariableOverride]
    manifest: BatchAuditManifestV3  # pyright: ignore[reportIncompatibleVariableOverride]

    @field_validator("schema_version", mode="before")
    @classmethod
    def strict_version(cls, value: object) -> object:
        if type(value) is not int or value != 3:
            raise ValueError("Anthropic Batch audit report version must be integer 3")
        return value


class GeminiBatchJobProvenanceV1(BatchJobProvenanceV1):
    preparation: GeminiBatchExecutionShardV1  # pyright: ignore[reportIncompatibleVariableOverride]


class GeminiBatchOperationProvenanceV1(BatchOperationProvenanceV1):
    receipt: GeminiBatchCreateReceiptV1 | BatchOperationReceiptV1 | None  # pyright: ignore[reportIncompatibleVariableOverride]


class GeminiBatchControlProvenanceV1(BatchControlProvenanceV1):
    record: (  # pyright: ignore[reportIncompatibleVariableOverride]
        GeminiBatchCreateReceiptV1
        | BatchOperationReceiptV1
        | BatchStopV1
        | BatchCursorV1
        | BatchDiagnosticV1
        | GeminiBatchJobV1
        | GeminiBatchFileV1
        | GeminiBatchFileV2
        | GeminiBatchFileV3
        | GeminiBatchEOFV1
        | GeminiBatchEOFV2
        | GeminiBatchEOFV3
        | GeminiBatchAdmissionV1
        | GeminiBatchCarrierV1
        | GeminiBatchFailureV1
        | GeminiBatchHTTPV1
        | GeminiBatchSelectionV1
    )


class BatchAuditManifestV4(BatchAuditManifestV1):
    schema_version: Literal[4] = 4  # pyright: ignore[reportIncompatibleVariableOverride]

    @field_validator("schema_version", mode="before")
    @classmethod
    def strict_version(cls, value: object) -> object:
        if type(value) is not int or value != 4:
            raise ValueError("Gemini Batch audit version must be integer 4")
        return value


class BatchAuditReportV4(BatchAuditReportV1):
    schema_version: Literal[4] = 4  # pyright: ignore[reportIncompatibleVariableOverride]
    manifest: BatchAuditManifestV4  # pyright: ignore[reportIncompatibleVariableOverride]

    @field_validator("schema_version", mode="before")
    @classmethod
    def strict_version(cls, value: object) -> object:
        if type(value) is not int or value != 4:
            raise ValueError("Gemini Batch audit report version must be integer 4")
        return value


class StudyGeminiBatchJobProvenanceV1(BatchJobProvenanceV1):
    preparation: GeminiStudyExecutionShardV1 | VertexStudyExecutionShardV1  # pyright: ignore[reportIncompatibleVariableOverride]


class StudyGeminiBatchOperationProvenanceV1(BatchOperationProvenanceV1):
    receipt: (  # pyright: ignore[reportIncompatibleVariableOverride]
        GeminiStudyBatchCreateReceiptV1
        | VertexBatchCreateReceiptV1
        | VertexBatchUploadReceiptV1
        | BatchOperationReceiptV1
        | None
    )


class StudyGeminiBatchControlProvenanceV1(BatchControlProvenanceV1):
    record: (  # pyright: ignore[reportIncompatibleVariableOverride]
        GeminiStudyBatchCreateReceiptV1
        | GeminiStudyBatchJobV1
        | GeminiStudyMediaV1
        | GeminiStudyCursorV1
        | VertexBatchCreateReceiptV1
        | VertexBatchUploadReceiptV1
        | VertexBatchStatusV1
        | VertexBatchAuthorityV1
        | VertexBatchOutputV1
        | VertexReadPageV1
        | VertexScanV1
        | GeminiRetryPlanV1
        | GeminiRetryReadyV1
        | GeminiRetryShardV1
        | GeminiBatchHTTPV1
        | GeminiBatchCarrierV1
        | GeminiBatchFailureV1
        | GeminiBatchSelectionV1
        | BatchOperationReceiptV1
        | BatchStopV1
        | BatchCursorV1
        | BatchDiagnosticV1
    )


class BatchAuditManifestV5(BatchAuditManifestV1):
    schema_version: Literal[5] = 5  # pyright: ignore[reportIncompatibleVariableOverride]

    @field_validator("schema_version", mode="before")
    @classmethod
    def strict_version(cls, value: object) -> object:
        if type(value) is not int or value != 5:
            raise ValueError("Gemini study Batch audit version must be integer 5")
        return value


class BatchAuditReportV5(BatchAuditReportV1):
    schema_version: Literal[5] = 5  # pyright: ignore[reportIncompatibleVariableOverride]
    manifest: BatchAuditManifestV5  # pyright: ignore[reportIncompatibleVariableOverride]

    @field_validator("schema_version", mode="before")
    @classmethod
    def strict_version(cls, value: object) -> object:
        if type(value) is not int or value != 5:
            raise ValueError(
                "Gemini study Batch audit report version must be integer 5"
            )
        return value


_ANTHROPIC_CURSORS = {
    model.model_fields["record_type"].default: model
    for model in (
        AnthropicBatchReadyV1,
        AnthropicBatchSelectionV1,
        AnthropicBatchAdmissionV1,
        AnthropicBatchCancelObservedV1,
    )
}

_OPENAI_CONTROLS = {
    model.model_fields["record_type"].default: model
    for model in (
        OpenAIBatchReadyV1,
        OpenAIBatchSelectionV1,
        OpenAIBatchProjectionV1,
        OpenAIBatchPreludeFailureV1,
        OpenAIBatchAdmissionV1,
        OpenAIBatchSourceBindingV1,
        OpenAIBatchAbsentV1,
    )
}

_GEMINI_CURSORS = {
    model.model_fields["record_type"].default: model
    for model in (
        GeminiBatchAdmissionV1,
        GeminiBatchCarrierV1,
        GeminiBatchEOFV1,
        GeminiBatchEOFV2,
        GeminiBatchEOFV3,
        GeminiBatchFailureV1,
        GeminiBatchFileV1,
        GeminiBatchFileV2,
        GeminiBatchFileV3,
        GeminiBatchHTTPV1,
        GeminiBatchSelectionV1,
    )
}


def _read_namespaced_control(
    manifest: NativeBatchManifest,
    kind: str,
    entity: str,
    fields: dict[str, object],
    raw: str,
) -> EvidenceModel | None:
    tag = fields.get("record_type")
    for prefix, model, seal, event in (
        (PREFIX, OpenAIBatchDiagnosticV1, ExecutableRunManifestV13, "cursor"),
        (
            RESULT_SCREEN_PREFIX,
            OpenAIBatchResultScreenV1,
            ExecutableRunManifestV13,
            "cursor",
        ),
        (
            "anthropic-http:",
            AnthropicBatchHTTPDiagnosticV1,
            ExecutableRunManifestV14,
            "status",
        ),
    ):
        reserved_entity = entity.startswith(prefix)
        reserved_type = tag == model.model_fields["record_type"].default
        if not (reserved_entity or reserved_type):
            continue
        # Historical run-scoped facts use the sealed run ID verbatim.
        if (
            reserved_entity
            and entity == manifest.run_id
            and "record_type" not in fields
        ):
            if kind in ("stop", "cancel_all"):
                command = BatchStopV1.model_validate_json(raw)
                if (command.run_id, command.kind) != (entity, kind):
                    raise IntegrityError("batch stop fact binding differs")
                return command
            if kind == "withheld":
                return BatchDiagnosticV1.model_validate_json(raw)
        name = (
            "Anthropic Batch HTTP diagnostic"
            if seal is ExecutableRunManifestV14
            else "OpenAI Batch diagnostic"
        )
        if not (reserved_entity and reserved_type):
            raise IntegrityError(f"{name} namespace differs")
        if not isinstance(manifest, seal):
            raise IntegrityError(f"{name} provider differs")
        if kind != event:
            raise IntegrityError(f"{name} kind differs")
        record = model.model_validate_json(raw)
        if isinstance(record, AnthropicBatchHTTPDiagnosticV1):
            if entity != prefix + record.call_id:
                raise IntegrityError("Anthropic Batch HTTP diagnostic call differs")
        elif entity != record.entity:
            raise IntegrityError("OpenAI Batch diagnostic identity differs")
        return record
    return None


def _chunks(path: Path) -> Iterator[bytes]:
    with path.open("rb") as stream:
        while chunk := stream.read(65_536):
            yield chunk


_V1_COMPANIONS = {
    "jobs.jsonl",
    "jobs.csv",
    "members.jsonl",
    "members.csv",
    "operations.jsonl",
    "operations.csv",
    "controls.jsonl",
    "controls.csv",
    "results.jsonl",
    "results.csv",
    "results_r.csv",
}


def write_audit_results(
    repository: Repository,
    run_id: str,
    cut: BatchAuditCutV1,
    task_kind: str,
    path: Path,
) -> int:
    records = repository.iter_results(
        run_id, high_water_mark=cut.result_high_water_mark
    )
    if path.name == "results.jsonl":
        return write_results_jsonl(path, records)
    if path.name == "results.csv":
        return export_results_csv(path, records)
    if task_kind == "rubric":
        return export_rubric_r_csv(
            path, (r for r in records if isinstance(r, RubricResult))
        )
    return export_pairwise_r_csv(
        path, (r for r in records if isinstance(r, PairwiseResult))
    )


def verify_audit_results(
    repository: Repository,
    bundle: BatchAuditManifestV2
    | BatchAuditManifestV3
    | BatchAuditManifestV4
    | BatchAuditManifestV5,
    task_kind: str,
    *,
    scratch_directory: Path | None,
) -> None:
    """Compare each published result view to its original registry projection."""
    with tempfile.TemporaryDirectory(
        prefix="judgmentllm-audit-", dir=scratch_directory
    ) as temporary:
        for file in bundle.files:
            if file.name.startswith("results"):
                path = Path(temporary) / file.name
                count = write_audit_results(
                    repository, bundle.run_id, bundle.cut, task_kind, path
                )
                with open_regular_file(
                    path, byte_length=file.artifact.byte_length
                ) as stream:
                    digest = file_digest(stream, "sha256").hexdigest()
                if (count, digest) != (file.rows, file.artifact.sha256):
                    provider = {2: "OpenAI", 3: "Anthropic", 4: "Gemini", 5: "Gemini"}[
                        bundle.schema_version
                    ]
                    raise IntegrityError(
                        f"{provider} Batch audit results differ from the cut"
                    )
                path.unlink()


def _openai_audit_cut_state(cut: BatchAuditCutV1) -> str:
    return f"openai-batch-audit-cut-v1:{cut.event_high_water_mark}:{cut.fact_high_water_mark}"


def _anthropic_wave_audit_cut_state(cut: BatchAuditCutV1) -> str:
    return "anthropic-original-wave-cut-v1:" + bytes_digest(canonical_bytes(cut))


def _gemini_study_cut_state(cut: BatchAuditCutV1) -> str:
    return "gemini-study-batch-cut-v1:" + bytes_digest(canonical_bytes(cut))


def _gemini_study_cursor_model(entity: str, tag: object) -> type[EvidenceModel]:
    if entity == "vertex-batch-authority":
        return VertexBatchAuthorityV1
    for prefix, model in (
        (DEVELOPER_STUDY_MEDIA, GeminiStudyMediaV1),
        ("gemini-source:", GeminiStudyCursorV1),
        (VERTEX_SCAN, VertexScanV1),
        (VERTEX_SNAPSHOT, VertexBatchOutputV1),
        (VERTEX_PAGE, VertexReadPageV1),
        (GEMINI_RETRY_PLAN, GeminiRetryPlanV1),
        (GEMINI_RETRY_READY, GeminiRetryReadyV1),
        (GEMINI_RETRY_SHARD, GeminiRetryShardV1),
    ):
        if entity.startswith(prefix):
            return model
    return (
        _GEMINI_CURSORS.get(tag, BatchCursorV1)
        if isinstance(tag, str)
        else BatchCursorV1
    )


def _verify_study_developer_terminal_file(
    proof: GeminiStudyMediaV1, create_raw: bytes, status_raw: bytes
) -> None:
    binding = proof.binding
    create = GeminiStudyBatchCreateReceiptV1.model_validate_json(create_raw)
    status = GeminiStudyBatchJobV1.model_validate_json(status_raw)
    if (
        bytes_digest(status_raw) != binding.status_sha256
        or create.outcome != "accepted"
        or status.provider_state != "succeeded"
        or (
            status.submission_id,
            status.remote_id,
            status.model,
            status.input_file,
            status.member_count,
        )
        != (
            create.instance_id,
            create.remote_id,
            create.model,
            create.input.file,
            create.member_count,
        )
        or (binding.submission_id, binding.name)
        != (create.instance_id, status.output_file)
        or binding.source_id
        != semantic_digest(
            "gemini-batch-study-source-v1",
            [binding.create_sha256, binding.status_sha256, binding.size],
        )
        or (binding.size is not None and binding.size != proof.wire_bytes)
        or (
            proof.provider_sha256 is not None
            and proof.provider_sha256 != proof.wire_sha256
        )
        or proof.index.row_count > create.member_count
    ):
        raise IntegrityError(
            "Gemini Developer study File differs from its terminal Job evidence"
        )


def _study_member_source(
    repository: Repository,
    store: ArtifactStore,
    run_id: str,
    through: int,
    submission: str,
    *,
    vertex: bool,
    verify_developer_terminal: bool = False,
) -> tuple[str, dict[str, tuple[int, str, int | None]]]:
    def retained(kind: str, entity: str) -> bytes:
        return _gemini_fact_at(repository, store, run_id, through, kind, entity)

    positions: dict[str, tuple[int, str, int | None]] = {}
    if vertex:
        output = VertexBatchOutputV1.model_validate_json(
            retained("cursor", VERTEX_SNAPSHOT + submission)
        )
        status = VertexBatchStatusV1.model_validate_json(retained("status", submission))
        scan = VertexScanV1.model_validate_json(
            retained("cursor", VERTEX_SCAN + submission)
        )
        source_id = vertex_source_id(status, output, scan.source_id)
        if (
            scan.source_id != source_id
            or not scan.exhausted
            or scan.count != output.snapshot.rows
            or scan.pages > max(1, scan.count)
        ):
            raise IntegrityError("Vertex Batch audit lacks an exhausted snapshot scan")
        prefix = semantic_digest("vertex-batch-pages-origin-v1", source_id)
        for number in range(scan.pages):
            page = VertexReadPageV1.model_validate_json(
                retained("cursor", f"{VERTEX_PAGE}{source_id}:{number}")
            )
            if page.source_id != source_id or page.first != len(positions):
                raise IntegrityError(
                    "Vertex Batch audit page differs from its snapshot"
                )
            for offset, (key, digest, code) in enumerate(page.rows):
                if key in positions:
                    raise IntegrityError("Vertex Batch audit snapshot repeats a member")
                positions[key] = (page.first + offset, digest, code)
            prefix = semantic_digest("vertex-batch-snapshot-pages-v1", [prefix, page])
        if len(positions) != scan.count or scan.prefix_sha256 != prefix:
            raise IntegrityError("Vertex Batch audit snapshot prefix differs")
        return source_id, positions

    proof = GeminiStudyMediaV1.model_validate_json(
        retained("cursor", DEVELOPER_STUDY_MEDIA + submission)
    )
    if (
        proof.binding.submission_id != submission
        or proof.binding.source_id != proof.index.source_id
        or proof.observed_members != proof.index.row_count
    ):
        raise IntegrityError("Gemini Developer study audit File differs from its index")
    status_raw = retained("status", submission)
    create_raw = retained("operation", submission)
    if bytes_digest(create_raw) != proof.binding.create_sha256:
        raise IntegrityError(
            "Gemini Developer study audit File differs from its Job receipt"
        )
    if verify_developer_terminal:
        _verify_study_developer_terminal_file(proof, create_raw, status_raw)
    reader = repository.receipt_store(run_id) if repository.managed_authority else store
    for position, row, _ in iter_result_index(reader, proof.index):
        if row.key in positions:
            raise IntegrityError(
                "Gemini Developer study File repeats an indexed member"
            )
        positions[row.key] = (position, row.screened_sha256, row.terminal_rpc_code)
    return proof.binding.source_id, positions


def export_batch_audit(
    run_id: str,
    root: Path,
    *,
    bundle_id: str | None = None,
    scratch_directory: Path | None = None,
    publish_settled_for: str | None = None,
    settled_audit_sha256: str | None = None,
    _expected_manifest_sha256: str | None = None,
    _inspection: ReadOnlyRepository | None = None,
) -> (
    BatchAuditReportV1
    | BatchAuditReportV2
    | BatchAuditReportV3
    | BatchAuditReportV4
    | BatchAuditReportV5
):
    settled_cut = None
    original_create = None
    registered = None
    # The offline retry reader continues on the same private registry snapshot.
    if _inspection is not None and (
        bundle_id is None
        or scratch_directory is None
        or publish_settled_for is not None
        or settled_audit_sha256 is not None
        or _inspection.root != root.resolve()
    ):
        raise ValueError("a borrowed inspection requires a bounded named audit")
    inspection = (
        _inspection
        if _inspection is not None
        else ReadOnlyRepository(
            root,
            preserve_files=bundle_id is not None or publish_settled_for is not None,
            scratch_directory=scratch_directory,
        )
    )
    with nullcontext() if _inspection is not None else inspection:
        if bundle_id is None:
            preflight_run_write(inspection, run_id, gemini_execution=True)
        manifest = _load_manifest(
            inspection,
            run_id,
            unsealed=False,
            allow_v12_posix_read=bundle_id is not None,
            registered_manifest=scratch_directory is not None,
        )
        if not isinstance(manifest, NativeBatchManifest):
            raise ValueError("batch audit requires a native batch manifest")
        openai = isinstance(manifest, ExecutableRunManifestV13)
        anthropic = isinstance(manifest, ExecutableRunManifestV14)
        anthropic_waves = anthropic and manifest.ordinary_partition is not None
        study_gemini = isinstance(
            manifest, (ExecutableRunManifestV20, ExecutableRunManifestV21)
        )
        gemini = isinstance(manifest, ExecutableRunManifestV16) and not study_gemini
        if study_gemini and (
            publish_settled_for is not None or settled_audit_sha256 is not None
        ):
            raise ValueError("Gemini study Batch has an independent named audit cut")
        bundle_model = (
            BatchAuditManifestV5
            if study_gemini
            else BatchAuditManifestV4
            if gemini
            else BatchAuditManifestV3
            if anthropic
            else BatchAuditManifestV2
            if openai
            else BatchAuditManifestV1
        )
        bounded = scratch_directory is not None
        store = ArtifactStore(
            inspection.run_directory(run_id), create=False, bounded_reads=bounded
        )
        settled = publish_settled_for is not None or settled_audit_sha256 is not None
        if settled:
            inspection.connection.execute("BEGIN")
            registered = read_settled_registration(inspection, store, run_id)
            if registered is not None:
                settled_cut, _ = registered
                if publish_settled_for is not None:
                    if publish_settled_for != settled_cut.create_proof_sha256:
                        raise IntegrityError(
                            "Batch settled audit differs from the original create proof"
                        )
                    bundle_id = settled_cut.bundle_id
                    settled_audit_sha256 = settled_cut.audit_manifest_sha256
            if settled_audit_sha256 is not None and (
                settled_cut is None
                or settled_cut.bundle_id != bundle_id
                or settled_cut.audit_manifest_sha256 != settled_audit_sha256
                or settled_cut.store_sha256 != settled_store_sha256(root)
            ):
                raise IntegrityError(
                    "Batch audit differs from the registered settled cut"
                )
            commitment = (
                settled_cut.create_proof_sha256
                if settled_cut is not None
                else publish_settled_for
            )
            assert commitment is not None
            run = inspection.get_run(run_id)
            seal = run.manifest_sha256
            if seal is None or (
                settled_cut is not None
                and (
                    settled_cut.source_manifest_sha256,
                    settled_cut.provider,
                    settled_cut.model,
                )
                != (seal, run.provider, run.model)
            ):
                raise IntegrityError("Batch settled audit differs from the sealed run")
            original_create = verify_settled_create(
                inspection, manifest, seal, commitment, bounded_reads=bounded
            )
        if gemini:
            from judgmentllm.execution.gemini_batch import (
                reject_unbound_developer_scope,
            )

            reject_unbound_developer_scope(store)
        if bundle_id is not None:
            if (
                not settled
                and (openai or gemini or study_gemini or anthropic_waves)
                and not inspection.connection.in_transaction
            ):
                inspection.connection.execute("BEGIN")
            verify_named = (
                type(manifest) is ExecutableRunManifestV12
                or openai
                or anthropic
                or gemini
                or study_gemini
            )
            bundle = read_reference(
                inspection,
                run_id,
                f"batch/audits/{bundle_id}.json",
                bundle_model,
                registered=verify_named and bounded,
            )
            if (
                bundle is None
                or bundle.bundle_id != bundle_id
                or bundle.run_id != run_id
            ):
                raise IntegrityError("batch audit bundle identity differs")
            if verify_named:
                seal = (
                    inspection.get_run(run_id).manifest_sha256
                    if bounded
                    else inspection.get_manifest(run_id).artifact.sha256
                )
                if bundle.cut.source_manifest_sha256 != seal:
                    raise IntegrityError("batch audit cut differs from the run seal")
                if (
                    semantic_digest("native-batch-audit-v1", [run_id, bundle.cut])
                    != bundle_id
                ):
                    raise IntegrityError("batch audit cut differs from the bundle ID")
                digest = bytes_digest(canonical_bytes(bundle))
                if (
                    _expected_manifest_sha256 is not None
                    and digest != _expected_manifest_sha256
                ):
                    raise IntegrityError("Batch audit differs from its pinned manifest")
                if settled_cut is not None:
                    assert original_create is not None and registered is not None
                    _, registration_event = registered
                    preceding_event = inspection.connection.execute(
                        "SELECT max(event_seq) FROM events WHERE run_id=? AND event_seq<?",
                        (run_id, registration_event),
                    ).fetchone()[0]
                    if (digest, bundle.cut.event_high_water_mark) != (
                        settled_cut.audit_manifest_sha256,
                        preceding_event,
                    ):
                        raise IntegrityError(
                            "Batch settlement registration differs from the audit cut"
                        )
                    require_create_at_cut(
                        inspection,
                        run_id,
                        bundle.cut.fact_high_water_mark,
                        original_create,
                    )
                if not bounded:
                    store.read(inspection.get_artifact(run_id, digest))
                if (
                    study_gemini
                    and not inspection.connection.execute(
                        "SELECT 1 FROM events WHERE run_id=? AND kind='artifact_registered' "
                        "AND entity_kind='artifact' AND entity_id=? AND new_state=? AND event_seq>?",
                        (
                            run_id,
                            digest,
                            _gemini_study_cut_state(bundle.cut),
                            bundle.cut.event_high_water_mark,
                        ),
                    ).fetchone()
                ):
                    raise IntegrityError(
                        "Gemini study Batch audit lacks its original publication cut"
                    )
                if (
                    openai
                    and not inspection.connection.execute(
                        "SELECT 1 FROM events WHERE run_id=? AND kind='artifact_registered' "
                        "AND entity_kind='artifact' AND entity_id=? AND new_state=?",
                        (run_id, digest, _openai_audit_cut_state(bundle.cut)),
                    ).fetchone()
                ):
                    raise IntegrityError(
                        "OpenAI Batch audit lacks a verified publication cut"
                    )
                if (
                    anthropic_waves
                    and not inspection.connection.execute(
                        "SELECT 1 FROM events WHERE run_id=? AND kind='artifact_registered' "
                        "AND entity_kind='artifact' AND entity_id=? AND new_state=? AND event_seq>?",
                        (
                            run_id,
                            digest,
                            _anthropic_wave_audit_cut_state(bundle.cut),
                            bundle.cut.event_high_water_mark,
                        ),
                    ).fetchone()
                ):
                    raise IntegrityError(
                        "Anthropic Batch audit lacks its verified wave cut"
                    )
                if (
                    len(bundle.files) != len(_V1_COMPANIONS)
                    or {file.name for file in bundle.files} != _V1_COMPANIONS
                ):
                    raise IntegrityError("batch audit companion set differs")
            retained_files: dict[str, Path] = {}
            for file in bundle.files:
                if verify_named and bounded:
                    try:
                        registered = inspection.get_registered_artifact(
                            run_id, file.artifact.sha256
                        )
                    except NotFoundError:
                        raise IntegrityError(
                            "Batch audit companion has no registration"
                        ) from None
                    if (registered.relative_path, registered.byte_length) != (
                        file.artifact.relative_path,
                        file.artifact.byte_length,
                    ):
                        raise IntegrityError(
                            "Batch audit companion differs from registration"
                        )
                if gemini and file.name in (
                    "jobs.jsonl",
                    "members.jsonl",
                    "operations.jsonl",
                    "controls.jsonl",
                ):
                    # The V4 verifiers hash each of these while parsing its records.
                    continue
                retained = store.verify(file.artifact)
                if verify_named and retained is None:
                    raise IntegrityError(
                        "batch audit companion bytes were not retained"
                    )
                if openai and retained is not None:
                    if not bounded:
                        registered = inspection.get_artifact(
                            run_id, file.artifact.sha256
                        )
                        if (registered.relative_path, registered.byte_length) != (
                            file.artifact.relative_path,
                            file.artifact.byte_length,
                        ):
                            raise IntegrityError(
                                "OpenAI Batch audit companion differs from registration"
                            )
                    retained_files[file.name] = retained
            if isinstance(manifest, ExecutableRunManifestV13):
                from judgmentllm.execution.openai_batch_audit import verify_named_openai

                verify_named_openai(
                    inspection,
                    store,
                    manifest,
                    cast(BatchAuditManifestV2, bundle),
                    retained_files,
                    scratch_directory=scratch_directory,
                )
            if anthropic:
                _verify_named_http_diagnostics(
                    inspection,
                    store,
                    manifest.capture,
                    cast(BatchAuditManifestV3, bundle),
                )
            if isinstance(bundle, BatchAuditManifestV5):
                verify_audit_results(
                    inspection,
                    bundle,
                    manifest.task_kind,
                    scratch_directory=scratch_directory,
                )
            if isinstance(manifest, ExecutableRunManifestV16) and not study_gemini:
                _verify_named_gemini_controls(
                    inspection,
                    store,
                    cast(BatchAuditManifestV4, bundle),
                    expanded_file_route=manifest.expanded_file_route,
                    file_version=manifest.gemini_file_version,
                )
                named = cast(BatchAuditManifestV4, bundle)
                _verify_named_gemini_jobs_and_members(
                    inspection, store, manifest, named
                )
                _verify_named_gemini_operations(inspection, store, named)
            return report(inspection, store, bundle, settled_cut)
    with Repository(root) as repository:
        connection = repository.connection

        def high(table: str, column: str) -> int:
            return int(
                connection.execute(
                    f"SELECT coalesce(max({column}),0) FROM {table} WHERE run_id=?",
                    (run_id,),
                ).fetchone()[0]
            )

        connection.execute("BEGIN")
        try:
            cut = BatchAuditCutV1(
                source_manifest_sha256=repository.get_manifest(run_id).artifact.sha256,
                event_high_water_mark=high("events", "event_seq"),
                result_high_water_mark=high("results", "result_seq"),
                fact_high_water_mark=high("batch_facts", "fact_seq"),
                operation_count=int(
                    connection.execute(
                        "SELECT count(*) FROM batch_operations WHERE run_id=?",
                        (run_id,),
                    ).fetchone()[0]
                ),
                member_receipt_count=int(
                    connection.execute(
                        "SELECT count(*) FROM batch_member_receipts WHERE run_id=?",
                        (run_id,),
                    ).fetchone()[0]
                ),
            )
            identifier = semantic_digest("native-batch-audit-v1", [run_id, cut])
            bundle = _render_audit(
                repository, store, manifest, run_id, cut, bundle_model
            )
        finally:
            connection.execute("ROLLBACK")
        identity = store.put(canonical_bytes(bundle), "application/json")
        reference = f"batch/audits/{identifier}.json"
        with repository.transaction():
            if publish_settled_for is not None:
                assert original_create is not None
                if read_settled_registration(repository, store, run_id) is not None:
                    raise IntegrityError(
                        "Batch settled audit was registered during publication"
                    )
                if (
                    high("events", "event_seq"),
                    high("results", "result_seq"),
                    high("batch_facts", "fact_seq"),
                ) != (
                    cut.event_high_water_mark,
                    cut.result_high_water_mark,
                    cut.fact_high_water_mark,
                ):
                    raise IntegrityError(
                        "Batch audit cut advanced during settlement publication"
                    )
                batch = detail(repository, run_id, manifest.batch_shard_count)
                if (
                    batch.jobs != 1
                    or batch.accepted_jobs != 1
                    or batch.recovery_required
                    or batch.local_stop
                ):
                    raise IntegrityError("Batch audit cut has unsettled collection")
                require_create_at_cut(
                    repository, run_id, cut.fact_high_water_mark, original_create
                )
                assert isinstance(
                    manifest, (ExecutableRunManifestV13, ExecutableRunManifestV14)
                )
                settled_cut = BatchSettledCutV1(
                    run_id=run_id,
                    store_sha256=settled_store_sha256(root),
                    source_manifest_sha256=cut.source_manifest_sha256,
                    provider="openai" if openai else "anthropic",
                    model=manifest.batch_context.model,
                    create_proof_sha256=publish_settled_for,
                    bundle_id=identifier,
                    audit_manifest_sha256=identity.sha256,
                )
                registration = store.put(
                    canonical_bytes(settled_cut), "application/json"
                )
                repository._register_artifact(  # pyright: ignore[reportPrivateUsage]
                    run_id, registration, event_state=SETTLED_CUT_EVENT
                )
            if openai:
                # A shared fact receipt can be reused without creating an event.
                # Recheck both append-only boundaries under the writer lock before
                # the bundle's registration event attests the snapshot.
                if publish_settled_for is None and (
                    high("events", "event_seq"),
                    high("batch_facts", "fact_seq"),
                ) != (
                    cut.event_high_water_mark,
                    cut.fact_high_water_mark,
                ):
                    raise IntegrityError(
                        "OpenAI Batch audit cut advanced during publication"
                    )
                repository._register_artifact(  # pyright: ignore[reportPrivateUsage]
                    run_id, identity, event_state=_openai_audit_cut_state(cut)
                )
            if anthropic_waves:
                if (
                    high("events", "event_seq"),
                    high("results", "result_seq"),
                    high("batch_facts", "fact_seq"),
                ) != (
                    cut.event_high_water_mark,
                    cut.result_high_water_mark,
                    cut.fact_high_water_mark,
                ):
                    raise IntegrityError(
                        "Anthropic Batch wave cut advanced during publication"
                    )
                repository._register_artifact(  # pyright: ignore[reportPrivateUsage]
                    run_id, identity, event_state=_anthropic_wave_audit_cut_state(cut)
                )
            if study_gemini:
                if (
                    high("events", "event_seq"),
                    high("results", "result_seq"),
                    high("batch_facts", "fact_seq"),
                ) != (
                    cut.event_high_water_mark,
                    cut.result_high_water_mark,
                    cut.fact_high_water_mark,
                ):
                    raise IntegrityError(
                        "Gemini study Batch audit cut advanced during publication"
                    )
                repository._register_artifact(  # pyright: ignore[reportPrivateUsage]
                    run_id, identity, event_state=_gemini_study_cut_state(cut)
                )
            for file in bundle.files:
                register(repository, run_id, file.artifact)
            if not openai and not anthropic_waves and not study_gemini:
                register(repository, run_id, identity)
            if publish_settled_for is not None:
                # Commit the designation only after its named audit can be opened.
                store.publish_reference(identity, reference)
        if publish_settled_for is None:
            store.publish_reference(identity, reference)
        return report(repository, store, bundle, settled_cut)


def _render_audit(
    repository: Repository,
    store: ArtifactStore,
    manifest: NativeBatchManifest,
    run_id: str,
    cut: BatchAuditCutV1,
    bundle_model: type[BatchAuditManifestV1],
) -> BatchAuditManifestV1:
    """Serialize the existing provider audit contracts from one pinned read."""
    openai = isinstance(manifest, ExecutableRunManifestV13)
    anthropic = isinstance(manifest, ExecutableRunManifestV14)
    anthropic_waves = anthropic and manifest.ordinary_partition is not None
    study_gemini = isinstance(
        manifest, (ExecutableRunManifestV20, ExecutableRunManifestV21)
    )
    gemini = isinstance(manifest, ExecutableRunManifestV16) and not study_gemini
    connection = repository.connection
    identifier = semantic_digest("native-batch-audit-v1", [run_id, cut])
    evidence_store = (
        repository.receipt_store(run_id) if repository.managed_authority else store
    )
    job_model = (
        StudyGeminiBatchJobProvenanceV1
        if study_gemini
        else GeminiBatchJobProvenanceV1
        if gemini
        else AnthropicBatchJobProvenanceV1
        if anthropic
        else OpenAIBatchJobProvenanceV1
        if openai
        else BatchJobProvenanceV1
    )
    member_model = (
        AnthropicBatchMemberProvenanceV1 if anthropic else BatchMemberProvenanceV1
    )
    receipt_model = member_receipt_model(manifest.batch_context)
    operation_model = (
        StudyGeminiBatchOperationProvenanceV1
        if study_gemini
        else GeminiBatchOperationProvenanceV1
        if gemini
        else AnthropicBatchOperationProvenanceV1
        if anthropic
        else BatchOperationProvenanceV1
    )
    control_model = (
        StudyGeminiBatchControlProvenanceV1
        if study_gemini
        else GeminiBatchControlProvenanceV1
        if gemini
        else AnthropicBatchControlProvenanceV1
        if anthropic
        else OpenAIBatchControlProvenanceV1
        if openai
        else BatchControlProvenanceV1
    )
    wave_receipts: dict[str, AnthropicBatchCreateReceiptV1] = {}
    if (
        isinstance(manifest, ExecutableRunManifestV14)
        and manifest.ordinary_partition is not None
    ):
        from judgmentllm.execution._anthropic_original_waves import (
            original_jobs,
            retry_create_receipts,
        )

        wave_receipts = {
            job.acceptance.submission_id: job.acceptance.create_receipt
            for job in original_jobs(repository, manifest, cut.source_manifest_sha256)
            if job.acceptance is not None
        }
        wave_receipts.update(
            (receipt.instance_id, receipt)
            for receipt in retry_create_receipts(
                repository, manifest, cut.source_manifest_sha256
            )
        )
    files: list[BatchAuditFileV1] = []

    def publish(path: Path, media_type: str) -> ArtifactIdentity:
        if not repository.managed_authority:
            return store.put_stream(_chunks(path), media_type)
        with open_regular_file(path) as stream:
            length = path.stat().st_size
            digest = file_digest(stream, "sha256").hexdigest()
        identity = ArtifactIdentity(
            sha256=digest,
            byte_length=length,
            media_type=media_type,
            relative_path=f"objects/{digest[:2]}/{digest}",
        )
        return store.put_expected_stream(
            _chunks(path), identity, phase="publishing a managed Batch audit companion"
        )

    with (
        storage_write("staging the managed Batch audit", store.root)
        if repository.managed_authority
        else nullcontext(),
        tempfile.TemporaryDirectory(
            prefix=".batch-export-", dir=store.root
        ) as temporary,
    ):
        directory = Path(temporary)

        def companion(
            name: str,
            records: Iterator[EvidenceModel],
            record_type: type[EvidenceModel],
        ) -> None:
            path, cells = (
                directory / (name + ".jsonl"),
                directory / (name + ".csv"),
            )
            count = 0
            with (
                path.open("wb") as stream,
                cells.open("w", encoding="utf-8", newline="") as cell_stream,
            ):
                writer = csv.writer(cell_stream)
                fields = tuple(record_type.model_fields)
                writer.writerow(fields)
                for record in records:
                    stream.write(canonical_bytes(record) + b"\n")
                    data = record.model_dump(mode="json")
                    writer.writerow(
                        canonical_bytes(data[field]).decode() for field in fields
                    )
                    count += 1
            files.extend(
                (
                    BatchAuditFileV1(
                        name=path.name,
                        artifact=publish(path, "application/x-ndjson"),
                        rows=count,
                    ),
                    BatchAuditFileV1(
                        name=cells.name,
                        artifact=publish(cells, "text/csv"),
                        rows=count,
                    ),
                )
            )

        def jobs() -> Iterator[EvidenceModel]:
            for shard in (
                chain(
                    iter_verified_gemini_study_shards(repository, manifest),
                    gemini_retry_shards(repository, manifest),
                )
                if isinstance(
                    manifest,
                    (ExecutableRunManifestV20, ExecutableRunManifestV21),
                )
                else rows(
                    repository,
                    "batch_preparations",
                    run_id,
                    shard_model(manifest.batch_context),
                )
            ):
                row = connection.execute(
                    "SELECT submission_id,remote_id FROM submissions WHERE run_id=? AND batch_uid=? AND certainty='accepted'",
                    (run_id, shard.shard_id),
                ).fetchone()
                job = job_model.model_validate(
                    dict(
                        preparation=shard,
                        submission_id=row[0] if row else None,
                        remote_id=row[1] if row else None,
                    )
                )
                if (
                    isinstance(manifest, ExecutableRunManifestV20)
                    and manifest.gemini_cache_binding_version == 1
                    and isinstance(job, StudyGeminiBatchJobProvenanceV1)
                ):
                    _verify_gemini_job_at_cut(repository, store, manifest, cut, job)
                yield job

        def members() -> Iterator[EvidenceModel]:
            @lru_cache(maxsize=1)
            def source(
                submission: str,
            ) -> tuple[str, dict[str, tuple[int, str, int | None]]]:
                return _study_member_source(
                    repository,
                    store,
                    run_id,
                    cut.fact_high_water_mark,
                    submission,
                    vertex=isinstance(manifest, ExecutableRunManifestV21),
                    verify_developer_terminal=repository.managed_authority,
                )

            fixture = True
            if gemini:
                carrier = connection.execute(
                    "SELECT record_json FROM batch_facts WHERE run_id=? AND kind='cursor' "
                    "AND entity_id='gemini-carrier' AND fact_seq<=? ORDER BY fact_seq DESC LIMIT 1",
                    (run_id, cut.fact_high_water_mark),
                ).fetchone()
                fixture = (
                    carrier is None
                    or GeminiBatchCarrierV1.model_validate_json(carrier[0]).carrier
                    == "synthetic_fixture"
                )
            prepared_members = (
                (
                    member
                    for _, members in _sealed_gemini_shards(repository, manifest)
                    for member in members
                )
                if isinstance(manifest, ExecutableRunManifestV16)
                and not study_gemini
                and binds_gemini_member_outputs(manifest)
                else rows(repository, "batch_prepared_members", run_id, BatchMemberV1)
            )
            for member in prepared_members:
                row = connection.execute(
                    "SELECT record_json,receipt_sha256 FROM batch_member_receipts WHERE run_id=? AND attempt_id=?",
                    (run_id, member.attempt_id),
                ).fetchone()
                evidence = receipt_model.model_validate_json(row[0]) if row else None
                if evidence is not None:
                    if bytes_digest(canonical_bytes(evidence)) != row[1] or (
                        evidence.identity.attempt_id,
                        evidence.identity.request_uid,
                        evidence.member_key,
                    ) != (
                        member.attempt_id,
                        member.request_uid,
                        member.member_key,
                    ):
                        raise IntegrityError(
                            "batch audit member differs from its bridge"
                        )
                    evidence_store.verify(repository.get_artifact(run_id, row[1]))
                    if (
                        isinstance(manifest, ExecutableRunManifestV16)
                        and not study_gemini
                        and evidence.retained.relative_path is not None
                    ):
                        _read_gemini_audit_member(
                            store,
                            evidence,
                            fixture=fixture,
                            file_version=manifest.gemini_file_version,
                            native_comparative=manifest.native_comparative,
                        )
                    else:
                        evidence_store.verify(evidence.retained)
                    if study_gemini:
                        submission = evidence.identity.submission_id
                        source_id, positions = source(submission)
                        position = positions.get(member.member_key)
                        if (
                            evidence.source_id != source_id
                            or position is None
                            or position[:2]
                            != (
                                evidence.source_position,
                                evidence.retained.sha256,
                            )
                        ):
                            raise IntegrityError(
                                "Gemini study member differs from its original result source"
                            )
                result_ids = tuple(
                    int(r[0])
                    for r in repository.attempt_result_links(
                        run_id,
                        member.attempt_id,
                        through=cut.result_high_water_mark,
                    )
                )
                yield member_model.model_validate(
                    dict(
                        preparation=member,
                        evidence=evidence,
                        result_ids=result_ids,
                    )
                )

        def operations() -> Iterator[EvidenceModel]:
            for row in connection.execute(
                "SELECT record_json,intent_sha256 FROM batch_operations WHERE run_id=? ORDER BY rowid",
                (run_id,),
            ):
                intent = BatchOperationIntentV1.model_validate_json(row[0])
                if bytes_digest(canonical_bytes(intent)) != row[1]:
                    raise IntegrityError(
                        "batch audit intent differs from its commitment"
                    )
                evidence_store.verify(repository.get_artifact(run_id, row[1]))
                if (
                    isinstance(repository, AuthorityRepository)
                    and manifest.generation.provider != "mock"
                ):
                    read_batch_dispatch(repository, intent)
                receipt = latest(
                    repository,
                    run_id,
                    "operation",
                    intent.instance_id,
                    operation_receipt_model(manifest.batch_context, intent.kind),
                )
                if (
                    (anthropic or gemini or study_gemini)
                    and receipt is not None
                    and (
                        receipt.instance_id != intent.instance_id
                        or receipt.intent_sha256 != row[1]
                    )
                ):
                    raise IntegrityError(
                        "Anthropic Batch audit receipt differs from its intent"
                        if anthropic
                        else "Gemini Batch audit receipt differs from its intent"
                    )
                if (
                    anthropic_waves
                    and receipt is not None
                    and receipt != wave_receipts.get(intent.instance_id)
                ):
                    raise IntegrityError(
                        "Anthropic audit operation differs from its verified wave receipt"
                    )
                yield operation_model(intent=intent, receipt=receipt)

        companion("jobs", jobs(), job_model)
        companion("members", members(), member_model)
        companion("operations", operations(), operation_model)

        def controls() -> Iterator[EvidenceModel]:
            from judgmentllm.batch_models import BatchProviderPressureV1
            from judgmentllm.execution._batch_processing import (
                DEFERRAL,
                FILE_SPACE,
                PRESSURE,
                PROCESSING,
                BatchCapacityDeferralV1,
                BatchProcessingReservationV1,
                GeminiUploadReservationV1,
            )

            models = {
                "operation": BatchOperationReceiptV1,
                "stop": BatchStopV1,
                "cancel_all": BatchStopV1,
                "status": BatchStatusEvidenceV1,
                "cursor": BatchCursorV1,
                "conflict": BatchDiagnosticV1,
                "withheld": BatchDiagnosticV1,
            }
            if openai:
                models["status"] = OpenAIBatchStatusV1
            elif anthropic:
                models["status"] = AnthropicBatchStatusV1
            elif gemini:
                models["status"] = GeminiBatchJobV1
            elif isinstance(manifest, ExecutableRunManifestV20):
                models["status"] = GeminiStudyBatchJobV1
            elif isinstance(manifest, ExecutableRunManifestV21):
                models["status"] = VertexBatchStatusV1
            for sequence, kind, entity, digest, raw in connection.execute(
                "SELECT fact_seq,kind,entity_id,receipt_sha256,record_json FROM batch_facts WHERE run_id=? AND fact_seq<=? ORDER BY fact_seq",
                (run_id, cut.fact_high_water_mark),
            ):
                fields = decode_assessment_output(raw)
                if not isinstance(fields, dict):
                    if kind == "cursor":
                        raise IntegrityError("batch cursor record is invalid")
                    raise IntegrityError("batch control record is invalid")
                fields = cast(dict[str, object], fields)
                private = (
                    {
                        APPROVAL: StudyAnchor,
                        SENDER: StudySender,
                        COMPARATIVE_SENDER: ComparativeSender,
                        DIRECT_SENDER: DirectSender,
                    }.get(entity)
                    if openai and kind == "cursor"
                    else None
                )
                if (
                    repository.managed_authority
                    and (openai or anthropic)
                    and kind == "cursor"
                ):
                    from judgmentllm.execution.managed_batch_cancel import (
                        managed_cancel_evidence_model,
                    )

                    private = (
                        managed_cancel_evidence_model(entity, anthropic=anthropic)
                        or private
                    )
                if kind == "cursor" and entity.startswith(PROCESSING):
                    private = BatchProcessingReservationV1
                if kind == "cursor" and entity.startswith(DEFERRAL):
                    private = BatchCapacityDeferralV1
                if kind == "cursor" and entity.startswith(PRESSURE):
                    private = BatchProviderPressureV1
                if kind == "cursor" and entity.startswith(FILE_SPACE):
                    private = GeminiUploadReservationV1
                if kind == "cursor" and entity.startswith("result-expiry:"):
                    private = BatchResultExpiryV1
                if (
                    isinstance(manifest, ExecutableRunManifestV13)
                    and manifest.ordinary_partition is not None
                    and kind == "cursor"
                ):
                    from judgmentllm.execution._openai_original_waves import (
                        wave_record_type,
                    )

                    private = wave_record_type(entity) or private
                if (
                    anthropic
                    and kind == "cursor"
                    and entity in (HAIKU_SENDER, SONNET_SENDER)
                ):
                    private = BatchCredentialSenderV1
                if (
                    isinstance(manifest, ExecutableRunManifestV14)
                    and manifest.ordinary_partition is not None
                    and kind == "cursor"
                ):
                    from judgmentllm.execution._anthropic_original_waves import (
                        wave_record_type as anthropic_wave_record_type,
                    )

                    private = anthropic_wave_record_type(entity) or private
                if private is not None:
                    record = private.model_validate_json(raw)
                else:
                    record = _read_namespaced_control(
                        manifest, kind, entity, fields, raw
                    )
                if record is None:
                    model = models[kind]
                    tag = fields.get("record_type")
                    if study_gemini and kind == "cursor":
                        model = _gemini_study_cursor_model(entity, tag)
                    elif gemini and kind == "cursor" and isinstance(tag, str):
                        model = _GEMINI_CURSORS.get(tag, BatchCursorV1)
                    elif (
                        (openai or anthropic)
                        and kind == "cursor"
                        and isinstance(tag, str)
                    ):
                        model = (
                            _OPENAI_CONTROLS if openai else _ANTHROPIC_CURSORS
                        ).get(tag, BatchCursorV1)
                    elif (anthropic or gemini or study_gemini) and kind == "operation":
                        intent_kind = connection.execute(
                            "SELECT kind FROM batch_operations WHERE run_id=? AND instance_id=?",
                            (run_id, entity),
                        ).fetchone()
                        if intent_kind is None:
                            raise IntegrityError(
                                "Anthropic Batch operation fact lacks its intent"
                                if anthropic
                                else "Gemini Batch operation fact lacks its intent"
                            )
                        model = operation_receipt_model(
                            manifest.batch_context, intent_kind[0]
                        )
                    record = model.model_validate_json(raw)
                if (
                    canonical_bytes(record).decode() != raw
                    or bytes_digest(canonical_bytes(record)) != digest
                ):
                    raise IntegrityError("batch control evidence encoding conflicts")
                artifact = repository.get_artifact(run_id, digest)
                if isinstance(record, BatchResultExpiryV1) and (
                    not (openai or study_gemini)
                    or record.basis != "provider_file_metadata"
                    or record.file_id is None
                    or artifact.relative_path is None
                ):
                    raise IntegrityError(
                        "Batch result expiry lacks retained file evidence"
                    )
                if isinstance(record, BatchCapacityDeferralV1) and (
                    entity != DEFERRAL + record.shard_id
                    or artifact.relative_path is None
                    or connection.execute(
                        "SELECT 1 FROM batch_preparations WHERE run_id=? AND shard_id=? AND ordinal<?",
                        (run_id, record.shard_id, manifest.batch_shard_count),
                    ).fetchone()
                    is None
                ):
                    raise IntegrityError(
                        "Batch capacity deferral differs from its prepared job"
                    )
                evidence_store.verify(artifact)
                if private is not None:
                    continue
                if isinstance(record, AnthropicBatchHTTPDiagnosticV1):
                    _verify_http_diagnostic(
                        repository,
                        store,
                        run_id,
                        manifest.capture,
                        cut.source_manifest_sha256,
                        sequence,
                        entity,
                        record,
                    )
                if isinstance(manifest, ExecutableRunManifestV16) and not study_gemini:
                    _verify_gemini_control(
                        repository,
                        store,
                        run_id,
                        cut.source_manifest_sha256,
                        sequence,
                        kind,
                        entity,
                        record,
                        expanded_file_route=manifest.expanded_file_route,
                        file_version=manifest.gemini_file_version,
                    )
                yield control_model.model_validate(
                    dict(
                        fact_seq=sequence,
                        kind=kind,
                        entity_id=entity,
                        receipt_sha256=digest,
                        record=record,
                    )
                )

        companion("controls", controls(), control_model)
        for name in ("results.jsonl", "results.csv", "results_r.csv"):
            path = directory / name
            count = write_audit_results(
                repository, run_id, cut, manifest.task_kind, path
            )
            files.append(
                BatchAuditFileV1(
                    name=name,
                    artifact=publish(
                        path,
                        "application/x-ndjson"
                        if name == "results.jsonl"
                        else "text/csv",
                    ),
                    rows=count,
                )
            )
    return bundle_model(
        run_id=run_id, bundle_id=identifier, cut=cut, files=tuple(files)
    )


def _verify_named_http_diagnostics(
    repository: Repository,
    store: ArtifactStore,
    capture: str,
    bundle: BatchAuditManifestV3,
) -> None:
    for sequence, entity, digest, raw in repository.connection.execute(
        "SELECT fact_seq,entity_id,receipt_sha256,record_json FROM batch_facts "
        "WHERE run_id=? AND kind='status' AND entity_id LIKE 'anthropic-http:%' AND fact_seq<=?",
        (bundle.run_id, bundle.cut.fact_high_water_mark),
    ):
        diagnostic = AnthropicBatchHTTPDiagnosticV1.model_validate_json(raw)
        if (
            canonical_bytes(diagnostic) != raw.encode()
            or _read_audit_metadata(repository, store, bundle.run_id, digest)
            != raw.encode()
        ):
            raise IntegrityError("Anthropic Batch HTTP diagnostic encoding differs")
        _verify_http_diagnostic(
            repository,
            store,
            bundle.run_id,
            capture,
            bundle.cut.source_manifest_sha256,
            sequence,
            entity,
            diagnostic,
        )


def _verify_http_diagnostic(
    repository: Repository,
    store: ArtifactStore,
    run_id: str,
    capture: str,
    manifest_sha256: str,
    fact_seq: int,
    entity: str,
    record: AnthropicBatchHTTPDiagnosticV1,
) -> None:
    if entity != "anthropic-http:" + record.call_id:
        raise IntegrityError("Anthropic Batch HTTP diagnostic call differs")
    shard = None
    if record.submission_id is not None:
        submission = repository.connection.execute(
            "SELECT batch_uid,remote_id,certainty FROM submissions WHERE run_id=? AND submission_id=?",
            (run_id, record.submission_id),
        ).fetchone()
        if (
            submission is None
            or submission[0] is None
            or (submission[1], submission[2]) != (record.job_id, "accepted")
        ):
            raise IntegrityError("Anthropic Batch HTTP diagnostic job differs")
        shard = str(submission[0])
        if record.source_id is not None and record.source_id != batch_source_id(
            manifest_sha256, shard, record.submission_id
        ):
            raise IntegrityError("Anthropic Batch HTTP diagnostic source differs")
    if record.intent_id is not None:
        row = repository.connection.execute(
            "SELECT intent_sha256 FROM batch_operations WHERE run_id=? AND instance_id=?",
            (run_id, record.intent_id),
        ).fetchone()
        if row is not None:
            intent = BatchOperationIntentV1.model_validate_json(
                _read_audit_metadata(repository, store, run_id, row[0])
            )
        elif (
            repository.managed_authority
            and record.stage == "cancel"
            and record.submission_id is not None
        ):
            from judgmentllm.execution.managed_batch_cancel import (
                checked_cancel_diagnostic_intent,
            )

            intent = checked_cancel_diagnostic_intent(
                repository, run_id, record.submission_id, fact_seq
            )
        else:
            intent = None
        if intent is None:
            raise IntegrityError("Anthropic Batch HTTP diagnostic lacks its intent")
        if (
            intent.run_id != run_id
            or intent.instance_id != record.intent_id
            or intent.manifest_sha256 != manifest_sha256
            or intent.service_id != "anthropic-v1"
            or intent.sequence != 1
            or intent.kind != ("create" if record.stage == "create" else "cancel")
            or intent.remote_id != record.job_id
            or (shard is not None and intent.shard_id != shard)
        ):
            raise IntegrityError("Anthropic Batch HTTP diagnostic intent differs")
    if record.body is not None:
        if (record.body.relative_path is not None) != (
            capture == "full"
        ) or repository.get_registered_artifact(
            run_id, record.body.sha256
        ) != record.body:
            raise IntegrityError("Anthropic Batch HTTP diagnostic retention differs")
        (
            repository.receipt_store(run_id) if repository.managed_authority else store
        ).verify(record.body)
    if record.headers_sha256 is not None:
        row = repository.connection.execute(
            "SELECT 1 FROM batch_facts WHERE run_id=? AND kind='status' AND entity_id=? AND receipt_sha256=? AND fact_seq<?",
            (run_id, entity, record.headers_sha256, fact_seq),
        ).fetchone()
        if row is None:
            raise IntegrityError("Anthropic Batch HTTP diagnostic lacks its headers")
        header = AnthropicBatchHTTPDiagnosticV1.model_validate_json(
            _read_audit_metadata(repository, store, run_id, record.headers_sha256)
        )
        common = (
            "call_id",
            "stage",
            "intent_id",
            "submission_id",
            "job_id",
            "source_id",
            "http_status",
            "request_id",
        )
        if header.phase != "headers" or any(
            getattr(header, name) != getattr(record, name) for name in common
        ):
            raise IntegrityError("Anthropic Batch HTTP diagnostic headers differ")


def _gemini_fact_at(
    repository: Repository,
    store: ArtifactStore,
    run_id: str,
    limit: int,
    kind: str,
    entity: str,
    digest: str | None = None,
) -> bytes:
    row = repository.connection.execute(
        "SELECT receipt_sha256 FROM batch_facts "
        "WHERE run_id=? AND kind=? AND entity_id=? AND fact_seq<=? "
        "AND (? IS NULL OR receipt_sha256=?) ORDER BY fact_seq DESC LIMIT 1",
        (run_id, kind, entity, limit, digest, digest),
    ).fetchone()
    if row is None:
        raise IntegrityError("Gemini Batch audit lacks associated evidence")
    return _read_audit_metadata(repository, store, run_id, row[0])


def _verify_gemini_control(
    repository: Repository,
    store: ArtifactStore,
    run_id: str,
    seal: str,
    sequence: int,
    kind: str,
    entity: str,
    record: EvidenceModel,
    *,
    expanded_file_route: BatchRoute | None,
    file_version: GeminiFileVersion,
) -> None:
    from judgmentllm.execution.gemini_batch import (
        ADMISSION,
        CARRIER,
        EOF,
        FAILURE,
        FILE,
        HTTP,
        SELECTION,
        SOURCE,
        cursor_for,
        file_binding,
    )

    def retained(event: str, key: str, digest: str | None = None) -> bytes:
        return _gemini_fact_at(
            repository, store, run_id, sequence - 1, event, key, digest
        )

    def intent(scope: str, operation: str, shard_id: str | None = None) -> str:
        row = repository.connection.execute(
            "SELECT record_json,intent_sha256 FROM batch_operations "
            "WHERE run_id=? AND instance_id=? AND kind=?",
            (run_id, scope, operation),
        ).fetchone()
        if row is None:
            raise IntegrityError("Gemini Batch audit lacks its original intent")
        parsed = BatchOperationIntentV1.model_validate_json(row[0])
        if (
            (parsed.run_id, parsed.instance_id, parsed.kind, parsed.manifest_sha256)
            != (run_id, scope, operation, seal)
            or shard_id is not None
            and parsed.shard_id != shard_id
            or bytes_digest(canonical_bytes(parsed)) != row[1]
            or _read_audit_metadata(repository, store, run_id, row[1])
            != canonical_bytes(parsed)
        ):
            raise IntegrityError("Gemini Batch audit intent differs")
        return row[1]

    def accepted(
        identity: str, shard_id: str | None = None
    ) -> GeminiBatchCreateReceiptV1:
        original = intent(identity, "create", shard_id)
        receipt = GeminiBatchCreateReceiptV1.model_validate_json(
            retained("operation", identity)
        )
        if (receipt.instance_id, receipt.intent_sha256, receipt.outcome) != (
            identity,
            original,
            "accepted",
        ):
            raise IntegrityError("Gemini Batch audit lacks its accepted job")
        verify_create_carrier(receipt)
        return receipt

    def carrier_at_cut() -> str | None:
        prior_carrier = repository.connection.execute(
            "SELECT receipt_sha256 FROM batch_facts WHERE run_id=? AND kind='cursor' "
            "AND entity_id=? AND fact_seq<? ORDER BY fact_seq DESC LIMIT 1",
            (run_id, CARRIER, sequence),
        ).fetchone()
        return prior_carrier[0] if prior_carrier is not None else None

    def verify_create_carrier(receipt: GeminiBatchCreateReceiptV1) -> None:
        carrier_sha = carrier_at_cut()
        if (
            carrier_sha is not None
            and not GeminiBatchCarrierV1.model_validate_json(
                retained("cursor", CARRIER, carrier_sha)
            ).authenticated
        ):
            carrier_sha = None
        if receipt.carrier_sha256 != carrier_sha:
            raise IntegrityError("Gemini Batch audit create carrier differs")

    expected_kind, expected_entity = kind, entity
    if isinstance(record, GeminiBatchCarrierV1):
        if (
            carrier_at_cut() is not None
            or (record.run_id, record.manifest_sha256) != (run_id, seal)
            or expanded_file_route is not None
            and record.route != expanded_file_route
        ):
            raise IntegrityError("Gemini Batch audit carrier differs from the run")
        expected_kind, expected_entity = "cursor", CARRIER
    elif isinstance(record, GeminiBatchHTTPV1):
        if record.carrier_sha256 != carrier_at_cut():
            raise IntegrityError("Gemini Batch audit HTTP carrier differs from its cut")
        expected_kind, expected_entity = (
            "cursor",
            HTTP + record.call_id + ":" + record.phase,
        )
        if record.stage in ("start", "finalize", "input"):
            intent(record.scope_id, "upload")
        elif record.stage == "create":
            intent(record.scope_id, "create")
        else:
            accepted(record.scope_id)
        if record.header_sha256 is not None:
            header = GeminiBatchHTTPV1.model_validate_json(
                retained(
                    "cursor", HTTP + record.call_id + ":headers", record.header_sha256
                )
            )
            if header != record.model_copy(
                update={
                    "phase": "headers",
                    "header_sha256": None,
                    "outcome": None,
                }
            ):
                raise IntegrityError("Gemini Batch audit headers differ")
    elif isinstance(record, GeminiBatchCreateReceiptV1):
        verify_create_carrier(record)
        expected_kind, expected_entity = "operation", record.instance_id
        upload = BatchOperationReceiptV1.model_validate_json(
            retained(
                "operation",
                record.input.upload_intent,
                record.input.upload_receipt,
            )
        )
        if record.intent_sha256 != intent(record.instance_id, "create") or (
            upload.outcome,
            upload.remote_id,
            upload.intent_sha256,
        ) != (
            "accepted",
            record.input.file,
            intent(record.input.upload_intent, "upload"),
        ):
            raise IntegrityError("Gemini Batch audit create binding differs")
    elif isinstance(record, BatchOperationReceiptV1):
        expected_kind, expected_entity = "operation", record.instance_id
        if record.outcome != "accepted" or record.intent_sha256 != intent(
            record.instance_id, "upload"
        ):
            raise IntegrityError("Gemini Batch audit upload binding differs")
    elif isinstance(record, GeminiBatchJobV1):
        expected_kind, expected_entity = "status", record.submission_id
        receipt = accepted(record.submission_id)
        if (record.remote_id, record.model, record.input_file, record.member_count) != (
            receipt.remote_id,
            receipt.model,
            receipt.input.file,
            receipt.member_count,
        ):
            raise IntegrityError("Gemini Batch audit job differs")
    elif isinstance(record, GeminiBatchFileV1):
        expected_kind, expected_entity = "cursor", FILE + record.submission_id
        status = GeminiBatchJobV1.model_validate_json(
            retained("status", record.submission_id, record.status_sha256)
        )
        if record != file_binding(
            status,
            accepted(record.submission_id),
            record.size,
            file_version=file_version,
        ):
            raise IntegrityError("Gemini Batch audit File binding differs")
    elif isinstance(record, GeminiBatchEOFV1):
        expected_kind, expected_entity = "cursor", EOF + record.binding.submission_id
        if type(record) is not EOF_MODELS[file_version] or canonical_bytes(
            record.binding
        ) != retained("cursor", FILE + record.binding.submission_id):
            raise IntegrityError("Gemini Batch audit EOF lacks its File")
        if record.scan is not None:
            carrier = GeminiBatchCarrierV1.model_validate_json(
                retained("cursor", CARRIER)
            )
            members = repository.connection.execute(
                "SELECT m.member_key FROM batch_prepared_members m JOIN batch_operations o "
                "USING(run_id,shard_id) WHERE o.run_id=? AND o.kind='create' AND o.instance_id=?",
                (run_id, record.binding.submission_id),
            )
            if not (
                carrier.route == expanded_file_route
                if expanded_file_route is not None
                else carrier.route == "developer_wire_fixture" or carrier.authenticated
            ) or {row[0] for row in members} != {
                *(row.key for row in record.rows),
                *record.scan.invalid_keys,
                *record.scan.conflicting_keys,
                *record.scan.missing_keys,
            }:
                raise IntegrityError(
                    "Gemini Batch audit scan differs from its carrier or sealed members"
                )
    elif isinstance(record, BatchCursorV1):
        expected_kind, expected_entity = "cursor", SOURCE + record.submission_id
        proof = EOF_MODELS[file_version].model_validate_json(
            retained("cursor", EOF + record.submission_id, record.index_sha256)
        )
        if record.position > len(proof.rows) or record != cursor_for(
            proof, run_id, record.position
        ):
            raise IntegrityError("Gemini Batch audit cursor differs")
    elif isinstance(record, GeminiBatchAdmissionV1):
        if not entity.startswith(ADMISSION):
            raise IntegrityError("Gemini Batch audit admission namespace differs")
        binding = FILE_MODELS[file_version].model_validate_json(
            retained("cursor", FILE + entity[len(ADMISSION) :])
        )
        if binding.source_id != record.source_id:
            raise IntegrityError("Gemini Batch audit admission differs")
        expected_kind, expected_entity = "cursor", ADMISSION + binding.submission_id
        repeated_retry = False
        if file_version == 3 and record.sequence > 1:
            previous_raw = retained("cursor", expected_entity)
            previous = GeminiBatchAdmissionV1.model_validate_json(previous_raw)
            if (
                record.sequence != previous.sequence + 1
                or record.source_id != previous.source_id
                or record.frontier < previous.frontier
                or previous.had_eof
                and not record.had_eof
            ):
                raise IntegrityError("Gemini Batch audit admission sequence differs")
            progressed = (
                record.frontier > previous.frontier
                or record.had_eof
                and not previous.had_eof
            )
            stalls = 1 if progressed else min(previous.stalls + 1, 3)
            repeated_retry = not progressed and previous.stalls == 3
            if record.stalls != stalls or (
                repeated_retry and record.retry_of != bytes_digest(previous_raw)
            ):
                raise IntegrityError(
                    "Gemini Batch audit download retry differs from its admission"
                )
        if (record.retry_of is not None) != repeated_retry or (
            repeated_retry
            and repository.connection.execute(
                "SELECT 1 FROM batch_facts WHERE run_id=? AND kind='stop' AND fact_seq<? LIMIT 1",
                (run_id, sequence),
            ).fetchone()
            is not None
        ):
            raise IntegrityError(
                "Gemini Batch audit download retry differs from its admission"
            )
    elif isinstance(record, GeminiBatchFailureV1):
        expected_kind, expected_entity = "cursor", FAILURE + record.submission_id
        accepted(record.submission_id)
    elif isinstance(record, GeminiBatchSelectionV1):
        expected_kind, expected_entity = "cursor", SELECTION + record.invocation_id
        receipt = accepted(record.submission_id, record.shard_id)
        job = GeminiBatchJobV1.model_validate_json(
            retained("status", record.submission_id)
        )
        previous = repository.connection.execute(
            "SELECT entity_id,record_json FROM batch_facts WHERE run_id=? AND kind='cursor' "
            "AND entity_id LIKE ? AND fact_seq<? ORDER BY fact_seq DESC LIMIT 1",
            (run_id, SELECTION + "%", sequence),
        ).fetchone()
        preceding = (
            GeminiBatchSelectionV1.model_validate_json(
                retained("cursor", previous[0])
            ).sequence
            if previous is not None
            else 0
        )
        shard = repository.connection.execute(
            "SELECT receipt_sha256,record_json FROM batch_preparations "
            "WHERE run_id=? AND shard_id=? AND ordinal=?",
            (run_id, record.shard_id, record.ordinal),
        ).fetchone()
        blocked = repository.connection.execute(
            "SELECT 1 FROM batch_facts WHERE run_id=? AND kind='cursor' AND fact_seq<? "
            "AND (entity_id=? OR "
            "(entity_id=? AND (?=0 OR json_extract(record_json,'$.code') IS NOT 'collection_no_progress')) "
            "OR (entity_id=? AND json_extract(record_json,'$.exhausted')=1)) LIMIT 1",
            (
                run_id,
                sequence,
                expected_entity,
                FAILURE + record.submission_id,
                file_version == 3,
                SOURCE + record.submission_id,
            ),
        ).fetchone()
        if (
            record.manifest_sha256 != seal
            or record.sequence != preceding + 1
            or shard is None
            or _read_audit_metadata(repository, store, run_id, shard[0])
            != shard[1].encode()
            or blocked is not None
            or (
                job.state,
                job.submission_id,
                job.remote_id,
                job.model,
                job.input_file,
                job.member_count,
            )
            != (
                "completed",
                receipt.instance_id,
                receipt.remote_id,
                receipt.model,
                receipt.input.file,
                receipt.member_count,
            )
        ):
            raise IntegrityError("Gemini Batch audit selection mark differs")
    if (kind, entity) != (expected_kind, expected_entity):
        raise IntegrityError("Gemini Batch audit control identity differs")


def _verify_named_gemini_controls(
    repository: Repository,
    store: ArtifactStore,
    bundle: BatchAuditManifestV4,
    *,
    expanded_file_route: BatchRoute | None,
    file_version: GeminiFileVersion,
) -> None:
    companion = next(file for file in bundle.files if file.name == "controls.jsonl")
    path = _gemini_audit_path(store, companion)
    facts = repository.connection.execute(
        "SELECT fact_seq,kind,entity_id,receipt_sha256,record_json FROM batch_facts "
        "WHERE run_id=? AND fact_seq<=? ORDER BY fact_seq",
        (bundle.run_id, bundle.cut.fact_high_water_mark),
    )
    count = 0
    with closing(audit_lines(path, companion)) as source:
        for line, row in zip_longest(source, facts):
            if line is None or row is None:
                raise IntegrityError("Gemini Batch named audit control set differs")
            control = GeminiBatchControlProvenanceV1.model_validate_json(line)
            record = canonical_bytes(control.record)
            if (
                canonical_bytes(control) + b"\n" != line
                or (
                    control.fact_seq,
                    control.kind,
                    control.entity_id,
                    control.receipt_sha256,
                    record.decode(),
                )
                != tuple(row)
                or bytes_digest(record) != control.receipt_sha256
                or _read_audit_metadata(
                    repository, store, bundle.run_id, control.receipt_sha256
                )
                != record
            ):
                raise IntegrityError("Gemini Batch named audit evidence differs")
            _verify_gemini_control(
                repository,
                store,
                bundle.run_id,
                bundle.cut.source_manifest_sha256,
                control.fact_seq,
                control.kind,
                control.entity_id,
                control.record,
                expanded_file_route=expanded_file_route,
                file_version=file_version,
            )
            count += 1
    if count != companion.rows:
        raise IntegrityError("Gemini Batch named audit row count differs")


def _sealed_gemini_shards(
    repository: Repository, manifest: ExecutableRunManifestV16
) -> Iterator[tuple[GeminiBatchExecutionShardV1, tuple[BatchMemberV1, ...]]]:
    run_id = manifest.run_id
    sealed = rows(repository, "batch_prepared_members", run_id, BatchMemberV1)
    index = sha256(b"judgmentllm.batch-index.v1\n")
    position = shard_count = 0
    for shard in rows(
        repository, "batch_preparations", run_id, GeminiBatchExecutionShardV1
    ):
        if (shard.run_id, shard.ordinal, shard.context) != (
            run_id,
            shard_count,
            manifest.batch_context,
        ) or shard.member_count > manifest.batch_context.limits.max_members:
            raise IntegrityError("Gemini Batch audit shard differs from the seal")
        members = tuple(islice(sealed, shard.member_count))
        crosswalk = repository.connection.execute(
            "SELECT position,attempt_id FROM batch_members WHERE run_id=? AND batch_uid=? "
            "ORDER BY position LIMIT ?",
            (run_id, shard.shard_id, shard.member_count + 1),
        )
        if (
            len(members) != shard.member_count
            or shard_membership_digest(manifest, members) != shard.membership_sha256
            or tuple((row[0], row[1]) for row in crosswalk)
            != tuple(
                (offset, member.attempt_id) for offset, member in enumerate(members)
            )
        ):
            raise IntegrityError("Gemini Batch audit membership differs from the seal")
        for member in members:
            if (
                (member.run_id, member.shard_id, member.position)
                != (run_id, shard.shard_id, position)
                or member.member_key
                != semantic_digest(
                    "batch-member-key-v1",
                    [run_id, member.request_uid, member.attempt_id],
                )
                or repository.get_attempt(run_id, member.attempt_id).request_uid
                != member.request_uid
            ):
                raise IntegrityError("Gemini Batch audit member differs from the seal")
            position += 1
        index.update(canonical_bytes(shard) + b"\n")
        shard_count += 1
        yield shard, members
    if next(sealed, None) is not None or (shard_count, position, index.hexdigest()) != (
        manifest.batch_shard_count,
        manifest.batch_member_count,
        manifest.batch_index_sha256,
    ):
        raise IntegrityError("Gemini Batch audit preparation index differs")


def _verify_gemini_job_at_cut(
    repository: Repository,
    store: ArtifactStore,
    manifest: ExecutableRunManifestV16,
    cut: BatchAuditCutV1,
    job: GeminiBatchJobProvenanceV1 | StudyGeminiBatchJobProvenanceV1,
) -> GeminiBatchCreateReceiptV1 | None:
    from judgmentllm.execution.gemini_batch import GeminiBatchSession
    from judgmentllm.gemini_transport import model_path
    from judgmentllm.providers.gemini_batch import create_body

    run_id, shard = manifest.run_id, job.preparation
    submissions = repository.connection.execute(
        "SELECT s.submission_id,s.remote_id,s.correlation_id,s.payload_sha256 "
        "FROM submissions s JOIN events e ON e.run_id=s.run_id "
        "AND e.entity_kind='submission' AND e.entity_id=s.submission_id "
        "AND e.kind='transition' AND e.new_state='acknowledged' AND e.event_seq<=? "
        "WHERE s.run_id=? AND s.batch_uid=? AND s.certainty='accepted' LIMIT 2",
        (cut.event_high_water_mark, run_id, shard.shard_id),
    ).fetchall()
    if len(submissions) > 1 or (job.submission_id, job.remote_id) != (
        tuple(submissions[0])[:2] if submissions else (None, None)
    ):
        raise IntegrityError(
            "Gemini Batch audit job differs from its submission at the cut"
        )
    creates = repository.connection.execute(
        "SELECT o.record_json,o.intent_sha256,f.receipt_sha256 "
        "FROM batch_operations o JOIN batch_facts f ON f.run_id=o.run_id "
        "AND f.kind='operation' AND f.entity_id=o.instance_id AND f.fact_seq<=? "
        "WHERE o.run_id=? AND o.shard_id=? AND o.kind='create' LIMIT 2",
        (cut.fact_high_water_mark, run_id, shard.shard_id),
    ).fetchall()
    if not submissions and not creates:
        return None
    if len(creates) != 1 or not submissions:
        raise IntegrityError(
            "Gemini Batch audit job lacks its original acceptance at the cut"
        )
    intent_json, intent_digest, receipt_digest = creates[0]
    intent = BatchOperationIntentV1.model_validate_json(intent_json)
    create_model = (
        GeminiStudyBatchCreateReceiptV1
        if isinstance(manifest, ExecutableRunManifestV20)
        else GeminiBatchCreateReceiptV1
    )
    receipt = create_model.model_validate_json(
        _read_audit_metadata(repository, store, run_id, receipt_digest)
    )
    if (receipt.instance_id, receipt.remote_id, receipt.outcome) != (
        job.submission_id,
        job.remote_id,
        "accepted",
    ) or (receipt.instance_id, receipt.intent_sha256) != (
        intent.instance_id,
        intent_digest,
    ):
        raise IntegrityError(
            "Gemini Batch audit job differs from its original create receipt"
        )
    expected_input = shard.input
    if (
        isinstance(manifest, ExecutableRunManifestV20)
        and manifest.gemini_cache_binding_version == 1
    ):
        from judgmentllm.execution._managed_gemini_cache import read_gemini_cache_spool

        if not repository.managed_authority or receipt.carrier_sha256 is None:
            raise IntegrityError(
                "Gemini named-cache audit requires its original managed carrier"
            )
        carrier = GeminiBatchCarrierV1.model_validate_json(
            _read_audit_metadata(repository, store, run_id, receipt.carrier_sha256)
        )
        if (carrier.run_id, carrier.manifest_sha256, carrier.carrier) != (
            run_id,
            cut.source_manifest_sha256,
            "configured_credential",
        ) or carrier.credential_binding_sha256 is None:
            raise IntegrityError(
                "Gemini named-cache audit carrier differs from its seal"
            )
        expected_input = read_gemini_cache_spool(
            repository,
            manifest,
            shard,
            receipt.input.sha256,
            carrier.credential_binding_sha256,
        )
    upload = repository.connection.execute(
        "SELECT 1 FROM batch_operations WHERE run_id=? AND instance_id=? "
        "AND shard_id=? AND kind='upload' AND sequence=1 "
        "AND json_extract(record_json,'$.payload_sha256')=?",
        (run_id, receipt.input.upload_intent, shard.shard_id, expected_input.sha256),
    ).fetchone()
    if (
        (intent.shard_id, intent.service_id, intent.sequence, intent.remote_id)
        != (shard.shard_id, shard.context.service_id, 1, receipt.input.file)
        or (submissions[0]["correlation_id"], submissions[0]["payload_sha256"])
        != (intent.instance_id, intent.payload_sha256)
        or intent.payload_sha256 != bytes_digest(create_body(receipt.input.file))
        or (
            receipt.input.sha256,
            receipt.input.size,
            receipt.member_count,
            receipt.model,
        )
        != (
            expected_input.sha256,
            expected_input.byte_length,
            shard.member_count,
            model_path(shard.context.model),
        )
        or upload is None
    ):
        raise IntegrityError(
            "Gemini Batch audit create differs from its sealed input File"
        )
    if (
        read_reference(
            repository,
            run_id,
            GeminiBatchSession.receipt_reference(receipt.instance_id),
            create_model,
            registered=store.bounded_reads,
        )
        != receipt
    ):
        raise IntegrityError(
            "Gemini Batch audit lacks its original named create receipt"
        )
    return receipt


def _read_gemini_audit_member(
    store: ArtifactStore,
    evidence: BatchMemberReceiptV1,
    *,
    fixture: bool,
    file_version: GeminiFileVersion,
    native_comparative: bool,
) -> None:
    from judgmentllm._gemini_batch_wire import MEDIA_LIMIT
    from judgmentllm.batch_models import GEMINI_STREAM_RESULT_RECORD_BYTES
    from judgmentllm.execution.gemini_batch import read_retained_member

    if store.bounded_reads:
        store.verify(evidence.retained)
    try:
        _, (_, response, reported, _, exact) = read_retained_member(
            store,
            evidence.retained,
            evidence.member_key,
            fixture=fixture,
            record_limit=GEMINI_STREAM_RESULT_RECORD_BYTES
            if file_version == 3
            else MEDIA_LIMIT,
            native_comparative=native_comparative and file_version == 3,
        )
    except BatchWireError:
        raise IntegrityError("Gemini Batch audit retained member is unsafe") from None
    if (response.kind, response.observation_key, exact) != (
        evidence.kind,
        evidence.observation_key,
        evidence.disposition == "exact",
    ):
        raise IntegrityError(
            "Gemini Batch audit retained member differs from its receipt"
        )
    usage = reported.model_dump(exclude={"schema_version"})
    if usage != evidence.usage.model_dump(include=set(usage)):
        raise IntegrityError(
            "Gemini Batch audit retained usage differs from its receipt"
        )


def _verify_gemini_member_at_cut(
    repository: Repository,
    store: ArtifactStore,
    bundle: BatchAuditManifestV4,
    capture: str,
    link: BatchMemberProvenanceV1,
    receipt: GeminiBatchCreateReceiptV1 | None,
    *,
    proof: GeminiBatchEOFV1 | None,
    first: int | None,
    create_sha256: str | None,
    file_version: GeminiFileVersion,
    native_comparative: bool,
) -> bool:
    run_id, cut, member, evidence = (
        bundle.run_id,
        bundle.cut,
        link.preparation,
        link.evidence,
    )
    bridge = repository.connection.execute(
        "SELECT b.* FROM batch_member_receipts b JOIN events e ON e.run_id=b.run_id "
        "AND e.entity_kind='observation' AND e.entity_id=b.observation_id "
        "AND e.kind='observation_recorded' AND e.event_seq<=? "
        "WHERE b.run_id=? AND b.attempt_id=? LIMIT 2",
        (cut.event_high_water_mark, run_id, member.attempt_id),
    ).fetchall()
    if len(bridge) != int(evidence is not None):
        raise IntegrityError(
            "Gemini Batch audit member receipt does not belong to the cut"
        )
    results = repository.connection.execute(
        "SELECT result_seq,observation_id FROM results WHERE run_id=? AND attempt_id=? "
        "AND result_seq<=? ORDER BY result_seq",
        (run_id, member.attempt_id, cut.result_high_water_mark),
    ).fetchall()
    if tuple(row[0] for row in results) != link.result_ids or any(
        evidence is None or row[1] != evidence.identity.observation_id
        for row in results
    ):
        raise IntegrityError("Gemini Batch audit member results differ from the cut")
    if evidence is None:
        return False
    raw = canonical_bytes(evidence)
    digest = bytes_digest(raw)
    identity = evidence.identity
    original = bridge[0]
    if identity.observation_id is None:
        raise IntegrityError("Gemini Batch audit member lacks its observation")
    observation = repository.get_observation(run_id, identity.observation_id)
    if (
        (
            identity.run_id,
            identity.request_uid,
            identity.attempt_id,
            evidence.member_key,
            evidence.capture,
        )
        != (run_id, member.request_uid, member.attempt_id, member.member_key, capture)
        or (
            original["submission_id"],
            original["shard_id"],
            original["member_key"],
            original["observation_id"],
            original["observation_key"],
            original["receipt_sha256"],
            original["record_json"],
        )
        != (
            identity.submission_id,
            member.shard_id,
            member.member_key,
            identity.observation_id,
            evidence.observation_key,
            digest,
            raw.decode(),
        )
        or (
            observation.submission_id,
            observation.attempt_id,
            observation.kind,
            observation.observation_key,
            observation.raw_sha256,
        )
        != (
            identity.submission_id,
            identity.attempt_id,
            evidence.kind,
            evidence.observation_key,
            evidence.retained.sha256,
        )
        or identity.observation_id
        != semantic_digest(
            "batch-observation-id-v1", [identity.submission_id, member.member_key]
        )
        or evidence.observation_key
        != semantic_digest(
            "batch-observation-v1",
            [member.member_key, "output" if evidence.kind == "response" else "error"],
        )
        or _read_audit_metadata(repository, store, run_id, digest) != raw
    ):
        raise IntegrityError("Gemini Batch audit member observation bridge differs")
    if receipt is None or receipt.instance_id != identity.submission_id:
        raise IntegrityError("Gemini Batch audit member differs from its accepted job")
    if (
        proof is None
        or (
            proof.binding.submission_id,
            proof.binding.create_sha256,
            proof.binding.source_id,
        )
        != (
            identity.submission_id,
            create_sha256,
            evidence.source_id,
        )
        or first is None
        or evidence.source_position != first
    ):
        raise IntegrityError(
            "Gemini Batch audit member differs from its screened position"
        )
    row = proof.rows[first]
    if (
        evidence.retained.sha256 != row.screened_sha256
        or (evidence.original.sha256 if evidence.original is not None else None)
        != row.original_sha256
        or evidence.disposition
        != ("exact" if row.original_sha256 is not None else "redacted")
        or (evidence.retained.relative_path is not None) != (capture == "full")
    ):
        raise IntegrityError("Gemini Batch audit member disposition differs")
    artifact = repository.connection.execute(
        "SELECT sha256,byte_length,media_type,relative_path FROM artifacts WHERE run_id=? AND sha256=?",
        (run_id, evidence.retained.sha256),
    ).fetchone()
    if (
        artifact is None
        or ArtifactIdentity.model_validate(dict(artifact)) != evidence.retained
    ):
        raise IntegrityError("Gemini Batch audit retained identity differs")
    if capture == "full":
        _read_gemini_audit_member(
            store,
            evidence,
            fixture=receipt.carrier_sha256 is None,
            file_version=file_version,
            native_comparative=native_comparative,
        )
    return True


def _verify_named_gemini_jobs_and_members(
    repository: Repository,
    store: ArtifactStore,
    manifest: ExecutableRunManifestV16,
    bundle: BatchAuditManifestV4,
) -> None:
    from judgmentllm.execution.gemini_batch import EOF

    files = {file.name: file for file in bundle.files}
    job_file, member_file = files["jobs.jsonl"], files["members.jsonl"]
    job_path, member_path = (
        _gemini_audit_path(store, job_file),
        _gemini_audit_path(store, member_file),
    )
    jobs = members = receipts = 0
    with (
        closing(audit_lines(job_path, job_file)) as job_lines,
        closing(audit_lines(member_path, member_file)) as member_lines,
    ):
        for line, prepared in zip_longest(
            job_lines, _sealed_gemini_shards(repository, manifest)
        ):
            if line is None or prepared is None:
                raise IntegrityError("Gemini Batch named audit job set differs")
            shard, prepared_members = prepared
            job = GeminiBatchJobProvenanceV1.model_validate_json(line)
            if canonical_bytes(job) + b"\n" != line or job.preparation != shard:
                raise IntegrityError(
                    "Gemini Batch named audit job differs from the seal"
                )
            receipt = _verify_gemini_job_at_cut(
                repository, store, manifest, bundle.cut, job
            )
            create_sha256 = (
                bytes_digest(canonical_bytes(receipt)) if receipt is not None else None
            )
            proof = None
            positions: dict[str, int] = {}
            for member in prepared_members:
                line = next(member_lines, None)
                if line is None:
                    raise IntegrityError("Gemini Batch named audit member set differs")
                link = BatchMemberProvenanceV1.model_validate_json(line)
                if canonical_bytes(link) + b"\n" != line or link.preparation != member:
                    raise IntegrityError("Gemini Batch named audit preparation differs")
                if link.evidence is not None and receipt is not None and proof is None:
                    proof = EOF_MODELS[
                        manifest.gemini_file_version
                    ].model_validate_json(
                        _gemini_fact_at(
                            repository,
                            store,
                            bundle.run_id,
                            bundle.cut.fact_high_water_mark,
                            "cursor",
                            EOF + receipt.instance_id,
                        )
                    )
                    positions = first_result_positions(proof)
                receipts += _verify_gemini_member_at_cut(
                    repository,
                    store,
                    bundle,
                    manifest.capture,
                    link,
                    receipt,
                    proof=proof,
                    first=positions.get(member.member_key),
                    create_sha256=create_sha256,
                    file_version=manifest.gemini_file_version,
                    native_comparative=manifest.native_comparative,
                )
                members += 1
            jobs += 1
        if next(member_lines, None) is not None:
            raise IntegrityError("Gemini Batch named audit member set differs")
    if jobs != job_file.rows:
        raise IntegrityError("Gemini Batch named audit job count differs")
    if (members, receipts) != (member_file.rows, bundle.cut.member_receipt_count):
        raise IntegrityError("Gemini Batch named audit member count differs")


def _verify_named_gemini_operations(
    repository: Repository, store: ArtifactStore, bundle: BatchAuditManifestV4
) -> None:
    run_id, cut = bundle.run_id, bundle.cut
    original = repository.connection.execute(
        "SELECT o.intent_sha256, o.record_json, "
        "(SELECT record_json FROM batch_facts f WHERE f.run_id=o.run_id "
        "AND f.kind='operation' AND f.entity_id=o.instance_id AND f.fact_seq<=? "
        "ORDER BY fact_seq DESC LIMIT 1) AS receipt "
        "FROM batch_operations o JOIN events e ON e.run_id=o.run_id "
        "AND e.entity_kind='artifact' AND e.entity_id=o.intent_sha256 "
        "AND e.kind='artifact_registered' AND e.event_seq<=? "
        "WHERE o.run_id=? ORDER BY o.rowid",
        (cut.fact_high_water_mark, cut.event_high_water_mark, run_id),
    )
    companion = next(file for file in bundle.files if file.name == "operations.jsonl")
    path = _gemini_audit_path(store, companion)
    count = 0
    with closing(audit_lines(path, companion)) as lines:
        for line, row in zip_longest(lines, original):
            if line is None or row is None:
                raise IntegrityError(
                    "Gemini Batch audit operation set differs from the cut"
                )
            operation = GeminiBatchOperationProvenanceV1.model_validate_json(line)
            intent = canonical_bytes(operation.intent)
            receipt = operation.receipt
            if (
                canonical_bytes(operation) + b"\n" != line
                or intent.decode() != row["record_json"]
                or _read_audit_metadata(repository, store, run_id, row["intent_sha256"])
                != intent
                or row["receipt"]
                != (canonical_bytes(receipt).decode() if receipt is not None else None)
            ):
                raise IntegrityError(
                    "Gemini Batch audit operation differs from the cut"
                )
            count += 1
    if count != companion.rows or count != cut.operation_count:
        raise IntegrityError("Gemini Batch audit operation count differs from the cut")


def _gemini_audit_path(store: ArtifactStore, file: BatchAuditFileV1) -> Path:
    path = store._path(file.artifact)  # pyright: ignore[reportPrivateUsage]
    if path is None:
        raise IntegrityError("Gemini Batch audit companion bytes were not retained")
    return path


def report(
    repository: Repository,
    store: ArtifactStore,
    bundle: BatchAuditManifestV1,
    settled_cut: BatchSettledCutV1 | None = None,
) -> (
    BatchAuditReportV1
    | BatchAuditReportV2
    | BatchAuditReportV3
    | BatchAuditReportV4
    | BatchAuditReportV5
):
    path = str(store.reference_path(f"batch/audits/{bundle.bundle_id}.json"))
    model = (
        BatchAuditReportV5
        if isinstance(bundle, BatchAuditManifestV5)
        else BatchAuditReportV4
        if isinstance(bundle, BatchAuditManifestV4)
        else BatchAuditReportV3
        if isinstance(bundle, BatchAuditManifestV3)
        else BatchAuditReportV2
        if isinstance(bundle, BatchAuditManifestV2)
        else BatchAuditReportV1
    )
    return model.model_validate(
        dict(
            run_id=bundle.run_id,
            run_status=repository.get_run(bundle.run_id).state,
            manifest_path=path,
            manifest=bundle,
            artifacts={"store": str(repository.root), "export": path},
            settled_cut=settled_cut,
        )
    )
