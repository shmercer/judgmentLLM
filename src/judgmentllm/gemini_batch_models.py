"""Private evidence records for the synthetic Gemini Developer Batch lifecycle."""

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from judgmentllm.batch_models import BatchOperationReceiptV1, BatchStatusEvidenceV1
from judgmentllm.evidence._base import EvidenceModel
from judgmentllm.evidence.usage import ReportedUsageInput
from judgmentllm.models import ID
from judgmentllm.persistence.models import SHA256
from judgmentllm.providers.protocol import ProviderResponse

FileName = Annotated[str, Field(pattern=r"^files/[A-Za-z0-9_-]{1,160}$")]
JobName = Annotated[str, Field(pattern=r"^batches/[A-Za-z0-9_-]{1,160}$")]
RPCCode = Annotated[int, Field(ge=1, le=16)]
MemberCount = Annotated[int, Field(ge=1, le=16)]
Stage = Literal["start", "finalize", "input", "create", "job", "file", "media"]
FixtureRoute = Literal["fixture", "developer_wire_fixture"]
FailureCode = Literal["source_integrity", "collection_no_progress"]
ScreenedBatchRow = tuple[str, ProviderResponse, ReportedUsageInput, bytes, bool]


class GeminiBatchInputV1(EvidenceModel):
    upload_intent: SHA256
    upload_receipt: SHA256
    file: FileName
    sha256: SHA256
    size: int = Field(gt=0, le=16_777_216)


class GeminiBatchCreateReceiptV1(BatchOperationReceiptV1):
    record_type: Literal["gemini_batch_create_v1"] = "gemini_batch_create_v1"
    remote_id: JobName = Field()  # pyright: ignore[reportIncompatibleVariableOverride]
    model: str
    input: GeminiBatchInputV1
    member_count: MemberCount


class GeminiBatchJobV1(BatchStatusEvidenceV1):
    record_type: Literal["gemini_batch_job_v1"] = "gemini_batch_job_v1"
    remote_id: JobName
    model: str
    input_file: FileName
    member_count: MemberCount
    provider_state: Literal[
        "pending", "running", "succeeded", "failed", "cancelled", "expired"
    ]
    output_file: FileName | None = None
    error_code: RPCCode | None = None

    @model_validator(mode="after")
    def settlement(self) -> Self:
        states = {
            "pending": "running",
            "running": "running",
            "succeeded": "completed",
            "failed": "failed",
            "cancelled": "cancelled",
            "expired": "failed",
        }
        if (
            self.state != states[self.provider_state]
            or (self.output_file is not None) != (self.state == "completed")
            or self.output_file == self.input_file
            or (self.error_code is not None) != (self.state in ("failed", "cancelled"))
        ):
            raise ValueError("Gemini Batch terminal evidence is inconsistent")
        return self


class GeminiBatchFileV1(EvidenceModel):
    record_type: Literal["gemini_batch_file_v1"] = "gemini_batch_file_v1"
    submission_id: SHA256
    create_sha256: SHA256
    status_sha256: SHA256
    source_id: SHA256
    name: FileName
    size: int = Field(ge=0, le=65_536)


class GeminiBatchRowV1(EvidenceModel):
    key: SHA256
    screened_sha256: SHA256
    original_sha256: SHA256 | None


class GeminiBatchEOFV1(EvidenceModel):
    record_type: Literal["gemini_batch_eof_v1"] = "gemini_batch_eof_v1"
    binding: GeminiBatchFileV1
    rows: tuple[GeminiBatchRowV1, ...] = Field(max_length=32)


class GeminiBatchAdmissionV1(EvidenceModel):
    record_type: Literal["gemini_batch_admission_v1"] = "gemini_batch_admission_v1"
    source_id: SHA256
    sequence: int = Field(gt=0)
    frontier: int = Field(ge=0, le=32)
    had_eof: bool
    stalls: int = Field(ge=1, le=3)


class GeminiBatchSelectionV1(EvidenceModel):
    record_type: Literal["gemini_batch_selection_v1"] = "gemini_batch_selection_v1"
    invocation_id: Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
    sequence: int = Field(gt=0)
    manifest_sha256: SHA256
    ordinal: int = Field(ge=0)
    shard_id: ID
    submission_id: SHA256


class GeminiBatchFailureV1(EvidenceModel):
    record_type: Literal["gemini_batch_failure_v1"] = "gemini_batch_failure_v1"
    submission_id: SHA256
    code: FailureCode


class GeminiBatchCarrierV1(EvidenceModel):
    record_type: Literal["gemini_batch_carrier_v1"] = "gemini_batch_carrier_v1"
    run_id: ID
    manifest_sha256: SHA256
    carrier: Literal["synthetic_fixture"] = "synthetic_fixture"
    route: FixtureRoute


class GeminiBatchHTTPV1(EvidenceModel):
    record_type: Literal["gemini_batch_http_v1"] = "gemini_batch_http_v1"
    call_id: Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
    stage: Stage
    scope_id: SHA256
    phase: Literal["headers", "completion"]
    status: int | None = Field(default=None, ge=100, le=599)
    request_id: str | None = Field(default=None, pattern=r"^req_[A-Za-z0-9_-]{1,80}$")
    carrier_sha256: SHA256 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    header_sha256: SHA256 | None = None
    outcome: (
        Literal[
            "observed",
            "pending",
            "integrity",
            "budget",
            "cancelled",
            "interrupted",
            "cleanup",
        ]
        | None
    ) = None

    @model_validator(mode="after")
    def phase_binding(self) -> Self:
        if self.phase == "headers":
            if (
                self.status is None
                or self.header_sha256 is not None
                or self.outcome is not None
            ):
                raise ValueError("Gemini Batch headers are inconsistent")
        elif self.outcome is None or (self.status is None) != (
            self.header_sha256 is None
        ):
            raise ValueError("Gemini Batch completion is inconsistent")
        if self.request_id is not None and self.status is None:
            raise ValueError("Gemini Batch request ID lacks headers")
        return self
