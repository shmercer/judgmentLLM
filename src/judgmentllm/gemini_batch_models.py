"""Evidence records for the Gemini Developer Batch lifecycle."""

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from judgmentllm.batch_models import (
    GEMINI_DIRECT_RESULT_FILE_BYTES,
    GEMINI_STREAM_RESULT_FILE_BYTES,
    BatchOperationReceiptV1,
    BatchStatusEvidenceV1,
)
from judgmentllm.batch_models import SecretServiceItemV1 as GeminiBatchKeyringItemV1
from judgmentllm.evidence._base import EvidenceModel
from judgmentllm.evidence.usage import ReportedUsageInput
from judgmentllm.gemini_batch_capacity import (
    MAX_STUDY_BYTES,
    MAX_STUDY_REQUESTS,
    STUDY_RESULT_RECORD_BYTES,
)
from judgmentllm.models import ID
from judgmentllm.persistence.models import SHA256
from judgmentllm.providers.protocol import ProviderResponse

FileName = Annotated[str, Field(pattern=r"^files/[A-Za-z0-9_-]{1,160}$")]
JobName = Annotated[str, Field(pattern=r"^batches/[A-Za-z0-9_-]{1,160}$")]
RPCCode = Annotated[int, Field(ge=1, le=16)]
MemberCount = Annotated[int, Field(ge=1, le=16)]
Stage = Literal["start", "finalize", "input", "create", "job", "file", "media"]
CONFIGURED_DEVELOPER_ROUTE = "developer_configured_v1"
BatchRoute = Literal[
    "fixture", "developer_wire_fixture", "developer_live", "developer_configured_v1"
]
GeminiCredentialSource = Literal["GOOGLE_API_KEY", "GEMINI_API_KEY"]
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
    carrier_sha256: SHA256 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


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
    size: int | None = Field(ge=0, le=65_536)


class GeminiStudyBatchInputV1(GeminiBatchInputV1):
    size: int = Field(gt=0, le=MAX_STUDY_BYTES)


class GeminiStudyBatchCreateReceiptV1(GeminiBatchCreateReceiptV1):
    record_type: Literal["gemini_study_batch_create_v1"] = (  # pyright: ignore[reportIncompatibleVariableOverride]
        "gemini_study_batch_create_v1"  # pyright: ignore[reportIncompatibleVariableOverride]
    )
    input: GeminiStudyBatchInputV1  # pyright: ignore[reportIncompatibleVariableOverride]
    member_count: int = Field(ge=1, le=MAX_STUDY_REQUESTS)


class GeminiStudyBatchJobV1(GeminiBatchJobV1):
    record_type: Literal["gemini_study_batch_job_v1"] = "gemini_study_batch_job_v1"  # pyright: ignore[reportIncompatibleVariableOverride]
    member_count: int = Field(ge=1, le=MAX_STUDY_REQUESTS)


class GeminiStudyBatchFileV1(GeminiBatchFileV1):
    record_type: Literal["gemini_study_batch_file_v1"] = "gemini_study_batch_file_v1"  # pyright: ignore[reportIncompatibleVariableOverride]
    size: int | None = Field(ge=0, le=MAX_STUDY_REQUESTS * STUDY_RESULT_RECORD_BYTES)


class GeminiBatchRowV1(EvidenceModel):
    key: SHA256
    screened_sha256: SHA256
    original_sha256: SHA256 | None
    terminal_rpc_code: RPCCode | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class GeminiBatchFileScanV1(EvidenceModel):
    local_sha256: SHA256 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    byte_length: int | None = Field(
        default=None, ge=0, le=65_536, exclude_if=lambda value: value is None
    )
    provider_checksum_verified: Literal[True] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    malformed_rows: int = Field(ge=0, le=32)
    missing_key_rows: int = Field(ge=0, le=32)
    unknown_key_rows: int = Field(ge=0, le=32)
    withheld_rows: int = Field(
        default=0, ge=0, le=32, exclude_if=lambda value: value == 0
    )
    invalid_keys: tuple[SHA256, ...] = Field(max_length=16)
    conflicting_keys: tuple[SHA256, ...] = Field(max_length=16)
    missing_keys: tuple[SHA256, ...] = Field(max_length=16)


class GeminiBatchEOFV1(EvidenceModel):
    record_type: Literal["gemini_batch_eof_v1"] = "gemini_batch_eof_v1"
    binding: GeminiBatchFileV1
    rows: tuple[GeminiBatchRowV1, ...] = Field(max_length=32)
    scan: GeminiBatchFileScanV1 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def checked_scan(self) -> Self:
        scan = self.scan
        if scan is None and self.binding.size is None:
            raise ValueError("Gemini Batch Developer File requires its scan")
        if scan is not None:
            keys = (
                tuple(row.key for row in self.rows)
                + scan.invalid_keys
                + scan.conflicting_keys
                + scan.missing_keys
            )
            withheld = (
                scan.malformed_rows
                or scan.missing_key_rows
                or scan.unknown_key_rows
                or scan.withheld_rows
                or scan.invalid_keys
                or scan.conflicting_keys
                or any(row.original_sha256 is None for row in self.rows)
            )
            if (
                (scan.local_sha256 is None) != (scan.byte_length is None)
                or scan.local_sha256 is not None
                and withheld
                or scan.byte_length is not None
                and self.binding.size not in (None, scan.byte_length)
                or len(set(keys)) != len(keys)
                or len(keys) > 16
            ):
                raise ValueError(
                    "Gemini Batch scan disagrees with its File or member set"
                )
        return self


def first_result_positions(proof: GeminiBatchEOFV1) -> dict[str, int]:
    """Index the first occurrence without changing historical duplicate semantics."""
    positions: dict[str, int] = {}
    for position, row in enumerate(proof.rows):
        positions.setdefault(row.key, position)
    return positions


class GeminiBatchFileV2(GeminiBatchFileV1):
    record_type: Literal["gemini_batch_file_v2"] = "gemini_batch_file_v2"  # pyright: ignore[reportIncompatibleVariableOverride]
    size: int | None = Field(ge=0, le=GEMINI_DIRECT_RESULT_FILE_BYTES)


class GeminiBatchFileScanV2(GeminiBatchFileScanV1):
    byte_length: int | None = Field(
        default=None,
        ge=0,
        le=GEMINI_DIRECT_RESULT_FILE_BYTES,
        exclude_if=lambda value: value is None,
    )


class GeminiBatchEOFV2(GeminiBatchEOFV1):
    record_type: Literal["gemini_batch_eof_v2"] = "gemini_batch_eof_v2"  # pyright: ignore[reportIncompatibleVariableOverride]
    binding: GeminiBatchFileV2  # pyright: ignore[reportIncompatibleVariableOverride]
    scan: GeminiBatchFileScanV2 = Field()  # pyright: ignore[reportIncompatibleVariableOverride]


class GeminiBatchFileV3(GeminiBatchFileV1):
    record_type: Literal["gemini_batch_file_v3"] = "gemini_batch_file_v3"  # pyright: ignore[reportIncompatibleVariableOverride]
    size: int | None = Field(ge=0, le=GEMINI_STREAM_RESULT_FILE_BYTES)


class GeminiBatchFileScanV3(GeminiBatchFileScanV1):
    byte_length: int | None = Field(
        default=None,
        ge=0,
        le=GEMINI_STREAM_RESULT_FILE_BYTES,
        exclude_if=lambda value: value is None,
    )


class GeminiBatchEOFV3(GeminiBatchEOFV1):
    record_type: Literal["gemini_batch_eof_v3"] = "gemini_batch_eof_v3"  # pyright: ignore[reportIncompatibleVariableOverride]
    binding: GeminiBatchFileV3  # pyright: ignore[reportIncompatibleVariableOverride]
    scan: GeminiBatchFileScanV3 = Field()  # pyright: ignore[reportIncompatibleVariableOverride]


GeminiFileVersion = Literal[1, 2, 3]
FILE_MODELS = {1: GeminiBatchFileV1, 2: GeminiBatchFileV2, 3: GeminiBatchFileV3}
EOF_MODELS = {1: GeminiBatchEOFV1, 2: GeminiBatchEOFV2, 3: GeminiBatchEOFV3}
SCAN_MODELS = {
    1: GeminiBatchFileScanV1,
    2: GeminiBatchFileScanV2,
    3: GeminiBatchFileScanV3,
}


class GeminiBatchAdmissionV1(EvidenceModel):
    record_type: Literal["gemini_batch_admission_v1"] = "gemini_batch_admission_v1"
    source_id: SHA256
    sequence: int = Field(gt=0)
    frontier: int = Field(ge=0, le=32)
    had_eof: bool
    stalls: int = Field(ge=1, le=3)
    retry_of: SHA256 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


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
    carrier: Literal["synthetic_fixture", "local_keyring", "configured_credential"] = (
        "synthetic_fixture"
    )
    route: BatchRoute
    store_sha256: SHA256 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    grant_sha256: SHA256 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    credential_binding_sha256: SHA256 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @property
    def authenticated(self) -> bool:
        return self.route in ("developer_live", CONFIGURED_DEVELOPER_ROUTE)

    @model_validator(mode="after")
    def route_scope(self) -> Self:
        keyring = self.route == "developer_live"
        configured = self.route == CONFIGURED_DEVELOPER_ROUTE
        if (
            keyring != (self.carrier == "local_keyring")
            or keyring != (self.store_sha256 is not None)
            or keyring != (self.grant_sha256 is not None)
            or configured != (self.carrier == "configured_credential")
            or configured != (self.credential_binding_sha256 is not None)
        ):
            raise ValueError("Gemini Batch carrier has incompatible route authority")
        return self


GEMINI_BATCH_CREDENTIAL_SELECTOR = "provider=gemini"


class GeminiBatchCredentialBindingV1(EvidenceModel):
    """Private account binding. Only its commitment belongs in an audit."""

    record_type: Literal["gemini_batch_credential_binding_v1"] = (
        "gemini_batch_credential_binding_v1"
    )
    scope_sha256: SHA256
    nonce: SHA256 = Field(repr=False)
    key_mac: SHA256 = Field(repr=False)


class GeminiBatchKeyringGrantV1(EvidenceModel):
    """Private reference, excluded from the registered audit controls."""

    scope_sha256: SHA256
    nonce: SHA256
    key_mac: SHA256
    item: GeminiBatchKeyringItemV1 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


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
