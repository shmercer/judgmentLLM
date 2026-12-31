"""Version-one native batch contracts, independent of provider wire formats."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal, Self

from pydantic import (
    AfterValidator,
    AwareDatetime,
    ConfigDict,
    Field,
    TypeAdapter,
    model_validator,
)

from judgmentllm.evidence._base import EvidenceIdentity, EvidenceModel
from judgmentllm.evidence.usage import ProviderUsage
from judgmentllm.gemini_batch_capacity import GeminiBatchStudyCapacityV1
from judgmentllm.google_sdk import GOOGLE_WIRE_RUNTIME, GoogleWireRuntime
from judgmentllm.models import ID, StrictModel
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import (
    SHA256,
    ArtifactIdentity,
    ExecutionModel,
    RunState,
)
from judgmentllm.presentation import PresentationVersion
from judgmentllm.storage import StorageEstimateV1

if TYPE_CHECKING:
    from judgmentllm.vertex_batch_evidence import VertexBatchScope


class BatchLimitsV1(EvidenceModel):
    """Frozen synthetic limits; these declare no real provider capability."""

    max_members: int = Field(default=1000, gt=0)
    max_input_bytes: int = Field(default=16_777_216, gt=0)
    max_record_bytes: int = Field(default=1_048_576, gt=0)


class BatchControlOptionsV1(EvidenceModel):
    """One invocation's finite admission budget, never a spend guarantee."""

    deadline_seconds: float = Field(default=30, gt=0, allow_inf_nan=False)
    max_polls: int = Field(default=1, gt=0)
    poll_interval_seconds: float = Field(default=1, ge=0, allow_inf_nan=False)
    max_io_steps: int = Field(default=1024, gt=0)
    max_result_rows: int = Field(default=128, gt=0)


class BatchSubmitLimitsV1(EvidenceModel):
    """Optional workload limits for one ordinary OpenAI Responses submit."""

    max_members: int | None = Field(default=None, gt=0)
    max_input_bytes: int | None = Field(default=None, gt=0)
    max_output_tokens: int | None = Field(default=None, gt=0)


class SecretServiceItemV1(EvidenceModel):
    """Private identity of one item in the original Secret Service session."""

    bus_id: Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
    owner: Annotated[str, Field(pattern=r"^:[0-9]+\.[0-9]+$", max_length=64)]
    path: Annotated[
        str,
        Field(
            pattern=r"^/org/freedesktop/secrets/collection/[A-Za-z0-9_]+(?:/[A-Za-z0-9_]+)+$",
            max_length=512,
        ),
    ]
    created: int = Field(gt=0, le=2**64 - 1)


class BatchMockOptions(ExecutionModel):
    """Caller-owned offline fixture and original independent service ledger."""

    ledger_path: Path | None = None
    fixture_path: Path | None = None
    reconciliation_available: bool = True
    retrieval_available: bool = True
    limits: BatchLimitsV1 = Field(default_factory=BatchLimitsV1)


class BatchContextV1(EvidenceModel):
    protocol: Literal["mock-native-batch-v1"] = "mock-native-batch-v1"
    service_id: ID
    fixture_sha256: SHA256
    limits: BatchLimitsV1


class BatchMemberV1(EvidenceModel):
    run_id: ID
    shard_id: ID
    member_key: SHA256
    request_uid: ID
    attempt_id: ID
    position: int = Field(ge=0)
    dependency_sha256: SHA256
    membership_sha256: SHA256
    prompt: ArtifactIdentity
    payload: ArtifactIdentity
    row_sha256: SHA256
    row_bytes: int = Field(gt=0)
    parent_receipt_sha256: SHA256 | None = None
    output_commitment_sha256: SHA256 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class BatchOccurrenceLink(StrictModel):
    """One prepared comparative task/attempt with a committed Batch member."""

    model_config = ConfigDict(frozen=True)

    pair_uid: ID
    pair_id: ID
    trait_id: ID
    original_order: tuple[ID, ID]
    presented_order: tuple[ID, ID]
    task_id: ID
    request_uid: ID
    attempt_id: ID
    attempt_number: int = Field(ge=1)
    shard_id: ID
    member_key: SHA256


class BatchOccurrenceCrosswalkV1(ExecutionModel):
    """One registry snapshot of comparative identities tied to the run seal."""

    crosswalk_version: Literal[1] = 1
    run_id: ID
    source_manifest_sha256: SHA256
    presentation_version: PresentationVersion
    rows: tuple[BatchOccurrenceLink, ...]


class BatchShardV1(EvidenceModel):
    run_id: ID
    shard_id: ID
    ordinal: int = Field(ge=0)
    member_count: int = Field(gt=0)
    membership_sha256: SHA256
    input: ArtifactIdentity
    context: BatchContextV1


class BatchOperationIntentV1(EvidenceModel):
    run_id: ID
    shard_id: ID
    logical_id: SHA256
    instance_id: SHA256
    sequence: int = Field(ge=1, le=3)
    kind: Literal["upload", "create", "cancel"]
    service_id: ID
    manifest_sha256: SHA256
    payload_sha256: SHA256
    owner_token: ID
    remote_id: ID | None = None
    predecessor_sha256: SHA256 | None = None

    @model_validator(mode="after")
    def successor(self) -> Self:
        if (self.sequence == 1) != (self.predecessor_sha256 is None):
            raise ValueError("successor requires its predecessor proof")
        if self.kind == "cancel" and self.remote_id is None:
            raise ValueError("cancel requires the exact known job")
        return self


class BatchCredentialSenderV1(EvidenceModel):
    """Private owner and keyed credential verifier for an ordinary original send."""

    owner_token: ID
    nonce: SHA256 = Field(repr=False)
    key_mac: SHA256 = Field(repr=False)
    shard_id: ID | None = Field(default=None, exclude_if=lambda value: value is None)


class BatchFenceV1(EvidenceModel):
    service_id: ID
    instance_id: SHA256
    intent_sha256: SHA256
    sender_token: ID
    proof_sha256: SHA256


class BatchOperationReceiptV1(EvidenceModel):
    instance_id: SHA256
    intent_sha256: SHA256
    outcome: Literal["accepted", "not_accepted", "unresolved"]
    remote_id: ID | None = None
    fence: BatchFenceV1 | None = None

    @model_validator(mode="after")
    def authoritative(self) -> Self:
        if self.outcome == "accepted" and self.remote_id is None:
            raise ValueError("acceptance requires a real service identity")
        if self.outcome == "not_accepted" and self.fence is None:
            raise ValueError("nonacceptance requires a fenced sender")
        if self.outcome != "not_accepted" and self.fence is not None:
            raise ValueError("fence cannot imply acceptance")
        return self


class BatchStopV1(EvidenceModel):
    run_id: ID
    kind: Literal["stop", "cancel_all"]


class BatchDiagnosticV1(EvidenceModel):
    code: Literal[
        "conflicting_terminal",
        "conflicting_member",
        "unsafe_evidence",
        "operation_unresolved",
        "limit_exhausted",
    ]


class BatchStatusEvidenceV1(EvidenceModel):
    submission_id: SHA256
    remote_id: ID
    state: Literal["running", "completed", "failed", "cancelled"]


class BatchCursorV1(EvidenceModel):
    run_id: ID
    submission_id: ID
    source_id: SHA256
    position: int = Field(ge=0)
    prefix_sha256: SHA256
    index_sha256: SHA256 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    exhausted: bool = Field(default=False, exclude_if=lambda value: value is False)


class BatchSourceCommitmentV1(EvidenceModel):
    """Original service's immutable, job/payload-scoped source commitment."""

    source_id: SHA256
    scope_sha256: SHA256
    index_sha256: SHA256


class BatchSourceIndexV1(EvidenceModel):
    """Screened prefix hashes, including the empty prefix and final position."""

    scope_sha256: SHA256
    prefix_sha256: tuple[SHA256, ...] = Field(min_length=1)


class BatchMemberReceiptV1(EvidenceModel):
    identity: EvidenceIdentity
    member_key: SHA256
    source_id: SHA256
    source_position: int = Field(ge=0)
    observation_key: ID
    kind: Literal["response", "refusal", "provider_error", "confirmed_cancellation"]
    capture: Literal["full", "minimal"]
    original: ArtifactIdentity | None
    retained: ArtifactIdentity
    disposition: Literal["exact", "redacted", "withheld"]
    usage: ProviderUsage

    @model_validator(mode="after")
    def retention(self) -> Self:
        if self.original is not None and self.original.relative_path is not None:
            raise ValueError("original commitment is metadata only")
        if self.capture == "minimal" and self.retained.relative_path is not None:
            raise ValueError("minimal capture cannot retain raw bytes")
        if self.disposition != "exact" and self.original is not None:
            raise ValueError("unsafe original cannot acquire a digest")
        if self.usage.submission_id != self.identity.submission_id or (
            self.usage.attempt_id != self.identity.attempt_id
            or self.usage.observation_id != self.identity.observation_id
        ):
            raise ValueError("physical usage identity conflicts")
        return self


class ManagedBatchCancellationV1(EvidenceModel):
    schema_version: Literal[1] = 1
    requested: int = Field(ge=0)
    acknowledged: int = Field(ge=0)
    unresolved: int = Field(ge=0)
    observed_terminal_jobs: int = Field(ge=0)


class ManagedBatchCancelPassV1(EvidenceModel):
    """Disposition of targets in this explicit cancellation invocation."""

    schema_version: Literal[1] = 1
    selected: int = Field(ge=0, le=128)
    additional_eligible: bool
    unattempted: int = Field(ge=0)
    read_failed: int = Field(ge=0)
    skipped_terminal: int = Field(ge=0)
    skipped_cancel_pending: int = Field(ge=0)
    acknowledged: int = Field(ge=0)
    unknown: int = Field(ge=0)
    refused_before_forward: int = Field(ge=0)
    budget_exhausted: bool

    @model_validator(mode="after")
    def verify_total(self) -> Self:
        if self.selected != (
            self.unattempted
            + self.read_failed
            + self.skipped_terminal
            + self.skipped_cancel_pending
            + self.acknowledged
            + self.unknown
            + self.refused_before_forward
        ):
            raise ValueError(
                "Batch cancellation target dispositions differ from the snapshot"
            )
        return self


class BatchDetailV1(EvidenceModel):
    local_stop: bool
    cancel_all: bool
    stopped_before_forward: int = Field(
        default=0, ge=0, exclude_if=lambda value: not value
    )
    managed_cancellation: ManagedBatchCancellationV1 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    jobs: int = Field(ge=0)
    accepted_jobs: int = Field(ge=0)
    fenced_retry_jobs: int = Field(default=0, ge=0, exclude_if=lambda value: value == 0)
    unresolved_operations: int = Field(ge=0)
    missing_members: int = Field(ge=0)
    conflicts: int = Field(ge=0)
    recovery_required: bool
    accepted_collection_pending: bool | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class BatchSettledCutV1(EvidenceModel):
    """The one registered settled audit selected by ordinary Batch collection."""

    schema_version: Literal[1] = 1
    run_id: ID
    store_sha256: SHA256
    source_manifest_sha256: SHA256
    provider: Literal["openai", "anthropic"]
    model: ID
    create_proof_sha256: SHA256
    bundle_id: SHA256
    audit_manifest_sha256: SHA256


class OpenAIOriginalJobV1(EvidenceModel):
    ordinal: int = Field(ge=0)
    shard_id: ID
    state: Literal[
        "capacity_waiting",
        "ready",
        "upload_accepted",
        "acceptance_uncertain",
        "accepted",
    ]
    acceptance: OpenAIBatchCreateIdentityV1 | None = None
    members: int | None = Field(default=None, exclude_if=lambda value: value is None)
    input_bytes: int | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    estimated_input_tokens: int | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    collected_members: int | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    split_reason: (
        Literal["request_count", "input_bytes", "queue_tokens", "end_of_run"] | None
    ) = Field(default=None, exclude_if=lambda value: value is None)


class OpenAIStudyCapacityV1(EvidenceModel):
    envelope_version: Literal[3] = 3
    requested_requests: int
    requested_input_bytes: int
    max_requests: int
    max_input_bytes: int
    queue_source: Literal["openai_build_2026_12", "caller"] | None
    queue_input_tokens: int | None
    queue_utilization_percent: int | None
    queue_budget: int | None
    request_ceiling_at_token_floor: int | None
    result_record_bytes: int
    max_result_source_bytes: int
    original_job_count: int
    next_job_ordinal: int | None


class BatchOriginalAuditV1(EvidenceModel):
    """Named original-only Anthropic V3 audit of the response pass."""

    schema_version: Literal[1] = 1
    bundle_id: SHA256
    audit_manifest_sha256: SHA256


class GeminiStudyOriginalJobV1(EvidenceModel):
    ordinal: int = Field(ge=0)
    shard_id: ID
    member_count: int = Field(gt=0)
    input_bytes: int = Field(gt=0)
    state: Literal[
        "pending",
        "admitted",
        "submitted",
        "completed",
        "failed",
        "cancelled",
        "unresolved",
        "withheld",
    ]
    provider_state: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    submission_id: SHA256 | None = None
    acceptance: None = Field(default=None, exclude=True)


class GeminiStudyCapacityStatusV1(EvidenceModel):
    backend: Literal["developer", "vertex"]
    max_requests: int = Field(gt=0)
    max_input_bytes: int = Field(gt=0)
    result_record_bytes: int = Field(gt=0)
    max_result_source_bytes: int = Field(gt=0)
    original_job_count: int = Field(ge=0)
    accepted_original_jobs: int = Field(ge=0)
    next_job_ordinal: int | None = Field(default=None, ge=0)


class BatchProcessingCapacityStatusV1(EvidenceModel):
    basis: Literal["total", "available"]
    amount: int = Field(gt=0)
    unit: Literal["physical_requests", "estimated_model_input_tokens"]
    known_reserved: int | None = Field(
        default=None, ge=0, exclude_if=lambda value: value is None
    )
    known_remaining: int | None = Field(
        default=None, ge=0, exclude_if=lambda value: value is None
    )


class BatchProviderPressureV1(EvidenceModel):
    record_type: Literal["batch_provider_pressure_v1"] = "batch_provider_pressure_v1"
    operation_id: SHA256
    operation: Literal["upload", "create"]
    http_status: Literal[429] = 429


class BatchOriginalProgressV1(EvidenceModel):
    """Original jobs as described by locally retained provider evidence."""

    prepared: int = Field(ge=0)
    accepted: int = Field(ge=0)
    observed_processing: int = Field(ge=0)
    observed_terminal: int = Field(ge=0)
    accepted_without_status: int = Field(ge=0)
    unsubmitted: int = Field(ge=0)
    uncertain: int = Field(ge=0)
    previously_capacity_deferred: int = Field(ge=0)


class BatchResultExpiryV1(EvidenceModel):
    """Observed file expiry or a policy-derived estimate of result retention."""

    remote_job_id: ID
    file_id: ID | None
    expires_at: AwareDatetime = Field(
        description="Scheduled file expiry or estimated policy cutoff, without proof of retrieval."
    )
    basis: Literal["provider_file_metadata", "documented_anthropic_retention"]


class GeminiCacheUsageV1(EvidenceModel):
    """Named-resource evidence separate from assessed members' token usage."""

    usage_version: Literal[1] = 1
    create_intents: int = Field(ge=0)
    confirmed_resources: int = Field(ge=0)
    unresolved_creates: int = Field(ge=0)
    rejected_creates: int = Field(ge=0)
    unsent_creates: int = Field(default=0, ge=0, exclude_if=lambda value: value == 0)
    resources_with_usage: int = Field(ge=0)
    confirmed_prefix_tokens: int | None = Field(ge=0)
    estimated_storage_token_seconds: int | None = Field(ge=0)
    actual_charge_usd: float | None = None


class BatchRetryOutcomeV1(EvidenceModel):
    """Operation-scoped result and observed usage for a saved Batch retry."""

    operation_id: ID
    original_bundle_id: SHA256
    origin: Literal["explicit", "automatic"]
    disposition: Literal["pending", "settled", "no_eligible_members"]
    authorized_requests: int = Field(ge=0)
    settled_requests: int = Field(ge=0)
    verified_member_receipts: int = Field(ge=0)
    complete_scientific_units: int = Field(ge=0)
    planned_partitions: int = Field(ge=0)
    accepted_requests: int = Field(ge=0)
    unsent_requests: int = Field(ge=0)
    failed_requests: int = Field(ge=0)
    uncertain_requests: int = Field(ge=0)
    fenced_requests: int = Field(ge=0)
    fence_reasons: dict[str, int] = Field(
        default_factory=dict, exclude_if=lambda value: not value
    )
    unknown_usage_requests: int = Field(ge=0)
    cache_resources: GeminiCacheUsageV1 | None = None
    bound_cache_resources: int = Field(ge=0)
    reused_cache_resources: int = Field(ge=0)
    unused_cache_resources: int = Field(ge=0)
    known_input_tokens: int | None
    known_output_tokens: int | None
    known_cache_read_tokens: int | None
    known_cache_write_tokens: int | None
    actual_charge_usd: float | None = None


class BatchCollectionDiagnosticV1(EvidenceModel):
    schema_version: Literal[1] = 1
    code: Literal[
        "batch_source_binding",
        "batch_source_framing",
        "batch_row_rejected",
        "batch_source_prefix",
        "batch_source_eof",
        "batch_collection_storage",
        "batch_stream_interrupted",
    ]


class BatchRunStatusV1(EvidenceModel):
    batch_collection_diagnostic: BatchCollectionDiagnosticV1 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    cancel_pass: ManagedBatchCancelPassV1 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    retry_operation: BatchRetryOutcomeV1 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    result_expirations: tuple[BatchResultExpiryV1, ...] = Field(
        default=(), exclude_if=lambda value: not value
    )
    storage_estimate: StorageEstimateV1 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    run_id: ID
    run_status: RunState
    outcome: Literal["ok", "partial", "error"]
    batch: BatchDetailV1
    executor_active: bool | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    artifacts: dict[str, str | None]
    source_manifest_sha256: SHA256 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    collection: OpenAIBatchCollectionV1 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    create_receipt: AnthropicBatchCreateReceiptV1 | BatchOperationReceiptV1 | None = (
        Field(default=None, exclude_if=lambda value: value is None)
    )
    create_proof_sha256: SHA256 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    original_jobs: (
        tuple[
            OpenAIOriginalJobV1 | AnthropicOriginalJobV1 | GeminiStudyOriginalJobV1, ...
        ]
        | None
    ) = Field(default=None, exclude_if=lambda value: value is None)
    settled_cut: BatchSettledCutV1 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    original_audit: BatchOriginalAuditV1 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    anthropic_capacity: AnthropicStudyCapacityV1 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    openai_capacity: OpenAIStudyCapacityV1 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    gemini_capacity: GeminiStudyCapacityStatusV1 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    gemini_cache_usage: GeminiCacheUsageV1 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    processing_capacity: BatchProcessingCapacityStatusV1 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    provider_pressure: tuple[BatchProviderPressureV1, ...] = Field(
        default=(), exclude_if=lambda value: not value
    )
    original_progress: BatchOriginalProgressV1 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


OPENAI_ORDINARY_MAX_JOBS = 32
OPENAI_ORDINARY_RESULT_RECORD_BYTES = 262_144
OPENAI_ORDINARY_LEGACY_SOURCE_BYTES = 8 * 1024**2
OPENAI_ORDINARY_RETRY_SOURCE_BYTES = 12 * 1024**2
OPENAI_ORDINARY_RETRY_MAX_REQUESTS = (
    OPENAI_ORDINARY_RETRY_SOURCE_BYTES // OPENAI_ORDINARY_RESULT_RECORD_BYTES
)
OPENAI_ORDINARY_RETRY_MAX_INPUT_BYTES = 2 * 1024**2
OPENAI_ORDINARY_V1_MAX_REQUESTS = 128
OPENAI_ORDINARY_V1_MAX_INPUT_BYTES = 16 * 1024**2
# Bound worst-case result replay and per-job evidence verification.
OPENAI_ORDINARY_MAX_REQUESTS = 512
OPENAI_ORDINARY_MAX_INPUT_BYTES = 32 * 1024**2
OPENAI_ORDINARY_RESULT_SOURCE_BYTES = (
    OPENAI_ORDINARY_MAX_REQUESTS * OPENAI_ORDINARY_RESULT_RECORD_BYTES
)
OPENAI_BATCH_PROVIDER_REQUESTS = 50_000
OPENAI_BATCH_PROVIDER_INPUT_BYTES = 200_000_000
OPENAI_STUDY_MAX_REQUESTS = 25_000
OPENAI_STUDY_MAX_INPUT_BYTES = 128 * 1024**2
OPENAI_STUDY_MAX_SOURCE_BYTES = (
    OPENAI_STUDY_MAX_REQUESTS * OPENAI_ORDINARY_RESULT_RECORD_BYTES
)
OPENAI_ORDINARY_MAX_ESTIMATED_INPUT_TOKENS = (
    2 * OPENAI_STUDY_MAX_INPUT_BYTES + 8192 * OPENAI_STUDY_MAX_REQUESTS
)


def padded_input_tokens(row_bytes: int) -> int:
    # The row includes the complete prompt and native schema. Charge a second
    # copy of the byte count as padding for possible schema repetition, and
    # include a fixed allowance for provider framing and injected instructions.
    padded = 2 * row_bytes + 4096
    return max(8192, ((padded + 1023) // 1024) * 1024)


class OpenAIJobOptionsV1(EvidenceModel):
    """Optional targets and a caller-supplied model queue limit in input tokens."""

    max_requests: int = Field(default=5_000, gt=0, le=OPENAI_BATCH_PROVIDER_REQUESTS)
    max_input_bytes: int = Field(
        default=32 * 1024**2, gt=0, le=OPENAI_BATCH_PROVIDER_INPUT_BYTES
    )
    queue_input_tokens: int | None = Field(default=None, gt=0, le=2**63 - 1)
    utilization_percent: int = Field(default=80, ge=1, le=100)


class OpenAIOrdinaryPartitionV1(EvidenceModel):
    """Sealed local envelopes for one original Responses job."""

    envelope_version: Literal[1, 2, 3] = Field(
        default=1, exclude_if=lambda value: value == 1
    )
    # Defaults retain the immutable encoding of existing ordinary wave runs.
    max_requests: int = Field(default=32, gt=0, le=OPENAI_STUDY_MAX_REQUESTS)
    max_input_bytes: int = Field(default=131_072, gt=0, le=OPENAI_STUDY_MAX_INPUT_BYTES)
    max_result_source_bytes: int | None = Field(
        default=None,
        gt=0,
        le=OPENAI_STUDY_MAX_SOURCE_BYTES,
        exclude_if=lambda value: value is None,
    )
    queue_input_tokens: int | None = Field(
        default=None,
        gt=0,
        le=2**63 - 1,
        exclude_if=lambda value: value is None,
    )
    utilization_percent: int | None = Field(
        default=None,
        ge=1,
        le=100,
        exclude_if=lambda value: value is None,
    )
    queue_source: Literal["openai_build_2026_12", "caller"] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    requested: OpenAIJobOptionsV1 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    original_admission: Literal["provider_capacity"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    def with_provider_capacity(self) -> Self:
        unknown = self.queue_source == "openai_build_2026_12"
        return self.model_copy(
            update={
                "original_admission": "provider_capacity",
                "queue_input_tokens": None if unknown else self.queue_input_tokens,
                "utilization_percent": None if unknown else self.utilization_percent,
                "queue_source": None if unknown else self.queue_source,
            }
        )

    @property
    def source_bytes(self) -> int:
        return self.max_result_source_bytes or OPENAI_ORDINARY_LEGACY_SOURCE_BYTES

    @property
    def queue_budget(self) -> int | None:
        if self.queue_input_tokens is None or self.utilization_percent is None:
            return None
        return self.queue_input_tokens * self.utilization_percent // 100

    @model_validator(mode="after")
    def paired_bounds(self) -> Self:
        if self.max_requests * OPENAI_ORDINARY_RESULT_RECORD_BYTES > self.source_bytes:
            raise ValueError("OpenAI job size exceeds its result source envelope")
        if self.envelope_version >= 2:
            if (
                self.max_result_source_bytes
                != self.max_requests * OPENAI_ORDINARY_RESULT_RECORD_BYTES
                or self.queue_budget is None
                and self.original_admission is None
            ):
                raise ValueError(
                    "OpenAI envelope requires exact source and queue bounds"
                )
            if self.envelope_version == 2 and (
                self.max_requests > OPENAI_ORDINARY_MAX_REQUESTS
                or self.max_input_bytes > OPENAI_ORDINARY_MAX_INPUT_BYTES
            ):
                raise ValueError("Historical OpenAI V2 job bounds differ")
        elif (
            self.max_requests > OPENAI_ORDINARY_V1_MAX_REQUESTS
            or self.max_input_bytes > OPENAI_ORDINARY_V1_MAX_INPUT_BYTES
            or self.source_bytes
            > OPENAI_ORDINARY_V1_MAX_REQUESTS * OPENAI_ORDINARY_RESULT_RECORD_BYTES
        ):
            raise ValueError("Historical OpenAI wave bounds differ")
        if self.max_result_source_bytes is None and self.max_input_bytes > 131_072:
            raise ValueError("Historical OpenAI wave input bound differs")
        if (self.utilization_percent is None) != (self.queue_input_tokens is None) or (
            self.queue_source is None
        ) != (self.queue_input_tokens is None):
            raise ValueError("OpenAI queue limit requires its utilization and source")
        requested = self.requested
        if self.original_admission is not None and (
            self.envelope_version != 3 or self.queue_source == "openai_build_2026_12"
        ):
            raise ValueError("OpenAI provider capacity requires a study envelope")
        if self.envelope_version == 3:
            if requested is None or (
                self.max_requests
                != min(requested.max_requests, OPENAI_STUDY_MAX_REQUESTS)
                or self.max_input_bytes
                != min(requested.max_input_bytes, OPENAI_STUDY_MAX_INPUT_BYTES)
                or self.queue_input_tokens is not None
                and self.utilization_percent != requested.utilization_percent
                or (self.queue_source == "caller")
                != (requested.queue_input_tokens is not None)
                or (
                    requested.queue_input_tokens is not None
                    and self.queue_input_tokens != requested.queue_input_tokens
                )
            ):
                raise ValueError("OpenAI study job limits differ from their request")
        elif requested is not None:
            raise ValueError("Historical OpenAI envelope has unexpected job options")
        return self


class OpenAIBatchContextV1(EvidenceModel):
    """Generative Batch authority, independent of live model qualification."""

    protocol: Literal["openai-native-batch-v1"] = "openai-native-batch-v1"
    service_id: Literal["openai-v1"] = "openai-v1"
    endpoint: Literal["responses", "chat.completions"]
    model: ID
    sdk_version: Literal["3.42.1"] = "3.42.1"
    limits: BatchLimitsV1 = Field(default_factory=BatchLimitsV1)
    max_source_bytes: Literal[8_388_608] = 8_388_608


class OpenAIBatchShardV1(BatchShardV1):
    record_type: Literal["openai_batch_shard_v1"] = "openai_batch_shard_v1"
    context: OpenAIBatchContextV1  # pyright: ignore[reportIncompatibleVariableOverride]
    estimated_input_tokens: int | None = Field(
        default=None,
        gt=0,
        le=OPENAI_ORDINARY_MAX_ESTIMATED_INPUT_TOKENS,
        exclude_if=lambda value: value is None,
    )
    split_reason: (
        Literal["request_count", "input_bytes", "queue_tokens", "end_of_run"] | None
    ) = Field(default=None, exclude_if=lambda value: value is None)


GEMINI_BATCH_PREPARATION = "gemini-developer-batch-preparation-v1"
GEMINI_BATCH_EXECUTION = "gemini-developer-batch-execution-v1"
VERTEX_BATCH_EXECUTION = "vertex-gemini-bigquery-batch-v1"
GEMINI_DIRECT_RESULT_FILE_BYTES = 131_072
GEMINI_STREAM_RESULT_FILE_BYTES = 8_388_608
GEMINI_STREAM_RESULT_RECORD_BYTES = 524_288


class GeminiBatchContextV1(EvidenceModel):
    """Exact offline compilation scope. The seal grants no provider authority."""

    protocol: Literal["gemini-developer-batch-preparation-v1"] = (
        GEMINI_BATCH_PREPARATION
    )
    endpoint: Literal["models.generate_content"] = "models.generate_content"
    model: ID
    api_version: Literal["v1beta"] = "v1beta"
    google_wire_runtime: GoogleWireRuntime = GOOGLE_WIRE_RUNTIME
    httpx2_version: Literal["2.16.0"] = "2.16.0"
    limits: BatchLimitsV1 = Field(default_factory=BatchLimitsV1)


class GeminiBatchShardV1(BatchShardV1):
    record_type: Literal["gemini_batch_shard_v1"] = "gemini_batch_shard_v1"
    context: GeminiBatchContextV1  # pyright: ignore[reportIncompatibleVariableOverride]


class GeminiBatchExecutionContextV1(GeminiBatchContextV1):
    """Sealed execution intent for the offline Developer Batch lifecycle."""

    protocol: Literal["gemini-developer-batch-execution-v1"] = GEMINI_BATCH_EXECUTION  # pyright: ignore[reportIncompatibleVariableOverride]
    service_id: Literal["gemini-developer-batch-v1beta"] = (
        "gemini-developer-batch-v1beta"
    )
    limits: BatchLimitsV1 = BatchLimitsV1(max_members=16, max_record_bytes=65_536)
    max_source_bytes: Literal[65_536] = 65_536
    max_control_bytes: Literal[1_048_576] = 1_048_576

    @model_validator(mode="after")
    def execution_limits(self) -> Self:
        if self.limits != BatchLimitsV1(max_members=16, max_record_bytes=65_536):
            raise ValueError(
                "Gemini Batch execution limits differ from the sealed policy"
            )
        return self


class GeminiBatchExecutionShardV1(GeminiBatchShardV1):
    context: GeminiBatchExecutionContextV1  # pyright: ignore[reportIncompatibleVariableOverride]


class GeminiStudyExecutionContextV1(GeminiBatchExecutionContextV1):
    """Configured Developer study limits, sealed independently of its credential."""

    study_capacity: GeminiBatchStudyCapacityV1
    limits: BatchLimitsV1 = Field()
    max_source_bytes: int = Field(gt=0)  # pyright: ignore[reportIncompatibleVariableOverride]

    @model_validator(mode="after")
    def execution_limits(self) -> Self:
        if (
            self.study_capacity.backend != "developer"
            or self.limits != self.study_capacity.limits
            or self.max_source_bytes
            != self.limits.max_members * self.limits.max_record_bytes
        ):
            raise ValueError(
                "Gemini study Batch limits differ from the sealed capacity"
            )
        return self


class GeminiStudyExecutionShardV1(GeminiBatchExecutionShardV1):
    estimated_input_tokens: int | None = Field(
        default=None, gt=0, exclude_if=lambda value: value is None
    )
    context: GeminiStudyExecutionContextV1  # pyright: ignore[reportIncompatibleVariableOverride]


class VertexStudyExecutionContextV1(GeminiBatchContextV1):
    """BigQuery resource scope and capacity frozen before acquiring ADC."""

    protocol: Literal["vertex-gemini-bigquery-batch-v1"] = VERTEX_BATCH_EXECUTION  # pyright: ignore[reportIncompatibleVariableOverride]
    service_id: Literal["vertex-gemini-bigquery-batch-v1"] = VERTEX_BATCH_EXECUTION
    api_version: Literal["v1"] = "v1"  # pyright: ignore[reportIncompatibleVariableOverride]
    study_capacity: GeminiBatchStudyCapacityV1
    project: str = Field(pattern=r"^[a-z][a-z0-9-]{4,28}[a-z0-9]$")
    project_number: str = Field(pattern=r"^[0-9]{1,30}$")
    location: str
    dataset: str
    limits: BatchLimitsV1 = Field()

    @model_validator(mode="after")
    def execution_limits(self) -> Self:
        self.scope()
        if (
            self.study_capacity.backend != "vertex"
            or self.limits != self.study_capacity.limits
        ):
            raise ValueError("Vertex Batch limits differ from the sealed capacity")
        return self

    def scope(self) -> VertexBatchScope:
        from judgmentllm.vertex_batch_evidence import VertexBatchScope
        from judgmentllm.vertex_config import VertexRuntimeConfiguration

        return VertexBatchScope(
            VertexRuntimeConfiguration(self.project, self.location, "adc"),
            self.project_number,
            self.dataset,
        )

    @property
    def max_source_bytes(self) -> int:
        return self.limits.max_members * self.limits.max_record_bytes


class VertexStudyExecutionShardV1(GeminiBatchShardV1):
    context: VertexStudyExecutionContextV1  # pyright: ignore[reportIncompatibleVariableOverride]


_GEMINI_EXECUTION_CONTEXT = TypeAdapter(
    GeminiStudyExecutionContextV1 | GeminiBatchExecutionContextV1
)


def parse_gemini_execution_context(raw: str | bytes) -> GeminiBatchExecutionContextV1:
    return _GEMINI_EXECUTION_CONTEXT.validate_json(raw)


OpenAIBatchRole = Literal["output", "error"]
OPENAI_BATCH_ROLES: tuple[OpenAIBatchRole, ...] = ("output", "error")


class OpenAIBatchStatusV1(BatchStatusEvidenceV1):
    record_type: Literal["openai_batch_status_v1"] = "openai_batch_status_v1"
    input_file_id: ID
    endpoint: Literal["/v1/responses", "/v1/chat/completions"]
    provider_state: Literal[
        "validating",
        "failed",
        "in_progress",
        "finalizing",
        "completed",
        "expired",
        "cancelling",
        "cancelled",
    ]
    output_file_id: ID | None
    error_file_id: ID | None
    absent_roles: tuple[OpenAIBatchRole, ...] = Field(
        default=(), exclude_if=lambda value: not value
    )

    def file_for(self, role: OpenAIBatchRole) -> str | None:
        return self.output_file_id if role == "output" else self.error_file_id

    def knows_role(self, role: OpenAIBatchRole) -> bool:
        return self.file_for(role) is not None or role in self.absent_roles

    @model_validator(mode="after")
    def explicit_absences(self) -> Self:
        if self.absent_roles and (
            self.state == "running"
            or self.absent_roles
            != tuple(
                role
                for role in OPENAI_BATCH_ROLES
                if role in self.absent_roles and self.file_for(role) is None
            )
        ):
            raise ValueError("invalid authoritative Batch source absence")
        return self


class OpenAIBatchReadyV1(EvidenceModel):
    record_type: Literal["openai_batch_ready_v1"] = "openai_batch_ready_v1"
    run_id: ID
    manifest_sha256: SHA256
    shard_id: ID
    submission_id: ID
    source_id: SHA256
    role: OpenAIBatchRole
    status_sha256: SHA256


class OpenAIBatchSourceBindingV1(EvidenceModel):
    record_type: Literal["openai_batch_source_binding_v1"] = (
        "openai_batch_source_binding_v1"
    )
    ready: OpenAIBatchReadyV1
    create_receipt_sha256: SHA256
    job: OpenAIBatchStatusV1
    file_id: ID
    purpose: Literal["batch_output"]
    byte_size: int = Field(ge=0, strict=True)

    @model_validator(mode="after")
    def exact_association(self) -> Self:
        if (
            self.ready.submission_id != self.job.submission_id
            or self.ready.status_sha256 != bytes_digest(canonical_bytes(self.job))
            or self.file_id != self.job.file_for(self.ready.role)
            or self.job.state == "running"
        ):
            raise ValueError("result file differs from its accepted job/source")
        return self


class OpenAIBatchSelectionV1(EvidenceModel):
    record_type: Literal["openai_batch_selection_v1"] = "openai_batch_selection_v1"
    run_id: ID
    sequence: int = Field(default=1, gt=0)
    after: int = Field(ge=0)
    cut: int = Field(ge=0)


class OpenAIBatchAdmissionV1(EvidenceModel):
    """A debit survives death; only a verified frontier or EOF resets stalls."""

    record_type: Literal["openai_batch_admission_v1"] = "openai_batch_admission_v1"
    run_id: ID
    source_id: SHA256
    sequence: int = Field(gt=0)
    frontier: int = Field(ge=0)
    stalls: int = Field(ge=0, le=3)
    code: Literal[
        "admitted",
        "collection_partial",
        "collection_no_progress",
        "collection_budget_unfit",
        "collection_prelude_failed",
        "source_limit",
        "source_conflict",
        "source_overrun",
        "source_underrun",
        "source_framing",
        "unsafe_metadata",
        "source_exhausted",
    ]


class OpenAIBatchCollectionV1(EvidenceModel):
    failed_sources: int = Field(ge=0)
    pending_sources: int = Field(ge=0)
    selection_pending: bool = False
    prelude_failed: bool = False
    codes: tuple[str, ...] = ()


class AnthropicStudyCapacityV1(EvidenceModel):
    max_requests: int = Field(gt=0)
    max_input_bytes: int = Field(gt=0)
    max_in_flight_jobs: int | None = Field(
        default=1, gt=0, exclude_if=lambda value: value == 1
    )
    result_record_bytes: int = Field(gt=0)
    max_result_source_bytes: int = Field(gt=0)
    original_job_count: int = Field(gt=0)
    accepted_original_jobs: int = Field(ge=0)
    next_job_ordinal: int | None


class AnthropicOrdinaryPartitionV1(EvidenceModel):
    """Sealed per-job targets and original Messages Batch admission policy."""

    envelope_version: Literal[1, 2] = Field(
        default=1, exclude_if=lambda value: value == 1
    )

    max_requests: int = Field(gt=0)
    max_input_bytes: int = Field(gt=0)
    max_result_source_bytes: int | None = Field(
        default=None, gt=0, exclude_if=lambda value: value is None
    )
    max_in_flight_jobs: int = Field(
        default=1, gt=0, exclude_if=lambda value: value == 1
    )
    original_admission: Literal["provider_capacity"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    processing_job_limit: int | None = Field(
        default=None, gt=0, exclude_if=lambda value: value is None
    )

    def with_provider_capacity(self, job_limit: int | None) -> Self:
        return self.model_copy(
            update={
                "original_admission": "provider_capacity",
                "processing_job_limit": job_limit,
            }
        )

    @property
    def original_job_limit(self) -> int | None:
        if self.original_admission == "provider_capacity":
            return None
        return self.max_in_flight_jobs


class AnthropicBatchContextV1(EvidenceModel):
    protocol: Literal["anthropic-native-batch-v1"] = "anthropic-native-batch-v1"
    service_id: Literal["anthropic-v1"] = "anthropic-v1"
    endpoint: Literal["messages"] = "messages"
    model: ID
    sdk_version: Literal["2.3.0"] = "2.3.0"
    http_version: Literal["2.16.0"] = "2.16.0"
    api_version: Literal["2026-10-21"] = "2026-10-21"
    limits: BatchLimitsV1 = Field(default_factory=BatchLimitsV1)
    max_source_bytes: Literal[8_388_608] = 8_388_608

    @model_validator(mode="after")
    def exact_limits(self) -> Self:
        if self.limits != BatchLimitsV1():
            raise ValueError("Anthropic Batch limits differ from the route")
        return self


class AnthropicBatchShardV1(BatchShardV1):
    record_type: Literal["anthropic_batch_shard_v1"] = "anthropic_batch_shard_v1"
    context: AnthropicBatchContextV1  # pyright: ignore[reportIncompatibleVariableOverride]


AnthropicBatchResult = Literal["succeeded", "errored", "canceled", "expired"]


class AnthropicBatchMemberReceiptV1(BatchMemberReceiptV1):
    provider_result: AnthropicBatchResult


class AnthropicBatchCountsV1(EvidenceModel):
    processing: int = Field(ge=0)
    succeeded: int = Field(ge=0)
    errored: int = Field(ge=0)
    canceled: int = Field(ge=0)
    expired: int = Field(ge=0)

    @property
    def total(self) -> int:
        return (
            self.processing
            + self.succeeded
            + self.errored
            + self.canceled
            + self.expired
        )


def _anthropic_timestamp(value: str) -> str:
    if not re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,9})?(?:Z|[+-][0-9]{2}:[0-9]{2})",
        value,
    ):
        raise ValueError("invalid Batch timestamp")
    datetime.fromisoformat(value)
    return value


_AnthropicTimestamp = Annotated[str, AfterValidator(_anthropic_timestamp)]


class AnthropicBatchStatusV1(BatchStatusEvidenceV1):
    provider_state: Literal["in_progress", "canceling", "ended"]
    created_at: _AnthropicTimestamp
    expires_at: _AnthropicTimestamp
    ended_at: _AnthropicTimestamp | None
    archived_at: _AnthropicTimestamp | None
    cancel_initiated_at: _AnthropicTimestamp | None
    results_url: str | None
    counts: AnthropicBatchCountsV1


class AnthropicBatchCreateReceiptV1(BatchOperationReceiptV1):
    outcome: Literal["accepted"] = "accepted"  # pyright: ignore[reportIncompatibleVariableOverride]
    remote_id: ID = Field()  # pyright: ignore[reportIncompatibleVariableOverride]
    created_at: _AnthropicTimestamp
    expires_at: _AnthropicTimestamp


class AnthropicBatchCreateIdentityV1(EvidenceModel):
    """The original create receipt and its exact local and provider scope."""

    run_id: ID
    source_manifest_sha256: SHA256
    shard_id: ID
    submission_id: SHA256
    create_receipt: AnthropicBatchCreateReceiptV1

    @model_validator(mode="after")
    def receipt_matches_submission(self) -> Self:
        if self.submission_id != self.create_receipt.instance_id:
            raise ValueError("create receipt differs from the submission")
        return self

    @property
    def sha256(self) -> str:
        return semantic_digest("anthropic-batch-create-proof-v1", self)


class AnthropicBatchCreateProofV1(EvidenceModel):
    """Offline verification of an ordinary Anthropic Batch's original create."""

    proof_version: Literal[1] = 1
    run_id: ID
    source_manifest_sha256: SHA256
    state: Literal["accepted", "unresolved", "mismatch"]
    acceptance: AnthropicBatchCreateIdentityV1 | None = None
    create_proof_sha256: SHA256 | None = None

    @model_validator(mode="after")
    def proof_matches_state(self) -> Self:
        acceptance = self.acceptance
        if self.state == "accepted":
            if acceptance is None or (
                acceptance.run_id,
                acceptance.source_manifest_sha256,
                acceptance.sha256,
            ) != (self.run_id, self.source_manifest_sha256, self.create_proof_sha256):
                raise ValueError("acceptance differs from the create proof")
        elif acceptance is not None or self.create_proof_sha256 is not None:
            raise ValueError("unverified create proof cannot carry an acceptance")
        return self


class OpenAIBatchCreateIdentityV1(EvidenceModel):
    """The original ordinary OpenAI create receipt and its exact scope."""

    run_id: ID
    source_manifest_sha256: SHA256
    shard_id: ID
    submission_id: SHA256
    create_receipt: BatchOperationReceiptV1

    @model_validator(mode="after")
    def receipt_matches_submission(self) -> Self:
        if (
            self.submission_id != self.create_receipt.instance_id
            or self.create_receipt.outcome != "accepted"
        ):
            raise ValueError("acceptance differs from the original create receipt")
        return self

    @property
    def sha256(self) -> str:
        return semantic_digest("openai-batch-create-proof-v1", self)


class OpenAIBatchCreateProofV1(EvidenceModel):
    """Offline verification of an ordinary direct OpenAI Batch create."""

    proof_version: Literal[1] = 1
    run_id: ID
    source_manifest_sha256: SHA256
    state: Literal["accepted", "unresolved", "mismatch"]
    acceptance: OpenAIBatchCreateIdentityV1 | None = None
    create_proof_sha256: SHA256 | None = None

    @model_validator(mode="after")
    def proof_matches_state(self) -> Self:
        acceptance = self.acceptance
        if self.state == "accepted":
            if acceptance is None or (
                acceptance.run_id,
                acceptance.source_manifest_sha256,
                acceptance.sha256,
            ) != (self.run_id, self.source_manifest_sha256, self.create_proof_sha256):
                raise ValueError("acceptance differs from the create proof")
        elif acceptance is not None or self.create_proof_sha256 is not None:
            raise ValueError("unverified create proof cannot carry an acceptance")
        return self


class AnthropicOriginalJobV1(EvidenceModel):
    ordinal: int = Field(ge=0)
    shard_id: ID
    state: Literal["capacity_waiting", "ready", "acceptance_uncertain", "accepted"]
    acceptance: AnthropicBatchCreateIdentityV1 | None = None
    create_proof_sha256: SHA256 | None = None


class AnthropicBatchReadyV1(EvidenceModel):
    record_type: Literal["anthropic_batch_ready_v1"] = "anthropic_batch_ready_v1"
    shard_id: ID
    source_id: SHA256
    manifest_sha256: SHA256
    receipt_sha256: SHA256
    status: AnthropicBatchStatusV1


class AnthropicBatchSelectionV1(EvidenceModel):
    record_type: Literal["anthropic_batch_selection_v1"] = (
        "anthropic_batch_selection_v1"
    )
    sequence: int = Field(gt=0)
    after: int = Field(ge=0)


ANTHROPIC_BATCH_ADMISSION_PREFIX = "anthropic-admission:"


class AnthropicBatchAdmissionV1(EvidenceModel):
    record_type: Literal["anthropic_batch_admission_v1"] = (
        "anthropic_batch_admission_v1"
    )
    sequence: int = Field(gt=0)
    frontier: int = Field(ge=0)
    stalls: int = Field(ge=0, le=3)
    code: Literal[
        "admitted",
        "collection_no_progress",
        "source_limit",
        "source_conflict",
        "source_framing",
        "source_unavailable",
        "unsafe_metadata",
    ]


class AnthropicBatchCancelObservedV1(EvidenceModel):
    record_type: Literal["anthropic_batch_cancel_observed_v1"] = (
        "anthropic_batch_cancel_observed_v1"
    )
    intent_id: SHA256
    status: AnthropicBatchStatusV1


AnthropicBatchHTTPStage = Literal[
    "create",
    "cancel",
    "poll",
    "cancel_reconciliation",
    "results_prelude",
    "results_content",
    "results_confirmation",
]
AnthropicBatchError = Literal[
    "invalid_request_error",
    "authentication_error",
    "permission_error",
    "not_found_error",
    "rate_limit_error",
    "timeout_error",
    "overloaded_error",
    "api_error",
    "billing_error",
]
AnthropicBatchInterruption = Literal[
    "transport_error",
    "deadline",
    "budget",
    "body_limit",
    "unsafe_response",
    "row_quota",
    "cancelled",
    "cleanup_failed",
]


class AnthropicBatchHTTPDiagnosticV1(EvidenceModel):
    record_type: Literal["anthropic_batch_http_diagnostic_v1"] = (
        "anthropic_batch_http_diagnostic_v1"
    )
    call_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    stage: AnthropicBatchHTTPStage
    phase: Literal["headers", "completion"]
    intent_id: SHA256 | None = None
    submission_id: SHA256 | None = None
    job_id: str | None = Field(default=None, pattern=r"^msgbatch_[A-Za-z0-9_-]{1,160}$")
    source_id: SHA256 | None = None
    http_status: int | None = Field(default=None, ge=100, le=599)
    request_id: str | None = Field(default=None, pattern=r"^req_[A-Za-z0-9_-]{1,160}$")
    headers_sha256: SHA256 | None = None
    error_type: AnthropicBatchError | None = None
    interruption: AnthropicBatchInterruption | None = None
    disposition: Literal["exact", "redacted", "withheld"] | None = None
    body: ArtifactIdentity | None = None

    @model_validator(mode="after")
    def evidence_scope(self) -> Self:
        mutation = self.stage in ("create", "cancel", "cancel_reconciliation")
        results = self.stage.startswith("results_")
        if (
            mutation != (self.intent_id is not None)
            or (self.stage != "create")
            != (self.submission_id is not None and self.job_id is not None)
            or (self.submission_id is None) != (self.job_id is None)
            or results != (self.source_id is not None)
            or self.http_status is None
            and self.request_id is not None
            or (self.disposition in ("exact", "redacted")) != (self.body is not None)
            or self.body is not None
            and self.body.byte_length > 1_048_576
        ):
            raise ValueError("Anthropic Batch HTTP diagnostic binding differs")
        if self.phase == "headers":
            if self.http_status is None or any(
                value is not None
                for value in (
                    self.headers_sha256,
                    self.error_type,
                    self.interruption,
                    self.disposition,
                )
            ):
                raise ValueError(
                    "Anthropic Batch HTTP headers contain completion evidence"
                )
        elif (self.http_status is None) != (self.headers_sha256 is None):
            raise ValueError("Anthropic Batch HTTP completion lacks its headers proof")
        return self


BatchContext = (
    BatchContextV1
    | OpenAIBatchContextV1
    | AnthropicBatchContextV1
    | GeminiStudyExecutionContextV1
    | GeminiBatchExecutionContextV1
    | VertexStudyExecutionContextV1
)

BatchRunStatusV1.model_rebuild()


def shard_model(
    context: BatchContext | GeminiBatchContextV1,
) -> type[BatchShardV1]:
    if isinstance(context, AnthropicBatchContextV1):
        return AnthropicBatchShardV1
    if isinstance(context, GeminiStudyExecutionContextV1):
        return GeminiStudyExecutionShardV1
    if isinstance(context, GeminiBatchExecutionContextV1):
        return GeminiBatchExecutionShardV1
    if isinstance(context, VertexStudyExecutionContextV1):
        return VertexStudyExecutionShardV1
    if isinstance(context, GeminiBatchContextV1):
        return GeminiBatchShardV1
    if isinstance(context, OpenAIBatchContextV1):
        return OpenAIBatchShardV1
    return BatchShardV1


def member_receipt_model(context: BatchContext) -> type[BatchMemberReceiptV1]:
    if isinstance(context, AnthropicBatchContextV1):
        return AnthropicBatchMemberReceiptV1
    return BatchMemberReceiptV1


def operation_receipt_model(
    context: BatchContext, kind: str
) -> type[BatchOperationReceiptV1]:
    if isinstance(context, VertexStudyExecutionContextV1):
        from judgmentllm.vertex_batch_models import (
            VertexBatchCreateReceiptV1,
            VertexBatchUploadReceiptV1,
        )

        if kind == "create":
            return VertexBatchCreateReceiptV1
        if kind == "upload":
            return VertexBatchUploadReceiptV1
    if isinstance(context, AnthropicBatchContextV1) and kind == "create":
        return AnthropicBatchCreateReceiptV1
    if isinstance(context, GeminiBatchExecutionContextV1) and kind == "create":
        from judgmentllm.gemini_batch_models import (
            GeminiBatchCreateReceiptV1,
            GeminiStudyBatchCreateReceiptV1,
        )

        if isinstance(context, GeminiStudyExecutionContextV1):
            return GeminiStudyBatchCreateReceiptV1
        return GeminiBatchCreateReceiptV1
    return BatchOperationReceiptV1


class OpenAIBatchAbsentV1(EvidenceModel):
    record_type: Literal["openai_batch_absent_v1"] = "openai_batch_absent_v1"
    ready: OpenAIBatchReadyV1


class OpenAIBatchProjectionV1(EvidenceModel):
    record_type: Literal["openai_batch_projection_v1"] = "openai_batch_projection_v1"
    run_id: ID
    sequence: int = Field(default=1, gt=0)
    after: int = Field(ge=0)
    cut: int = Field(ge=0)


class OpenAIBatchPreludeFailureV1(EvidenceModel):
    record_type: Literal["openai_batch_prelude_failure_v1"] = (
        "openai_batch_prelude_failure_v1"
    )
    run_id: ID
    code: Literal["collection_prelude_failed"] = "collection_prelude_failed"
