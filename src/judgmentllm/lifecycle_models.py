"""Typed, content-free public execution controls and summaries, version 1."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Literal

from pydantic import ConfigDict, Field, model_validator

from judgmentllm.batch_models import BatchDetailV1, GeminiCacheUsageV1
from judgmentllm.cache_advisory import CacheAdvisoryReport
from judgmentllm.decisions.records import (
    GEMINI_DECISIONS_CONTEXT_WARNING,
    GEMINI_DECISIONS_PROTOCOL,
    TYPESAFE_CONTEXT_WARNING,
    TYPESAFE_PROTOCOL,
    DecisionsPreparationBindingV1,
    GeminiDecisionsLimitsV4,
    TypeSafeDecisionsLimitsV3,
)
from judgmentllm.models import ID, StrictModel, VersionedModel
from judgmentllm.output_commitments import SchemaSelectionV2
from judgmentllm.persistence.models import SHA256, ExecutionModel, RunState
from judgmentllm.planning import CapabilityProfile, ValidationIssue
from judgmentllm.preparation.store_identity import PreparationIdentity
from judgmentllm.storage import StorageEstimateV1, StorageWriteError

Count = Annotated[int, Field(ge=0)]
ProgressCount = Annotated[int, Field(ge=0, le=2**31 - 1)]

ErrorCategory = Literal[
    "usage",
    "validation",
    "unsupported_capability",
    "retry_account_unverified",
    "not_found",
    "execution",
    "partial_completion",
    "interrupted",
    "internal",
]
ErrorReason = Literal[
    "batch_approval_expired",
    "batch_create_proof_mismatch",
    "saved_request_reconstruction_failed",
]


class LifecycleError(RuntimeError):
    """Safe provider-neutral error; never carries assessment or exception text."""

    def __init__(
        self,
        category: ErrorCategory,
        message: str,
        *,
        retryable: bool = False,
        run_id: str | None = None,
        store: str | None = None,
        reason: ErrorReason | None = None,
        storage_failure: StorageWriteError | None = None,
    ) -> None:
        super().__init__(message)
        self.category: ErrorCategory = category
        self.message = message
        self.retryable = retryable
        self.run_id = run_id
        self.store = store
        self.reason: ErrorReason | None = reason
        self.storage_failure = storage_failure


class PublicModel(StrictModel):
    """Immutable nested public control record."""

    model_config = ConfigDict(frozen=True)


class MockExecutionOptions(PublicModel):
    """Explicit synthetic service inputs; fixtures remain caller-owned files."""

    ledger_path: Path | None = None
    fixture_path: Path | None = None
    retrieval_available: bool = True
    reconciliation_available: bool = True


class RetrySelection(PublicModel):
    """One original request's exact selected tasks and durable operation ID."""

    task_ids: tuple[ID, ...]
    operation_id: ID
    allow_completed: bool = False

    @model_validator(mode="after")
    def unique_members(self) -> RetrySelection:
        if not self.task_ids or len(set(self.task_ids)) != len(self.task_ids):
            raise ValueError("retry selection requires unique task IDs")
        return self


class ProgressEvent(ExecutionModel):
    """Coarse lifecycle event; no assessment material or arbitrary messages."""

    stage: Literal["started", "prepared", "finished"]
    run_id: str
    store: str


Progress = Callable[[ProgressEvent], None]


class BatchProgressCountsV1(PublicModel):
    """Counts from an existing verified local Batch status summary."""

    prepared_jobs: ProgressCount | None
    accepted_jobs: ProgressCount | None
    missing_members: ProgressCount | None


BatchProgressStage = Literal[
    "started",
    "indexing_inputs",
    "building_shards",
    "prepared",
    "pending",
    "heartbeat",
    "settled",
    "partial",
    "deadline_expired",
    "approval_expired",
    "interrupted",
    "failed",
]
BatchProgressMode = Literal["prepare", "collect", "wait", "extended_wait"]

BatchCollectionPhase = Literal[
    "waiting", "acquiring", "processing", "verifying", "publishing", "finished"
]


class BatchCollectionProgressV1(PublicModel):
    """Checked local results and advisory acquisition and timing counters."""

    phase: BatchCollectionPhase
    expected: ProgressCount
    saved: ProgressCount
    new: ProgressCount
    failed: ProgressCount
    jobs: ProgressCount
    accepted: ProgressCount
    ready: ProgressCount
    source_bytes: Annotated[int, Field(ge=0, le=2**53 - 1)] | None
    source_total: Annotated[int, Field(ge=0, le=2**53 - 1)] | None
    rate: Annotated[float, Field(gt=0)] | None
    eta_seconds: ProgressCount | None


class BatchProgressEventV1(VersionedModel):
    """Bounded, advisory Batch progress frame, scoped to one invocation."""

    model_config = ConfigDict(frozen=True)

    event: Literal["batch_progress"] = "batch_progress"
    mode: BatchProgressMode
    stage: BatchProgressStage
    elapsed_seconds: ProgressCount
    wait_seconds: Annotated[float, Field(gt=0, le=86400)] | None
    local: BatchProgressCountsV1 | None
    collection: BatchCollectionProgressV1 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


BatchProgress = Callable[[BatchProgressEventV1], None]


class LiveProgressCountsV1(PublicModel):
    """Planned and locally persisted live run counts."""

    planned_tasks: ProgressCount | None
    planned_requests: ProgressCount | None
    completed_tasks: ProgressCount | None
    failed_tasks: ProgressCount | None
    unresolved_submissions: ProgressCount | None


LiveProgressStage = Literal[
    "preparing", "executing", "settled", "partial", "failed", "interrupted"
]


class LiveProgressEventV1(VersionedModel):
    """Bounded, advisory live progress frame, scoped to one invocation."""

    model_config = ConfigDict(frozen=True)

    event: Literal["live_progress"] = "live_progress"
    mode: Literal["live", "bulk_live"] = "live"
    stage: LiveProgressStage
    elapsed_seconds: ProgressCount
    local: LiveProgressCountsV1 | None
    physical_in_flight: ProgressCount | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    peak_physical_concurrency: ProgressCount | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


LiveProgress = Callable[[LiveProgressEventV1], None]


class DecisionsProgressCountsV1(PublicModel):
    """Local progress counts. Physical work and scientific outcomes have separate units."""

    planned_assessments: ProgressCount | None = None
    planned_requests: ProgressCount | None = None
    observed_responses: ProgressCount | None = None
    verified_successes: ProgressCount | None = None
    terminal_failures: ProgressCount | None = None
    unresolved_requests: ProgressCount | None = None
    untouched_requests: ProgressCount | None = None
    admitted_results: ProgressCount | None = None
    eligible_retries: ProgressCount | None = None
    selected_retry_assessments: ProgressCount | None = None


class DecisionsProgressEventV1(VersionedModel):
    """Provider-neutral Decisions progress, independent of command stdout."""

    model_config = ConfigDict(frozen=True)
    event: Literal["decisions_progress"] = "decisions_progress"
    mode: Literal["live", "bulk_live"]
    stage: Literal[
        "preparing",
        "prepared",
        "recovering",
        "retrying",
        "executing",
        "settled",
        "partial",
        "failed",
        "interrupted",
    ]
    elapsed_seconds: ProgressCount
    local: DecisionsProgressCountsV1 | None = None


DecisionsProgress = Callable[[DecisionsProgressEventV1], None]


class InputValidationReport(ExecutionModel):
    """Complete input validation with bounded, safe issue reporting."""

    valid: bool
    response_count: Count | None = Field(default=None, ge=0)
    pair_count: Count | None = Field(default=None, ge=0)
    source_count: Count | None = Field(default=None, ge=0)
    issues: tuple[ValidationIssue, ...] = ()
    total_issues: Count = 0
    truncated: bool = False
    cache_advisory: CacheAdvisoryReport | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    output_selection: SchemaSelectionV2 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    decisions: DecisionsPreparationV1 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class DecisionsPreparationV1(PublicModel):
    detail_version: Literal[1] = 1
    logical_tasks: Count
    physical_requests: Count
    presentations: Count | None


class DecisionsExecutionPlanV1(ExecutionModel):
    """V4 plan: grouping is source-specific, without historical trait_groups."""

    plan_version: Literal[1] = 1
    run_spec_version: Literal[4] = 4
    storage_estimate: StorageEstimateV1 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    task_kind: Literal["rubric", "pairwise"]
    response_count: Count
    pair_count: Count
    source_count: Count
    logical_tasks: Count
    requests: Count
    presentations: Count | None
    cache_policy: Literal["off"] = "off"
    cache_report: Literal["uncached"] = "uncached"
    estimated_input_tokens: Count | None = None
    estimated_output_tokens: Count | None = None
    estimated_cost: float | None = None
    pricing: Literal["not_applicable"] = "not_applicable"
    transport_protocol: Literal["judgmentllm-decisions-offline-v1"] = (
        "judgmentllm-decisions-offline-v1"
    )
    preparation_binding: DecisionsPreparationBindingV1 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class TypeSafeDecisionsExecutionPlanV2(DecisionsExecutionPlanV1):
    plan_version: Literal[2] = 2  # pyright: ignore[reportIncompatibleVariableOverride]
    cache_report: Literal["unknown"] = "unknown"  # pyright: ignore[reportIncompatibleVariableOverride]
    pricing: Literal["unknown"] = "unknown"  # pyright: ignore[reportIncompatibleVariableOverride]
    transport_protocol: Literal["typesafe-systemone-production-v1"] = TYPESAFE_PROTOCOL  # pyright: ignore[reportIncompatibleVariableOverride]
    limits: TypeSafeDecisionsLimitsV3
    warnings: tuple[str, ...] = (TYPESAFE_CONTEXT_WARNING,)


class GeminiDecisionsExecutionPlanV3(DecisionsExecutionPlanV1):
    plan_version: Literal[3] = 3  # pyright: ignore[reportIncompatibleVariableOverride]
    pricing: Literal["unknown"] = "unknown"  # pyright: ignore[reportIncompatibleVariableOverride]
    transport_protocol: Literal["gemini-decisions-production-v1"] = (  # pyright: ignore[reportIncompatibleVariableOverride]
        GEMINI_DECISIONS_PROTOCOL
    )
    limits: GeminiDecisionsLimitsV4
    max_serialized_body_bytes: Count
    warnings: tuple[str, ...] = (GEMINI_DECISIONS_CONTEXT_WARNING,)


class ExecutionPlan(ExecutionModel):
    """Exact prepared structural counts, with unknown estimates explicit."""

    storage_estimate: StorageEstimateV1 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    task_kind: Literal["rubric", "pairwise"]
    response_count: Count
    pair_count: Count
    source_count: Count
    logical_tasks: Count
    requests: Count
    trait_groups: tuple[tuple[str, ...], ...]
    capabilities: CapabilityProfile | None
    cache_policy: str
    cache_report: Literal["uncached", "unknown"]
    cache_advisory: CacheAdvisoryReport | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    estimated_input_tokens: Count | None = None
    estimated_output_tokens: Count | None = None
    estimated_cost: float | None = Field(default=None, ge=0)
    pricing: Literal["not_applicable", "unknown"]
    output_selection: SchemaSelectionV2 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    transport_protocol: (
        Literal[
            "openai-production-v1",
            "anthropic-production-v1",
            "gemini-production-v1",
            "vertex-production-v1",
        ]
        | None
    ) = Field(default=None, exclude_if=lambda value: value is None)
    selected_transports: (
        dict[
            Literal[
                "text",
                "openai.responses.text.format",
                "openai.chat.response_format",
                "anthropic.messages.output_config.format",
                "vertex.generate_content.response_schema",
                "vertex.generate_content.response_json_schema",
                "gemini.generate_content.response_schema",
                "gemini.generate_content.response_json_schema",
            ],
            Count,
        ]
        | None
    ) = Field(default=None, exclude_if=lambda value: value is None)


class ArtifactPaths(PublicModel):
    """Absolute durable paths; unavailable artifacts are explicitly null."""

    store: str | None = None
    run_directory: str | None = None
    registry: str | None = None
    manifest: str | None = None
    results_jsonl: str | None = None
    results_csv: str | None = None
    results_r_csv: str | None = None
    export: str | None = None


class SubmissionCounts(PublicModel):
    not_started: Count = 0
    not_submitted: Count = 0
    unknown: Count = 0
    accepted: Count = 0


class UsageSummary(PublicModel):
    """Unreported provider usage stays unknown, including for synthetic billing."""

    input_tokens: Count | None = None
    output_tokens: Count | None = None
    cost: float | None = Field(default=None, ge=0)
    physical_submissions: Count | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    input_tokens_reported: Count | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    output_tokens_reported: Count | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class DecisionsBoundPreparationV1(PublicModel):
    preparation_version: Literal[1] = 1
    source_manifest_sha256: SHA256


class DecisionsPreparationIdentityV1(PublicModel):
    preparation_identity_version: Literal[1] = 1
    run_id: ID
    preparation_identity: PreparationIdentity
    artifacts: ArtifactPaths


class DecisionsPreparationProofV1(PublicModel):
    preparation_proof_version: Literal[1] = 1
    run_id: ID
    preparation_identity: PreparationIdentity
    source_manifest_sha256: SHA256
    artifacts: ArtifactPaths


class DecisionsRunReferenceV1(PublicModel):
    """A committed Decisions execution address, usable after process loss."""

    reference_version: Literal[1] = 1
    run_id: ID
    store: str
    source_manifest_sha256: SHA256
    mode: Literal["live", "bulk_live"]
    continuation: Literal["resume", "start"]


class GenerativeRunReferenceV1(PublicModel):
    """A committed address for original-only generative execution."""

    reference_version: Literal[1] = 1
    run_id: ID
    store: str
    mode: Literal["live", "bulk_live"]
    source_manifest_sha256: SHA256
    configuration_file_sha256: SHA256 | None
    managed_live_retry: bool = Field(default=False, exclude_if=lambda value: not value)


class RunStatus(ExecutionModel):
    """Bounded persisted inspection; historical outcomes differ from tasks."""

    run_id: str
    run_status: RunState
    storage_estimate: StorageEstimateV1 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    task_kind: Literal["rubric", "pairwise"]
    provider: str
    endpoint: str
    model: str
    capture: Literal["full", "minimal"]
    created_at: str
    updated_at: str
    planned_tasks: Count | None
    planned_requests: Count | None
    materialized_tasks: Count
    completed_tasks: Count
    failed_tasks: Count
    cancelled_tasks: Count
    blocked_tasks: Count
    pending_tasks: Count | None
    requests: Count
    attempts: Count
    results: Count
    successful_results: Count
    unsuccessful_results: Count
    unresolved_submissions: Count
    retry_operations: Count
    submission_certainty: SubmissionCounts
    executor_active: bool | None
    recovery_required: bool
    local_scheduling_stopped: bool = Field(
        default=False, exclude_if=lambda value: not value
    )
    usage: UsageSummary = Field(default_factory=UsageSummary)
    gemini_cache_usage: GeminiCacheUsageV1 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    artifacts: ArtifactPaths
    output_selection: SchemaSelectionV2 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    decisions: DecisionsStatusV1 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    preparation: DecisionsBoundPreparationV1 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    saved_run: DecisionsRunReferenceV1 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    generative_run: GenerativeRunReferenceV1 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    untouched_original_requests: Count | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    decisions_progress: DecisionsProgressCountsV1 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    batch: BatchDetailV1 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class DecisionsRejectionDiagnostic(PublicModel):
    code: Literal[
        "max_tokens_exceeded", "payload_too_large", "safety_refusal", "request_rejected"
    ]
    message: str
    rejected_attempts: int = Field(gt=0)


class DecisionsStatusV1(PublicModel):
    detail_version: Literal[1] = 1
    logical_tasks: Count
    physical_requests: Count
    presentations: Count | None
    known_invocations: Count
    invocation_unknown: Count
    observed_responses: Count
    usage_evidence: Literal[
        "unavailable", "unknown", "partial", "reported", "not_applicable"
    ]
    input_tokens: Count | None
    output_tokens: Count | None
    cost: float | None
    cost_currency: str | None = None
    cost_evidence: Literal[
        "unavailable", "unknown", "partial", "reported", "not_applicable"
    ]
    provenance_manifest: str | None = None
    held_account_unverified_retries: int | None = Field(
        default=None, gt=0, exclude_if=lambda value: value is None
    )
    diagnostics: tuple[DecisionsRejectionDiagnostic, ...] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class RunSummary(RunStatus):
    """A blocking processing operation's outcome and final persisted status."""

    outcome: Literal["ok", "partial", "error"]
    retry_operation_id: str | None = None
    peak_physical_concurrency: Count | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class RunPage(ExecutionModel):
    """Bounded newest-first run summaries and an opaque continuation cursor."""

    runs: tuple[RunStatus, ...]
    next_cursor: str | None


class ExportFile(PublicModel):
    path: str
    sha256: str
    byte_length: Count


class ResultManifest(ExecutionModel):
    """Immutable all-attempt export identity and current source completeness."""

    run_id: str
    run_status: RunState
    export_id: str
    format: Literal["jsonl", "csv"]
    view: Literal["canonical", "r"]
    row_count: Count
    result_high_water_mark: Count
    incomplete_source: bool
    files: tuple[ExportFile, ...]
    artifacts: ArtifactPaths
