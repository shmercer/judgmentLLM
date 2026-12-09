"""Closed command-specific response for the original CLI scoring invocation."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import ConfigDict, Field, model_validator

from judgmentllm.lifecycle_models import ErrorCategory, PublicModel
from judgmentllm.models import VersionedModel
from judgmentllm.persistence.models import RunState

ScoringMode = Literal["live", "bulk_live"]
ScoringRunId = Annotated[
    str,
    Field(
        min_length=32,
        max_length=32,
        pattern=r"^[0-9a-f]{12}4[0-9a-f]{3}[89ab][0-9a-f]{15}$",
    ),
]
ScoringCount = Annotated[int, Field(ge=0, le=2**53 - 1)]


class ScoringCounts(PublicModel):
    """Current logical task counts and retained attempt/result totals."""

    planned_tasks: ScoringCount | None
    completed_tasks: ScoringCount
    failed_tasks: ScoringCount
    cancelled_tasks: ScoringCount
    blocked_tasks: ScoringCount
    pending_tasks: ScoringCount | None
    attempts: ScoringCount
    successful_results: ScoringCount
    unsuccessful_results: ScoringCount
    unresolved_submissions: ScoringCount

    @model_validator(mode="after")
    def consistent_counts(self) -> ScoringCounts:
        # Status projects pending from the plan minus the three disjoint terminal
        # task counts. Blocked tasks are part of the unfinished work.
        terminal = self.completed_tasks + self.failed_tasks + self.cancelled_tasks
        planned = self.planned_tasks
        pending = self.pending_tasks
        if pending != (None if planned is None else planned - terminal) or (
            pending is not None and self.blocked_tasks > pending
        ):
            raise ValueError("inconsistent planned and current scoring counts")

        # Results are historical and unique per task and attempt. A grouped
        # attempt can retain several rows, and retries can retain several rows
        # for one task. Local cancellation does not require a result.
        results = self.successful_results + self.unsuccessful_results
        if (
            self.completed_tasks > self.successful_results
            or self.failed_tasks > self.unsuccessful_results
            or self.unresolved_submissions > self.attempts
            or (not self.attempts and (results or self.blocked_tasks))
            or (
                planned is not None
                and (
                    (not planned and self.attempts) or results > planned * self.attempts
                )
            )
        ):
            raise ValueError("inconsistent scoring attempt and outcome counts")
        return self


class ScoringReceiptV1(VersionedModel):
    """Versioned data specific to the opt-in scoring view."""

    model_config = ConfigDict(frozen=True)

    schema_version: Literal[1] = Field()
    mode: ScoringMode | None
    task_kind: Literal["rubric", "pairwise"] | None
    counts: ScoringCounts | None


class ScoringControlError(PublicModel):
    category: ErrorCategory
    message: Literal["Scoring command did not complete. Inspect the original store."]
    retryable: bool


class ScoringControlEnvelopeV1(VersionedModel):
    """Version-1 control envelope with a closed scoring-specific payload."""

    model_config = ConfigDict(frozen=True)

    schema_version: Literal[1] = Field()
    command: Literal["run"]
    status: Literal["ok", "partial", "error"]
    run_id: ScoringRunId | None
    run_status: RunState | None
    artifacts: Annotated[dict[str, str], Field(max_length=0)]
    data: ScoringReceiptV1
    error: ScoringControlError | None

    @model_validator(mode="after")
    def consistent_outcome(self) -> ScoringControlEnvelopeV1:
        counts = self.data.counts
        if self.run_status is None:
            if (
                self.status != "error"
                or counts is not None
                or self.data.task_kind is not None
            ):
                raise ValueError("missing original scoring summary")
        elif (
            self.run_id is None
            or self.data.mode is None
            or self.data.task_kind is None
            or counts is None
        ):
            raise ValueError("incomplete original scoring summary")
        else:
            expected = (
                "ok"
                if self.run_status == "completed" and counts.unresolved_submissions == 0
                else "partial"
                if counts.successful_results
                or counts.unsuccessful_results
                or self.run_status in {"partial", "cancelled"}
                else "error"
            )
            if self.status != expected:
                raise ValueError("inconsistent scoring summary outcome")
            if self.status == "ok" and (
                counts.failed_tasks or counts.cancelled_tasks or counts.blocked_tasks
            ):
                raise ValueError(
                    "completed scoring has unfinished or unsuccessful tasks"
                )
        if (self.status == "ok") != (self.error is None):
            raise ValueError("inconsistent scoring error")
        if self.error is not None and (
            (self.status == "partial") != (self.error.category == "partial_completion")
            or (counts is not None and self.error.retryable)
            or (
                counts is not None
                and self.status == "error"
                and self.error.category != "execution"
            )
        ):
            raise ValueError("inconsistent scoring error category")
        return self
