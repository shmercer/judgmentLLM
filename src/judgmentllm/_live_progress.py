"""Advisory progress for live and managed bulk-live runs."""

import asyncio
from collections.abc import Callable
from time import monotonic
from typing import Literal

from judgmentllm.lifecycle_models import (
    DecisionsProgress,
    DecisionsProgressCountsV1,
    DecisionsProgressEventV1,
    LiveProgress,
    LiveProgressCountsV1,
    LiveProgressEventV1,
    LiveProgressStage,
    RunSummary,
)

_MAX_COUNT = 2**31 - 1
_SNAPSHOT_INTERVAL_SECONDS = 15
_DECISIONS_HEARTBEAT_SECONDS = 15
_OUTCOME_STAGE: dict[str, LiveProgressStage] = {
    "ok": "settled",
    "partial": "partial",
    "error": "failed",
}

DecisionsStage = Literal[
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


class DecisionsProgressReporter:
    """Shared advisory reporting for Decisions start, score and continue."""

    def __init__(self, callback: DecisionsProgress) -> None:
        self.callback = callback
        self.mode: Literal["live", "bulk_live"] | None = None
        self.stage: DecisionsStage = "preparing"
        self.started = monotonic()
        self.snapshot: Callable[[], DecisionsProgressCountsV1 | None] | None = None

    def begin(
        self,
        mode: Literal["live", "bulk_live"],
        snapshot: Callable[[], DecisionsProgressCountsV1 | None],
        *,
        stage: DecisionsStage = "preparing",
        local: DecisionsProgressCountsV1 | None = None,
    ) -> None:
        self.mode = mode
        self.snapshot = snapshot
        self.emit(stage, local)

    def emit(
        self, stage: DecisionsStage, local: DecisionsProgressCountsV1 | None = None
    ) -> None:
        if self.mode is None:
            return
        self.stage = stage
        try:
            self.callback(
                DecisionsProgressEventV1(
                    mode=self.mode,
                    stage=stage,
                    elapsed_seconds=min(_MAX_COUNT, int(monotonic() - self.started)),
                    local=local,
                )
            )
        except Exception:
            # Observation must not change dispatch or its outcome.
            pass

    async def heartbeat(self) -> None:
        while True:
            await asyncio.sleep(_DECISIONS_HEARTBEAT_SECONDS)
            if self.snapshot is not None:
                local = await self.read()
                self.emit(self.stage, local)

    async def read(self) -> DecisionsProgressCountsV1 | None:
        if self.snapshot is None:
            return None
        try:
            return await asyncio.to_thread(self.snapshot)
        except Exception:
            # Startup, a concurrent commit or a closed store can withhold counts.
            return None


def _count(value: int | None) -> int | None:
    return value if value is not None and 0 <= value <= _MAX_COUNT else None


class LiveProgressReporter:
    """Emit transitions and rate-limited snapshots from committed bulk work."""

    def __init__(self, callback: LiveProgress) -> None:
        self.callback = callback
        self.mode: Literal["live", "bulk_live"] = "live"
        self.physical_in_flight: int | None = None
        self.peak_physical_concurrency: int | None = None
        self.entered: float | None = None
        self.planned_tasks: int | None = None
        self.planned_requests: int | None = None
        self.completed_tasks: int | None = None
        self.next_snapshot = 0.0
        self.stage: LiveProgressStage = "preparing"
        self.last_emitted = 0.0

    def emit(
        self, stage: LiveProgressStage, local: LiveProgressCountsV1 | None = None
    ) -> None:
        try:
            if stage == "preparing" and self.entered is None:
                self.entered = monotonic()
            if self.entered is None:
                return
            self.stage = stage
            self.last_emitted = monotonic()
            self.callback(
                LiveProgressEventV1(
                    mode=self.mode,
                    stage=stage,
                    elapsed_seconds=min(_MAX_COUNT, int(monotonic() - self.entered)),
                    local=local,
                    physical_in_flight=_count(self.physical_in_flight),
                    peak_physical_concurrency=_count(self.peak_physical_concurrency),
                )
            )
        except Exception:
            # Advisory reporting must not alter execution or its result.
            pass

    async def heartbeat(self) -> None:
        """Report the current phase even if a provider has no new counts."""
        while True:
            until_next = _SNAPSHOT_INTERVAL_SECONDS
            if self.entered is not None:
                until_next -= monotonic() - self.last_emitted
            await asyncio.sleep(max(0, until_next))
            if self.entered is not None and (
                monotonic() - self.last_emitted >= _SNAPSHOT_INTERVAL_SECONDS
            ):
                if self.stage == "executing":
                    self._bulk_snapshot(completed=self.completed_tasks)
                else:
                    self.emit(self.stage)

    def complete(self, summary: RunSummary) -> None:
        if self.entered is not None:
            if summary.peak_physical_concurrency is not None:
                self.physical_in_flight = 0
                self.peak_physical_concurrency = summary.peak_physical_concurrency
            self.emit(
                _OUTCOME_STAGE[summary.outcome],
                LiveProgressCountsV1(
                    planned_tasks=_count(summary.planned_tasks),
                    planned_requests=_count(summary.planned_requests),
                    completed_tasks=_count(summary.completed_tasks),
                    failed_tasks=_count(summary.failed_tasks),
                    unresolved_submissions=_count(summary.unresolved_submissions),
                ),
            )

    def transport_activity(self, in_flight: int, peak: int) -> None:
        previous_peak = self.peak_physical_concurrency
        self.physical_in_flight = in_flight
        self.peak_physical_concurrency = peak
        if peak != previous_peak:
            self._bulk_snapshot(completed=self.completed_tasks)

    def bulk_started(
        self, planned_tasks: int, planned_requests: int, *, prior_debits: bool
    ) -> None:
        self.planned_tasks = _count(planned_tasks)
        self.planned_requests = _count(planned_requests)
        # A fresh OpenAI Decisions bulk run has no earlier completions. Its
        # successful tasks cannot be retried through this route.
        self.completed_tasks = None if prior_debits else 0
        self._bulk_snapshot(completed=None)

    def after_bulk_result(self, completed: int) -> None:
        """Account for one committed physical group on the ordered I/O thread."""
        try:
            if self.completed_tasks is not None:
                self.completed_tasks += completed
            now = monotonic()
            if now < self.next_snapshot:
                return
            self.next_snapshot = now + _SNAPSHOT_INTERVAL_SECONDS
            self._bulk_snapshot(completed=self.completed_tasks)
        except Exception:
            # Interim accounting and emission are advisory.
            pass

    def _bulk_snapshot(self, *, completed: int | None) -> None:
        self.emit(
            "executing",
            LiveProgressCountsV1(
                planned_tasks=self.planned_tasks,
                planned_requests=self.planned_requests,
                completed_tasks=_count(completed),
                failed_tasks=None,
                unresolved_submissions=None,
            ),
        )
