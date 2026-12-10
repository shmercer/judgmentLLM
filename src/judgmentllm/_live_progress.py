"""Advisory progress for ordinary Decisions live and managed bulk-live runs."""

from time import monotonic

from judgmentllm.lifecycle_models import (
    LiveProgress,
    LiveProgressCountsV1,
    LiveProgressEventV1,
    LiveProgressStage,
    RunSummary,
)

_MAX_COUNT = 2**31 - 1
_SNAPSHOT_INTERVAL_SECONDS = 10
_OUTCOME_STAGE: dict[str, LiveProgressStage] = {
    "ok": "settled",
    "partial": "partial",
    "error": "failed",
}


def _count(value: int | None) -> int | None:
    return value if value is not None and 0 <= value <= _MAX_COUNT else None


class LiveProgressReporter:
    """Emit transitions and rate-limited snapshots from committed bulk work."""

    def __init__(self, callback: LiveProgress) -> None:
        self.callback = callback
        self.entered: float | None = None
        self.planned_tasks: int | None = None
        self.planned_requests: int | None = None
        self.completed_tasks: int | None = None
        self.next_snapshot = 0.0

    def emit(
        self, stage: LiveProgressStage, local: LiveProgressCountsV1 | None = None
    ) -> None:
        try:
            if stage == "preparing":
                self.entered = monotonic()
            if self.entered is None:
                return
            self.callback(
                LiveProgressEventV1(
                    stage=stage,
                    elapsed_seconds=min(_MAX_COUNT, int(monotonic() - self.entered)),
                    local=local,
                )
            )
        except Exception:
            # Advisory reporting must not alter execution or its result.
            pass

    def complete(self, summary: RunSummary) -> None:
        if self.entered is not None:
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
