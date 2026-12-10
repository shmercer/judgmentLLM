"""Advisory progress for ordinary Decisions live and managed bulk-live runs."""

from __future__ import annotations

from time import monotonic
from typing import TYPE_CHECKING

from judgmentllm.lifecycle_models import (
    LiveProgress,
    LiveProgressCountsV1,
    LiveProgressEventV1,
    LiveProgressStage,
    RunSummary,
)

if TYPE_CHECKING:
    from judgmentllm.persistence.repository import Repository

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

    def bulk_started(self, planned_tasks: int, planned_requests: int) -> None:
        self.planned_tasks = _count(planned_tasks)
        self.planned_requests = _count(planned_requests)
        self._bulk_snapshot(completed=None, failed=None)

    def after_bulk_result(self, repository: Repository, run_id: str) -> None:
        """Sample task outcomes on the existing I/O thread after a durable commit."""
        try:
            now = monotonic()
            if now < self.next_snapshot:
                return
            self.next_snapshot = now + _SNAPSHOT_INTERVAL_SECONDS
            row = repository.connection.execute(
                "SELECT COUNT(*) FILTER (WHERE state='complete'),"
                "COUNT(*) FILTER (WHERE state IN ('invalid','refused','errored')) "
                "FROM tasks WHERE run_id=?",
                (run_id,),
            ).fetchone()
            if row is not None:
                self._bulk_snapshot(completed=int(row[0]), failed=int(row[1]))
        except Exception:
            # Snapshot reads are advisory too.
            pass

    def _bulk_snapshot(self, *, completed: int | None, failed: int | None) -> None:
        self.emit(
            "executing",
            LiveProgressCountsV1(
                planned_tasks=self.planned_tasks,
                planned_requests=self.planned_requests,
                completed_tasks=_count(completed),
                failed_tasks=_count(failed),
                unresolved_submissions=None,
            ),
        )
