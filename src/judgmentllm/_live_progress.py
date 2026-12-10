"""Advisory progress for the ordinary Decisions live CLI run."""

from time import monotonic

from judgmentllm.lifecycle_models import (
    LiveProgress,
    LiveProgressCountsV1,
    LiveProgressEventV1,
    LiveProgressStage,
    RunSummary,
)

_MAX_COUNT = 2**31 - 1
_OUTCOME_STAGE: dict[str, LiveProgressStage] = {
    "ok": "settled",
    "partial": "partial",
    "error": "failed",
}


def _count(value: int | None) -> int | None:
    return value if value is not None and value <= _MAX_COUNT else None


class LiveProgressReporter:
    """Emit fixed transitions and reuse the final summary without reading storage."""

    def __init__(self, callback: LiveProgress) -> None:
        self.callback = callback
        self.entered: float | None = None

    def emit(self, stage: LiveProgressStage, summary: RunSummary | None = None) -> None:
        try:
            if stage == "preparing":
                self.entered = monotonic()
            if self.entered is None:
                return
            self.callback(
                LiveProgressEventV1(
                    stage=stage,
                    elapsed_seconds=min(_MAX_COUNT, int(monotonic() - self.entered)),
                    local=LiveProgressCountsV1(
                        planned_tasks=_count(summary.planned_tasks),
                        planned_requests=_count(summary.planned_requests),
                        completed_tasks=_count(summary.completed_tasks),
                        failed_tasks=_count(summary.failed_tasks),
                        unresolved_submissions=_count(summary.unresolved_submissions),
                    )
                    if summary is not None
                    else None,
                )
            )
        except Exception:
            # Advisory reporting must not alter execution or its result.
            pass

    def complete(self, summary: RunSummary) -> None:
        self.emit(_OUTCOME_STAGE[summary.outcome], summary)
