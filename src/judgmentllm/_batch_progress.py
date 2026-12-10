"""Invocation-local reporting for Batch preparation and collection."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Generator
from contextlib import contextmanager
from time import monotonic
from typing import TYPE_CHECKING

from judgmentllm.lifecycle_models import (
    BatchProgress,
    BatchProgressCountsV1,
    BatchProgressEventV1,
    BatchProgressMode,
    BatchProgressStage,
)

if TYPE_CHECKING:
    from judgmentllm.batch_models import BatchRunStatusV1

_INTERVAL = 10
_MAX_COUNT = 2**31 - 1
_OUTCOME_STAGE: dict[str, BatchProgressStage] = {
    "ok": "settled",
    "partial": "partial",
    "error": "failed",
}


def _local_counts(status: BatchRunStatusV1) -> BatchProgressCountsV1:
    def count(value: int) -> int | None:
        return value if value <= _MAX_COUNT else None

    return BatchProgressCountsV1(
        prepared_jobs=count(status.batch.jobs),
        accepted_jobs=count(status.batch.accepted_jobs),
        missing_members=count(status.batch.missing_members),
    )


def _emit(
    callback: BatchProgress,
    *,
    mode: BatchProgressMode,
    stage: BatchProgressStage,
    elapsed: float,
    wait_seconds: float | None = None,
    local: BatchProgressCountsV1 | None = None,
) -> None:
    try:
        callback(
            BatchProgressEventV1(
                mode=mode,
                stage=stage,
                elapsed_seconds=min(_MAX_COUNT, int(elapsed)),
                wait_seconds=wait_seconds,
                local=local,
            )
        )
    except Exception:
        # Observers are advisory. Reporting failures do not alter Batch work.
        pass


@contextmanager
def preparation_progress(
    callback: BatchProgress | None,
) -> Generator[Callable[[BatchProgressStage, BatchRunStatusV1 | None], None] | None]:
    if callback is None:
        yield None
        return

    entered = monotonic()

    def report(stage: BatchProgressStage, status: BatchRunStatusV1 | None) -> None:
        _emit(
            callback,
            mode="prepare",
            stage=stage,
            elapsed=monotonic() - entered,
            local=_local_counts(status) if status is not None else None,
        )

    report("started", None)
    try:
        yield report
    except KeyboardInterrupt:
        report("interrupted", None)
        raise
    except Exception:
        report("failed", None)
        raise


class BatchProgressReporter:
    """Keep a single timer and the last verified summary; perform no I/O reads."""

    def __init__(
        self,
        callback: BatchProgress,
        *,
        entered: float,
        wait: bool,
        wait_seconds: float | None,
    ) -> None:
        self.callback = callback
        self.loop = asyncio.get_running_loop()
        self.entered = entered
        self.mode: BatchProgressMode = (
            "extended_wait"
            if wait_seconds is not None
            else "wait"
            if wait
            else "collect"
        )
        self.wait_seconds = (
            wait_seconds
            if wait_seconds is not None and 0 < wait_seconds <= 86_400
            else None
        )
        self.deadline: float | None = None
        self.local: BatchProgressCountsV1 | None = None
        self.reported: BatchProgressCountsV1 | None = None
        self.emit("started")
        self.timer = self.loop.call_at(entered + _INTERVAL, self.tick)

    def observe(self, status: BatchRunStatusV1) -> None:
        self.local = _local_counts(status)

    def tick(self) -> None:
        self.emit("pending" if self.local != self.reported else "heartbeat")
        self.reported = self.local
        self.timer = self.loop.call_later(_INTERVAL, self.tick)

    def complete(self, status: BatchRunStatusV1) -> None:
        self.observe(status)
        stage = _OUTCOME_STAGE[status.outcome]
        if (
            stage == "partial"
            and self.deadline is not None
            and self.loop.time() >= self.deadline
        ):
            stage = "deadline_expired"
        self.emit(stage)

    def emit(self, stage: BatchProgressStage) -> None:
        _emit(
            self.callback,
            mode=self.mode,
            stage=stage,
            elapsed=self.loop.time() - self.entered,
            wait_seconds=self.wait_seconds,
            local=self.local,
        )
