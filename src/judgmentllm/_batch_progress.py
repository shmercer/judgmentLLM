"""Invocation-local reporting for Batch preparation and collection."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Generator
from contextlib import contextmanager, suppress
from contextvars import ContextVar, copy_context
from threading import Event, Thread
from time import monotonic
from typing import TYPE_CHECKING, Literal

from judgmentllm.lifecycle_models import (
    BatchCollectionPhase,
    BatchCollectionProgressV1,
    BatchProgress,
    BatchProgressCountsV1,
    BatchProgressEventV1,
    BatchProgressMode,
    BatchProgressStage,
)

if TYPE_CHECKING:
    from judgmentllm.batch_models import BatchRunStatusV1
    from judgmentllm.persistence.repository import Repository

_INTERVAL = 10
_COLLECTION_INTERVAL = 3
_MAX_COUNT = 2**31 - 1
_OUTCOME_STAGE: dict[str, BatchProgressStage] = {
    "ok": "settled",
    "partial": "partial",
    "error": "failed",
}


@contextmanager
def synchronous_heartbeat(callback: Callable[[float], None]) -> Generator[None]:
    """Report elapsed time during synchronous work without observing its state."""
    stopped = Event()
    entered = monotonic()

    def report() -> None:
        while not stopped.wait(_INTERVAL):
            with suppress(Exception):
                callback(monotonic() - entered)

    context = copy_context()
    worker = Thread(target=context.run, args=(report,), daemon=True)
    with suppress(RuntimeError):
        worker.start()
    try:
        yield
    finally:
        stopped.set()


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
    collection: BatchCollectionProgressV1 | None = None,
) -> None:
    try:
        callback(
            BatchProgressEventV1(
                mode=mode,
                stage=stage,
                elapsed_seconds=min(_MAX_COUNT, int(elapsed)),
                wait_seconds=wait_seconds,
                local=local,
                collection=collection,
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
        with synchronous_heartbeat(
            lambda elapsed: _emit(
                callback, mode="prepare", stage="heartbeat", elapsed=elapsed
            )
        ):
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
        self.collection: ManagedCollectionProgress | None = None
        self.collection_seed_attempted = False
        self.emit("started")
        self.timer = self.loop.call_at(entered + _INTERVAL, self.tick)

    def observe(self, status: BatchRunStatusV1) -> None:
        self.local = _local_counts(status)
        if self.collection is not None and status.original_progress is not None:
            self.collection.accepted = status.original_progress.accepted
            self.collection.observed_ready = status.original_progress.observed_terminal

    def tick(self) -> None:
        if self.collection is not None:
            self.collection.update()
            self.timer = self.loop.call_later(_COLLECTION_INTERVAL, self.tick)
            return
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
        if self.collection is not None:
            self.collection.phase = "finished"
        self.emit(stage)

    def emit(self, stage: BatchProgressStage) -> None:
        collection = None
        if self.collection is not None:
            with suppress(ValueError):
                collection = self.collection.details()
        _emit(
            self.callback,
            mode=self.mode,
            stage=stage,
            elapsed=self.loop.time() - self.entered,
            wait_seconds=self.wait_seconds,
            local=self.local if collection is None else None,
            collection=collection,
        )


_reporter: ContextVar[BatchProgressReporter | None] = ContextVar(
    "batch_reporter", default=None
)


@contextmanager
def observe_managed_collection(reporter: BatchProgressReporter) -> Generator[None]:
    token = _reporter.set(reporter)
    try:
        yield
    finally:
        _reporter.reset(token)


def managed_collection_progress() -> ManagedCollectionProgress | None:
    reporter = _reporter.get()
    return reporter.collection if reporter is not None else None


def start_managed_collection(repository: Repository, run: str) -> None:
    reporter = _reporter.get()
    if reporter is None or reporter.collection_seed_attempted:
        return
    reporter.collection_seed_attempted = True
    # The writer already owns the run and has opened this checked snapshot.
    with suppress(Exception):
        reporter.collection = ManagedCollectionProgress(reporter, repository, run)
        reporter.timer.cancel()
        reporter.timer = reporter.loop.call_later(_COLLECTION_INTERVAL, reporter.tick)
        reporter.collection.update(force=True)


class ManagedCollectionProgress:
    """One initial snapshot followed by counts reported by the checked writer."""

    def __init__(
        self, reporter: BatchProgressReporter, repository: Repository, run: str
    ) -> None:
        connection = repository.connection
        self.reporter = reporter
        self.expected = connection.execute(
            "SELECT count(*) FROM attempts WHERE run_id=?", (run,)
        ).fetchone()[0]
        self.saved = connection.execute(
            "SELECT count(*) FROM batch_member_receipts WHERE run_id=?", (run,)
        ).fetchone()[0]
        self.failed = connection.execute(
            "SELECT count(*) FROM (SELECT attempt_id FROM batch_member_receipts "
            "WHERE run_id=? AND json_extract(record_json,'$.kind')!='response' "
            "UNION SELECT attempt_id FROM results WHERE run_id=? AND status!='complete')",
            (run, run),
        ).fetchone()[0]
        self.jobs = connection.execute(
            "SELECT count(*) FROM batch_preparations WHERE run_id=?", (run,)
        ).fetchone()[0]
        self.accepted = connection.execute(
            "SELECT count(*) FROM submissions WHERE run_id=? AND batch_uid IS NOT NULL "
            "AND certainty='accepted'",
            (run,),
        ).fetchone()[0]
        self.ready = {
            job
            for (job,) in connection.execute(
                "SELECT DISTINCT s.submission_id FROM submissions s JOIN batch_facts f "
                "ON f.run_id=s.run_id AND f.entity_id=s.submission_id AND f.kind='status' "
                "WHERE s.run_id=? AND s.certainty='accepted' "
                "AND json_extract(f.record_json,'$.state') "
                "IN ('completed','failed','cancelled','expired')",
                (run,),
            )
        }
        self.observed_ready = 0
        self.phase: BatchCollectionPhase = "waiting"
        self.source_bytes: int | None = None
        self.source_total: int | None = None
        self.new = 0
        self.recent = 0
        self.rate: float | None = None
        self.updated = reporter.loop.time()

    def begin_source(self, job: str, total: int | None) -> None:
        self.ready.add(job)
        self.source_bytes = 0
        self.source_total = total
        self.transition("acquiring", force=True)

    def receive(self, size: int) -> None:
        if self.source_bytes is not None:
            self.source_bytes += size
            self.update()

    def transition(
        self,
        phase: Literal["acquiring", "processing", "verifying", "publishing"],
        *,
        force: bool = False,
    ) -> None:
        if force or self.phase != phase:
            self.phase = phase
            self.update(force=True)

    def committed(self, count: int, failed: int) -> None:
        self.new += count
        self.failed += failed

    def verifying(self) -> None:
        if self.saved + self.new >= self.expected:
            self.transition("verifying")

    def update(self, *, force: bool = False) -> None:
        now = self.reporter.loop.time()
        interval = now - self.updated
        if interval < _COLLECTION_INTERVAL and not force:
            return
        if interval >= _COLLECTION_INTERVAL:
            count = self.new - self.recent
            self.rate = round(count / interval, 2) or None
            self.recent = self.new
            self.updated = now
        self.reporter.emit("pending")

    def details(self) -> BatchCollectionProgressV1:
        remaining = max(0, self.expected - self.saved - self.new)
        eta = int(remaining / self.rate + 0.5) if self.rate else None
        return BatchCollectionProgressV1(
            phase=self.phase,
            expected=self.expected,
            saved=self.saved,
            new=self.new,
            failed=self.failed,
            jobs=self.jobs,
            accepted=max(self.accepted, len(self.ready)),
            ready=max(self.observed_ready, len(self.ready)),
            source_bytes=self.source_bytes,
            source_total=self.source_total,
            rate=self.rate,
            eta_seconds=eta if eta is not None and eta <= _MAX_COUNT else None,
        )
