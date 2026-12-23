"""Extended collection through the normal service with synthetic jobs and clocks."""

import asyncio
from itertools import pairwise
from math import inf, nextafter
from pathlib import Path

import pytest
from batch_clock import batch_clock
from test_native_batch import batch_spec, mock_fixture, service_counts

from judgmentllm import (
    BatchControlOptionsV1,
    BatchProgressEventV1,
    BatchRunStatusV1,
    RetrySelection,
    acollect_batch,
    aresume_batch,
    asubmit_batch,
    get_batch_status,
    native_batch,
    prepare_batch,
    submit_batch,
)
from judgmentllm.batch_models import BatchStatusEvidenceV1
from judgmentllm.config import RunSpecification
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.persistence.ownership import executor_is_active
from judgmentllm.persistence.repository import ReadOnlyRepository
from judgmentllm.providers.batch_mock import MockBatchAdapter


@pytest.fixture
def accepted(tmp_path: Path) -> Path:
    store = tmp_path / "store"
    prepare_batch(batch_spec(tmp_path), store=store, run_id="001")
    assert submit_batch("001", store=store).batch.accepted_jobs == 1
    return store


def test_long_mock_wait_projects_saved_create_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = tmp_path / "store"
    prepare_batch(batch_spec(tmp_path), store=store, run_id="001")

    def cut(stage: str, _instance: str) -> None:
        if stage == "after_batch_operation_receipt" and service_counts(store)["jobs"]:
            raise OSError("synthetic crash before projection")

    assert submit_batch("001", store=store, _fault=cut).outcome == "partial"
    assert get_batch_status("001", store=store).batch.accepted_jobs == 0
    events: list[BatchProgressEventV1] = []

    async def wait() -> BatchRunStatusV1:
        with batch_clock(monkeypatch) as clock:

            async def idle(seconds: float) -> None:
                clock.advance(seconds)

            monkeypatch.setattr(native_batch, "sleep", idle)
            return await acollect_batch(
                "001", store=store, wait=True, wait_seconds=90, progress=events.append
            )

    final = asyncio.run(wait())
    assert final.outcome == "ok" and not final.batch.recovery_required
    assert final.batch.accepted_jobs == 1 and final.batch.unresolved_operations == 0
    assert service_counts(store) == {"forwards": 2, "jobs": 1, "cancelled": 0}
    assert [event.stage for event in events] == ["started", "pending", "settled"]
    local = events[-1].local
    assert local is not None and local.accepted_jobs == 1


@pytest.mark.asyncio
async def test_long_wait_excludes_retry_accepted_while_idle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = tmp_path / "store"
    spec = batch_spec(tmp_path)
    mock = mock_fixture(
        tmp_path, reverse_results=False, rows=[{"outcome": "invalid"}, {}]
    )
    prepare_batch(spec, store=store, run_id="001", mock=mock)
    await asubmit_batch("001", store=store, mock=mock)
    await acollect_batch(
        "001",
        store=store,
        mock=mock,
        wait=True,
        options=BatchControlOptionsV1(max_result_rows=1),
    )
    with ReadOnlyRepository(store) as repo:
        failed = next(repo.iter_results("001"))
        assert failed.status == "invalid"
    retry = RetrySelection(task_ids=(failed.task_id,), operation_id="idle-retry")
    events: list[BatchProgressEventV1] = []
    with batch_clock(monkeypatch) as clock:

        def cut(stage: str, _instance: str) -> None:
            if (
                stage == "after_batch_operation_commit"
                and service_counts(store)["jobs"] == 2
            ):
                raise RuntimeError("synthetic interruption after child acceptance")

        async def idle(seconds: float) -> None:
            assert seconds == 35 and clock.time() == clock.start
            with ReadOnlyRepository(store) as repo:
                assert not executor_is_active(repo, "001")
            with pytest.raises(LifecycleError, match="lifecycle operation"):
                await aresume_batch(
                    "001", store=store, mock=mock, retry=retry, _fault=cut
                )
            clock.advance(seconds)

        monkeypatch.setattr(native_batch, "sleep", idle)
        result = await acollect_batch(
            "001",
            store=store,
            mock=mock,
            wait=True,
            wait_seconds=99,
            progress=events.append,
            options=BatchControlOptionsV1(poll_interval_seconds=35),
        )
    assert result.outcome == "partial" and result.batch.accepted_jobs == 2
    assert result.batch.missing_members == 1
    local = events[-1].local
    assert events[-1].stage == "partial"
    assert local is not None and local.accepted_jobs == 2
    with ReadOnlyRepository(store) as repo:
        (child,) = repo.connection.execute(
            "SELECT submission_id FROM submissions s JOIN batch_preparations p "
            "ON p.run_id=s.run_id AND p.shard_id=s.batch_uid WHERE p.ordinal=1"
        ).fetchone()
        assert repo.get_submission("001", child).certainty == "accepted"
        assert not repo.connection.execute(
            "SELECT 1 FROM batch_facts WHERE kind IN ('status','cursor') "
            "AND json_extract(record_json,'$.submission_id')=?",
            (child,),
        ).fetchone()
    assert service_counts(store) == {"forwards": 4, "jobs": 2, "cancelled": 0}


@pytest.mark.asyncio
async def test_long_wait_rejects_more_than_24_hours_before_opening(
    tmp_path: Path,
) -> None:
    with pytest.raises(LifecycleError, match="at most 86400 seconds"):
        await acollect_batch("absent", store=tmp_path, wait=True, wait_seconds=86_401)


@pytest.mark.asyncio
@pytest.mark.parametrize("wait_seconds", [None, 12, 90])
@pytest.mark.parametrize("quiet", [False, True])
async def test_started_observer_time_consumes_wait_budget(
    accepted: Path,
    monkeypatch: pytest.MonkeyPatch,
    wait_seconds: float | None,
    quiet: bool,
) -> None:
    original = MockBatchAdapter.status
    discover = native_batch.discover_store
    events: list[BatchProgressEventV1] = []
    reads: list[float] = []
    # Keep the whole-second display assertion independent of the host clock's origin.
    with batch_clock(monkeypatch, origin=63.0) as clock:

        def observe(event: BatchProgressEventV1) -> None:
            events.append(event)
            if event.stage == "started":
                clock.advance(1)

        def discover_quiet(
            store: str | Path | None, spec: RunSpecification | None = None
        ) -> Path:
            clock.advance(1)
            return discover(store, spec)

        async def late(
            adapter: MockBatchAdapter, submission_id: str, remote_id: str
        ) -> BatchStatusEvidenceV1:
            reads.append(clock.time())
            status = await original(adapter, submission_id, remote_id)
            clock.advance(11)
            return status

        monkeypatch.setattr(MockBatchAdapter, "status", late)
        if quiet:
            monkeypatch.setattr(native_batch, "discover_store", discover_quiet)
        result = await acollect_batch(
            "001",
            store=accepted,
            wait=True,
            wait_seconds=wait_seconds,
            options=BatchControlOptionsV1(deadline_seconds=12),
            progress=None if quiet else observe,
        )
        assert reads == [clock.start + 1]
        assert clock.time() == clock.budgets[0].deadline == clock.start + 12
    if not quiet:
        assert events[0].stage == "started" and events[0].elapsed_seconds == 0
        assert events[-1].stage == (
            "deadline_expired" if wait_seconds == 12 else "partial"
        )
        assert events[-1].elapsed_seconds == 12
    assert result.outcome == "partial" and result.batch.missing_members == 2
    with ReadOnlyRepository(accepted) as repository:
        assert (
            repository.connection.execute(
                "SELECT count(*) FROM batch_facts WHERE kind='status'"
            ).fetchone()[0]
            == 0
        )
    assert service_counts(accepted) == {"forwards": 2, "jobs": 1, "cancelled": 0}


@pytest.mark.asyncio
@pytest.mark.parametrize("report", [False, True])
async def test_long_wait_stops_at_24_hours(
    accepted: Path, monkeypatch: pytest.MonkeyPatch, report: bool
) -> None:
    duration, interval = 86_400, 25_200
    reads: list[float] = []
    sleeps: list[float] = []
    events: list[BatchProgressEventV1] = []
    # This origin rounds both elapsed poll offsets and the final clipped sleep.
    with batch_clock(monkeypatch, origin=6_000.000000000008) as clock:
        deadline = clock.start + duration

        async def running(
            adapter: MockBatchAdapter, submission_id: str, remote_id: str
        ) -> BatchStatusEvidenceV1:
            reads.append(clock.time())
            return BatchStatusEvidenceV1(
                submission_id=submission_id, remote_id=remote_id, state="running"
            )

        async def idle(seconds: float) -> None:
            with ReadOnlyRepository(accepted) as repository:
                assert not executor_is_active(repository, "001")
            sleeps.append(seconds)
            if report:
                wake = clock.time() + seconds
                for _ in range(2):
                    clock.advance(10)
                    await asyncio.sleep(0)
                    await asyncio.sleep(0)
                clock.now = wake
                await asyncio.sleep(0)
                await asyncio.sleep(0)
                return
            clock.advance(seconds)

        monkeypatch.setattr(MockBatchAdapter, "status", running)
        monkeypatch.setattr(native_batch, "sleep", idle)
        pending = await acollect_batch(
            "001",
            store=accepted,
            wait=True,
            wait_seconds=duration,
            progress=events.append if report else None,
            options=BatchControlOptionsV1(
                deadline_seconds=20, max_polls=30, poll_interval_seconds=interval
            ),
        )
        assert len(reads) == 4 and reads[0] == clock.start
        assert reads[1:] == [previous + interval for previous in reads[:-1]]
        assert sleeps == [interval, interval, interval, deadline - reads[-1]]
        assert clock.time() == deadline
        assert all(
            budget.options.deadline_seconds == 20 and budget.options.max_polls == 1
            for budget in clock.budgets
        )
    assert pending.outcome == "partial" and pending.batch.accepted_jobs == 1
    assert service_counts(accepted) == {"forwards": 2, "jobs": 1, "cancelled": 0}
    if report:
        assert [event.stage for event in events[:3]] == [
            "started",
            "pending",
            "heartbeat",
        ]
        assert events[-1].stage == "deadline_expired"
        assert events[-1].elapsed_seconds == duration
        beats = events[1:-1]
        assert len(beats) == 3 * len(sleeps)
        assert [beat.elapsed_seconds for beat in beats[:2]] == [10, 20]
        assert all(
            later.elapsed_seconds - earlier.elapsed_seconds >= 10
            for earlier, later in pairwise(beats)
        )
        local = beats[0].local
        assert local is not None
        assert local.model_dump() == {
            "prepared_jobs": 1,
            "accepted_jobs": 1,
            "missing_members": 2,
        }
        assert all(beat.local == local for beat in beats)


@pytest.mark.asyncio
async def test_long_wait_continues_past_poll_and_row_limits_on_the_same_job(
    accepted: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = MockBatchAdapter.status
    reads = 0
    sleeps: list[float] = []
    with batch_clock(monkeypatch) as clock:

        async def pending_then_complete(
            adapter: MockBatchAdapter, submission_id: str, remote_id: str
        ) -> BatchStatusEvidenceV1:
            nonlocal reads
            reads += 1
            if reads == 1:
                return BatchStatusEvidenceV1(
                    submission_id=submission_id, remote_id=remote_id, state="running"
                )
            return await original(adapter, submission_id, remote_id)

        async def idle(seconds: float) -> None:
            sleeps.append(seconds)
            clock.advance(seconds)

        monkeypatch.setattr(MockBatchAdapter, "status", pending_then_complete)
        monkeypatch.setattr(native_batch, "sleep", idle)
        final = await acollect_batch(
            "001",
            store=accepted,
            wait=True,
            wait_seconds=300,
            options=BatchControlOptionsV1(max_result_rows=1),
        )
        assert all(budget.result_rows <= 1 for budget in clock.budgets)
    assert final.outcome == "ok" and not final.batch.recovery_required
    assert reads == 2 and sleeps == [30, 30, 30, 30]
    with ReadOnlyRepository(accepted) as repository:
        summary = repository.summary("001")
        assert summary.attempts == summary.successful_results == 2
    assert service_counts(accepted) == {"forwards": 2, "jobs": 1, "cancelled": 0}


@pytest.mark.asyncio
async def test_long_wait_can_reopen_after_idle_interruption(
    accepted: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    idle = asyncio.Event()
    events: list[BatchProgressEventV1] = []

    async def pause(_seconds: float) -> None:
        idle.set()
        await asyncio.Future[None]()

    with monkeypatch.context() as patch:
        patch.setattr(native_batch, "sleep", pause)
        task = asyncio.create_task(
            acollect_batch(
                "001",
                store=accepted,
                wait=True,
                wait_seconds=300,
                progress=events.append,
            )
        )
        try:
            await asyncio.wait_for(idle.wait(), timeout=5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
    before = get_batch_status("001", store=accepted).batch
    assert before.accepted_jobs == 1 and before.recovery_required
    assert before.missing_members == 0 and not before.local_stop
    assert [event.stage for event in events] == ["started", "interrupted"]
    final = await acollect_batch("001", store=accepted, wait=True)
    assert final.outcome == "ok" and not final.batch.recovery_required
    assert service_counts(accepted) == {"forwards": 2, "jobs": 1, "cancelled": 0}


@pytest.mark.asyncio
@pytest.mark.parametrize("before_deadline", [True, False], ids=["before", "at"])
async def test_long_wait_only_retains_evidence_returned_before_overall_deadline(
    accepted: Path, monkeypatch: pytest.MonkeyPatch, before_deadline: bool
) -> None:
    original = MockBatchAdapter.status
    events: list[BatchProgressEventV1] = []
    sleeps: list[float] = []
    # Adding 12 crosses a precision boundary and rounds the absolute deadline
    # down. The elapsed subtraction can report 11 whole seconds at that deadline.
    with batch_clock(monkeypatch, origin=nextafter(63.0, inf)) as clock:

        async def idle(seconds: float) -> None:
            sleeps.append(seconds)
            clock.advance(seconds)

        async def status_at_boundary(
            adapter: MockBatchAdapter, submission_id: str, remote_id: str
        ) -> BatchStatusEvidenceV1:
            status = await original(adapter, submission_id, remote_id)
            clock.advance(11.75)
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            if not before_deadline:
                clock.advance(0.25)
            return status

        monkeypatch.setattr(MockBatchAdapter, "status", status_at_boundary)
        monkeypatch.setattr(native_batch, "sleep", idle)
        pending = await acollect_batch(
            "001", store=accepted, wait=True, wait_seconds=12, progress=events.append
        )
        assert clock.time() == clock.budgets[0].deadline == clock.start + 12
    assert sleeps == ([0.25] if before_deadline else [])
    assert pending.outcome == "partial"
    assert pending.batch.missing_members == (0 if before_deadline else 2)
    assert [event.stage for event in events] == [
        "started",
        "heartbeat",
        "deadline_expired",
    ]
    assert events[1].local is None
    assert events[1].elapsed_seconds == events[-1].elapsed_seconds == 11
    with ReadOnlyRepository(accepted) as repository:
        assert not executor_is_active(repository, "001")
        status_count = repository.connection.execute(
            "SELECT count(*) FROM batch_facts WHERE kind='status'"
        ).fetchone()[0]
        assert status_count == int(before_deadline)
