"""Extended collection through the normal service with synthetic jobs and clocks."""

import asyncio
from pathlib import Path

import pytest
from batch_clock import batch_clock
from test_native_batch import batch_spec, service_counts

from judgmentllm import (
    BatchControlOptionsV1,
    acollect_batch,
    get_batch_status,
    native_batch,
    prepare_batch,
    submit_batch,
)
from judgmentllm.batch_models import BatchStatusEvidenceV1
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


@pytest.mark.asyncio
async def test_long_wait_rejects_more_than_24_hours_before_opening(
    tmp_path: Path,
) -> None:
    with pytest.raises(LifecycleError, match="at most 86400 seconds"):
        await acollect_batch("absent", store=tmp_path, wait=True, wait_seconds=86_401)


@pytest.mark.asyncio
async def test_long_wait_stops_at_24_hours(
    accepted: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reads: list[float] = []
    sleeps: list[float] = []
    with batch_clock(monkeypatch) as clock:

        async def running(
            adapter: MockBatchAdapter, submission_id: str, remote_id: str
        ) -> BatchStatusEvidenceV1:
            reads.append(clock.time() - clock.start)
            return BatchStatusEvidenceV1(
                submission_id=submission_id, remote_id=remote_id, state="running"
            )

        async def idle(seconds: float) -> None:
            with ReadOnlyRepository(accepted) as repository:
                assert not executor_is_active(repository, "001")
            sleeps.append(seconds)
            clock.advance(seconds)

        monkeypatch.setattr(MockBatchAdapter, "status", running)
        monkeypatch.setattr(native_batch, "sleep", idle)
        pending = await acollect_batch(
            "001",
            store=accepted,
            wait=True,
            wait_seconds=86_400,
            options=BatchControlOptionsV1(
                deadline_seconds=20, max_polls=30, poll_interval_seconds=25_200
            ),
        )
        assert all(
            budget.options.deadline_seconds == 20 and budget.options.max_polls == 1
            for budget in clock.budgets
        )
    assert reads == [0, 25_200, 50_400, 75_600]
    assert sleeps == [25_200, 25_200, 25_200, 10_800]
    assert pending.outcome == "partial" and pending.batch.accepted_jobs == 1
    assert service_counts(accepted) == {"forwards": 2, "jobs": 1, "cancelled": 0}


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

    async def pause(_seconds: float) -> None:
        idle.set()
        await asyncio.Future[None]()

    with monkeypatch.context() as patch:
        patch.setattr(native_batch, "sleep", pause)
        task = asyncio.create_task(
            acollect_batch("001", store=accepted, wait=True, wait_seconds=300)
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
    final = await acollect_batch("001", store=accepted, wait=True)
    assert final.outcome == "ok" and not final.batch.recovery_required
    assert service_counts(accepted) == {"forwards": 2, "jobs": 1, "cancelled": 0}


@pytest.mark.asyncio
async def test_long_wait_rejects_evidence_returned_at_overall_deadline(
    accepted: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = MockBatchAdapter.status
    with batch_clock(monkeypatch) as clock:

        async def late(
            adapter: MockBatchAdapter, submission_id: str, remote_id: str
        ) -> BatchStatusEvidenceV1:
            status = await original(adapter, submission_id, remote_id)
            clock.advance(2)
            return status

        monkeypatch.setattr(MockBatchAdapter, "status", late)
        pending = await acollect_batch("001", store=accepted, wait=True, wait_seconds=2)
        assert clock.budgets[0].deadline == clock.start + 2
    assert pending.outcome == "partial" and pending.batch.missing_members == 2
    with ReadOnlyRepository(accepted) as repository:
        assert not executor_is_active(repository, "001")
        assert (
            repository.connection.execute(
                "SELECT count(*) FROM batch_facts WHERE kind='status'"
            ).fetchone()[0]
            == 0
        )
