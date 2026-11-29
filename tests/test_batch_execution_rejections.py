"""Native batch control never turns inconsistent evidence into new authority."""

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from typing import cast

import pytest
from test_batch_adapter_rejections import batch_session as batch_session
from test_batch_adapter_rejections import operation
from test_batch_preparation_rejections import corrupt_row
from test_batch_rejections import prepared_batch as prepared_batch

from judgmentllm import (
    BatchControlOptionsV1,
    BatchMockOptions,
    RetrySelection,
    RunSpecV2,
    acollect_batch,
    aresume_batch,
    asubmit_batch,
)
from judgmentllm.batch_models import (
    BatchCursorV1,
    BatchFenceV1,
    BatchOperationIntentV1,
    BatchOperationReceiptV1,
    BatchShardV1,
    BatchStatusEvidenceV1,
)
from judgmentllm.execution import native_batch
from judgmentllm.execution.native_batch import (
    BatchSession,
    BudgetExhausted,
    InvocationBudget,
)
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import IntegrityError
from judgmentllm.persistence.native_batch import read_reference, rows
from judgmentllm.persistence.ownership import executor_is_active
from judgmentllm.persistence.repository import Repository
from judgmentllm.preparation import prepare_run
from judgmentllm.providers.batch_mock import MockBatchAdapter
from judgmentllm.providers.protocol import PreparedRequestV2


def test_batch_status_keeps_v14_recovery_separate_from_v15_preparation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gemini_fixture import batch_preparation_case

    from judgmentllm import (
        collect_batch,
        get_batch_status,
        get_run,
        poll_batch,
        prepare_batch,
        resume_batch,
        submit_batch,
    )
    from judgmentllm.persistence.models import PersistenceError
    from judgmentllm.providers.gemini import GeminiAdapter
    from scripts.anthropic_batch_fixture import (
        BATCH_PATH,
        Service,
        installed,
        write_case,
    )

    def interrupt_create(stage: str, _identity: str) -> None:
        if stage == "after_batch_operation_receipt":
            raise PersistenceError("synthetic interruption before create projection")

    directory = tmp_path / "anthropic"
    config = write_case(directory, capture="minimal")
    store = directory / "store"
    prepare_batch(config, store=store, run_id="001")
    service = Service(directory / "service.sqlite")
    service.set("status", "in_progress")
    with installed(service):
        with pytest.raises(
            LifecycleError, match="durable run integrity or storage operation failed"
        ):
            submit_batch("001", store=store, _fault=interrupt_create)
        unresolved = get_batch_status("001", store=store).batch
        assert (
            unresolved.jobs,
            unresolved.accepted_jobs,
            unresolved.unresolved_operations,
            unresolved.missing_members,
        ) == (1, 0, 1, 2)
        assert unresolved.recovery_required

        resume_batch("001", store=store)
        accepted = get_batch_status("001", store=store).batch
        assert (
            accepted.accepted_jobs,
            accepted.unresolved_operations,
            accepted.missing_members,
        ) == (1, 0, 2)
        assert accepted.recovery_required

        service.set("status", "ended")
        poll_batch("001", store=store)
        ready = get_batch_status("001", store=store)
        assert ready.collection is not None and ready.collection.pending_sources == 1
        assert ready.batch.recovery_required
        settled = collect_batch("001", store=store)
    assert settled.outcome == "ok" and not settled.batch.recovery_required
    assert (
        settled.batch.accepted_jobs,
        settled.batch.unresolved_operations,
        settled.batch.missing_members,
    ) == (1, 0, 0)
    assert get_run("001", store=store).batch == settled.batch
    assert service.events().count(("POST", BATCH_PATH)) == 1

    def deny_gemini_client(*_args: object, **_kwargs: object) -> None:
        pytest.fail("Gemini adapter constructed during local preparation")

    monkeypatch.setattr(GeminiAdapter, "__init__", deny_gemini_client)
    directory = tmp_path / "gemini"
    spec = batch_preparation_case(directory)
    store = directory / "store"
    prepare_batch(spec, store=store, run_id="001")
    prepared = get_batch_status("001", store=store)
    assert (
        prepared.batch.jobs,
        prepared.batch.accepted_jobs,
        prepared.batch.unresolved_operations,
        prepared.batch.missing_members,
    ) == (1, 0, 0, 2)
    assert prepared.collection is None and not prepared.batch.recovery_required
    run = get_run("001", store=store)
    assert run.batch == prepared.batch and not run.recovery_required


def test_v14_wait_denied_before_fixture_admission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from judgmentllm import collect_batch, prepare_batch
    from judgmentllm.persistence.ownership import ExecutorOwnership
    from scripts.anthropic_batch_fixture import write_case

    store = tmp_path / "store"
    prepare_batch(write_case(tmp_path, capture="minimal"), store=store, run_id="001")
    before = {path: path.read_bytes() for path in store.rglob("*") if path.is_file()}

    def unexpected(*_args: object, **_kwargs: object) -> None:
        pytest.fail("V14 wait reached a fixture, writer, owner, or client entry point")

    monkeypatch.setattr("judgmentllm.native_batch._admit_anthropic_fixture", unexpected)
    monkeypatch.setattr(Repository, "__init__", unexpected)
    monkeypatch.setattr(ExecutorOwnership, "__init__", unexpected)
    monkeypatch.setattr(
        "judgmentllm.providers.anthropic._resolve_credentials", unexpected
    )
    monkeypatch.setattr(
        "judgmentllm.providers.anthropic_batch._protected_client", unexpected
    )

    with pytest.raises(LifecycleError) as denied:
        collect_batch("001", store=store, wait=True)
    assert denied.value.category == "unsupported_capability"
    assert denied.value.message == "Anthropic Batch remote controls are disabled"
    assert {
        path: path.read_bytes() for path in store.rglob("*") if path.is_file()
    } == before


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["plain-manifest", "context"])
async def test_session_initialization_releases_ownership_on_rejection(
    prepared_batch: tuple[RunSpecV2, Path],
    fault: str,
) -> None:
    spec, root = prepared_batch
    identifier = "001"
    if fault == "plain-manifest":
        spec.execution.mode = "live"
        identifier = "plain"
        with prepare_run(spec, store=root, run_id=identifier):
            pass
    adapter = MockBatchAdapter(root / "mock-batch-service.sqlite3", BatchMockOptions())
    if fault == "context":
        adapter.identity = "other-service"
    with pytest.raises(IntegrityError):
        BatchSession(
            identifier, root, adapter, InvocationBudget(BatchControlOptionsV1())
        )
    with Repository(root) as repository:
        assert not executor_is_active(repository, identifier)


@pytest.mark.asyncio
async def test_scientific_retry_is_rejected_outside_explicit_resume(
    prepared_batch: tuple[RunSpecV2, Path],
) -> None:
    spec, root = prepared_batch
    with pytest.raises(LifecycleError) as error:
        await asubmit_batch(
            "001",
            store=root,
            spec=spec,
            retry=RetrySelection(task_ids=("unsubmitted",), operation_id="retry"),
        )
    assert error.value.category == "validation"
    with Repository(root) as repository:
        assert not executor_is_active(repository, "001")


@pytest.mark.asyncio
async def test_wait_rejects_retry_before_resolving_a_run(tmp_path: Path) -> None:
    store = tmp_path / "absent"
    with pytest.raises(LifecycleError) as error:
        await acollect_batch(
            "001",
            store=store,
            wait=True,
            retry=RetrySelection(task_ids=("selected",), operation_id="retry"),
        )
    assert error.value.category == "validation" and not store.exists()


@pytest.mark.asyncio
async def test_wait_mock_caps_rounds_without_changing_ordinary_polling(
    prepared_batch: tuple[RunSpecV2, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from judgmentllm import apoll_batch

    spec, root = prepared_batch
    await asubmit_batch("001", store=root, spec=spec)
    polls = 0

    async def running(
        self: MockBatchAdapter, submission_id: str, remote_id: str
    ) -> BatchStatusEvidenceV1:
        nonlocal polls
        polls += 1
        return BatchStatusEvidenceV1(
            submission_id=submission_id, remote_id=remote_id, state="running"
        )

    monkeypatch.setattr(MockBatchAdapter, "status", running)
    result = await acollect_batch(
        "001",
        store=root,
        spec=spec,
        wait=True,
        options=BatchControlOptionsV1(poll_interval_seconds=0.001),
    )
    assert result.outcome == "partial" and polls == 30
    await apoll_batch(
        "001",
        store=root,
        options=BatchControlOptionsV1(max_polls=31, poll_interval_seconds=0),
    )
    assert polls == 61


@pytest.mark.asyncio
async def test_wait_cancellation_drains_under_owner_without_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from batch_clock import batch_clock
    from test_native_batch import batch_spec, mock_fixture, service_counts

    from judgmentllm import get_batch_status, prepare_batch
    from judgmentllm.batch_models import BatchMemberReceiptV1, BatchMemberV1
    from judgmentllm.persistence.models import OwnershipError
    from judgmentllm.persistence.native_batch import latest
    from judgmentllm.persistence.ownership import ExecutorOwnership
    from judgmentllm.persistence.repository import ReadOnlyRepository

    spec = batch_spec(tmp_path, responses=1)
    mock_rows: list[dict[str, object]] = [{}]
    mock = mock_fixture(tmp_path, rows=mock_rows, input_tokens=7, output_tokens=3)
    root = tmp_path / "store"
    prepare_batch(spec, store=root, run_id="001", mock=mock)
    submitted = await asubmit_batch("001", store=root, spec=spec, mock=mock)
    assert submitted.batch.accepted_jobs == 1
    before = get_batch_status("001", store=root)
    forwards = service_counts(root)
    assert forwards == {"forwards": 2, "jobs": 1, "cancelled": 0}
    accepted_job = (
        "SELECT submission_id,remote_id,batch_uid FROM submissions "
        "WHERE run_id='001' AND certainty='accepted'"
    )
    with ReadOnlyRepository(root) as repo:
        (accepted,) = map(tuple, repo.connection.execute(accepted_job))
        submission_id, remote_id, shard_id = accepted
        assert remote_id is not None
        (member,) = rows(repo, "batch_prepared_members", "001", BatchMemberV1)
        (shard,) = rows(repo, "batch_preparations", "001", BatchShardV1)
        assert member.shard_id == shard.shard_id == shard_id
    sources = tuple(
        semantic_digest(
            "batch-result-source-v1",
            [submission_id, role, shard.context.fixture_sha256],
        )
        for role in ("output", "error")
    )

    async def cancelled_wait(close_failure: type[Exception]) -> asyncio.CancelledError:
        entered, draining, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
        closing, close_release = asyncio.Event(), asyncio.Event()

        async def status(
            self: MockBatchAdapter, submission_id: str, remote_id: str
        ) -> BatchStatusEvidenceV1:
            entered.set()
            try:
                await asyncio.Future[None]()
            except asyncio.CancelledError:
                draining.set()
                await release.wait()
            raise RuntimeError("synthetic read failure during cancellation drain")

        async def close(self: MockBatchAdapter) -> None:
            closing.set()
            await close_release.wait()
            raise close_failure("synthetic close failure")

        with batch_clock(monkeypatch) as clock, monkeypatch.context() as patch:
            patch.setattr(MockBatchAdapter, "status", status)
            patch.setattr(MockBatchAdapter, "aclose", close, raising=False)
            task = asyncio.create_task(
                acollect_batch("001", store=root, spec=spec, mock=mock, wait=True)
            )
            try:
                await clock.gate(entered, task)
                task.cancel("caller cancelled the wait")
                await clock.gate(draining, task)
                with Repository(root) as repo, pytest.raises(OwnershipError):
                    ExecutorOwnership(repo, "001").acquire()
                release.set()
                await clock.gate(closing, task)
                with Repository(root) as repo, pytest.raises(OwnershipError):
                    ExecutorOwnership(repo, "001").acquire()
                for message in (
                    "caller cancelled again during close",
                    "caller cancelled a third time during close",
                ):
                    assert task.cancel(message)
                    close_turn = asyncio.Event()
                    asyncio.get_running_loop().call_soon(close_turn.set)
                    await clock.gate(close_turn, task)
                with Repository(root) as repo, pytest.raises(OwnershipError):
                    ExecutorOwnership(repo, "001").acquire()
                close_release.set()
                with pytest.raises(
                    asyncio.CancelledError, match="caller cancelled the wait"
                ) as interruption:
                    await clock.wait(task)
            finally:
                close_release.set()
                await clock.cleanup(task, release)
        assert get_batch_status("001", store=root) == before
        assert service_counts(root) == forwards
        with Repository(root) as repo:
            assert not executor_is_active(repo, "001")
            assert not (repo.run_directory("001") / "batch" / "stop.json").exists()
            assert not repo.connection.execute(
                "SELECT 1 FROM batch_facts WHERE kind IN ('stop','cancel_all','status')"
            ).fetchone()
        return interruption.value

    await cancelled_wait(OSError)
    previous_interruption = await cancelled_wait(RuntimeError)

    with batch_clock(monkeypatch) as clock:

        async def read_past_deadline() -> None:
            clock.advance(1)
            try:
                await asyncio.Future[None]()
            except asyncio.CancelledError:
                raise RuntimeError(
                    "synthetic read failure during deadline drain"
                ) from None

        async def deadline_only() -> None:
            budget = InvocationBudget(
                BatchControlOptionsV1(deadline_seconds=1), waiting=True
            )
            await budget.call(read_past_deadline)

        deadline_task = asyncio.create_task(deadline_only())
        try:
            with pytest.raises(RuntimeError, match="deadline drain"):
                await clock.wait(deadline_task)
        finally:
            if not deadline_task.done():
                deadline_task.cancel()
                await clock.wait(asyncio.gather(deadline_task, return_exceptions=True))

    def collected_evidence():
        with ReadOnlyRepository(root) as repo:
            (current_job,) = map(tuple, repo.connection.execute(accepted_job))
            (current_member,) = rows(
                repo, "batch_prepared_members", "001", BatchMemberV1
            )
            assert current_job == accepted and current_member == member
            assert repo.summary("001").attempts == 1
            (result,) = repo.iter_results("001")
            assert (result.status, result.request_uid, result.attempt_id) == (
                "complete",
                member.request_uid,
                member.attempt_id,
            )
            (observation_row,) = repo.connection.execute(
                "SELECT observation_id FROM observations WHERE run_id='001'"
            )
            observation = repo.get_observation("001", observation_row[0])
            assert (observation.submission_id, observation.attempt_id) == (
                submission_id,
                member.attempt_id,
            )
            (receipt_row,) = repo.connection.execute(
                "SELECT submission_id,shard_id,member_key,attempt_id,observation_id,"
                "receipt_sha256,record_json FROM batch_member_receipts "
                "WHERE run_id='001'"
            )
            assert tuple(receipt_row)[:5] == (
                submission_id,
                shard_id,
                member.member_key,
                member.attempt_id,
                observation.observation_id,
            )
            receipt = BatchMemberReceiptV1.model_validate_json(
                receipt_row["record_json"]
            )
            assert receipt.source_id == sources[0]
            assert (receipt.usage.input_tokens, receipt.usage.output_tokens) == (7, 3)
            cursors = tuple(
                latest(
                    repo, "001", "cursor", source, BatchCursorV1, require_retained=True
                )
                for source in sources
            )
            assert not executor_is_active(repo, "001")
            assert not (repo.run_directory("001") / "batch" / "stop.json").exists()
            assert not repo.connection.execute(
                "SELECT 1 FROM batch_facts WHERE kind IN ('stop','cancel_all')"
            ).fetchone()
        assert service_counts(root) == forwards
        return (result, observation, receipt, receipt_row["receipt_sha256"]), cursors

    try:
        raise previous_interruption
    except asyncio.CancelledError:
        first = await acollect_batch("001", store=root, spec=spec, mock=mock, wait=True)
    assert first.outcome == "partial" and first.batch.missing_members == 0
    evidence, (output, error) = collected_evidence()
    assert output is not None and output.exhausted and output.index_sha256 is not None
    assert (output.submission_id, output.position) == (submission_id, 1)
    assert error is None

    final = await acollect_batch("001", store=root, spec=spec, mock=mock, wait=True)
    assert final.outcome == "ok" and not final.batch.recovery_required
    settled = collected_evidence()
    recovered, (output_after, error) = settled
    assert recovered == evidence and output_after == output
    assert error is not None and error.exhausted and error.index_sha256 is not None
    assert (error.submission_id, error.position) == (submission_id, 0)

    repeated = await acollect_batch("001", store=root, spec=spec, mock=mock, wait=True)
    assert repeated == final
    assert collected_evidence() == settled


@pytest.mark.asyncio
async def test_wait_mock_skips_unobserved_shard_and_stops_after_withholding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_native_batch import batch_spec, mock_fixture, service_counts

    from judgmentllm import BatchLimitsV1, prepare_batch
    from judgmentllm.batch_models import BatchDiagnosticV1
    from judgmentllm.persistence.repository import ReadOnlyRepository

    spec = batch_spec(tmp_path, responses=2)
    mock = mock_fixture(tmp_path, status_failures=1, unsafe_cursor=True).model_copy(
        update={"limits": BatchLimitsV1(max_members=1)}
    )
    root = tmp_path / "store"
    prepare_batch(spec, store=root, run_id="001", mock=mock)
    submitted = await asubmit_batch("001", store=root, spec=spec, mock=mock)
    assert submitted.batch.accepted_jobs == 2
    forwards = service_counts(root)
    with ReadOnlyRepository(root) as repo:
        _, terminal = repo.connection.execute(
            "SELECT s.submission_id,s.remote_id FROM batch_preparations p "
            "JOIN submissions s ON s.run_id=p.run_id AND s.batch_uid=p.shard_id "
            "WHERE p.run_id='001' AND s.certainty='accepted' ORDER BY p.ordinal"
        ).fetchall()
    submission_id, remote_id = terminal
    adapter = MockBatchAdapter(root / "mock-batch-service.sqlite3", mock)
    with pytest.raises(OSError, match="synthetic finalizing status 503"):
        await adapter.status(submission_id, remote_id)

    probes: list[tuple[str, str]] = []
    result_source = MockBatchAdapter.result_source

    async def observe_source(self: MockBatchAdapter, job: str, source: str) -> str:
        probes.append((job, source))
        return await result_source(self, job, source)

    monkeypatch.setattr(MockBatchAdapter, "result_source", observe_source)
    pending = await acollect_batch(
        "001",
        store=root,
        spec=spec,
        mock=mock,
        wait=True,
        options=BatchControlOptionsV1(max_polls=1),
    )
    assert pending.outcome == "partial" and pending.batch.missing_members == 2
    assert probes == [(submission_id, "output")]
    assert service_counts(root) == forwards
    with ReadOnlyRepository(root) as repo:
        (status,) = repo.connection.execute(
            "SELECT record_json FROM batch_facts WHERE kind='status'"
        ).fetchall()
        observed = BatchStatusEvidenceV1.model_validate_json(status["record_json"])
        assert (observed.submission_id, observed.remote_id, observed.state) == (
            submission_id,
            remote_id,
            "completed",
        )
        (withheld,) = repo.connection.execute(
            "SELECT entity_id,record_json FROM batch_facts WHERE kind='withheld'"
        ).fetchall()
        assert withheld["entity_id"] == semantic_digest(
            "batch-result-source-v1",
            [submission_id, "output", adapter.context().fixture_sha256],
        )
        assert (
            BatchDiagnosticV1.model_validate_json(withheld["record_json"]).code
            == "unsafe_evidence"
        )
        assert repo.summary("001").results == 0
        assert not executor_is_active(repo, "001")


@pytest.mark.asyncio
async def test_wait_mock_rejects_rebound_status_and_unindexed_eof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sqlite3 import Row

    from test_native_batch import batch_spec, mock_fixture, service_counts

    from judgmentllm import BatchLimitsV1, apoll_batch, prepare_batch
    from judgmentllm.batch_models import BatchMemberReceiptV1
    from judgmentllm.persistence.native_batch import put, register
    from judgmentllm.persistence.repository import ReadOnlyRepository

    spec = batch_spec(tmp_path, responses=2)
    mock = mock_fixture(tmp_path, input_tokens=7, output_tokens=3).model_copy(
        update={"limits": BatchLimitsV1(max_members=1)}
    )
    root = tmp_path / "store"
    prepare_batch(spec, store=root, run_id="001", mock=mock)
    submitted = await asubmit_batch("001", store=root, spec=spec, mock=mock)
    assert submitted.batch.accepted_jobs == 2
    await apoll_batch("001", store=root, mock=mock)
    with ReadOnlyRepository(root) as repo:
        target, sibling = repo.connection.execute(
            "SELECT f.* FROM batch_preparations p "
            "JOIN submissions s ON s.run_id=p.run_id AND s.batch_uid=p.shard_id "
            "JOIN batch_facts f ON f.run_id=s.run_id AND f.entity_id=s.submission_id "
            "WHERE p.run_id='001' AND s.certainty='accepted' AND f.kind='status' "
            "ORDER BY p.ordinal"
        ).fetchall()
    forwards = service_counts(root)
    probes: list[tuple[str, str]] = []
    status = MockBatchAdapter.status
    result_source = MockBatchAdapter.result_source

    async def observe_status(
        self: MockBatchAdapter, submission_id: str, remote_id: str
    ) -> BatchStatusEvidenceV1:
        probes.append((submission_id, "status"))
        return await status(self, submission_id, remote_id)

    async def observe_source(
        self: MockBatchAdapter, submission_id: str, source: str
    ) -> str:
        probes.append((submission_id, source))
        return await result_source(self, submission_id, source)

    monkeypatch.setattr(MockBatchAdapter, "status", observe_status)
    monkeypatch.setattr(MockBatchAdapter, "result_source", observe_source)

    def evidence() -> dict[str, tuple[tuple[object, ...], ...]]:
        with ReadOnlyRepository(root) as repo:
            return {
                table: tuple(
                    tuple(row)
                    for row in repo.connection.execute(
                        f"SELECT * FROM {table} WHERE run_id='001' ORDER BY rowid"
                    )
                )
                for table in (
                    "attempts",
                    "submissions",
                    "observations",
                    "results",
                    "batch_member_receipts",
                )
            }

    async def reject_replacement(
        row: Row, raw: str, digest: str, diagnostic: str
    ) -> None:
        statement = (
            "UPDATE batch_facts SET record_json=?,receipt_sha256=? WHERE fact_seq=?"
        )
        before = evidence()
        probes_before = tuple(probes)
        corrupt_row(root, "batch_facts", statement, (raw, digest, row["fact_seq"]))
        try:
            with pytest.raises(LifecycleError) as error:
                await acollect_batch("001", store=root, spec=spec, mock=mock, wait=True)
            assert error.value.category == "execution"
            assert (
                error.value.message
                == "durable run integrity or storage operation failed"
            )
            cause = error.value.__context__
            assert isinstance(cause, IntegrityError)
            assert cause.args == (diagnostic,)
            assert tuple(probes) == probes_before
            assert service_counts(root) == forwards and evidence() == before
            with ReadOnlyRepository(root) as repo:
                assert repo.get_owner("001") is None and not executor_is_active(
                    repo, "001"
                )
        finally:
            corrupt_row(
                root,
                "batch_facts",
                statement,
                (row["record_json"], row["receipt_sha256"], row["fact_seq"]),
            )

    await reject_replacement(
        target,
        sibling["record_json"],
        sibling["receipt_sha256"],
        "status differs from its accepted job",
    )
    partial = await acollect_batch("001", store=root, spec=spec, mock=mock, wait=True)
    assert partial.outcome == "partial" and partial.batch.missing_members == 1
    assert probes == [(target["entity_id"], "output")]
    with ReadOnlyRepository(root) as repo:
        (eof,) = repo.connection.execute(
            "SELECT * FROM batch_facts WHERE kind='cursor' "
            "AND json_extract(record_json,'$.exhausted')=1"
        ).fetchall()
        cursor = BatchCursorV1.model_validate_json(eof["record_json"])
        assert (
            cursor.exhausted
            and cursor.position == 1
            and cursor.index_sha256 is not None
        )
        assert cursor.submission_id == target["entity_id"]
        (member,) = repo.connection.execute(
            "SELECT record_json FROM batch_member_receipts"
        ).fetchall()
        receipt = BatchMemberReceiptV1.model_validate_json(member["record_json"])
        assert receipt.identity.submission_id == cursor.submission_id
        assert (receipt.usage.input_tokens, receipt.usage.output_tokens) == (7, 3)

    unindexed = cursor.model_copy(update={"index_sha256": None})
    with Repository(root) as repo:
        retained = put(repo, "001", unindexed)
        register(repo, "001", retained)
    await reject_replacement(
        eof,
        canonical_bytes(unindexed).decode(),
        retained.sha256,
        "indexed source EOF lacks its index commitment",
    )


@pytest.mark.asyncio
async def test_wait_mock_final_eof_can_use_last_io_step(
    prepared_batch: tuple[RunSpecV2, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextlib import aclosing

    from batch_clock import batch_clock

    spec, root = prepared_batch
    await asubmit_batch("001", store=root, spec=spec)
    original = MockBatchAdapter.results
    visited: list[str] = []
    with batch_clock(monkeypatch) as clock:

        async def observed(
            adapter: MockBatchAdapter,
            submission_id: str,
            remote_id: str,
            source: str,
            members: list[tuple[str, int, PreparedRequestV2]],
            cursor: BatchCursorV1 | None = None,
        ) -> AsyncIterator[bytes]:
            visited.append(source)
            async with aclosing(
                original(adapter, submission_id, remote_id, source, members, cursor)
            ) as stream:
                async for chunk in stream:
                    yield chunk
            if source == "error":
                budget = clock.budgets[-1]
                assert budget.steps == budget.options.max_io_steps
                clock.advance(budget.deadline - clock.now - 0.25)

        monkeypatch.setattr(MockBatchAdapter, "results", observed)
        first = await acollect_batch("001", store=root, spec=spec, wait=True)
        assert first.outcome == "partial" and first.batch.missing_members == 0
        assert visited == ["output"]
        result = await acollect_batch(
            "001",
            store=root,
            spec=spec,
            wait=True,
            options=BatchControlOptionsV1(deadline_seconds=5, max_io_steps=3),
        )
    assert result.outcome == "ok" and not result.batch.recovery_required
    assert visited == ["output", "error"]
    assert clock.budgets[-1].steps == 3 and clock.now < clock.budgets[-1].deadline


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["withheld", "observation", "conflict", "bridge"])
async def test_member_acceptance_rechecks_attribution_and_durable_bridge(
    batch_session: BatchSession,
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
) -> None:
    import json

    from judgmentllm.batch_models import BatchMemberV1
    from judgmentllm.preparation.batch import reconstruct

    session = batch_session
    await session.submit()
    assert session.prepared is not None
    member = next(
        rows(session.repository, "batch_prepared_members", "001", BatchMemberV1)
    )
    submission = session.accepted_submission(member.shard_id)
    assert submission is not None
    adapter = cast(MockBatchAdapter, session.adapter)
    wire = reconstruct(session.prepared, adapter, member)[1]
    assert isinstance(wire, PreparedRequestV2)
    raw = adapter.source_row(wire, member.position, member.member_key, "output")
    assert raw is not None
    raw = raw.rstrip(b"\n")
    if fault == "withheld":

        def withheld(*args: object) -> None:
            return None

        monkeypatch.setattr(adapter, "screen_result", withheld)
        digest = session.save_member(member, submission, "f" * 64, 0, raw)
        assert digest == semantic_digest("batch-withheld-v1", ["f" * 64, 0])
        assert session.repository.summary("001").results == 0
    elif fault == "observation":
        fields = json.loads(raw)
        fields["response"]["observation_key"] = "other-observation"
        with pytest.raises(IntegrityError, match="sealed attribution"):
            session.save_member(
                member, submission, "f" * 64, 0, canonical_bytes(fields)
            )
    else:
        session.save_member(member, submission, "f" * 64, 0, raw)
        if fault == "conflict":
            fields = json.loads(raw)
            fields["usage"]["input_tokens"] = 999
            session.save_member(
                member, submission, "f" * 64, 0, canonical_bytes(fields)
            )
            assert (
                session.repository.connection.execute(
                    "SELECT count(*) FROM batch_facts WHERE kind='conflict'"
                ).fetchone()[0]
                == 1
            )
        else:
            manifest_sha = session.repository.get_manifest("001").artifact.sha256
            corrupt_row(
                session.root,
                "batch_member_receipts",
                "UPDATE batch_member_receipts SET receipt_sha256=?",
                (manifest_sha,),
            )
            with pytest.raises(IntegrityError, match="durable bridge"):
                session.save_member(member, submission, "f" * 64, 0, raw)
        assert session.repository.summary("001").results == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["source", "budget", "index-size", "prefix"])
async def test_collection_rejects_unverified_index_metadata_before_results(
    batch_session: BatchSession,
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
) -> None:
    import json

    from judgmentllm.batch_models import BatchSourceCommitmentV1

    session = batch_session
    await session.submit()
    adapter = cast(MockBatchAdapter, session.adapter)
    original = adapter.result_index
    if fault == "source":

        async def source(*args: object) -> str:
            return "f" * 64

        monkeypatch.setattr(adapter, "result_source", source)
        await session.collect()
    else:
        if fault == "budget":
            session.budget.bytes = (
                session.budget.options.max_result_rows
                * session.manifest.batch_context.limits.max_record_bytes
            )

        async def index(
            submission_id: str,
            remote_id: str,
            source: str,
            members: list[tuple[str, int, PreparedRequestV2]],
        ) -> tuple[BatchSourceCommitmentV1, bytes]:
            commitment, raw = await original(submission_id, remote_id, source, members)
            if fault == "index-size":
                return commitment, b" " * (
                    session.manifest.batch_context.limits.max_record_bytes + 1
                )
            if fault == "prefix":
                data = json.loads(raw)
                data["prefix_sha256"][0] = "f" * 64
                raw = canonical_bytes(data)
                commitment = commitment.model_copy(
                    update={"index_sha256": bytes_digest(raw)}
                )
            return commitment, raw

        monkeypatch.setattr(adapter, "result_index", index)
        with pytest.raises(BudgetExhausted if fault == "budget" else IntegrityError):
            await session.collect()
    assert session.repository.summary("001").results == 0


@pytest.mark.asyncio
async def test_replay_keeps_active_tasks_without_duplicate_results(
    batch_session: BatchSession,
) -> None:
    from judgmentllm.batch_models import BatchMemberV1

    session = batch_session
    member = next(
        rows(session.repository, "batch_prepared_members", "001", BatchMemberV1)
    )
    with session.repository.execution_transaction("001", session.token):
        session.repository.transition("request", "001", member.request_uid, "active")
        for task_id in session.repository.attempt_task_ids("001", member.attempt_id):
            session.repository.transition("task", "001", task_id, "active")
    await session.submit()
    await session.collect()
    shard = next(rows(session.repository, "batch_preparations", "001", BatchShardV1))
    submission = session.accepted_submission(shard.shard_id)
    assert submission is not None
    _, cursor = session.result_cursor(shard, submission, "output")
    assert cursor is not None and cursor.exhausted
    await session.collect()
    assert session.repository.summary("001").results == 1
    assert session.result_cursor(shard, submission, "output")[1] == cursor


@pytest.mark.asyncio
async def test_missing_fence_readback_never_authorizes_a_successor(
    batch_session: BatchSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = batch_session
    adapter = cast(MockBatchAdapter, session.adapter)
    adapter.fixture = adapter.fixture.model_copy(update={"upload": "rejected"})
    shard = next(rows(session.repository, "batch_preparations", "001", BatchShardV1))
    data = session.store.read(shard.input)
    first = await session.mutate(shard, "upload", data)
    assert first is not None and first.outcome == "not_accepted"
    session.block_mutations = False

    async def unavailable(intent: BatchOperationIntentV1) -> None:
        return None

    monkeypatch.setattr(adapter, "reconcile_operation", unavailable)
    assert await session.mutate(shard, "upload", data) is None
    assert session.block_mutations
    assert (
        session.repository.connection.execute(
            "SELECT count(*) FROM batch_operations"
        ).fetchone()[0]
        == 1
    )


@pytest.mark.asyncio
async def test_cleanup_exception_survives_invocation_cancellation() -> None:
    entered = asyncio.Event()

    async def operation() -> None:
        entered.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            raise RuntimeError("synthetic cleanup failure") from None

    async def invoke() -> None:
        await InvocationBudget(BatchControlOptionsV1()).call(operation)

    task = asyncio.create_task(invoke())
    await entered.wait()
    task.cancel()
    with pytest.raises(RuntimeError, match="cleanup failure"):
        await task


@pytest.mark.asyncio
async def test_completion_overlap_cannot_return_after_external_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from collections.abc import Awaitable

    original = asyncio.wait_for
    budgets: list[InvocationBudget] = []

    async def cancelled_completion(
        future: Awaitable[object], timeout: float | None
    ) -> object:
        result = await original(future, timeout)
        task = asyncio.current_task()
        assert task is not None
        task.cancel()
        return result

    monkeypatch.setattr(asyncio, "wait_for", cancelled_completion)

    async def invoke() -> None:
        budget = InvocationBudget(BatchControlOptionsV1())
        budgets.append(budget)
        await budget.call(lambda: asyncio.sleep(0))
        pytest.fail("cancelled invocation returned a result")

    with pytest.raises(asyncio.CancelledError):
        await asyncio.create_task(invoke())
    assert budgets[0].closed and budgets[0].external_cancelled()


@pytest.mark.asyncio
async def test_unexpected_shield_failure_is_propagated_with_owned_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from collections.abc import Awaitable

    children: list[asyncio.Task[object]] = []

    async def operation() -> None:
        task = asyncio.current_task()
        assert task is not None
        children.append(task)
        await asyncio.Event().wait()

    async def interrupted(future: Awaitable[object], timeout: float | None) -> object:
        await asyncio.sleep(0)
        raise TimeoutError("synthetic wait failure")

    async def failed_shield(future: Awaitable[object]) -> object:
        raise RuntimeError("synthetic shield failure")

    monkeypatch.setattr(asyncio, "wait_for", interrupted)
    monkeypatch.setattr(asyncio, "shield", failed_shield)
    try:
        with pytest.raises(RuntimeError, match="shield failure"):
            await InvocationBudget(BatchControlOptionsV1()).call(operation)
    finally:
        for task in children:
            task.cancel()
        await asyncio.gather(*children, return_exceptions=True)
    assert children and all(task.done() for task in children)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fault", ["unresolved", "fence", "stale-sender", "replay", "intent"]
)
async def test_control_evidence_cannot_create_or_repeat_an_unproven_forward(
    batch_session: BatchSession,
    fault: str,
) -> None:
    session = batch_session
    adapter = cast(MockBatchAdapter, session.adapter)
    intent = operation(adapter)
    if fault == "unresolved":
        session.accept_receipt(
            intent,
            BatchOperationReceiptV1(
                instance_id=intent.instance_id,
                intent_sha256=bytes_digest(canonical_bytes(intent)),
                outcome="unresolved",
            ),
        )
        assert (
            session.repository.connection.execute(
                "SELECT count(*) FROM batch_facts"
            ).fetchone()[0]
            == 0
        )
    elif fault == "fence":
        digest = bytes_digest(canonical_bytes(intent))
        receipt = BatchOperationReceiptV1(
            instance_id=intent.instance_id,
            intent_sha256=digest,
            outcome="not_accepted",
            fence=BatchFenceV1(
                service_id=adapter.identity,
                instance_id="f" * 64,
                intent_sha256=digest,
                sender_token=intent.owner_token,
                proof_sha256=semantic_digest(
                    "batch-fence-v1",
                    [adapter.identity, intent.instance_id, digest, intent.owner_token],
                ),
            ),
        )
        with pytest.raises(IntegrityError, match="earlier sender"):
            session.accept_receipt(intent, receipt)
    elif fault == "stale-sender":
        with pytest.raises(IntegrityError, match="stopped or stale"):
            session.forward_guard(intent)
    else:
        await session.submit()
        if fault == "intent":
            corrupt_row(
                session.root,
                "batch_operations",
                "UPDATE batch_operations SET record_json=json_set(record_json,'$.owner_token','other')",
            )
            with pytest.raises(IntegrityError, match="durable intent"):
                await session.recover_operations()
        else:
            before = session.repository.connection.execute(
                "SELECT count(*) FROM batch_facts"
            ).fetchone()[0]
            for row in session.repository.connection.execute(
                "SELECT record_json FROM batch_operations"
            ):
                intent = BatchOperationIntentV1.model_validate_json(row[0])
                receipt = session.operation_receipt(intent)
                assert receipt is not None
                session.accept_receipt(intent, receipt)
            assert (
                session.repository.connection.execute(
                    "SELECT count(*) FROM batch_facts"
                ).fetchone()[0]
                == before
            )


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["submit", "collect", "payload"])
async def test_unfinished_shards_require_the_original_fixture_and_bytes(
    batch_session: BatchSession,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
) -> None:
    session = batch_session
    adapter = cast(MockBatchAdapter, session.adapter)
    if action == "collect":
        await session.submit()
    if action == "payload":
        original = native_batch.encode_row

        def changed_row(key: str, wire: PreparedRequestV2) -> bytes:
            return original(key, wire) + b" "

        monkeypatch.setattr(native_batch, "encode_row", changed_row)
    else:
        adapter.fixture = adapter.fixture.model_copy(update={"input_tokens": 9})
    with pytest.raises(IntegrityError):
        await (session.collect() if action == "collect" else session.submit())
    assert session.repository.summary("001").results == 0


@pytest.mark.asyncio
async def test_mismatched_status_is_withheld_without_inventing_a_terminal_job(
    batch_session: BatchSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = batch_session
    await session.submit()

    async def status(submission_id: str, remote_id: str) -> BatchStatusEvidenceV1:
        return BatchStatusEvidenceV1(
            submission_id="f" * 64, remote_id=remote_id, state="completed"
        )

    monkeypatch.setattr(session.adapter, "status", status)
    await session.poll()
    assert (
        session.repository.connection.execute(
            "SELECT count(*) FROM batch_facts WHERE kind='withheld'"
        ).fetchone()[0]
        == 1
    )
    assert (
        session.repository.connection.execute(
            "SELECT count(*) FROM batch_facts WHERE kind='status'"
        ).fetchone()[0]
        == 0
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["cursor", "member", "withheld"])
async def test_collection_requires_matching_local_and_service_evidence(
    batch_session: BatchSession,
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
) -> None:
    session = batch_session
    await session.submit()
    shard = next(rows(session.repository, "batch_preparations", "001", BatchShardV1))
    submission = session.accepted_submission(shard.shard_id)
    assert submission is not None
    if fault == "cursor":
        source_id, _ = session.result_cursor(shard, submission, "output")
        session.write_fact(
            "cursor",
            source_id,
            BatchCursorV1(
                run_id="other",
                submission_id=submission.submission_id,
                source_id=source_id,
                position=0,
                prefix_sha256="f" * 64,
            ),
        )
        with pytest.raises(IntegrityError, match="cursor differs"):
            session.result_cursor(shard, submission, "output")
    elif fault == "member":
        await session.collect()
        original = read_reference

        def missing(*args: object) -> object:
            if str(args[2]).startswith("batch/members/"):
                return None
            return original(*args)  # type: ignore[arg-type]

        monkeypatch.setattr(native_batch, "read_reference", missing)
        with pytest.raises(IntegrityError, match="matching evidence"):
            await session.collect()
    else:

        def withheld(*args: object) -> None:
            return None

        monkeypatch.setattr(session.adapter, "screen_result", withheld)
        await session.collect()
        assert session.repository.summary("001").results == 0
        assert (
            session.repository.connection.execute(
                "SELECT count(*) FROM batch_facts WHERE kind='withheld'"
            ).fetchone()[0]
            > 0
        )


@pytest.mark.asyncio
async def test_unterminated_record_is_rejected_before_cursor_or_result_commit(
    batch_session: BatchSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = batch_session
    await session.submit()
    session.budget.options = session.budget.options.model_copy(
        update={"max_result_rows": 2}
    )

    async def oversized(*args: object) -> AsyncIterator[bytes]:
        for _ in range(17):
            yield b"x" * 65_536

    monkeypatch.setattr(session.adapter, "results", oversized)
    with pytest.raises(IntegrityError, match="record exceeds"):
        await session.collect()
    assert session.repository.summary("001").results == 0


@pytest.mark.asyncio
async def test_exhausted_row_budget_does_not_commit_an_extra_member(
    batch_session: BatchSession,
) -> None:
    session = batch_session
    await session.submit()
    session.budget.result_rows = session.budget.options.max_result_rows
    with pytest.raises(BudgetExhausted):
        await session.collect()
    assert session.repository.summary("001").results == 0


@pytest.mark.asyncio
async def test_cancellation_during_final_storage_failure_still_records_stop(
    prepared_batch: tuple[RunSpecV2, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec, root = prepared_batch

    def finish(session: BatchSession) -> None:
        task = asyncio.current_task()
        assert task is not None
        task.cancel()
        raise OSError("synthetic final storage failure")

    monkeypatch.setattr(BatchSession, "finish", finish)
    task = asyncio.create_task(aresume_batch("001", store=root, spec=spec))
    with pytest.raises(asyncio.CancelledError):
        await task
    from judgmentllm import get_batch_status

    assert get_batch_status("001", store=root).batch.local_stop
    with Repository(root) as repository:
        assert not executor_is_active(repository, "001")


@pytest.mark.asyncio
async def test_wait_cancelled_during_final_transition_preserves_eof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_native_batch import batch_spec, mock_fixture, service_counts

    from judgmentllm import get_batch_status, prepare_batch
    from judgmentllm.persistence.repository import Entity, ReadOnlyRepository

    spec = batch_spec(tmp_path, responses=1)
    mock = mock_fixture(tmp_path, input_tokens=7, output_tokens=3)
    root = tmp_path / "store"
    prepare_batch(spec, store=root, run_id="001", mock=mock)
    assert (
        await asubmit_batch("001", store=root, spec=spec, mock=mock)
    ).batch.accepted_jobs == 1
    output = await acollect_batch("001", store=root, spec=spec, mock=mock, wait=True)
    assert output.outcome == "partial" and output.batch.missing_members == 0
    forwards = service_counts(root)

    def member_evidence(repo: Repository) -> tuple[object, ...]:
        (receipt,) = repo.connection.execute(
            "SELECT * FROM batch_member_receipts WHERE run_id='001'"
        ).fetchall()
        (result,) = repo.iter_results("001")
        return (
            result,
            tuple(receipt),
            repo.get_submission("001", receipt["submission_id"]),
        )

    with ReadOnlyRepository(root) as repo:
        original = member_evidence(repo)
        before = repo.get_run("001").state

    probes: list[str] = []
    result_source = MockBatchAdapter.result_source

    async def observe_source(
        self: MockBatchAdapter, submission_id: str, source: str
    ) -> str:
        probes.append(source)
        return await result_source(self, submission_id, source)

    monkeypatch.setattr(MockBatchAdapter, "result_source", observe_source)
    transition = Repository.transition

    def fail_final_transition(
        self: Repository,
        entity: Entity,
        run_id: str,
        entity_id: str,
        target: str,
        *,
        authorization_id: str | None = None,
        remote_id: str | None = None,
    ) -> None:
        transition(
            self,
            entity,
            run_id,
            entity_id,
            target,
            authorization_id=authorization_id,
            remote_id=remote_id,
        )
        if entity == "run" and target == "completed":
            assert asyncio.current_task() is waiter
            assert self.connection.in_transaction and self.get_owner(run_id) is not None
            assert self.get_run(run_id).state == "completed"
            assert waiter.cancel("caller cancelled during final transition")
            raise OSError("synthetic final transition storage failure")

    with monkeypatch.context() as patch:
        patch.setattr(Repository, "transition", fail_final_transition)
        waiter = asyncio.create_task(
            acollect_batch("001", store=root, spec=spec, mock=mock, wait=True)
        )
        with pytest.raises(asyncio.CancelledError):
            await waiter

    interrupted = get_batch_status("001", store=root)
    assert interrupted.run_status == before
    assert not interrupted.batch.local_stop and not interrupted.batch.cancel_all
    assert probes == ["error"]
    eof_query = (
        "SELECT record_json FROM batch_facts WHERE run_id='001' AND kind='cursor' "
        "AND json_extract(record_json,'$.exhausted')=1 ORDER BY fact_seq"
    )
    with ReadOnlyRepository(root) as repo:
        assert member_evidence(repo) == original
        eof = tuple(row["record_json"] for row in repo.connection.execute(eof_query))
        assert [BatchCursorV1.model_validate_json(raw).position for raw in eof] == [
            1,
            0,
        ]
        assert repo.get_owner("001") is None and not executor_is_active(repo, "001")

    final = await acollect_batch("001", store=root, spec=spec, mock=mock, wait=True)
    assert final.outcome == "ok" and final.run_status == "completed"
    assert probes == ["error"] and service_counts(root) == forwards
    with ReadOnlyRepository(root) as repo:
        assert member_evidence(repo) == original
        assert (
            tuple(row["record_json"] for row in repo.connection.execute(eof_query))
            == eof
        )
        assert repo.get_owner("001") is None and not executor_is_active(repo, "001")


@pytest.mark.asyncio
async def test_completed_error_member_still_requires_unread_source_eof(
    tmp_path: Path,
) -> None:
    from test_native_batch import batch_spec, mock_fixture, service_counts

    from judgmentllm import prepare_batch

    spec = batch_spec(tmp_path, responses=1)
    mock = mock_fixture(tmp_path, rows=[{"outcome": "provider_error"}])
    root = tmp_path / "store"
    prepare_batch(spec, store=root, run_id="001", mock=mock)
    first = await aresume_batch(
        "001",
        store=root,
        spec=spec,
        mock=mock,
        options=BatchControlOptionsV1(max_result_rows=1),
    )
    assert first.batch.missing_members == 0 and first.batch.recovery_required
    before = service_counts(root)
    final = await aresume_batch("001", store=root, spec=spec, mock=mock)
    assert not final.batch.recovery_required
    assert service_counts(root) == before
    with Repository(root) as repository:
        assert [result.status for result in repository.iter_results("001")] == [
            "errored"
        ]


@pytest.mark.asyncio
async def test_cancellation_after_collection_records_stop_before_returning(
    prepared_batch: tuple[RunSpecV2, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec, root = prepared_batch
    original = BatchSession.collect

    async def collected(session: BatchSession) -> None:
        await original(session)
        task = asyncio.current_task()
        assert task is not None
        task.cancel()

    monkeypatch.setattr(BatchSession, "collect", collected)
    with pytest.raises(asyncio.CancelledError):
        await asyncio.create_task(aresume_batch("001", store=root, spec=spec))
    from judgmentllm import get_batch_status

    assert get_batch_status("001", store=root).batch.local_stop
    with Repository(root) as repository:
        assert repository.summary("001").results == 1
        assert not executor_is_active(repository, "001")


@pytest.mark.asyncio
async def test_internal_stop_control_opens_no_sources_or_mutations(
    prepared_batch: tuple[RunSpecV2, Path],
) -> None:
    from test_native_batch import service_counts

    from judgmentllm.native_batch import _control  # pyright: ignore[reportPrivateUsage]

    _, root = prepared_batch
    status = await _control("stop", "001", store=root)
    assert status.batch.local_stop
    assert service_counts(root) == {"forwards": 0, "jobs": 0, "cancelled": 0}
