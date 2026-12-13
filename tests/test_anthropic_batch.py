"""Actual pinned SDK Batch calls, private evidence, and offline recovery."""

import asyncio
import errno
import json
import logging
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from collections.abc import AsyncIterator, Callable, Generator
from contextlib import aclosing, closing, contextmanager
from io import BytesIO
from pathlib import Path
from types import TracebackType
from typing import IO, Any, cast
from unittest.mock import patch

import pytest
from pydantic import ValidationError
from test_batch_preparation_rejections import corrupt_row

from judgmentllm import (
    BatchMockOptions,
    RetrySelection,
    acollect_batch,
    cancel_batch,
    collect_batch,
    estimate_run,
    export_batch_provenance,
    get_batch_status,
    load_run_spec,
    poll_batch,
    prepare_batch,
    preview_prompt,
    resume_batch,
    resume_run,
    stop_batch,
    submit_batch,
)
from judgmentllm.anthropic_batch_transport import (
    BATCH_ORIGIN,
    BATCH_PATH,
    PreparedAnthropicBatchRequest,
    batch_context,
    batch_source_id,
    compile_request,
)
from judgmentllm.anthropic_prompts import RenderedAnthropicPromptV1
from judgmentllm.batch_models import (
    AnthropicBatchCancelObservedV1,
    AnthropicBatchContextV1,
    AnthropicBatchCreateReceiptV1,
    AnthropicBatchHTTPDiagnosticV1,
    AnthropicBatchHTTPStage,
    AnthropicBatchMemberReceiptV1,
    AnthropicBatchReadyV1,
    AnthropicBatchSelectionV1,
    AnthropicBatchShardV1,
    AnthropicBatchStatusV1,
    BatchControlOptionsV1,
    BatchCursorV1,
    BatchLimitsV1,
    BatchMemberV1,
    BatchOperationIntentV1,
    BatchOperationReceiptV1,
)
from judgmentllm.evidence.usage import ReportedUsageInput
from judgmentllm.execution.anthropic_batch import (
    AnthropicBatchSession,
    _run_bound_batch,  # pyright: ignore[reportPrivateUsage]
    run_bound_fixture,
)
from judgmentllm.execution.batch_exports import BatchAuditReportV3
from judgmentllm.execution.native_batch import InvocationBudget
from judgmentllm.lifecycle_models import ExecutionPlan, LifecycleError
from judgmentllm.persistence.artifacts import ArtifactStore, StagedArtifact
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import (
    ArtifactIdentity,
    ArtifactIntegrityError,
    IntegrityError,
    NotFoundError,
    PersistenceError,
    RunRecord,
)
from judgmentllm.persistence.native_batch import fact, read_reference
from judgmentllm.persistence.ownership import ExecutorOwnership, executor_is_active
from judgmentllm.persistence.repository import (
    ReadOnlyRepository,
    RegistrySnapshotChanged,
    Repository,
)
from judgmentllm.preparation import PreparationError, open_prepared_run, prepare_run
from judgmentllm.preparation.batch_retry import prepare_batch_retry
from judgmentllm.preparation.manifest import (
    ExecutableRunManifestV14,
    parse_executable_manifest,
)
from judgmentllm.preparation.session import PreparedRun
from judgmentllm.providers.anthropic_batch import (
    AcceptedJob,
    AnthropicBatchAdapter,
    _CredentialGrant,  # pyright: ignore[reportPrivateUsage]
    _FixtureWorkspace,  # pyright: ignore[reportPrivateUsage]
)
from judgmentllm.providers.anthropic_batch_response import (
    ScreenedAnthropicBatchRowV1,
    screen_row,
)
from judgmentllm.providers.batch_protocol import BatchAdapter, BatchEvidenceWithheld
from judgmentllm.results import RubricResult
from scripts.anthropic_batch_fixture import (
    PRIVATE,
    REJECTION,
    SECRET,
    Parts,
    Service,
    installed,
    write_case,
)

_SOURCE_CURSORS = "kind='cursor' AND json_extract(record_json,'$.position') IS NOT NULL"
_BOUND_KEY = "synthetic-anthropic-carrier-alpha-key"
_BOUND_SCOPE = "synthetic-anthropic-workspace-alpha"


def records(
    root: Path, where: str = "entity_id LIKE 'anthropic-http:%'"
) -> list[dict[str, Any]]:
    with ReadOnlyRepository(root / "store", preserve_files=True) as repo:
        return [
            json.loads(row[0])
            for row in repo.connection.execute(
                "SELECT record_json FROM batch_facts WHERE "
                + where
                + " ORDER BY fact_seq"
            )
        ]


def member_receipts(repo: Repository) -> list[AnthropicBatchMemberReceiptV1]:
    return [
        AnthropicBatchMemberReceiptV1.model_validate_json(row[0])
        for row in repo.connection.execute(
            "SELECT record_json FROM batch_member_receipts ORDER BY member_key"
        )
    ]


def ready(
    root: Path, *, capture: str = "full", count: int = 2, poll: bool = True
) -> Service:
    config = write_case(root, capture=capture, count=count)
    prepare_batch(config, store=root / "store", run_id="001")
    service = Service(root / "service.sqlite")
    with installed(service):
        assert submit_batch("001", store=root / "store").outcome == "ok"
        if poll:
            assert poll_batch("001", store=root / "store").outcome == "ok"
    return service


async def _fixture_wait(
    service: Service, store: Path, options: BatchControlOptionsV1
) -> tuple[str, bool, bool]:
    from judgmentllm import native_batch

    budget = InvocationBudget(options, waiting=True)
    with ReadOnlyRepository(store, preserve_files=True) as repo:
        artifacts = ArtifactStore(repo.run_directory("001"), create=False)
        manifest = parse_executable_manifest(
            artifacts.read(repo.get_manifest("001").artifact)
        )
        assert isinstance(manifest, ExecutableRunManifestV14)
    with installed(service):
        adapter = native_batch._admit_anthropic_fixture(  # pyright: ignore[reportPrivateUsage]
            manifest.batch_context
        )
        session = AnthropicBatchSession("001", store, adapter, budget)
        with session:
            try:
                outcome = await session.wait_collect(
                    spec=None, use_frozen_snapshot=False
                )
            finally:
                await budget.close_reader(adapter)
            return outcome, session.selection_pending, session.collection_budget_unfit


@contextmanager
def restore_batch_store(
    store: Path, *, damaged_name: str = "damaged-store"
) -> Generator[None, None, None]:
    # The fixture is quiescent here, with all repository handles closed.
    backup = store.with_name("intact-store")
    shutil.copytree(store, backup)
    try:
        yield
    finally:
        store.rename(store.with_name(damaged_name))
        backup.rename(store)


def private_body(root: Path, record: dict[str, Any]) -> bytes | None:
    assert record["body"] is not None
    with ReadOnlyRepository(root / "store", preserve_files=True) as repo:
        store = ArtifactStore(repo.run_directory("001"), create=False)
        identity = ArtifactIdentity.model_validate(record["body"])
        return None if identity.relative_path is None else store.read(identity)


def assert_private(root: Path, *, extra: tuple[bytes, ...] = ()) -> None:
    needles = (PRIVATE.encode(), SECRET.encode(), *extra)
    for path in (root / "store").rglob("*"):
        if path.is_file():
            content = path.read_bytes()
            assert not any(
                needle in content or bytes_digest(needle).encode() in content
                for needle in needles
            )


@pytest.mark.parametrize("capture", ["full", "minimal"])
def test_success_mixed_replay_and_http_provenance(tmp_path: Path, capture: str) -> None:
    root = tmp_path / "store"
    service = ready(tmp_path, capture=capture)
    service.set("duplicate", True)
    with installed(service):
        assert (
            collect_batch(
                "001", store=root, options=BatchControlOptionsV1(max_result_rows=1)
            ).outcome
            == "partial"
        )
        assert collect_batch("001", store=root).outcome == "ok"
    with ReadOnlyRepository(root) as repo:
        results = list(repo.iter_results("001"))
        assert len(results) == 4 and all(row.status == "complete" for row in results)
        usage = [
            json.loads(row[0])["usage"]
            for row in repo.connection.execute(
                "SELECT record_json FROM batch_member_receipts"
            )
        ]
        assert len(usage) == 2
        assert sum(item["input_tokens"] for item in usage) == 14
        assert all(
            item["total_tokens"] is None and item["reported_cost"] is None
            for item in usage
        )
    assert service.events().count(("POST", BATCH_PATH)) == 1
    assert service.events().count(("GET", BATCH_PATH + "/msgbatch_1/results")) == 2
    assert b"caf\xc3\xa9" in service.body()
    assert all(
        member["params"]["max_tokens"] == 4096
        and member["params"]["stream"] is False
        and member["params"]["service_tier"] == "standard_only"
        for member in json.loads(service.body())["requests"]
    )
    diagnostics = records(tmp_path)
    headers = {x["call_id"] for x in diagnostics if x["phase"] == "headers"}
    assert len(headers) == 7
    assert len(diagnostics) == 2 * len(headers)
    create = next(
        x for x in diagnostics if x["stage"] == "create" and x["phase"] == "completion"
    )
    assert create["http_status"] == 200 and create["request_id"] == "req_fixture"
    assert (
        create["intent_id"]
        and create["headers_sha256"]
        and create["disposition"] == "exact"
    )
    body = private_body(tmp_path, create)
    assert (body is not None) == (capture == "full")
    if body is not None:
        assert json.loads(body)["id"] == "msgbatch_1"
    audit = export_batch_provenance("001", store=root)
    assert audit.schema_version == 3 and len(audit.manifest.files) == 11
    assert (
        export_batch_provenance(
            "001", store=root, bundle_id=audit.manifest.bundle_id
        ).manifest
        == audit.manifest
    )
    assert_private(tmp_path)


@pytest.mark.parametrize("capture", ["full", "minimal"])
def test_rejection_is_diagnostic_and_never_reposts(
    tmp_path: Path, capture: str, caplog: pytest.LogCaptureFixture
) -> None:
    config = write_case(tmp_path, capture=capture)
    root = tmp_path / "store"
    prepare_batch(config, store=root, run_id="001")
    service = Service(tmp_path / "service.sqlite")
    service.set("reject", True)
    service.set("request_id", "req_" + SECRET)
    with installed(service), caplog.at_level(logging.DEBUG):
        assert submit_batch("001", store=root).outcome == "partial"
        assert resume_batch("001", store=root).batch.unresolved_operations == 1
    assert service.events() == [("POST", BATCH_PATH), ("CLOSE", BATCH_PATH)]
    header, completion = records(tmp_path)
    assert header["phase"] == "headers" and header["request_id"] is None
    assert (
        completion["call_id"] == header["call_id"] and completion["http_status"] == 400
    )
    assert (
        completion["error_type"] == "invalid_request_error"
        and completion["disposition"] == "redacted"
    )
    retained = private_body(tmp_path, completion)
    if capture == "full":
        assert retained is not None and json.loads(retained) == {
            "type": "error",
            "error": {"type": "invalid_request_error"},
        }
    else:
        assert retained is None and completion["body"]["sha256"]
    assert PRIVATE not in caplog.text and SECRET not in caplog.text
    assert_private(tmp_path, extra=(REJECTION,))


@pytest.mark.parametrize("capture", ["full", "minimal"])
def test_stream_interrupt_commits_first_short_row_and_replays(
    tmp_path: Path, capture: str
) -> None:
    service = ready(tmp_path, capture=capture)
    store = tmp_path / "store"
    service.set("interrupt", True)
    with installed(service):
        assert collect_batch("001", store=store).batch.missing_members == 1
    result = [x for x in records(tmp_path) if x["stage"] == "results_content"]
    assert [x["phase"] for x in result] == ["headers", "completion"]
    assert result[-1]["interruption"] == "transport_error"
    assert ("CLOSE", "/results") in service.events()
    service.set("interrupt", False)
    with installed(Service(service.path)):
        assert not collect_batch("001", store=store).batch.recovery_required
    assert service.events().count(("POST", BATCH_PATH)) == 1
    with ReadOnlyRepository(store) as repo:
        assert (
            repo.connection.execute(
                "SELECT count(*) FROM batch_member_receipts"
            ).fetchone()[0]
            == 2
        )


def test_stream_integrity_error_closes_and_withholds_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from httpx2 import Request, Response

    service = ready(tmp_path, capture="minimal", count=1)
    store = tmp_path / "store"
    job = BATCH_PATH + "/msgbatch_1"
    events = service.events()
    payload = ArtifactStore(tmp_path / "offline-body")
    tail = payload.put(b'"unread"}\n')
    retained = payload.verify(tail)
    assert retained is not None
    retained.write_bytes(b"damaged")

    class CorruptTail(Parts):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            async for part in super().__aiter__():
                yield part
            yield payload.read(tail)

    response = Response(
        200,
        headers={"content-type": "application/json", "request-id": "req_fixture"},
        stream=CorruptTail(service, [b'{"custom_id":'], False),
    )
    request = service.request

    async def respond(incoming: Request) -> Response:
        if (incoming.method, incoming.url.path) != ("GET", job + "/results"):
            return await request(incoming)
        service.record(incoming.method, incoming.url.path)
        return response

    monkeypatch.setattr(service, "request", respond)
    with (
        installed(service),
        pytest.raises(
            LifecycleError, match="^durable run integrity or storage operation failed$"
        ) as raised,
    ):
        collect_batch("001", store=store)
    cause = raised.value.__context__
    assert isinstance(cause, ArtifactIntegrityError)
    assert cause.args == ("retained artifact failed content verification",)
    assert response.is_stream_consumed and response.is_closed
    assert service.events() == events + [
        ("GET", job),
        ("GET", job + "/results"),
        ("CLOSE", "/results"),
    ]
    header, completion = (
        item for item in records(tmp_path) if item["stage"] == "results_content"
    )
    assert (header["phase"], completion["phase"]) == ("headers", "completion")
    assert completion["headers_sha256"] == bytes_digest(canonical_bytes(header))
    assert completion["interruption"] == "unsafe_response"
    assert completion["body"] is None
    assert not records(tmp_path, _SOURCE_CURSORS)
    with ReadOnlyRepository(store) as repo:
        assert not member_receipts(repo) and repo.summary("001").results == 0
        assert repo.get_owner("001") is None


def test_committed_prefix_rejects_changed_usage_for_same_member(tmp_path: Path) -> None:
    service = ready(tmp_path)
    store = tmp_path / "store"
    with installed(service):
        initial = collect_batch(
            "001", store=store, options=BatchControlOptionsV1(max_result_rows=1)
        )
    assert initial.outcome == "partial" and initial.batch.missing_members == 1
    (cursor,) = records(tmp_path, _SOURCE_CURSORS)
    assert cursor["position"] == 1 and not cursor.get("exhausted", False)
    with ReadOnlyRepository(store) as repo:
        (retained,) = member_receipts(repo)
        prefix = list(repo.iter_results("001"))
        run_dir = repo.run_directory("001")
    reference = run_dir / "batch" / "members" / f"{retained.member_key}.json"
    original_receipt = reference.read_bytes()
    assert len(prefix) == 2 and all(row.status == "complete" for row in prefix)
    assert (retained.usage.input_tokens, retained.usage.output_tokens) == (7, 3)

    requests = json.loads(service.body())["requests"]
    changed, _ = service.result_rows(1, requests, canceled=False)
    assert changed["custom_id"] == retained.member_key
    assert changed["result"]["type"] == retained.provider_result == "succeeded"
    changed["result"]["message"]["usage"]["input_tokens"] = 8
    service.set("first_wire_row", canonical_bytes(changed).decode())
    with installed(service):
        conflict = resume_batch("001", store=store)
    assert conflict.outcome == "error" and conflict.batch.missing_members == 1
    assert conflict.collection is not None and conflict.collection.codes == (
        "source_conflict",
    )
    assert conflict.batch.conflicts == 1

    service.set("first_wire_row", None)
    with installed(Service(service.path)):
        resumed = resume_batch("001", store=store)
    assert resumed.outcome == "error" and resumed.collection == conflict.collection
    assert resumed.batch == conflict.batch
    assert records(tmp_path, _SOURCE_CURSORS) == [cursor]
    assert reference.read_bytes() == original_receipt
    with ReadOnlyRepository(store) as repo:
        assert member_receipts(repo) == [retained]
        assert list(repo.iter_results("001")) == prefix
        assert (
            repo.connection.execute("SELECT count(*) FROM observations").fetchone()[0]
            == 1
        )
    events = service.events()
    assert events.count(("GET", BATCH_PATH + "/msgbatch_1/results")) == 2
    assert [event for event in events if event[0] == "POST"] == [("POST", BATCH_PATH)]


def test_committed_prefix_rejects_unreceipted_member(tmp_path: Path) -> None:
    service = ready(tmp_path)
    store = tmp_path / "store"
    with installed(service):
        initial = collect_batch(
            "001", store=store, options=BatchControlOptionsV1(max_result_rows=1)
        )
    assert initial.outcome == "partial" and initial.batch.missing_members == 1
    (cursor,) = records(tmp_path, _SOURCE_CURSORS)
    assert cursor["position"] == 1 and not cursor.get("exhausted", False)
    with ReadOnlyRepository(store) as repo:
        (retained,) = member_receipts(repo)
        results = list(repo.iter_results("001"))
        references = repo.run_directory("001") / "batch" / "members"
    (reference,) = references.glob("*.json")
    before = reference.read_bytes()
    assert before == canonical_bytes(retained)
    assert (retained.usage.input_tokens, retained.usage.output_tokens) == (7, 3)

    requests = json.loads(service.body())["requests"]
    first, unreceipted = service.result_rows(1, requests, canceled=False)
    assert first["custom_id"] == retained.member_key != unreceipted["custom_id"]
    assert first["result"]["type"] == unreceipted["result"]["type"] == "succeeded"
    service.set("swap", True)
    with installed(service):
        conflict = resume_batch("001", store=store)
    assert conflict.outcome == "error" and conflict.batch.missing_members == 1
    assert conflict.collection is not None and conflict.collection.codes == (
        "source_conflict",
    )

    service.set("swap", False)
    with installed(Service(service.path)):
        resumed = resume_batch("001", store=store)
    assert resumed.outcome == "error" and resumed.collection == conflict.collection
    assert resumed.batch == conflict.batch
    assert records(tmp_path, _SOURCE_CURSORS) == [cursor]
    assert list(references.glob("*.json")) == [reference]
    assert reference.read_bytes() == before
    with ReadOnlyRepository(store) as repo:
        assert member_receipts(repo) == [retained]
        assert list(repo.iter_results("001")) == results
        assert (
            repo.connection.execute("SELECT count(*) FROM observations").fetchone()[0]
            == 1
        )
    events = service.events()
    assert events.count(("GET", BATCH_PATH + "/msgbatch_1/results")) == 2
    assert [event for event in events if event[0] == "POST"] == [("POST", BATCH_PATH)]


def test_committed_prefix_rejects_withheld_replay_at_saved_frontier(
    tmp_path: Path,
) -> None:
    service = ready(tmp_path)
    store = tmp_path / "store"
    with installed(service):
        initial = collect_batch(
            "001", store=store, options=BatchControlOptionsV1(max_result_rows=1)
        )
    assert initial.outcome == "partial" and initial.batch.missing_members == 1
    (cursor,) = records(tmp_path, _SOURCE_CURSORS)
    assert cursor["position"] == 1 and not cursor.get("exhausted", False)
    with ReadOnlyRepository(store) as repo:
        (retained,) = member_receipts(repo)
        prefix = list(repo.iter_results("001"))
        references = repo.run_directory("001") / "batch" / "members"
    (reference,) = references.glob("*.json")
    original_receipt = reference.read_bytes()
    assert retained.source_position == 0 and len(prefix) == 2
    assert all(result.status == "complete" for result in prefix)
    assert (retained.usage.input_tokens, retained.usage.output_tokens) == (7, 3)

    requests = json.loads(service.body())["requests"]
    first, _ = service.result_rows(1, requests, canceled=False)
    assert first["custom_id"] == retained.member_key
    assert first["result"]["type"] == retained.provider_result == "succeeded"
    first["result"]["debug_detail"] = PRIVATE
    raw = canonical_bytes(first)
    service.set("first_wire_row", raw.decode())
    with installed(Service(service.path)):
        conflict = resume_batch("001", store=store)
    assert conflict.outcome == "error" and conflict.batch.missing_members == 1
    assert conflict.batch.conflicts == 0
    assert conflict.collection is not None and conflict.collection.codes == (
        "source_conflict",
    )

    service.set("first_wire_row", None)
    with installed(Service(service.path)):
        resumed = resume_batch("001", store=store)
    assert resumed.outcome == "error" and resumed.collection == conflict.collection
    assert resumed.batch == conflict.batch
    assert records(tmp_path, _SOURCE_CURSORS) == [cursor]
    assert not records(tmp_path, "kind='withheld'")
    assert list(references.glob("*.json")) == [reference]
    assert reference.read_bytes() == original_receipt
    with ReadOnlyRepository(store) as repo:
        assert member_receipts(repo) == [retained]
        assert list(repo.iter_results("001")) == prefix
        assert (
            repo.connection.execute("SELECT count(*) FROM observations").fetchone()[0]
            == 1
        )
    assert [
        (row["stage"], row["interruption"])
        for row in records(tmp_path)
        if row["phase"] == "completion"
        and row["stage"] in ("results_content", "results_confirmation")
    ] == [("results_content", "row_quota"), ("results_content", "unsafe_response")]
    events = service.events()
    assert events.count(("GET", BATCH_PATH + "/msgbatch_1/results")) == 2
    assert [event for event in events if event[0] == "POST"] == [("POST", BATCH_PATH)]
    assert_private(tmp_path, extra=(raw,))


def test_short_clean_eof_conflicts_with_committed_prefix(tmp_path: Path) -> None:
    service = ready(tmp_path)
    store = tmp_path / "store"
    with installed(service):
        initial = collect_batch(
            "001", store=store, options=BatchControlOptionsV1(max_result_rows=2)
        )
    assert initial.outcome == "partial" and initial.batch.missing_members == 0
    assert initial.batch.recovery_required
    cursors = records(tmp_path, _SOURCE_CURSORS)
    assert [row["position"] for row in cursors] == [1, 2]
    assert not any(row.get("exhausted", False) for row in cursors)
    with ReadOnlyRepository(store) as repo:
        receipts = member_receipts(repo)
        results = list(repo.iter_results("001"))
    assert len(results) == 4
    assert [(r.usage.input_tokens, r.usage.output_tokens) for r in receipts] == [
        (7, 3)
    ] * 2

    service.set("missing", True)
    with installed(service):
        truncated = resume_batch("001", store=store)
    assert truncated.outcome == "error" and truncated.batch.missing_members == 0
    assert truncated.collection is not None and truncated.collection.codes == (
        "source_conflict",
    )

    service.set("missing", False)
    with installed(Service(service.path)):
        resumed = resume_batch("001", store=store)
    assert resumed.outcome == "error" and resumed.collection == truncated.collection
    assert resumed.batch == truncated.batch
    assert records(tmp_path, _SOURCE_CURSORS) == cursors
    with ReadOnlyRepository(store) as repo:
        assert member_receipts(repo) == receipts
        assert list(repo.iter_results("001")) == results
        assert (
            repo.connection.execute("SELECT count(*) FROM observations").fetchone()[0]
            == 2
        )
    assert [
        (row["stage"], row["interruption"])
        for row in records(tmp_path)
        if row["phase"] == "completion"
        and row["stage"] in ("results_content", "results_confirmation")
    ] == [("results_content", "row_quota"), ("results_content", None)]
    events = service.events()
    assert events.count(("GET", BATCH_PATH + "/msgbatch_1/results")) == 2
    assert events.count(("CLOSE", "/results")) == 2
    assert [event for event in events if event[0] == "POST"] == [("POST", BATCH_PATH)]


def test_stream_context_exit_failure_retains_prefix_for_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from anthropic import AsyncAPIResponse
    from anthropic._response import AsyncResponseContextManager

    service = ready(tmp_path)
    store = tmp_path / "store"
    service.set("interrupt", True)
    context_type = cast(
        type[AsyncResponseContextManager[AsyncAPIResponse[object]]],
        AsyncResponseContextManager,
    )
    original_exit = context_type.__aexit__
    injected = False

    async def fail_after_exit(
        context: AsyncResponseContextManager[AsyncAPIResponse[object]],
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        nonlocal injected
        await original_exit(context, exc_type, exc, traceback)
        if not injected:
            assert service.events().count(("CLOSE", "/results")) == 1
            injected = True
            raise OSError("synthetic failure after SDK results-context exit")

    with installed(service), monkeypatch.context() as fault:
        fault.setattr(context_type, "__aexit__", fail_after_exit)
        with pytest.raises(
            LifecycleError, match="durable run integrity or storage operation failed"
        ):
            collect_batch(
                "001", store=store, options=BatchControlOptionsV1(max_result_rows=2)
            )
    assert injected
    content = [row for row in records(tmp_path) if row["stage"] == "results_content"]
    assert [(row["phase"], row["interruption"]) for row in content] == [
        ("headers", None),
        ("completion", "cleanup_failed"),
    ]
    (cursor,) = records(tmp_path, _SOURCE_CURSORS)
    assert cursor["position"] == 1 and not cursor.get("exhausted", False)
    with ReadOnlyRepository(store) as repo:
        (retained,) = member_receipts(repo)
        prefix = list(repo.iter_results("001"))
    assert retained.source_position == 0 and len(prefix) == 2

    service.set("interrupt", False)
    with installed(Service(service.path)):
        report = resume_batch("001", store=store)
    assert report.outcome == "ok" and not report.batch.recovery_required
    final_cursor = records(tmp_path, _SOURCE_CURSORS)[-1]
    assert final_cursor["position"] == 2 and final_cursor["exhausted"] is True
    with ReadOnlyRepository(store) as repo:
        receipts = member_receipts(repo)
        results = list(repo.iter_results("001"))
        assert (
            repo.connection.execute("SELECT count(*) FROM observations").fetchone()[0]
            == 2
        )
    assert len(results) == 4 and results[:2] == prefix and retained in receipts
    assert [(r.usage.input_tokens, r.usage.output_tokens) for r in receipts] == [
        (7, 3)
    ] * 2
    events = service.events()
    assert events.count(("GET", BATCH_PATH + "/msgbatch_1/results")) == 2
    assert [event for event in events if event[0] == "POST"] == [("POST", BATCH_PATH)]


def test_async_collection_cancel_closes_stream_and_replays_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = ready(tmp_path)
    store = tmp_path / "store"
    service.set("missing", True)
    iterate = Parts.__aiter__

    async def cancel_during_read() -> None:
        blocked, release = asyncio.Event(), asyncio.Event()

        async def pause_before_eof(parts: Parts) -> AsyncIterator[bytes]:
            async for fragment in iterate(parts):
                yield fragment
            blocked.set()
            await release.wait()

        with monkeypatch.context() as fault:
            fault.setattr(Parts, "__aiter__", pause_before_eof)
            async with asyncio.TaskGroup() as tasks:
                task = tasks.create_task(acollect_batch("001", store=store))
                try:
                    await asyncio.wait_for(blocked.wait(), timeout=10)
                    with ReadOnlyRepository(store) as repo:
                        (retained,) = member_receipts(repo)
                        assert retained.source_position == 0
                        assert repo.summary("001").results == 2
                    assert task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await asyncio.wait_for(task, timeout=10)
                finally:
                    release.set()

    with installed(service):
        asyncio.run(cancel_during_read())
    assert service.events().count(("CLOSE", "/results")) == 1
    content = [row for row in records(tmp_path) if row["stage"] == "results_content"]
    assert [(row["phase"], row["interruption"]) for row in content] == [
        ("headers", None),
        ("completion", "cancelled"),
    ]
    stopped = get_batch_status("001", store=store)
    assert stopped.run_status == "cancelled"
    assert stopped.batch.local_stop and not stopped.batch.cancel_all
    assert stopped.batch.recovery_required and stopped.batch.missing_members == 1
    (cursor,) = records(tmp_path, _SOURCE_CURSORS)
    assert cursor["position"] == 1 and not cursor.get("exhausted", False)
    with ReadOnlyRepository(store) as repo:
        (retained,) = member_receipts(repo)
        prefix = repo.get_results_for_attempt("001", retained.identity.attempt_id)
    assert len(prefix) == 2
    assert (retained.usage.input_tokens, retained.usage.output_tokens) == (7, 3)

    service.set("missing", False)
    with installed(Service(service.path)):
        resumed = resume_batch("001", store=store)
    assert resumed.outcome == "ok" and not resumed.batch.recovery_required
    assert resumed.batch.local_stop and resumed.batch.missing_members == 0
    cursors = records(tmp_path, _SOURCE_CURSORS)
    assert cursors[0] == cursor
    assert cursors[-1]["position"] == 2 and cursors[-1]["exhausted"] is True
    with ReadOnlyRepository(store) as repo:
        receipts = member_receipts(repo)
        assert retained in receipts
        assert [(r.usage.input_tokens, r.usage.output_tokens) for r in receipts] == [
            (7, 3)
        ] * 2
        assert repo.get_results_for_attempt("001", retained.identity.attempt_id) == (
            prefix
        )
        assert repo.summary("001").successful_results == 4
        assert (
            repo.connection.execute("SELECT count(*) FROM observations").fetchone()[0]
            == 2
        )
    events = service.events()
    assert events.count(("GET", BATCH_PATH + "/msgbatch_1/results")) == 2
    assert [event for event in events if event[0] == "POST"] == [("POST", BATCH_PATH)]


def test_async_collection_cancel_during_prelude_releases_body(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from httpx2 import Request, Response

    service = ready(tmp_path)
    store = tmp_path / "store"
    job_path = BATCH_PATH + "/msgbatch_1"
    requests = json.loads(service.body())["requests"]
    body = canonical_bytes(service.metadata(1, requests, "ended", False))
    prior_events = service.events()
    prior_diagnostics = len(records(tmp_path))
    (create,) = records(tmp_path, "kind='operation'")
    respond = service.request

    async def cancel_during_read() -> None:
        blocked, release = asyncio.Event(), asyncio.Event()

        class PausedMetadata(Parts):
            async def __aiter__(self) -> AsyncIterator[bytes]:
                first, tail = self.parts
                service.record("READ", job_path)
                yield first
                blocked.set()
                await release.wait()
                yield tail

        response = Response(
            200,
            headers={
                "content-type": "application/json",
                "content-length": str(len(body)),
                "request-id": "req_fixture",
            },
            stream=PausedMetadata(
                service, [body[:16], body[16:]], False, path=job_path
            ),
        )

        async def reply(request: Request) -> Response:
            if (request.method, request.url.path) != ("GET", job_path):
                return await respond(request)
            service.record("GET", job_path)
            return response

        with monkeypatch.context() as fault:
            fault.setattr(service, "request", reply)
            async with asyncio.TaskGroup() as tasks:
                task = tasks.create_task(acollect_batch("001", store=store))
                try:
                    await asyncio.wait_for(blocked.wait(), timeout=10)
                    (header,) = records(tmp_path)[prior_diagnostics:]
                    assert (header["stage"], header["phase"]) == (
                        "results_prelude",
                        "headers",
                    )
                    assert not response.is_closed
                    assert task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await asyncio.wait_for(task, timeout=10)
                finally:
                    release.set()
        assert response.is_stream_consumed and response.is_closed

    with installed(service):
        asyncio.run(cancel_during_read())
    assert service.events() == prior_events + [
        ("GET", job_path),
        ("READ", job_path),
        ("CLOSE", job_path),
    ]
    header, completion = records(tmp_path)[prior_diagnostics:]
    assert (completion["stage"], completion["phase"]) == (
        "results_prelude",
        "completion",
    )
    assert completion["call_id"] == header["call_id"]
    assert completion["headers_sha256"] == bytes_digest(canonical_bytes(header))
    assert (completion["http_status"], completion["request_id"]) == (200, "req_fixture")
    assert (completion["submission_id"], completion["job_id"]) == (
        create["instance_id"],
        create["remote_id"],
    )
    assert (completion["interruption"], completion["disposition"]) == (
        "cancelled",
        "withheld",
    )
    assert completion["body"] is None and completion["error_type"] is None
    stopped = get_batch_status("001", store=store)
    assert stopped.run_status == "cancelled"
    assert stopped.batch.local_stop and not stopped.batch.cancel_all
    assert stopped.batch.accepted_jobs == 1 and stopped.batch.unresolved_operations == 0
    assert stopped.batch.recovery_required and stopped.batch.missing_members == 2
    assert records(tmp_path, "kind='operation'") == [create]
    assert not records(tmp_path, "entity_id LIKE 'anthropic-admission:%'")
    assert not records(tmp_path, _SOURCE_CURSORS)
    with ReadOnlyRepository(store) as repo:
        assert not member_receipts(repo) and repo.summary("001").results == 0
    assert service.events().count(("POST", BATCH_PATH)) == 1


def test_prelude_diagnostic_publish_failure_closes_before_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from httpx2 import Request, Response

    service = ready(tmp_path, capture="minimal")
    store = tmp_path / "store"
    with installed(service):
        partial = collect_batch(
            "001", store=store, options=BatchControlOptionsV1(max_result_rows=1)
        )
    assert partial.outcome == "partial" and partial.batch.missing_members == 1
    (cursor,) = records(tmp_path, _SOURCE_CURSORS)
    assert cursor["position"] == 1 and not cursor.get("exhausted", False)
    (create,) = records(tmp_path, "kind='operation'")
    admission_where = "entity_id LIKE 'anthropic-admission:%'"
    admitted = records(tmp_path, admission_where)
    with ReadOnlyRepository(store) as repo:
        (committed,) = member_receipts(repo)
        prefix = list(repo.iter_results("001"))
        run_dir = repo.run_directory("001")
    assert len(prefix) == 2 and all(row.status == "complete" for row in prefix)
    assert (committed.usage.input_tokens, committed.usage.output_tokens) == (7, 3)

    job_path = BATCH_PATH + "/msgbatch_1"
    requests = json.loads(service.body())["requests"]
    body = canonical_bytes(service.metadata(1, requests, "ended", False))
    response = Response(
        200,
        headers={
            "content-type": "application/json",
            "content-length": str(len(body)),
            "request-id": "req_fixture",
        },
        stream=Parts(service, [body[:16], body[16:]], False, path=job_path),
    )
    respond = service.request

    async def stream_prelude(request: Request) -> Response:
        if (request.method, request.url.path) == ("GET", job_path):
            service.record("GET", job_path)
            return response
        return await respond(request)

    events = service.events()
    prior_diagnostics = len(records(tmp_path))
    publish = StagedArtifact.publish
    failed: list[AnthropicBatchHTTPDiagnosticV1] = []
    failure = "synthetic prelude completion publication failure"

    def fail_completion(staged: StagedArtifact) -> ArtifactIdentity:
        if (
            not failed
            and response.is_closed
            and staged.store.root == run_dir
            and staged.identity.media_type == "application/json"
        ):
            raw = staged.verify().read_bytes()
            decoded: object = json.loads(raw)
            record = (
                cast(dict[str, object], decoded) if isinstance(decoded, dict) else None
            )
            if (
                record is not None
                and record.get("record_type") == "anthropic_batch_http_diagnostic_v1"
                and (record.get("stage"), record.get("phase"))
                == ("results_prelude", "completion")
            ):
                completion = AnthropicBatchHTTPDiagnosticV1.model_validate_json(raw)
                assert canonical_bytes(completion) == raw
                failed.append(completion)
                raise PersistenceError(failure)
        return publish(staged)

    with (
        installed(service),
        monkeypatch.context() as fault,
        pytest.raises(
            LifecycleError, match="^durable run integrity or storage operation failed$"
        ) as raised,
    ):
        fault.setattr(service, "request", stream_prelude)
        fault.setattr(StagedArtifact, "publish", fail_completion)
        resume_batch("001", store=store)
    assert isinstance(raised.value.__context__, PersistenceError)
    assert raised.value.__context__.args == (failure,)
    assert failure not in str(raised.value)
    assert response.is_stream_consumed and response.is_closed
    assert service.events() == events + [("GET", job_path), ("CLOSE", job_path)]
    (completion,) = failed
    (header_record,) = records(tmp_path)[prior_diagnostics:]
    header = AnthropicBatchHTTPDiagnosticV1.model_validate(header_record)
    assert (header.stage, header.phase) == ("results_prelude", "headers")
    assert completion.call_id == header.call_id
    assert completion.headers_sha256 == bytes_digest(canonical_bytes(header))
    assert (completion.http_status, completion.request_id) == (200, "req_fixture")
    assert (completion.submission_id, completion.job_id, completion.source_id) == (
        create["instance_id"],
        create["remote_id"],
        cursor["source_id"],
    )
    assert completion.disposition == "exact" and completion.interruption is None
    assert completion.body is not None and completion.body.relative_path is None
    assert records(tmp_path, _SOURCE_CURSORS) == [cursor]
    assert records(tmp_path, admission_where) == admitted
    assert records(tmp_path, "kind='operation'") == [create]
    with ReadOnlyRepository(store) as repo:
        assert member_receipts(repo) == [committed]
        assert list(repo.iter_results("001")) == prefix

    with installed(Service(service.path)):
        recovered = resume_batch("001", store=store)
    assert recovered.outcome == "ok" and not recovered.batch.recovery_required
    with ReadOnlyRepository(store) as repo:
        receipts = member_receipts(repo)
        assert committed in receipts
        assert [
            (receipt.usage.input_tokens, receipt.usage.output_tokens)
            for receipt in receipts
        ] == [(7, 3)] * 2
        assert list(repo.iter_results("001"))[: len(prefix)] == prefix
        assert repo.summary("001").successful_results == 4
    assert [event for event in service.events() if event[0] == "POST"] == [
        ("POST", BATCH_PATH)
    ]


def test_streaming_result_drops_cookies_before_eof_confirmation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from httpx2 import Cookies, Response

    service = ready(tmp_path)
    service.set("fragment_bytes", 137)
    service.set(
        "result_headers",
        {
            "Set-Cookie": "synthetic_batch=1; Path=/v1/messages/batches",
            "Set-Cookie2": "synthetic_batch2=1; Version=1; Path=/v1/messages/batches",
        },
    )
    job = BATCH_PATH + "/msgbatch_1"
    seen: list[tuple[bool, bool]] = []
    extract = Cookies.extract_cookies

    def observe(cookies: Cookies, response: Response) -> None:
        if response.request.url.path == job + "/results":
            seen.append(
                ("set-cookie" in response.headers, "set-cookie2" in response.headers)
            )
        extract(cookies, response)

    monkeypatch.setattr(Cookies, "extract_cookies", observe)
    before = service.events()
    with installed(service):
        result = collect_batch("001", store=tmp_path / "store")
    assert seen == [(False, False)]
    assert result.outcome == "ok" and result.batch.missing_members == 0
    assert service.events()[len(before) :] == [
        ("GET", job),
        ("GET", job + "/results"),
        ("CLOSE", "/results"),
        ("GET", job),
    ]
    assert records(tmp_path, _SOURCE_CURSORS)[-1]["exhausted"] is True


@pytest.mark.parametrize("publication", ["cursor", "http-diagnostic"])
def test_artifact_resolution_failure_preserves_batch_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, publication: str
) -> None:
    from httpx2 import Request, Response

    service = ready(tmp_path, capture="minimal", count=1)
    store = tmp_path / "store"
    with ReadOnlyRepository(store) as repo:
        run_dir = repo.run_directory("001")
    job = BATCH_PATH + "/msgbatch_1"
    events, diagnostic_count = service.events(), len(records(tmp_path))
    cursor = publication == "cursor"
    checkpoint_name = (
        "after_batch_member_results" if cursor else "after_anthropic_batch_headers"
    )
    failure = (
        "Anthropic Batch evidence could not be durably published"
        if cursor
        else "Anthropic Batch HTTP diagnostic could not be durably published"
    )
    request = service.request

    async def respond(incoming: Request) -> Response:
        reply = await request(incoming)
        if incoming.url.path != job:
            return reply
        return Response(
            reply.status_code,
            headers=reply.headers,
            stream=Parts(service, [reply.content], False, path=job),
        )

    armed = failed = False
    resolve = Path.resolve

    def checkpoint(stage: str, identity: str) -> None:
        nonlocal armed
        if stage == checkpoint_name and (cursor or identity == "results_prelude"):
            armed = True

    def fail_resolution(path: Path, strict: bool = False) -> Path:
        nonlocal failed
        if armed and not failed and not strict and path == run_dir:
            failed = True
            raise OSError(errno.EIO, PRIVATE)
        return resolve(path, strict=strict)

    with (
        installed(service),
        monkeypatch.context() as fault,
        pytest.raises(
            LifecycleError, match="^durable run integrity or storage operation failed$"
        ) as raised,
    ):
        fault.setattr(service, "request", respond)
        fault.setattr(Path, "resolve", fail_resolution)
        collect_batch("001", store=store, _fault=checkpoint)
    cause = raised.value.__context__
    assert failed and isinstance(cause, PersistenceError) and cause.args == (failure,)
    expected = [("GET", job), ("CLOSE", job)]
    if cursor:
        expected.extend([("GET", job + "/results"), ("CLOSE", "/results")])
    else:
        (header,) = records(tmp_path)[diagnostic_count:]
        assert (header["stage"], header["phase"]) == ("results_prelude", "headers")
    assert service.events() == events + expected
    assert not records(tmp_path, _SOURCE_CURSORS)
    with ReadOnlyRepository(store) as repo:
        assert len(member_receipts(repo)) == (1 if cursor else 0)
        assert repo.summary("001").successful_results == (2 if cursor else 0)
        assert repo.get_owner("001") is None


@pytest.mark.parametrize("fault", ["unsafe", "oversized"])
def test_hidden_prelude_is_bounded_before_content_admission(
    tmp_path: Path, fault: str
) -> None:
    service = ready(tmp_path)
    service.set("metadata_fault", fault)
    with installed(service):
        assert collect_batch("001", store=tmp_path / "store").outcome == "error"
    assert not any(p.endswith("/results") for m, p in service.events() if m == "GET")
    assert records(tmp_path, "entity_id LIKE 'anthropic-admission:%'")[-1]["code"] in {
        "source_limit",
        "unsafe_metadata",
    }
    assert all(
        entry["code"] != "admitted"
        for entry in records(tmp_path, "entity_id LIKE 'anthropic-admission:%'")
    )


def test_hidden_prelude_pending_url_does_not_admit_content(tmp_path: Path) -> None:
    service = ready(tmp_path)
    store = tmp_path / "store"
    job_path = BATCH_PATH + "/msgbatch_1"
    before = len(service.events())
    service.set("pending_url", True)
    with installed(service):
        blocked = collect_batch("001", store=store)
    assert blocked.outcome == "partial" and blocked.batch.missing_members == 2
    assert blocked.collection is not None and blocked.collection.pending_sources == 1
    assert service.events()[before:] == [("GET", job_path)]
    assert not records(tmp_path, "entity_id LIKE 'anthropic-admission:%'")

    service.set("pending_url", False)
    with installed(service):
        recovered = collect_batch("001", store=store)
    assert recovered.outcome == "ok" and not recovered.batch.recovery_required
    assert service.events().count(("GET", job_path + "/results")) == 1
    assert service.events().count(("POST", BATCH_PATH)) == 1


def test_guarded_sdk_pending_url_sanitizes_and_resets_admission(tmp_path: Path) -> None:
    from anthropic import AnthropicError, APIConnectionError
    from httpx2 import MockTransport

    service = ready(tmp_path, capture="minimal", count=1)
    store = tmp_path / "store"
    (raw,) = records(tmp_path, "entity_id LIKE 'anthropic-ready:%'")
    projection = AnthropicBatchReadyV1.model_validate(raw)
    status = projection.status
    job = AcceptedJob(
        status.submission_id,
        status.remote_id,
        status.counts.total,
        (status.created_at, status.expires_at),
    )
    context = batch_context(load_run_spec(tmp_path / "config.json"))
    adapter = AnthropicBatchAdapter(
        context, fixture_transport=MockTransport(service.request)
    )
    events, diagnostic_count = service.events(), len(records(tmp_path))
    service.set("pending_url", True)
    preludes = 0

    def observe_pending(current: AnthropicBatchStatusV1) -> None:
        nonlocal preludes
        assert (current.provider_state, current.results_url) == ("ended", None)
        preludes += 1

    def unexpected_admission() -> None:
        pytest.fail("pending prelude admitted a result request")

    async def exercise() -> None:
        budget = InvocationBudget(BatchControlOptionsV1())
        with AnthropicBatchSession("001", store, adapter, budget):
            client = await adapter._execution_client()  # pyright: ignore[reportPrivateUsage]
            try:
                async with aclosing(
                    adapter.content(
                        job,
                        projection.source_id,
                        observe_pending,
                        unexpected_admission,
                        lambda: None,
                    )
                ) as stream:
                    with pytest.raises(OSError) as blocked:
                        await anext(stream)
                assert blocked.value.args == (
                    "Anthropic Batch HTTP call is unavailable",
                )
                assert blocked.value.__cause__ is None
                assert blocked.value.__suppress_context__
                origin = blocked.value.__context__
                assert isinstance(origin, AnthropicError)
                assert str(origin).startswith("No `results_url` for the given batch;")

                with pytest.raises(APIConnectionError) as unadmitted:
                    await client.messages.batches.retrieve(job.job_id)
                cause = unadmitted.value.__cause__
                assert isinstance(cause, IntegrityError)
                assert cause.args == ("Anthropic Batch forward lacks an admitted call",)
            finally:
                await adapter.aclose()
            assert client.is_closed()

    with installed(service):
        asyncio.run(exercise())
    assert preludes == 1
    assert service.events() == events + [("GET", f"{BATCH_PATH}/{job.job_id}")]
    header, completion = records(tmp_path)[diagnostic_count:]
    assert [(row["stage"], row["phase"]) for row in (header, completion)] == [
        ("results_prelude", "headers"),
        ("results_prelude", "completion"),
    ]
    assert completion["headers_sha256"] == bytes_digest(canonical_bytes(header))
    assert not records(tmp_path, "entity_id LIKE 'anthropic-admission:%'")
    with ReadOnlyRepository(store) as repo:
        assert repo.get_owner("001") is None


def test_guarded_sdk_prelude_only_results_closes_context(tmp_path: Path) -> None:
    from anthropic import AsyncAPIResponse
    from httpx2 import MockTransport

    service = ready(tmp_path, capture="minimal", count=1)
    store = tmp_path / "store"
    (raw,) = records(tmp_path, "entity_id LIKE 'anthropic-ready:%'")
    projection = AnthropicBatchReadyV1.model_validate(raw)
    status = projection.status
    job = AcceptedJob(
        status.submission_id,
        status.remote_id,
        status.counts.total,
        (status.created_at, status.expires_at),
    )
    context = batch_context(load_run_spec(tmp_path / "config.json"))
    adapter = AnthropicBatchAdapter(
        context, fixture_transport=MockTransport(service.request)
    )
    job_path = f"{BATCH_PATH}/{job.job_id}"
    events, diagnostic_count = service.events(), len(records(tmp_path))
    observed: list[AnthropicBatchStatusV1] = []

    def unexpected_admission() -> None:
        pytest.fail("prelude-only SDK call admitted result content")

    async def exercise() -> None:
        budget = InvocationBudget(BatchControlOptionsV1())
        with AnthropicBatchSession("001", store, adapter, budget):
            client = await adapter._execution_client()  # pyright: ignore[reportPrivateUsage]
            streaming = client.messages.batches.with_streaming_response
            try:
                with (
                    patch.object(streaming, "results", streaming.retrieve),
                    patch.object(
                        AsyncAPIResponse,
                        "close",
                        autospec=True,
                        side_effect=AsyncAPIResponse[object].close,
                    ) as close_response,
                ):
                    async with aclosing(
                        adapter.content(
                            job,
                            projection.source_id,
                            observed.append,
                            unexpected_admission,
                            lambda: None,
                        )
                    ) as stream:
                        with pytest.raises(IntegrityError) as raised:
                            await anext(stream)
                    assert raised.value.args == (
                        "Anthropic Batch SDK did not follow its guarded results sequence",
                    )
                    close_response.assert_awaited_once()
                    assert close_response.await_args is not None
                    (response,) = close_response.await_args.args
                    assert isinstance(response, AsyncAPIResponse)
                    assert response.http_request.url.path == job_path
                    assert response.http_response.is_closed
            finally:
                await adapter.aclose()
            assert client.is_closed()

    with installed(service):
        asyncio.run(exercise())
    assert observed == [status]
    assert service.events() == events + [("GET", job_path)]
    header, completion = records(tmp_path)[diagnostic_count:]
    assert [(row["stage"], row["phase"]) for row in (header, completion)] == [
        ("results_prelude", "headers"),
        ("results_prelude", "completion"),
    ]
    assert completion["headers_sha256"] == bytes_digest(canonical_bytes(header))
    assert not records(tmp_path, "entity_id LIKE 'anthropic-admission:%'")
    with ReadOnlyRepository(store) as repo:
        assert repo.get_owner("001") is None


@pytest.mark.parametrize(
    ("fault", "status", "interruption", "code"),
    [
        pytest.param(
            "buffered-over-cap",
            200,
            "body_limit",
            "source_limit",
            id="buffered-over-cap",
        ),
        pytest.param(
            "invalid-timestamp",
            200,
            "unsafe_response",
            "unsafe_metadata",
            id="invalid-timestamp",
        ),
        pytest.param(
            "malformed-http-error",
            400,
            "unsafe_response",
            "unsafe_metadata",
            id="malformed-http-error",
        ),
        pytest.param(
            "unrecognized-error-type",
            400,
            "unsafe_response",
            "unsafe_metadata",
            id="unrecognized-error-type",
        ),
    ],
)
def test_hidden_prelude_rejects_invalid_response_before_admission(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
    status: int,
    interruption: str,
    code: str,
) -> None:
    from httpx2 import Request, Response

    service = ready(tmp_path)
    job_path = BATCH_PATH + "/msgbatch_1"
    prior_events = service.events()
    requests = json.loads(service.body())["requests"]
    metadata = service.metadata(1, requests, "ended", False)
    if fault == "invalid-timestamp":
        metadata["ended_at"] = "2026-11-01T01:00:00"
    body = canonical_bytes(metadata)
    if fault == "buffered-over-cap":
        body = body.ljust(1_048_577, b" ")
    elif fault == "malformed-http-error":
        body = REJECTION[:-1]
    elif fault == "unrecognized-error-type":
        rejection = json.loads(REJECTION)
        rejection["error"]["type"] = "synthetic_unrecognized_error"
        body = canonical_bytes(rejection)
    respond = service.request

    async def reject_prelude(request: Request) -> Response:
        if (request.method, request.url.path) != ("GET", job_path):
            return await respond(request)
        service.record("GET", job_path)
        return Response(
            status,
            content=body,
            headers={"content-type": "application/json", "request-id": "req_fixture"},
        )

    monkeypatch.setattr(service, "request", reject_prelude)
    with installed(service):
        blocked = collect_batch("001", store=tmp_path / "store")
    assert blocked.outcome == "error" and blocked.batch.missing_members == 2
    assert blocked.collection is not None and blocked.collection.codes == (code,)
    events = service.events()
    assert events == prior_events + [("GET", job_path)]
    assert [event for event in events if event[0] == "POST"] == [("POST", BATCH_PATH)]
    assert not records(tmp_path, _SOURCE_CURSORS)
    (admission,) = records(tmp_path, "entity_id LIKE 'anthropic-admission:%'")
    assert admission["code"] == code
    assert admission["frontier"] == admission["stalls"] == 0

    header, completion = [
        row for row in records(tmp_path) if row["stage"].startswith("results_")
    ]
    for row, phase in ((header, "headers"), (completion, "completion")):
        assert (row["stage"], row["phase"]) == ("results_prelude", phase)
        assert (row["http_status"], row["request_id"]) == (status, "req_fixture")
        assert row["job_id"] == "msgbatch_1" and row["source_id"]
    assert completion["call_id"] == header["call_id"]
    assert completion["headers_sha256"] == bytes_digest(canonical_bytes(header))
    assert (completion["interruption"], completion["disposition"]) == (
        interruption,
        "withheld",
    )
    assert completion["error_type"] is None and completion["body"] is None
    assert_private(tmp_path, extra=(body,))


@pytest.mark.parametrize("fault", ["credential-echo", "wrong-job", "wrong-count"])
def test_hidden_prelude_rejects_misbound_job_before_content(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    fault: str,
) -> None:
    from httpx2 import Request, Response

    store = tmp_path / "store"
    service = ready(tmp_path)
    job_path = BATCH_PATH + "/msgbatch_1"
    before = service.events()
    seal = "kind='operation' OR entity_id LIKE 'anthropic-ready:%'"
    create, ready_fact = records(tmp_path, seal)
    requests = json.loads(service.body())["requests"]
    metadata = service.metadata(1, requests, "ended", False)
    echo = "sk-ant-synthetic-prelude-canary"
    if fault == "credential-echo":
        metadata["debug_detail"] = echo
    elif fault == "wrong-job":
        metadata["id"] = "msgbatch_other"
        metadata["results_url"] = f"{BATCH_ORIGIN}{BATCH_PATH}/msgbatch_other/results"
    else:
        counts = metadata["request_counts"]
        assert counts["processing"] == 0 and counts["succeeded"] == len(requests)
        counts["succeeded"] += 1
    body = canonical_bytes(metadata)
    respond = service.request

    class ObservedParts(Parts):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            self.service.record("READ", self.path)
            async for part in super().__aiter__():
                yield part

    async def reply(request: Request) -> Response:
        response = await respond(request)
        if (request.method, request.url.path) != ("GET", job_path):
            return response
        assert response.status_code == 200 and response.is_closed
        headers = response.headers.copy()
        headers["content-length"] = str(len(body))
        return Response(
            200,
            headers=headers,
            stream=ObservedParts(service, [body], False, path=job_path),
        )

    monkeypatch.setattr(service, "request", reply)
    with installed(service), caplog.at_level(logging.DEBUG):
        blocked = collect_batch("001", store=store)
    assert blocked.outcome == "error" and blocked.batch.missing_members == 2
    assert blocked.batch.accepted_jobs == 1 and blocked.batch.unresolved_operations == 0
    assert blocked.collection is not None and blocked.collection.codes == (
        "unsafe_metadata",
    )
    events = service.events()
    assert events == before + [
        ("GET", job_path),
        ("READ", job_path),
        ("CLOSE", job_path),
    ]
    assert [event for event in events if event[0] == "POST"] == [("POST", BATCH_PATH)]
    assert not records(tmp_path, _SOURCE_CURSORS)
    assert records(tmp_path, seal) == [create, ready_fact]
    with ReadOnlyRepository(store) as repo:
        accepted = repo.get_submission("001", create["instance_id"])
        assert accepted.certainty == "accepted"
        assert accepted.remote_id == create["remote_id"] == "msgbatch_1"
        assert not member_receipts(repo)
    (failure,) = records(tmp_path, "entity_id LIKE 'anthropic-admission:%'")
    assert (failure["code"], failure["frontier"], failure["stalls"]) == (
        "unsafe_metadata",
        0,
        0,
    )
    header, completion = [
        row for row in records(tmp_path) if row["stage"].startswith("results_")
    ]
    assert (header["stage"], header["phase"]) == ("results_prelude", "headers")
    assert (completion["stage"], completion["phase"]) == (
        "results_prelude",
        "completion",
    )
    assert completion["headers_sha256"] == bytes_digest(canonical_bytes(header))
    assert (
        completion["http_status"],
        completion["job_id"],
        completion["source_id"],
    ) == (
        200,
        create["remote_id"],
        ready_fact["source_id"],
    )
    assert (completion["interruption"], completion["disposition"]) == (
        "unsafe_response",
        "withheld",
    )
    assert completion["body"] is None
    assert echo not in caplog.text and bytes_digest(echo.encode()) not in caplog.text
    assert_private(tmp_path, extra=(echo.encode(), body))


@pytest.mark.parametrize(
    ("status", "headers"),
    [
        pytest.param(206, {}, id="partial-status"),
        pytest.param(200, {"content-range": "bytes 0-511/1024"}, id="content-range"),
        pytest.param(
            200, {"content-type": "multipart/byteranges; boundary=abc"}, id="multipart"
        ),
        pytest.param(
            200,
            {"transfer-encoding": "chunked", "content-length": "1024"},
            id="ambiguous-length",
        ),
    ],
)
def test_non_whole_source_is_closed_before_ingestion(
    tmp_path: Path,
    status: int,
    headers: dict[str, str],
) -> None:
    service = ready(tmp_path)
    service.set("result_status", status)
    service.set("result_headers", headers)
    service.set("track_result_reads", True)
    with installed(service):
        result = collect_batch("001", store=tmp_path / "store")
    assert result.outcome == "error" and result.batch.missing_members == 2
    assert result.collection is not None and result.collection.codes == (
        "source_framing",
    )
    assert ("CLOSE", "/results") in service.events() and (
        "READ",
        "/results",
    ) not in service.events()
    assert not records(
        tmp_path, "kind='cursor' AND json_extract(record_json,'$.position') IS NOT NULL"
    )
    assert service.events().count(("POST", BATCH_PATH)) == 1


def test_poll_rejects_content_range_and_reports_cleanup_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from httpx2 import Request, Response

    service = ready(tmp_path)
    store = tmp_path / "store"
    job = BATCH_PATH + "/msgbatch_1"
    before = service.events()
    prior_diagnostics = len(records(tmp_path))
    (create,) = records(tmp_path, "kind='operation'")
    requests = json.loads(service.body())["requests"]
    body = canonical_bytes(service.metadata(1, requests, "ended", False))
    request_id = "req_poll_range"

    class FailsAfterClose(Parts):
        def __aiter__(self) -> AsyncIterator[bytes]:
            service.record("READ", job)
            return super().__aiter__()

        async def aclose(self) -> None:
            await super().aclose()
            raise OSError(PRIVATE)

    response = Response(
        200,
        headers={
            "content-type": "application/json",
            "content-length": str(len(body)),
            "content-range": f"bytes 0-{len(body) - 1}/{2 * len(body)}",
            "request-id": request_id,
        },
        stream=FailsAfterClose(service, [body], False, path=job),
    )
    respond = service.request

    async def reply(request: Request) -> Response:
        if (request.method, request.url.path) != ("GET", job):
            return await respond(request)
        service.record("GET", job)
        return response

    monkeypatch.setattr(service, "request", reply)
    with (
        installed(service),
        caplog.at_level(logging.DEBUG),
        pytest.raises(
            LifecycleError, match="^durable run integrity or storage operation failed$"
        ) as raised,
    ):
        poll_batch("001", store=store)
    assert raised.value.category == "execution"
    assert isinstance(raised.value.__context__, PersistenceError)
    assert raised.value.__context__.args == ("Anthropic Batch HTTP cleanup failed",)
    assert response.is_closed and not response.is_stream_consumed
    assert service.events() == before + [("GET", job), ("CLOSE", job)]
    assert records(tmp_path, "kind='operation'") == [create]
    assert not records(tmp_path, _SOURCE_CURSORS)

    header, completion = records(tmp_path)[prior_diagnostics:]
    for row, phase in ((header, "headers"), (completion, "completion")):
        assert (row["stage"], row["phase"]) == ("poll", phase)
        assert (row["http_status"], row["request_id"]) == (200, request_id)
        assert (row["submission_id"], row["job_id"]) == (
            create["instance_id"],
            create["remote_id"],
        )
    assert completion["headers_sha256"] == bytes_digest(canonical_bytes(header))
    assert (completion["interruption"], completion["disposition"]) == (
        "cleanup_failed",
        "withheld",
    )
    assert completion["error_type"] is None and completion["body"] is None
    assert PRIVATE not in caplog.text
    assert_private(tmp_path)


def test_poll_timeout_records_deadline_without_reissuing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from httpx2 import Request, Response

    service = ready(tmp_path, capture="minimal")
    store = tmp_path / "store"
    job = BATCH_PATH + "/msgbatch_1"
    events, diagnostics = service.events(), records(tmp_path)

    async def timeout(request: Request) -> Response:
        assert (request.method, request.url.path) == ("GET", job)
        service.record("GET", job)
        raise TimeoutError(PRIVATE)

    monkeypatch.setattr(service, "request", timeout)
    with installed(service):
        result = poll_batch("001", store=store)

    assert result.outcome == "partial" and result.batch.accepted_jobs == 1
    assert service.events() == events + [("GET", job)]
    (completion,) = records(tmp_path)[len(diagnostics) :]
    assert (completion["stage"], completion["phase"], completion["interruption"]) == (
        "poll",
        "completion",
        "deadline",
    )
    assert completion["http_status"] is None and completion["body"] is None
    assert not records(tmp_path, _SOURCE_CURSORS)
    with ReadOnlyRepository(store) as repo:
        assert repo.get_owner("001") is None
    assert_private(tmp_path)


def test_poll_closes_temporary_client_on_sdk_construction_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from httpx2 import AsyncClient

    service = ready(tmp_path, capture="minimal")
    store = tmp_path / "store"
    events, diagnostics = service.events(), records(tmp_path)
    opened: list[AsyncClient] = []
    closed: list[AsyncClient] = []
    real_close = AsyncClient.aclose

    async def close(client: AsyncClient) -> None:
        closed.append(client)
        await real_close(client)

    def fail_client(
        _sdk: object, *, http_client: AsyncClient, **_options: object
    ) -> None:
        assert not http_client.is_closed
        opened.append(http_client)
        raise IntegrityError("synthetic SDK construction failure")

    monkeypatch.setattr(AsyncClient, "aclose", close)
    with (
        installed(service),
        patch("judgmentllm.providers.anthropic_batch._protected_client", fail_client),
        pytest.raises(LifecycleError) as raised,
    ):
        poll_batch("001", store=store)

    assert raised.value.category == "execution"
    assert isinstance(raised.value.__context__, IntegrityError)
    assert raised.value.__context__.args == ("synthetic SDK construction failure",)
    (client,) = opened
    assert closed == [client] and client.is_closed
    assert service.events() == events and records(tmp_path) == diagnostics
    with ReadOnlyRepository(store) as repo:
        assert repo.get_owner("001") is None


@pytest.mark.parametrize(
    ("fault", "status", "interruption"),
    [
        pytest.param("oversized", 200, "body_limit", id="oversized-declaration"),
        pytest.param("range", 200, "cleanup_failed", id="content-range-close-fails"),
        pytest.param("rejection", 429, None, id="screened-429"),
    ],
)
def test_results_wire_rejection_preserves_accepted_create(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    fault: str,
    status: int,
    interruption: str | None,
) -> None:
    from httpx2 import Request, Response

    service = ready(tmp_path)
    store = tmp_path / "store"
    before = service.events()
    job = BATCH_PATH + "/msgbatch_1"
    target = job + "/results"
    (create,) = records(tmp_path, "kind='operation'")
    requests = json.loads(service.body())["requests"]
    rows = service.result_rows(1, requests, canceled=False)
    parts = [canonical_bytes(row) + b"\n" for row in rows]
    service.set("track_result_reads", True)
    request_id = "req_results_fixture"
    headers = {"content-type": "application/json", "request-id": request_id}
    is_rejection = fault == "rejection"
    raw_error = b""
    if is_rejection:
        payload = json.loads(REJECTION)
        payload["request_id"] = request_id
        payload["error"]["type"] = "rate_limit_error"
        raw_error = canonical_bytes(payload)
        parts = [raw_error[:17], raw_error[17:]]
    headers["content-length"] = str(sum(map(len, parts)))
    if fault == "oversized":
        headers["content-length"] = str(8_388_608 + 1)
        headers.pop("request-id")
    elif fault == "range":
        length = sum(map(len, parts))
        headers["content-range"] = f"bytes 0-{length - 1}/{2 * length}"

    class FailsAfterClose(Parts):
        async def aclose(self) -> None:
            await super().aclose()
            raise OSError("synthetic close fault after releasing the rejected body")

    respond = service.request
    forwarded: list[Response] = []

    async def reply(request: Request) -> Response:
        if (request.method, request.url.path) != ("GET", target):
            return await respond(request)
        service.record("GET", target)
        stream = FailsAfterClose if fault == "range" else Parts
        response = Response(
            status, stream=stream(service, parts, False), headers=headers
        )
        forwarded.append(response)
        return response

    with monkeypatch.context() as injection, caplog.at_level(logging.DEBUG):
        injection.setattr(service, "request", reply)
        with installed(service):
            if fault == "range":
                with pytest.raises(
                    LifecycleError,
                    match="durable run integrity or storage operation failed",
                ) as raised:
                    collect_batch("001", store=store)
                assert isinstance(raised.value.__context__, PersistenceError)
                assert raised.value.__context__.args == (
                    "Anthropic Batch HTTP cleanup failed",
                )
                report = get_batch_status("001", store=store)
            else:
                report = collect_batch("001", store=store)
                assert report.outcome == ("partial" if is_rejection else "error")

    (response,) = forwarded
    assert response.is_closed and response.is_stream_consumed == is_rejection
    expected = before + [("GET", job), ("GET", target)]
    if is_rejection:
        expected.append(("READ", "/results"))
    assert service.events() == expected + [("CLOSE", "/results")]
    assert report.collection is not None
    limited = fault == "oversized"
    assert report.collection.codes == (("source_limit",) if limited else ())
    assert report.batch.accepted_jobs == 1 and report.batch.unresolved_operations == 0
    assert report.batch.missing_members == 2 and report.batch.recovery_required
    assert not records(tmp_path, _SOURCE_CURSORS)
    codes = [
        row["code"]
        for row in records(tmp_path, "entity_id LIKE 'anthropic-admission:%'")
    ]
    assert codes == (["admitted", "source_limit"] if limited else ["admitted"])
    header, completion = [
        row for row in records(tmp_path) if row["stage"].startswith("results_")
    ][-2:]
    for row, phase in ((header, "headers"), (completion, "completion")):
        assert (row["stage"], row["phase"]) == ("results_content", phase)
        assert (row["http_status"], row["request_id"]) == (
            status,
            None if limited else request_id,
        )
        assert (row["submission_id"], row["job_id"]) == (
            create["instance_id"],
            create["remote_id"],
        )
    assert completion["headers_sha256"] == bytes_digest(canonical_bytes(header))
    assert completion["interruption"] == interruption
    if is_rejection:
        assert completion["error_type"] == "rate_limit_error"
        assert completion["disposition"] == "redacted"
        assert private_body(tmp_path, completion) == canonical_bytes(
            {
                "type": "error",
                "error": {"type": "rate_limit_error"},
                "request_id": request_id,
            }
        )
        assert_private(tmp_path, extra=(raw_error,))
        assert all(
            canary not in caplog.text
            for secret in (PRIVATE, SECRET)
            for canary in (secret, bytes_digest(secret.encode()))
        )
    else:
        assert completion["error_type"] is None and completion["body"] is None
    with ReadOnlyRepository(store) as repo:
        assert not member_receipts(repo)

    if not limited:
        with installed(Service(service.path)):
            recovered = resume_batch("001", store=store)
        assert recovered.outcome == "ok" and not recovered.batch.recovery_required
        with ReadOnlyRepository(store) as repo:
            receipts = member_receipts(repo)
            assert {receipt.member_key for receipt in receipts} == {
                row["custom_id"] for row in rows
            }
            assert [
                (receipt.usage.input_tokens, receipt.usage.output_tokens)
                for receipt in receipts
            ] == [(7, 3)] * 2
            assert repo.summary("001").successful_results == 4
        assert service.events().count(("GET", target)) == 2
    assert records(tmp_path, "kind='operation'") == [create]
    assert [event for event in service.events() if event[0] == "POST"] == [
        ("POST", BATCH_PATH)
    ]


def test_buffered_bad_length_is_debited_before_framing_rejection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from httpx2 import Response

    service = ready(tmp_path)
    service.set("frame_size", [1024, 1024])
    service.set("buffer_result", True)
    service.set("result_headers", {"content-length": "malformed"})
    debit = InvocationBudget.receive_bytes
    charged: list[int] = []

    def receive(budget: InvocationBudget, size: int) -> None:
        charged.append(size)
        debit(budget, size)

    monkeypatch.setattr(InvocationBudget, "receive_bytes", receive)
    with installed(service):
        result = collect_batch("001", store=tmp_path / "store")
    assert result.collection is not None and result.collection.codes == (
        "source_framing",
    )
    assert result.batch.missing_members == 2
    requests = json.loads(service.body())["requests"]
    prelude = Response(200, json=service.metadata(1, requests, "ended", False))
    assert charged == [len(prelude.content), 2048]


@pytest.mark.parametrize(
    "ordinary_poll",
    [
        pytest.param(True, id="poll-numeric-length-mismatch"),
        pytest.param(False, id="well-framed-buffered-results"),
    ],
)
def test_buffered_response_framing_failures_preserve_accepted_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ordinary_poll: bool
) -> None:
    from httpx2 import Request, Response

    store = tmp_path / "store"
    service = ready(tmp_path)
    service.set("buffer_result", not ordinary_poll)
    job_path = BATCH_PATH + "/msgbatch_1"
    results_path = job_path + "/results"
    target = job_path if ordinary_poll else results_path
    stage = "poll" if ordinary_poll else "results_content"
    before = service.events()
    prior_diagnostics = len(records(tmp_path))
    seal = "kind='operation' OR entity_id LIKE 'anthropic-ready:%'"
    create, ready_fact = records(tmp_path, seal)
    requests = json.loads(service.body())["requests"]
    respond = service.request
    response_calls: list[str] = []

    class ObservedResponse(Response):
        async def aread(self) -> bytes:
            response_calls.append("read")
            return await super().aread()

        async def aclose(self) -> None:
            response_calls.append("close")
            await super().aclose()

    async def reply(request: Request) -> Response:
        response = await respond(request)
        if (request.method, request.url.path) != ("GET", target):
            return response
        assert response.status_code == 200
        assert response.is_stream_consumed and response.is_closed
        body = response.content
        assert 0 < len(body) < 1_048_576
        headers = response.headers.copy()
        assert headers.get_list("content-length") == [str(len(body))]
        assert "content-range" not in headers and "transfer-encoding" not in headers
        if ordinary_poll:
            assert json.loads(body) == service.metadata(1, requests, "ended", False)
            headers["content-length"] = str(len(body) + 1)
        else:
            assert body.endswith(b"\n")
            rows = [json.loads(line) for line in body.splitlines()]
            assert rows == service.result_rows(1, requests, canceled=False)
        return ObservedResponse(200, content=body, headers=headers)

    monkeypatch.setattr(service, "request", reply)
    action = poll_batch if ordinary_poll else collect_batch
    with installed(service):
        blocked = action("001", store=store)
    assert blocked.batch.missing_members == 2 and blocked.batch.accepted_jobs == 1
    assert blocked.batch.unresolved_operations == 0 and blocked.collection is not None
    admissions = records(tmp_path, "entity_id LIKE 'anthropic-admission:%'")
    events = service.events()
    if ordinary_poll:
        assert blocked.outcome == "partial" and blocked.collection.codes == ()
        assert blocked.collection.pending_sources == 1
        assert not admissions
        assert events == before + [("GET", job_path)]
    else:
        assert blocked.outcome == "error"
        assert blocked.collection.codes == ("source_framing",)
        assert [row["code"] for row in admissions] == ["admitted", "source_framing"]
        assert events == before + [("GET", job_path), ("GET", results_path)]
    assert response_calls == ["close"]
    assert [event for event in events if event[0] == "POST"] == [("POST", BATCH_PATH)]
    assert not records(tmp_path, _SOURCE_CURSORS)
    assert records(tmp_path, seal) == [create, ready_fact]
    with ReadOnlyRepository(store) as repo:
        accepted = repo.get_submission("001", create["instance_id"])
        assert accepted.certainty == "accepted"
        assert accepted.remote_id == create["remote_id"] == "msgbatch_1"
        assert not member_receipts(repo)
    header, completion = [
        row for row in records(tmp_path)[prior_diagnostics:] if row["stage"] == stage
    ]
    assert (header["phase"], completion["phase"]) == ("headers", "completion")
    assert completion["headers_sha256"] == bytes_digest(canonical_bytes(header))
    assert completion["http_status"] == 200
    assert completion["job_id"] == create["remote_id"]
    assert completion["interruption"] == "unsafe_response"
    assert completion["body"] is None


def test_budget_is_checked_between_rows_from_one_transport_chunk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = ready(tmp_path)
    service.set("coalesce_results", True)
    checkpoint = AnthropicBatchSession.checkpoint

    def expire(session: AnthropicBatchSession, stage: str, identity: str = "") -> None:
        checkpoint(session, stage, identity)
        if stage == "after_batch_cursor":
            session.budget.deadline = asyncio.get_running_loop().time()

    with installed(service):
        with monkeypatch.context() as clock:
            clock.setattr(AnthropicBatchSession, "checkpoint", expire)
            result = collect_batch("001", store=tmp_path / "store")
        assert result.outcome == "partial" and result.batch.missing_members == 1
        (frontier,) = records(
            tmp_path,
            "kind='cursor' AND json_extract(record_json,'$.position') IS NOT NULL",
        )
        assert frontier["position"] == 1 and not frontier.get("exhausted", False)
        assert collect_batch("001", store=tmp_path / "store").outcome == "ok"
    assert service.events().count(("POST", BATCH_PATH)) == 1


def test_public_remote_controls_fail_before_writer(tmp_path: Path) -> None:
    config = write_case(tmp_path, capture="full")
    store = tmp_path / "store"
    prepare_batch(config, store=store, run_id="001")
    before = {p: p.read_bytes() for p in store.rglob("*") if p.is_file()}
    with (
        patch(
            "judgmentllm.native_batch.Repository",
            side_effect=AssertionError("writable store opened"),
        ),
        patch(
            "judgmentllm.providers.anthropic._resolve_credentials",
            side_effect=AssertionError("credential lookup"),
        ),
        patch(
            "judgmentllm.providers.anthropic_batch._protected_client",
            side_effect=AssertionError("client constructed"),
        ),
    ):
        for operate in (
            submit_batch,
            cancel_batch,
            poll_batch,
            collect_batch,
            resume_batch,
        ):
            with pytest.raises(LifecycleError, match="remote controls are disabled"):
                operate("001", store=store)
        with pytest.raises(LifecycleError, match="remote controls are disabled"):
            collect_batch("001", store=store, wait=True)
    assert {p: p.read_bytes() for p in store.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("stage", ["prepare", "resume"])
def test_public_anthropic_batch_rejects_mock_options(
    tmp_path: Path, stage: str
) -> None:
    config = write_case(tmp_path, capture="minimal")
    store = tmp_path / "store"
    ledger = tmp_path / "unexpected-mock.sqlite"
    mock = BatchMockOptions(ledger_path=ledger)
    if stage == "resume":
        prepare_batch(config, store=store, run_id="001")
    before = {path: path.read_bytes() for path in store.rglob("*") if path.is_file()}
    with (
        patch(
            "judgmentllm.native_batch._admit_anthropic_fixture",
            side_effect=AssertionError("transport admitted"),
        ) as admission,
        patch(
            "judgmentllm.native_batch.Repository",
            side_effect=AssertionError("writable store opened"),
        ) as writer,
        pytest.raises(
            LifecycleError,
            match="configuration, source, or recovery inputs are invalid",
        ) as raised,
    ):
        if stage == "prepare":
            prepare_batch(config, store=store, run_id="001", mock=mock)
        else:
            resume_batch("001", store=store, mock=mock)
    assert raised.value.category == "validation"
    assert isinstance(raised.value.__context__, ValueError)
    assert raised.value.__context__.args == (
        "mock controls cannot configure an Anthropic Batch run",
    )
    admission.assert_not_called()
    writer.assert_not_called()
    assert not ledger.exists() and store.exists() == (stage == "resume")
    assert {
        path: path.read_bytes() for path in store.rglob("*") if path.is_file()
    } == before


@pytest.mark.parametrize("boundary", ["public-poll", "session-init"])
def test_fixture_scope_mismatch_rejects_before_remote_io(
    tmp_path: Path, boundary: str
) -> None:
    from httpx2 import MockTransport

    service = ready(tmp_path, capture="minimal")
    store = tmp_path / "store"
    spec = load_run_spec(tmp_path / "config.json")
    sealed = batch_context(spec)
    other = AnthropicBatchContextV1(model="claude-synthetic-other")
    before = service.events()
    (create,) = records(tmp_path, "kind='operation'")

    def wrong_fixture(context: AnthropicBatchContextV1) -> AnthropicBatchAdapter:
        assert context == sealed
        return AnthropicBatchAdapter(
            other, fixture_transport=MockTransport(service.request)
        )

    async def check_constructor() -> None:
        budget = InvocationBudget(BatchControlOptionsV1())
        with (
            pytest.raises(
                IntegrityError, match="^Anthropic Batch session differs from seal$"
            ),
            AnthropicBatchSession("001", store, wrong_fixture(sealed), budget),
        ):
            pytest.fail("opened a session with the wrong fixture scope")

    with installed(service):
        if boundary == "public-poll":
            files = {
                path: path.read_bytes() for path in store.rglob("*") if path.is_file()
            }
            with pytest.raises(ValueError, match="^Anthropic Batch scope differs$"):
                wrong_fixture(sealed).validate(spec)
            with (
                patch(
                    "judgmentllm.native_batch._admit_anthropic_fixture", wrong_fixture
                ),
                pytest.raises(
                    LifecycleError,
                    match="^configuration, source, or recovery inputs are invalid or incompatible$",
                ) as raised,
            ):
                poll_batch("001", store=store)
            assert raised.value.category == "validation"
            assert isinstance(raised.value.__context__, ValueError)
            assert raised.value.__context__.args == (
                "Anthropic Batch fixture context differs from seal",
            )
            assert {
                path: path.read_bytes() for path in store.rglob("*") if path.is_file()
            } == files
        else:
            asyncio.run(check_constructor())
            with ReadOnlyRepository(store) as repo:
                assert repo.get_owner("001") is None
        assert service.events() == before
        assert records(tmp_path, "kind='operation'") == [create]
        recovered = collect_batch("001", store=store)
    assert recovered.outcome == "ok" and recovered.batch.missing_members == 0
    assert service.events().count(("POST", BATCH_PATH)) == 1


def test_anthropic_session_rejects_foreign_adapter_before_io(tmp_path: Path) -> None:
    from judgmentllm.providers.batch_mock import MockBatchAdapter

    config = write_case(tmp_path, capture="minimal", count=1)
    store = tmp_path / "store"
    prepare_batch(config, store=store, run_id="001")
    foreign = MockBatchAdapter(
        tmp_path / "mock.sqlite", BatchMockOptions(), create=True
    )
    before = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}

    async def open_session() -> None:
        budget = InvocationBudget(BatchControlOptionsV1())
        with (
            pytest.raises(
                IntegrityError,
                match="^Anthropic Batch session requires its route adapter$",
            ),
            AnthropicBatchSession("001", store, foreign, budget),
        ):
            pytest.fail("opened an Anthropic session with a mock adapter")

    with (
        patch(
            "judgmentllm.execution.native_batch.Repository",
            side_effect=AssertionError("original store opened"),
        ) as open_store,
        patch.object(
            foreign, "connect", side_effect=AssertionError("mock transport opened")
        ) as open_transport,
    ):
        asyncio.run(open_session())
    open_store.assert_not_called()
    open_transport.assert_not_called()
    assert {
        path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()
    } == before


def copy_with_orphan_wal(source: Path, destination: Path) -> Path:
    wal = "registry.sqlite3-wal"
    shm = "registry.sqlite3-shm"
    assert (source / wal).stat().st_size > 0 and (source / shm).is_file()
    shutil.copytree(source, destination, ignore=shutil.ignore_patterns(shm))
    assert (destination / wal).is_file() and not (destination / shm).exists()
    with closing(
        sqlite3.connect(
            (destination / "registry.sqlite3").as_uri() + "?mode=ro&immutable=1",
            uri=True,
        )
    ) as main:
        assert main.execute("SELECT count(*) FROM runs").fetchone()[0] == 0
    return destination


@pytest.mark.parametrize("orphan", [False, True], ids=["active-wal", "orphan-wal"])
def test_both_resume_routes_deny_v14_without_touching_registry_files(
    tmp_path: Path,
    orphan: bool,
) -> None:
    from typer.testing import CliRunner

    from judgmentllm.cli import app

    config = write_case(tmp_path, capture="minimal")
    original = tmp_path / "original"
    with Repository(original) as held:
        held.connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        prepare_batch(config, store=original, run_id="001")
        store = (
            copy_with_orphan_wal(original, tmp_path / "store") if orphan else original
        )
        directory = store / "runs" / bytes_digest(b"001")
        before = {p: p.read_bytes() for p in store.rglob("*") if p.is_file()}
        with (
            patch(
                "judgmentllm.native_batch.Repository",
                side_effect=AssertionError("writer constructed"),
            ),
            patch(
                "judgmentllm.providers.anthropic_batch._protected_client",
                side_effect=AssertionError("client constructed"),
            ),
        ):
            for resume in (resume_batch, resume_run):
                for reference, root in (("001", store), (directory, None)):
                    with pytest.raises(
                        LifecycleError, match="remote controls are disabled"
                    ):
                        resume(reference, store=root)
            for group in ("batch", "runs"):
                result = CliRunner().invoke(
                    app,
                    [
                        group,
                        "resume",
                        "--run",
                        "001",
                        "--store",
                        str(store),
                        "--config",
                        str(config),
                        "--json",
                    ],
                )
                assert result.exit_code == 2
                assert (
                    "remote controls are disabled"
                    in json.loads(result.stdout)["error"]["message"]
                )
        assert {p: p.read_bytes() for p in store.rglob("*") if p.is_file()} == before


def legacy_batch_config(directory: Path, version: int) -> Path:
    config = write_case(directory, capture="minimal")
    data = json.loads(config.read_bytes())
    if version == 12:
        data.update(
            schema_version=2, provider="mock", endpoint="synthetic", model="synthetic"
        )
    else:
        data.update(provider="openai", endpoint="responses", model="gpt-6-luna")
    config.write_text(json.dumps(data), encoding="utf-8")
    return config


@pytest.mark.parametrize("version", [12, 13])
def test_legacy_batch_resume_reads_committed_orphan_wal(
    tmp_path: Path, version: int
) -> None:
    config = legacy_batch_config(tmp_path, version)
    original = tmp_path / "original"
    with Repository(original) as held:
        held.connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        prepare_batch(config, store=original, run_id="001")
        assert stop_batch("001", store=original).batch.local_stop
        store = copy_with_orphan_wal(original, tmp_path / "store")

    # The sticky stop lives in the WAL and prevents any provider transport.
    with patch(
        "judgmentllm.providers.openai._resolve_credentials",
        side_effect=AssertionError("credential lookup"),
    ):
        resumed = resume_run("001", store=store)
    assert resumed.batch is not None and resumed.batch.local_stop
    assert resumed.batch.accepted_jobs == 0


@pytest.mark.parametrize("version", [12, 13])
@pytest.mark.parametrize("entry", ["batch", "runs"])
@pytest.mark.parametrize("checkpoint", [False, True], ids=["append", "checkpoint"])
def test_legacy_preflight_observes_concurrent_committed_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    version: int,
    entry: str,
    checkpoint: bool,
) -> None:
    from judgmentllm import native_batch, preparation

    config = legacy_batch_config(tmp_path, version)
    store = tmp_path / "store"
    database = store / "registry.sqlite3"
    wal = store / "registry.sqlite3-wal"
    committed = False
    live_reads: list[Path] = []
    signature = ReadOnlyRepository._file_signature  # pyright: ignore[reportPrivateUsage]
    check = preparation._preflight_v12_write  # pyright: ignore[reportPrivateUsage]

    with Repository(store) as writer:
        writer.connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        prepare_batch(config, store=store, run_id="001")
        assert stop_batch("001", store=store).batch.local_stop

        def commit_during_probe(path: Path) -> tuple[int, int, int, int, int]:
            nonlocal committed
            observed = signature(path)
            if path == wal and not committed:
                writer.create_run(
                    RunRecord(
                        run_id="002",
                        task_kind="rubric",
                        provider="mock",
                        endpoint="synthetic",
                        model="synthetic",
                    )
                )
                assert wal.stat().st_size > observed[2]
                if checkpoint:
                    assert (
                        writer.connection.execute(
                            "PRAGMA wal_checkpoint(TRUNCATE)"
                        ).fetchone()[0]
                        == 0
                    )
                committed = True
            return observed

        def observe_preflight(repository: Repository, identifier: str) -> None:
            assert committed and repository.get_run("002").state == "created"
            opened = Path(
                repository.connection.execute("PRAGMA database_list").fetchone()[2]
            )
            assert opened.resolve() == database.resolve()
            live_reads.append(opened)
            check(repository, identifier)

        monkeypatch.setattr(
            ReadOnlyRepository, "_file_signature", staticmethod(commit_during_probe)
        )
        monkeypatch.setattr(preparation, "_preflight_v12_write", observe_preflight)
        monkeypatch.setattr(native_batch, "_preflight_v12_write", observe_preflight)
        with patch(
            "judgmentllm.providers.openai._resolve_credentials",
            side_effect=AssertionError("credential lookup"),
        ):
            resume = resume_batch if entry == "batch" else resume_run
            reference = (
                "001" if entry == "batch" else store / "runs" / bytes_digest(b"001")
            )
            resumed = resume(reference, store=store)

    assert committed and live_reads
    assert resumed.batch is not None and resumed.batch.local_stop
    assert resumed.batch.accepted_jobs == 0


def test_control_probe_rejects_wal_growth_with_a_rewritten_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = write_case(tmp_path, capture="minimal")
    original = tmp_path / "original"
    with Repository(original) as held:
        held.connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        prepare_batch(config, store=original, run_id="001")
        store = copy_with_orphan_wal(original, tmp_path / "store")
    wal = store / "registry.sqlite3-wal"
    signature = ReadOnlyRepository._file_signature  # pyright: ignore[reportPrivateUsage]
    samples = 0

    def rewrite_after_copy(path: Path) -> tuple[int, int, int, int, int]:
        nonlocal samples
        if path == wal:
            samples += 1
            if samples == 2:
                with wal.open("r+b") as stream:
                    first_byte = stream.read(1)
                    stream.seek(0)
                    stream.write(bytes([first_byte[0] ^ 1]))
                    stream.seek(0, os.SEEK_END)
                    stream.write(b"synthetic append")
        return signature(path)

    monkeypatch.setattr(
        ReadOnlyRepository, "_file_signature", staticmethod(rewrite_after_copy)
    )
    with (
        pytest.raises(IntegrityError, match="registry changed during inspection"),
        ReadOnlyRepository(store, preserve_files=True, allow_wal_appends=True),
    ):
        pass
    assert samples >= 2 and not (store / "registry.sqlite3-shm").exists()


@pytest.mark.parametrize("fault", ["short-read", "missing-wal"])
def test_append_aware_snapshot_discards_wal_read_fault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    original = tmp_path / "original"
    run = RunRecord(
        run_id="001",
        task_kind="rubric",
        provider="mock",
        endpoint="synthetic",
        model="synthetic",
    )
    with Repository(original) as writer:
        writer.connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        writer.create_run(run)
        store = copy_with_orphan_wal(original, tmp_path / "store").resolve()

    database = store / "registry.sqlite3"
    wal = store / "registry.sqlite3-wal"
    scratch = tmp_path / "snapshots"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))

    def snapshot() -> dict[Path, bytes]:
        return {path: path.read_bytes() for path in store.rglob("*") if path.is_file()}

    before = snapshot()
    wal_size = len(before[wal])
    assert wal_size > 1
    opened = False
    bytes_read = 0
    original_open = Path.open

    class ShortWal(BytesIO):
        def read(self, size: int | None = -1, /) -> bytes:
            nonlocal bytes_read
            assert size is not None and 0 < size <= 65_536
            chunk = super().read(size)
            bytes_read += len(chunk)
            return chunk

    def faulted_open(path: Path, mode: str = "r", *args: Any, **kwargs: Any) -> IO[Any]:
        nonlocal opened
        if path != wal or mode != "rb":
            return original_open(path, mode, *args, **kwargs)
        opened = True
        (private,) = scratch.iterdir()
        assert (private / database.name).read_bytes() == before[database]
        if fault == "missing-wal":
            raise FileNotFoundError("synthetic WAL vanished during open")
        with original_open(path, "rb") as source:
            return ShortWal(source.read(1))

    with monkeypatch.context() as read_fault:
        read_fault.setattr(Path, "open", faulted_open)
        with (
            pytest.raises(
                RegistrySnapshotChanged, match="registry changed during inspection"
            ),
            ReadOnlyRepository(store, preserve_files=True, allow_wal_appends=True),
        ):
            pytest.fail("WAL read fault unexpectedly yielded a registry")
    assert opened
    if fault == "short-read":
        assert 0 < bytes_read < wal_size
    else:
        assert bytes_read == 0
    assert not list(scratch.iterdir()) and snapshot() == before

    with ReadOnlyRepository(store, preserve_files=True, allow_wal_appends=True) as repo:
        path = Path(repo.connection.execute("PRAGMA database_list").fetchone()[2])
        assert path.resolve().parent.parent == scratch.resolve()
        assert repo.get_run("001") == run
    assert not list(scratch.iterdir()) and snapshot() == before


def test_append_aware_snapshot_rejects_replaced_wal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = write_case(tmp_path, capture="minimal")
    original = tmp_path / "original"
    with Repository(original) as writer:
        writer.connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        prepare_batch(config, store=original, run_id="001")
        store = copy_with_orphan_wal(original, tmp_path / "store").resolve()

    database = store / "registry.sqlite3"
    wal = store / "registry.sqlite3-wal"
    expected_database, expected_wal = database.read_bytes(), wal.read_bytes()
    original_stat = wal.stat()
    replacement = tmp_path / "replacement-wal"
    replacement.write_bytes(expected_wal)
    scratch = tmp_path / "snapshots"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    signature = ReadOnlyRepository._file_signature  # pyright: ignore[reportPrivateUsage]
    samples = 0

    def replace_after_copy(path: Path) -> tuple[int, int, int, int, int]:
        nonlocal samples
        if path == wal:
            samples += 1
            if samples == 2:
                (snapshot,) = scratch.iterdir()
                assert (snapshot / wal.name).read_bytes() == expected_wal
                replacement.replace(wal)
        return signature(path)

    monkeypatch.setattr(
        ReadOnlyRepository, "_file_signature", staticmethod(replace_after_copy)
    )
    message = "read-only registry changed during inspection"
    with (
        pytest.raises(RegistrySnapshotChanged, match=f"^{message}$"),
        ReadOnlyRepository(store, preserve_files=True, allow_wal_appends=True),
    ):
        pytest.fail("the replaced WAL was admitted")
    assert samples == 3 and not os.path.samestat(wal.stat(), original_stat)
    assert wal.read_bytes() == expected_wal
    assert database.read_bytes() == expected_database
    assert not list(scratch.iterdir()) and not (store / "registry.sqlite3-shm").exists()


def test_read_only_repository_rejects_nonboolean_append_policy(tmp_path: Path) -> None:
    store = tmp_path / "unopened"
    with pytest.raises(ValueError, match="^allow_wal_appends must be a boolean$"):
        ReadOnlyRepository(store, allow_wal_appends=cast(Any, 1))
    assert not store.exists()


@pytest.mark.parametrize(
    "selection",
    [
        "cache",
        "tier",
        "account",
        "reasoning",
        "sampling",
        "native",
        "native_pairwise",
        "strict",
        "tokens",
        "sdk",
    ],
)
def test_preparation_rejects_unqualified_controls_before_store_and_client(
    tmp_path: Path, selection: str
) -> None:
    path = write_case(tmp_path, capture="full", pairwise=selection == "native_pairwise")
    config = json.loads(path.read_bytes())
    if selection in ("cache", "tier"):
        config["execution"].update(
            {"cache_policy": "auto"}
            if selection == "cache"
            else {"tier": "standard_only"}
        )
    elif selection.startswith("native"):
        config["prompt"] = {
            "structured_output": "native",
            "native_mechanism": "anthropic.messages.output_config.format",
        }
        if selection != "native":
            config["model"] = "claude-haiku-5-5"
    elif selection in ("reasoning", "sampling", "tokens"):
        config["generation"] = {
            "reasoning": {"reasoning": {"effort": "low", "mode": "adaptive"}},
            "sampling": {"temperature": 0},
            "tokens": {"max_output_tokens": 128001},
        }[selection]
    elif selection == "strict":
        config["strict_capabilities"] = True
    elif selection == "account":
        config["account_scope"] = "synthetic"
    path.write_text(json.dumps(config), encoding="utf-8")
    sdk_access = (
        patch(
            "judgmentllm.anthropic_batch_transport.metadata.version",
            return_value="mismatched SDK",
        )
        if selection == "sdk"
        else patch(
            "judgmentllm.providers.anthropic_batch.require_sdk",
            side_effect=AssertionError("SDK accessed"),
        )
    )
    with (
        patch(
            "judgmentllm.providers.anthropic._resolve_credentials",
            side_effect=AssertionError("credential lookup"),
        ),
        patch(
            "judgmentllm.providers.anthropic_batch._protected_client",
            side_effect=AssertionError("client constructed"),
        ),
        sdk_access,
        pytest.raises(LifecycleError),
    ):
        prepare_batch(path, store=tmp_path / "store", run_id="001")
    assert not (tmp_path / "store").exists()


def test_preparation_rejects_adapter_for_different_model(tmp_path: Path) -> None:
    from httpx2 import MockTransport

    config = write_case(tmp_path, capture="full")
    spec = load_run_spec(config)
    store = tmp_path / "store"
    service = Service(tmp_path / "service.sqlite")
    sealed_context = batch_context(spec)
    adapter = AnthropicBatchAdapter(
        sealed_context.model_copy(update={"model": "claude-haiku-4-5"}),
        fixture_transport=MockTransport(service.request),
    )
    assert adapter.context() != sealed_context
    capabilities = AnthropicBatchAdapter.capabilities_for(
        spec.provider, spec.endpoint, spec.model
    )
    with (
        installed(service),
        pytest.raises(
            PreparationError, match="^batch adapter differs from the sealed context$"
        ),
        prepare_run(
            config,
            store=store,
            run_id="001",
            capabilities=capabilities,
            _batch_adapter=adapter,
        ),
    ):
        pytest.fail("preparation sealed a mismatched adapter")
    with ReadOnlyRepository(store) as repo:
        assert repo.get_run("001").manifest_sha256 is None
        assert not (repo.run_directory("001") / "manifest.json").exists()
    assert service.events() == []


def test_preparation_rejects_missing_sdk_metadata_before_store_and_client(
    tmp_path: Path,
) -> None:
    from importlib.metadata import PackageNotFoundError

    path = write_case(tmp_path, capture="minimal")
    store = tmp_path / "store"
    with (
        patch(
            "judgmentllm.anthropic_batch_transport.metadata.version",
            side_effect=PackageNotFoundError("anthropic"),
        ) as version,
        patch(
            "judgmentllm.anthropic_batch_transport.import_module",
            side_effect=AssertionError("SDK imported"),
        ) as sdk_import,
        patch(
            "judgmentllm.providers.anthropic._resolve_credentials",
            side_effect=AssertionError("credential lookup"),
        ) as credentials,
        patch(
            "judgmentllm.providers.anthropic_batch._protected_client",
            side_effect=AssertionError("client constructed"),
        ) as client,
        pytest.raises(LifecycleError) as error,
    ):
        prepare_batch(path, store=store, run_id="001")
    assert error.value.category == "unsupported_capability"
    assert error.value.message == (
        "Install judgmentllm[anthropic] before Anthropic execution"
    )
    version.assert_called_once_with("anthropic")
    sdk_import.assert_not_called()
    credentials.assert_not_called()
    client.assert_not_called()
    assert not store.exists()


def test_offline_auto_seals_the_requested_model_and_cap(tmp_path: Path) -> None:
    path = write_case(tmp_path, capture="full")
    config = json.loads(path.read_bytes())
    config["model"] = "claude-synthetic-passthrough"
    config["prompt"] = {
        "structured_output": "auto",
        "native_mechanism": "anthropic.messages.output_config.format",
    }
    config["generation"] = {"max_output_tokens": 128000}
    path.write_text(json.dumps(config), encoding="utf-8")
    store = tmp_path / "store"
    prepare_batch(path, store=store, run_id="001")
    service = Service(tmp_path / "service.sqlite")
    with installed(service):
        assert submit_batch("001", store=store).outcome == "ok"
    for row in json.loads(service.body())["requests"]:
        body = row["params"]
        assert body["model"] == config["model"] and body["max_tokens"] == 128000
        assert not {"output_config", "thinking", "temperature", "top_p"} & body.keys()


def test_adapter_capabilities_reject_an_unrelated_batch_route() -> None:
    context = AnthropicBatchContextV1(model="claude-sonnet-4-6")
    adapter: BatchAdapter = AnthropicBatchAdapter(context)
    profile = adapter.capabilities_for("anthropic", "messages", context.model)
    assert profile.modes == ("batch_native",)
    with pytest.raises(ValueError, match="^unsupported Anthropic Batch route$"):
        adapter.capabilities_for("openai", "responses", "gpt-5.2")


def test_adapter_requires_offline_transport(tmp_path: Path) -> None:
    from httpx2 import AsyncClient

    service = ready(tmp_path, capture="minimal", count=1)
    store = tmp_path / "store"
    (created,) = records(tmp_path, "kind='operation'")
    receipt = AnthropicBatchCreateReceiptV1.model_validate(created)
    context = batch_context(load_run_spec(tmp_path / "config.json"))
    adapter = AnthropicBatchAdapter(context)
    job = AcceptedJob(receipt.instance_id, receipt.remote_id, 1)
    events = service.events()

    async def retrieve() -> None:
        budget = InvocationBudget(BatchControlOptionsV1())
        with AnthropicBatchSession("001", store, adapter, budget):
            await adapter.retrieve(job)

    with (
        installed(service),
        patch.object(
            AsyncClient, "__init__", side_effect=AssertionError("client constructed")
        ) as constructor,
        pytest.raises(
            IntegrityError,
            match="^Anthropic Batch requires the private offline transport$",
        ),
    ):
        asyncio.run(retrieve())
    constructor.assert_not_called()
    assert service.events() == events


def test_typed_batch_parse_rejects_mismatched_response_kind() -> None:
    adapter = AnthropicBatchAdapter(AnthropicBatchContextV1(model="claude-sonnet-4-6"))
    key = "a" * 64
    screened = adapter.screen_result(
        canonical_bytes({"custom_id": key, "result": {"type": "expired"}}),
        {key: None},
    )
    assert screened is not None
    response = screened[1]
    parsed = adapter.parse(response, strict_output=True)
    assert parsed.kind == "provider_error" and parsed.output is None
    with pytest.raises(
        ValueError, match="^Anthropic Batch assessment identity differs$"
    ):
        adapter.parse(
            response.model_copy(update={"kind": "response"}), strict_output=True
        )


@pytest.mark.parametrize("fault", ["digest", "create-envelope", "cancel-body", "wire"])
def test_mutation_admission_rejects_inconsistent_body(
    tmp_path: Path, fault: str
) -> None:
    from httpx2 import MockTransport

    message = {
        "digest": "Anthropic Batch intent differs from its body",
        "create-envelope": "invalid Anthropic Batch create body",
        "cancel-body": "invalid Anthropic Batch mutation",
        "wire": "Anthropic Batch SDK request differs from the admitted wire",
    }[fault]
    service = ready(tmp_path, capture="minimal")
    store = tmp_path / "store"
    context = batch_context(load_run_spec(tmp_path / "config.json"))
    with ReadOnlyRepository(store) as repo:
        (raw,) = repo.connection.execute(
            "SELECT record_json FROM batch_operations WHERE run_id=? AND kind='create'",
            ("001",),
        ).fetchone()
    intent = BatchOperationIntentV1.model_validate_json(raw)
    body = service.body()
    assert bytes_digest(body) == intent.payload_sha256
    if fault == "create-envelope":
        body = b'{"requests":{}}'
    elif fault in ("digest", "wire"):
        body += b"\n"
    if fault != "digest":
        update = {"payload_sha256": bytes_digest(body)}
        if fault == "cancel-body":
            (created,) = records(tmp_path, "kind='operation'")
            receipt = AnthropicBatchCreateReceiptV1.model_validate(created)
            update.update(kind="cancel", remote_id=receipt.remote_id)
        intent = BatchOperationIntentV1.model_validate(dict(intent) | update)

    async def payload() -> AsyncIterator[bytes]:
        yield body

    def guard() -> None:
        pytest.fail("invalid mutation reached the send guard")

    async def invoke() -> None:
        adapter = AnthropicBatchAdapter(
            context, fixture_transport=MockTransport(service.request)
        )
        adapter.budget = InvocationBudget(BatchControlOptionsV1())
        try:
            with pytest.raises(IntegrityError) as raised:
                await adapter.invoke(intent, payload(), guard)
            assert raised.value.args == (message,)
        finally:
            await adapter.aclose()

    prior = service.events()
    with installed(service):
        asyncio.run(invoke())
    assert service.events() == prior


def test_v14_manifest_codec_rejects_wrong_version_or_scope(tmp_path: Path) -> None:
    config = write_case(tmp_path, capture="minimal")
    store = tmp_path / "store"
    prepared = prepare_batch(config, store=store, run_id="001")
    name = prepared.artifacts["manifest"]
    assert name is not None
    manifest_path = Path(name)
    raw = manifest_path.read_bytes()
    manifest = parse_executable_manifest(raw)
    assert isinstance(manifest, ExecutableRunManifestV14)
    assert canonical_bytes(manifest) == raw
    payload = json.loads(raw)
    with pytest.raises(ValidationError):
        ExecutableRunManifestV14.model_validate_json(
            canonical_bytes(payload | {"schema_version": 13})
        )
    with pytest.raises(ValidationError):
        parse_executable_manifest(
            canonical_bytes(payload | {"output_commitment_version": 5.0})
        )
    other_context = AnthropicBatchContextV1.model_validate(
        payload["batch_context"] | {"model": "claude-synthetic-other"}
    )
    with pytest.raises(ValidationError):
        parse_executable_manifest(
            canonical_bytes(payload | {"batch_context": other_context})
        )
    limits = BatchLimitsV1.model_validate(
        manifest.batch_context.limits.model_dump() | {"max_members": 999}
    )
    changed_context = payload["batch_context"] | {"limits": limits}
    with pytest.raises(ValidationError, match="Invalid evidence record"):
        parse_executable_manifest(
            canonical_bytes(payload | {"batch_context": changed_context})
        )
    assert manifest_path.read_bytes() == raw
    assert get_batch_status("001", store=store) == prepared


def test_prepared_request_rejects_stale_output_commitment(tmp_path: Path) -> None:
    config = write_case(tmp_path, capture="minimal", count=1)
    store = tmp_path / "store"
    service = Service(tmp_path / "service.sqlite")
    spec = load_run_spec(config)
    revised_path = tmp_path / "larger-output-cap.json"
    revised_path.write_text(
        json.dumps(
            json.loads(config.read_bytes())
            | {"generation": {"max_output_tokens": 8192}}
        ),
        encoding="utf-8",
    )
    revised = load_run_spec(revised_path)
    adapter = AnthropicBatchAdapter(batch_context(spec))

    with installed(service):
        prepare_batch(config, store=store, run_id="001")
        with open_prepared_run(
            "001", store=store, spec=spec, capabilities=adapter.capabilities(spec)
        ) as prepared:
            (dependency,) = prepared.iter_request_dependencies()
            prompt = prepared.render(dependency)
            assert isinstance(prompt, RenderedAnthropicPromptV1)
            wire = compile_request(spec, dependency, prompt)
            assert wire.output_commitment == prompt.output_commitment
            assert json.loads(wire.payload)["max_tokens"] == 4096
            encoded = wire.model_dump()
            assert PreparedAnthropicBatchRequest.model_validate(encoded) == wire
            for version in (10, "11"):
                with pytest.raises(
                    ValidationError,
                    match="Anthropic Batch preparation version must be integer 11",
                ):
                    PreparedAnthropicBatchRequest.model_validate(
                        encoded | {"preparation_version": version}
                    )
            with pytest.raises(
                ValueError, match="^Anthropic Batch prompt/output commitment differs$"
            ):
                compile_request(revised, dependency, prompt)
    assert get_batch_status("001", store=store).batch.accepted_jobs == 0
    assert service.events() == []


def test_offline_batch_estimate_and_preview(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = write_case(tmp_path / "case", capture="minimal")
    service = Service(config.parent / "service.sqlite")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    monkeypatch.setenv("JUDGMENTLLM_RUN_HOME", str(tmp_path / "unexpected-store"))
    monkeypatch.chdir(tmp_path)

    def snapshot() -> dict[Path, bytes | None]:
        return {
            path: path.read_bytes() if path.is_file() else None
            for path in tmp_path.rglob("*")
        }

    before = snapshot()
    with (
        installed(service),
        patch(
            "judgmentllm.providers.anthropic._resolve_credentials",
            side_effect=AssertionError("credential lookup"),
        ) as credentials,
        patch(
            "anthropic.AsyncAnthropic.__init__",
            side_effect=AssertionError("client constructed"),
        ) as client,
    ):
        plan = estimate_run(config)
        rendered = preview_prompt(config, item_id="001", trait_id="01")
    credentials.assert_not_called()
    client.assert_not_called()
    assert service.events() == []
    assert snapshot() == before

    assert isinstance(plan, ExecutionPlan)
    assert (plan.response_count, plan.logical_tasks, plan.requests) == (2, 4, 2)
    assert plan.trait_groups == (("01", "02"),)
    assert plan.capabilities is not None
    assert plan.capabilities.modes == ("batch_native",)
    assert plan.cache_policy == "off"
    assert plan.pricing == "unknown" and plan.estimated_cost is None
    assert "Synthetic café sample" not in plan.model_dump_json()
    assert isinstance(rendered, RenderedAnthropicPromptV1)
    assert rendered.renderer_version == 3
    commitment = rendered.output_commitment
    assert commitment.scope.model == "claude-sonnet-4-6"
    assert commitment.selection.mechanism == "text"
    assert commitment.request_policy.service_tier == "standard_only"
    assert "Synthetic café sample 1" in rendered.text
    assert "Synthetic café sample 2" not in rendered.text


@pytest.mark.parametrize("capture", ["full", "minimal"])
def test_remote_derivative_and_credential_echo_cannot_enter_the_store(
    tmp_path: Path,
    capture: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    service = ready(tmp_path, capture=capture)
    member = json.loads(service.body())["requests"][-1]
    forged = canonical_bytes(
        {
            "schema_version": 1,
            "record_type": "screened_anthropic_batch_row_v1",
            "custom_id": member["custom_id"],
            "provider_result": "succeeded",
            "kind": "response",
            "assessment_text": PRIVATE,
            "usage": ReportedUsageInput().model_dump(mode="json"),
            "remote_response_id": "msg_forged",
            "reported_model": member["params"]["model"],
            "provider_outcome": "completed",
        }
    )
    service.set("first_wire_row", forged.decode())
    service.set("message_override", SECRET)
    with installed(service), caplog.at_level(logging.DEBUG):
        result = collect_batch("001", store=tmp_path / "store")
    assert result.batch.missing_members == 2 and result.batch.recovery_required
    assert len(records(tmp_path, "kind='withheld'")) == 2
    assert PRIVATE not in caplog.text and SECRET not in caplog.text
    export_batch_provenance("001", store=tmp_path / "store")
    assert_private(tmp_path, extra=(forged,))


@pytest.mark.parametrize("capture", ["full", "minimal"])
def test_no_workspace_withholds_escaped_key_in_assessment(
    tmp_path: Path, capture: str, caplog: pytest.LogCaptureFixture
) -> None:
    config = write_case(tmp_path, capture=capture, count=1)
    spec = json.loads(config.read_text(encoding="utf-8"))
    spec["execution"]["explanations"] = True
    config.write_text(json.dumps(spec), encoding="utf-8")
    store = tmp_path / "store"
    prepare_batch(config, store=store, run_id="001")
    service = Service(tmp_path / "service.sqlite")
    assessment = json.dumps(
        {
            "scores": [
                {"trait_id": "01", "category_label": "middle", "explanation": SECRET},
                {
                    "trait_id": "02",
                    "category_label": "middle",
                    "explanation": "Synthetic",
                },
            ]
        }
    ).replace(SECRET, f"\\u{ord(SECRET[0]):04x}{SECRET[1:]}")
    assert SECRET not in assessment
    assert json.loads(assessment)["scores"][0]["explanation"] == SECRET
    service.set("message_override", assessment)

    with installed(service), caplog.at_level(logging.DEBUG):
        assert submit_batch("001", store=store).outcome == "ok"
        assert poll_batch("001", store=store).outcome == "ok"
        result = collect_batch("001", store=store)
    assert result.outcome == "partial" and result.batch.missing_members == 1
    assert len(records(tmp_path, "kind='withheld'")) == 1
    with ReadOnlyRepository(store) as repo:
        assert not member_receipts(repo)
        assert not list(repo.iter_results("001"))
        assert not repo.connection.execute("SELECT 1 FROM observations").fetchone()
    (row,) = service.result_rows(
        1, json.loads(service.body())["requests"], canceled=False
    )
    assert SECRET not in caplog.text
    assert_private(tmp_path, extra=(canonical_bytes(row), assessment.encode()))


def child(root: Path, action: str, fault: str = "") -> subprocess.CompletedProcess[str]:
    repo = Path(__file__).resolve().parents[1]
    env = {
        "HOME": str(root),
        "PATH": os.defpath,
        "PYTHONPATH": str(repo)
        if action.startswith("study-")
        else os.pathsep.join((str(repo), str(repo / "src"))),
        "TMPDIR": str(root),
        "TMP": str(root),
        "TEMP": str(root),
    }
    if sys.platform == "win32":
        env["SystemRoot"] = os.environ["SystemRoot"]
    return subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            """
import os, sys
from pathlib import Path
from scripts.anthropic_batch_fixture import Service, installed
from judgmentllm import submit_batch, collect_batch, resume_batch, cancel_batch, poll_batch, get_batch_status
root = Path(sys.argv[1])
action, selected = sys.argv[2:]
if action == 'status':
    print(get_batch_status('001', store=root / 'store').model_dump_json())
    sys.exit(0)
def fault(stage, identity):
    if stage == selected:
        os._exit(77)
if action in ('bound-submit', 'bound-wait'):
    import asyncio
    from judgmentllm.batch_models import BatchControlOptionsV1
    from judgmentllm.execution.anthropic_batch import run_bound_fixture
    service = Service(root / 'service.sqlite')
    with installed(service):
        print(asyncio.run(run_bound_fixture(
            '001', root / 'store', service.grant('001', 'alpha'), BatchControlOptionsV1(),
            waiting=action == 'bound-wait', fault=fault,
        )))
    sys.exit(0)
if action in ('credential-submit', 'credential-wait', 'credential-wait-other') or action.startswith('study-'):
    import asyncio
    from unittest.mock import patch
    import httpx2
    from judgmentllm.batch_models import BatchControlOptionsV1
    from judgmentllm.execution.anthropic_batch import _run_bound_batch
    from judgmentllm.persistence.repository import ReadOnlyRepository
    from judgmentllm.providers.anthropic_batch import _CredentialGrant

    service = Service(root / 'service.sqlite')
    issuer = Service(root / 'other-service.sqlite') if action == 'credential-wait-other' else service
    with ReadOnlyRepository(root / 'store', preserve_files=True) as repository:
        digest = repository.get_manifest('001').artifact.sha256
    enrolled_workspace, enrolled_tag = service.enrollment('001', digest)

    def admit(run_id, digest):
        enrollment = issuer.enrollment(run_id, digest)
        if enrollment is None:
            return None
        workspace, tag = enrollment
        return _CredentialGrant(tag, f'synthetic-anthropic-carrier-{workspace}-key')

    async def respond(request):
        assert request.headers.get_list('anthropic-workspace-id') == expected_header
        response = await service.request(request, grant=('001', enrolled_workspace, enrolled_tag))
        if selected == 'lost_ack':
            await response.aclose()
            raise httpx2.ReadError("synthetic lost create acknowledgment")
        return response

    def transport(**options):
        assert action != 'credential-wait-other'
        assert options == {'trust_env': False, 'retries': 0}
        return httpx2.MockTransport(respond)

    expected_header = []
    waiting = action != 'credential-submit'
    approving = False
    if action.startswith('study-'):
        from datetime import UTC, datetime
        from judgmentllm.execution._anthropic_batch_admission import StudyBatchFixtureAdmission
        operation, _, variant = action.partition(':')
        approved_workspace = service.get('study_workspace')
        expected_header = [] if approved_workspace is None else [approved_workspace]
        approving = operation == 'study-approve'
        waiting = operation == 'study-wait'

        def select_item(selector, item):
            assert selector == 'provider=anthropic'
            assert item == (None if approving else enrolled_tag)
            key = f'synthetic-anthropic-carrier-{enrolled_workspace}-key'
            if variant in ('wrong-selector', 'wrong-seal', 'unexpected-lookup'):
                print("unexpected study resolver call", file=sys.stderr)
                raise AssertionError("unexpected credential lookup")
            if variant == 'wrong-key':
                key = 'synthetic-anthropic-other-key'
            tag = 'e' * 32 if variant == 'wrong-item' else enrolled_tag
            workspace = 'wrkspc_SyntheticOther' if variant == 'wrong-workspace' else approved_workspace
            routing = 'workspace_header' if workspace else 'credential_scoped'
            if variant == 'unsupported-routing':
                workspace, routing = None, 'workspace_header'
            return _CredentialGrant(tag, key, workspace), routing

        async def wire(request):
            assert not approving and not variant, "unexpected synthetic forward"
            return await respond(request)

        def forbidden_transport(**options):
            raise AssertionError("study admission attempted a network transport")

        admit = StudyBatchFixtureAdmission(
            '0' * 64 if variant == 'wrong-seal' else digest,
            'provider=gemini' if variant == 'wrong-selector' else 'provider=anthropic',
            select_item,
            httpx2.MockTransport(wire),
            datetime(2500, 1, 1, tzinfo=UTC),
        )
        transport = forbidden_transport

    with installed(service), patch.object(httpx2, 'AsyncHTTPTransport', transport):
        print(asyncio.run(_run_bound_batch(
            '001', root / 'store', admit, BatchControlOptionsV1(),
            waiting=waiting, approving=approving, fault=fault,
        )))
    sys.exit(0)
with installed(Service(root / 'service.sqlite')):
    result = {'submit': submit_batch, 'collect': collect_batch, 'resume': resume_batch, 'cancel': cancel_batch, 'poll': poll_batch}[action]('001', store=root / 'store', _fault=fault)
    print(result.model_dump_json())
""",
            str(root),
            action,
            fault,
        ],
        env=env,
        cwd=root,
        text=True,
        capture_output=True,
        timeout=90,
        check=False,
    )


@pytest.mark.parametrize("capture", ["full", "minimal"])
@pytest.mark.parametrize("death", ["headers", "result"])
def test_hard_death_preserves_diagnostics_and_authority(
    tmp_path: Path, capture: str, death: str
) -> None:
    store = tmp_path / "store"
    service = Service(tmp_path / "service.sqlite")
    if death == "headers":
        prepare_batch(write_case(tmp_path, capture=capture), store=store, run_id="001")
        stopped = child(tmp_path, "submit", "after_anthropic_batch_headers")
    else:
        ready(tmp_path, capture=capture)
        stopped = child(tmp_path, "collect", "after_batch_member_results")
    assert stopped.returncode == 77, stopped.stderr
    diagnosed = records(tmp_path)
    last = diagnosed[-1]
    assert last["phase"] == "headers" and last["http_status"] == 200
    assert last["stage"] == ("create" if death == "headers" else "results_content")
    inspected = child(tmp_path, "status")
    assert inspected.returncode == 0, inspected.stderr
    snapshot = json.loads(inspected.stdout)["batch"]
    assert snapshot["unresolved_operations"] == (1 if death == "headers" else 0)
    assert snapshot["missing_members"] == (2 if death == "headers" else 1)
    recovered = child(tmp_path, "resume")
    assert recovered.returncode == 0, recovered.stderr
    status = get_batch_status("001", store=store)
    assert status.batch.unresolved_operations == (1 if death == "headers" else 0)
    assert status.batch.missing_members == (2 if death == "headers" else 0)
    assert service.events().count(("POST", BATCH_PATH)) == 1
    assert_private(tmp_path)


@pytest.mark.parametrize("capture", ["full", "minimal"])
@pytest.mark.parametrize("receipt_kind", ["create", "member"])
def test_named_receipt_survives_death_before_sql(
    tmp_path: Path,
    capture: str,
    receipt_kind: str,
) -> None:
    store = tmp_path / "store"
    if receipt_kind == "create":
        config = write_case(tmp_path, capture=capture)
        prepare_batch(config, store=store, run_id="001")
        service = Service(tmp_path / "service.sqlite")
        stopped = child(tmp_path, "submit", "after_batch_operation_receipt")
        reference = "operations"
    else:
        service = ready(tmp_path, capture=capture)
        stopped = child(tmp_path, "collect", "after_batch_member_receipt")
        reference = "members"
    assert stopped.returncode == 77, stopped.stderr
    with ReadOnlyRepository(store, preserve_files=True) as repo:
        (path,) = (repo.run_directory("001") / "batch" / reference).glob("*.json")
        proof = json.loads(path.read_bytes())
        assert repo.summary("001").results == 0
        assert not repo.connection.execute(
            "SELECT 1 FROM batch_member_receipts"
        ).fetchone()
        if receipt_kind == "create":
            assert not repo.connection.execute(
                "SELECT 1 FROM batch_facts WHERE kind='operation'"
            ).fetchone()
            assert (proof["remote_id"], proof["created_at"], proof["expires_at"]) == (
                "msgbatch_1",
                "2026-11-01T00:00:00Z",
                "2026-11-02T00:00:00Z",
            )
        else:
            assert proof["source_position"] == 0 and proof["capture"] == capture
            assert bool(proof["retained"]["relative_path"]) == (capture == "full")

    if receipt_kind == "member":
        service.set("interrupt_result_job", 1)
        recovering = child(tmp_path, "resume")
        assert recovering.returncode == 0, recovering.stderr
        with ReadOnlyRepository(store) as repo:
            assert repo.summary("001").results == (2 if capture == "full" else 0)
        service.set("interrupt_result_job", None)

    recovered = child(tmp_path, "resume")
    assert recovered.returncode == 0, recovered.stderr
    assert not json.loads(recovered.stdout)["batch"]["recovery_required"]
    assert service.events().count(("POST", BATCH_PATH)) == 1
    with ReadOnlyRepository(store) as repo:
        assert repo.summary("001").successful_results == 4
        receipts = [
            json.loads(row[0])
            for row in repo.connection.execute(
                "SELECT record_json FROM batch_member_receipts"
            )
        ]
        assert len(receipts) == 2
        assert sum(row["usage"]["input_tokens"] for row in receipts) == 14
        assert sum(row["usage"]["output_tokens"] for row in receipts) == 6
        if receipt_kind == "member":
            assert proof in receipts
    assert_private(tmp_path)


def _bound_fixture(
    service: Service,
    store: Path,
    *,
    waiting: bool,
    workspace: _FixtureWorkspace = "alpha",
    run_id: str = "001",
    options: BatchControlOptionsV1 | None = None,
) -> str:
    with installed(service):
        return asyncio.run(
            run_bound_fixture(
                run_id,
                store,
                service.grant(run_id, workspace),
                options if options is not None else BatchControlOptionsV1(),
                waiting=waiting,
            )
        )


@pytest.mark.parametrize(
    "phase,valid", [("completion", True), ("headers", True), ("headers", False)]
)
def test_create_diagnostic_failure_preserves_only_valid_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str, valid: bool
) -> None:
    store = tmp_path / "store"
    prepare_batch(
        write_case(tmp_path, capture="full", count=1), store=store, run_id="001"
    )
    service = Service(tmp_path / "service.sqlite")
    service.enroll(store, "001", "alpha")
    publish = AnthropicBatchSession.publish_diagnostic
    failure = f"synthetic create {phase} publication failure"
    attempted: list[Path] = []
    metadata = service.metadata

    def invalid_metadata(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return dict(metadata(*args, **kwargs), type="invalid_acknowledgment")

    def fail_diagnostic(
        session: AnthropicBatchSession,
        fields: dict[str, object],
        retained: bytes | None,
    ) -> str:
        if (fields["stage"], fields["phase"]) == ("create", phase):
            identity = fields["intent_id"]
            assert isinstance(identity, str)
            reference = session.store.reference_path(
                session.receipt_reference(identity)
            )
            assert reference.exists() is (phase == "completion")
            attempted.append(reference)
            raise PersistenceError(failure)
        return publish(session, fields, retained)

    with monkeypatch.context() as fault, pytest.raises(PersistenceError, match=failure):
        fault.setattr(AnthropicBatchSession, "publish_diagnostic", fail_diagnostic)
        if not valid:
            fault.setattr(service, "metadata", invalid_metadata)
        _bound_fixture(service, store, waiting=False)
    (receipt_path,) = attempted
    assert receipt_path.exists() is valid
    assert not records(tmp_path, "kind='operation'")
    assert [(row["stage"], row["phase"]) for row in records(tmp_path)] == (
        [("create", "headers")] if phase == "completion" else []
    )
    assert service.events() == [("POST", BATCH_PATH)]
    with ReadOnlyRepository(store, preserve_files=True) as repo:
        assert repo.get_submission("001", receipt_path.stem).certainty == "unknown"
    if not valid:
        assert _bound_fixture(service, store, waiting=True) == "partial"
        with pytest.raises(IntegrityError, match="create requires an unused shard"):
            _bound_fixture(service, store, waiting=False)
        assert service.events() == [("POST", BATCH_PATH)]
        return

    raw = receipt_path.read_bytes()
    receipt = AnthropicBatchCreateReceiptV1.model_validate_json(raw)
    assert receipt.remote_id == "msgbatch_1"
    recovered = child(tmp_path, "bound-wait")
    assert recovered.returncode == 0, recovered.stderr
    assert recovered.stdout.strip() == "ok"
    assert receipt_path.read_bytes() == raw
    assert records(tmp_path, "kind='operation'") == [json.loads(raw)]
    assert records(tmp_path, _SOURCE_CURSORS)[-1]["exhausted"] is True
    job = BATCH_PATH + "/msgbatch_1"
    assert [event for event in service.events() if event[0] != "CLOSE"] == [
        ("POST", BATCH_PATH),
        ("GET", job),
        ("GET", job),
        ("GET", job + "/results"),
        ("GET", job),
    ]


@pytest.mark.parametrize("echo", ["request-id", "receipt", "control-error"])
def test_control_response_withholds_same_response_cookie_echoes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, echo: str
) -> None:
    from httpx2 import Cookies, Request, Response

    config = write_case(tmp_path, capture="full", count=1)
    store = tmp_path / "store"
    prepare_batch(config, store=store, run_id="001")
    service = Service(tmp_path / "service.sqlite")
    cookie = "synthetic-first-cookie-value"
    cookie2 = "synthetic-second-cookie-value"
    request_id = "req_" + cookie
    respond = service.request
    captured: list[bytes] = []
    seen: list[tuple[bool, bool]] = []

    async def cookie_response(request: Request) -> Response:
        response = await respond(request)
        if echo == "control-error" and request.method == "POST":
            return response
        headers = {
            "request-id": request_id,
            "content-type": "application/json",
            "set-cookie": f"first={cookie}; Path=/",
            "set-cookie2": f'second="{cookie2}"; Version=1; Path=/',
        }
        status = 200
        body = response.json()
        await response.aclose()
        if echo == "receipt":
            body["id"] = "msgbatch_" + cookie2
        elif echo == "control-error":
            status = 400
            body = {
                "type": "error",
                "request_id": request_id,
                "error": {"type": "invalid_request_error", "message": cookie2},
            }
        raw = canonical_bytes(body)
        captured.append(raw)
        return Response(status, content=raw, headers=headers)

    extract = Cookies.extract_cookies

    def observe(cookies: Cookies, response: Response) -> None:
        seen.append(
            ("set-cookie" in response.headers, "set-cookie2" in response.headers)
        )
        extract(cookies, response)

    monkeypatch.setattr(service, "request", cookie_response)
    monkeypatch.setattr(Cookies, "extract_cookies", observe)
    with installed(service):
        created = submit_batch("001", store=store)
        if echo == "control-error":
            poll_batch("001", store=store)
    assert created.outcome == ("partial" if echo == "receipt" else "ok")
    assert seen == ([] if echo == "receipt" else [(False, False)])
    header, completion = records(tmp_path)[-2:]
    assert header["request_id"] is None and completion["request_id"] is None
    assert completion["headers_sha256"] == bytes_digest(canonical_bytes(header))
    if echo != "request-id":
        assert completion["disposition"] == "withheld" and completion["body"] is None
        if echo == "receipt":
            assert created.batch.unresolved_operations == 1
            assert not records(tmp_path, "kind='operation'")
        assert_private(tmp_path, extra=tuple(captured))
    assert_private(tmp_path, extra=(cookie.encode(), cookie2.encode()))


@pytest.mark.parametrize("operation", ["collect", "disconnect", "cancel"])
def test_credential_carrier_uses_locked_sdk_and_original_grant(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    operation: str,
) -> None:
    import httpx2

    from judgmentllm import native_batch

    store = tmp_path / "store"
    prepare_batch(write_case(tmp_path, capture="full"), store=store, run_id="001")
    service = Service(tmp_path / "service.sqlite")
    service.enroll(store, "001", "alpha")
    with ReadOnlyRepository(store) as repo:
        manifest = repo.get_manifest("001").artifact.sha256
        batch = repo.run_directory("001") / "batch"
    enrollment = service.enrollment("001", manifest)
    assert enrollment is not None
    workspace, tag = enrollment
    workspace_id = "wrkspc_SyntheticAnthropicAlpha"
    grant = _CredentialGrant(tag, _BOUND_KEY, workspace_id)
    service.set("request_id", "req_" + workspace_id)
    options = BatchControlOptionsV1()
    transports: list[dict[str, object]] = []

    def admit(run_id: str, digest: str) -> _CredentialGrant | None:
        return grant if (run_id, digest) == ("001", manifest) else None

    async def respond(request: httpx2.Request) -> httpx2.Response:
        assert request.url == httpx2.URL(BATCH_ORIGIN + request.url.path)
        assert request.headers.get_list("anthropic-workspace-id") == [workspace_id]
        assert request.headers.get_list("x-stainless-retry-count") == ["0"]
        if request.method == "POST":
            kind = "create" if request.url.path == BATCH_PATH else "cancel"
            with ReadOnlyRepository(store, preserve_files=True) as repo:
                (intent,) = repo.connection.execute(
                    "SELECT record_json FROM batch_operations WHERE kind=?", (kind,)
                )
                assert (
                    BatchOperationIntentV1.model_validate_json(intent[0]).kind == kind
                )
                assert json.loads((batch / "carrier-binding.json").read_bytes()) == {
                    "schema_version": 1,
                    "run_id": "001",
                    "manifest_sha256": manifest,
                    "tag": tag,
                    "carrier": "anthropic-credential",
                }
        response = await service.request(request, grant=("001", workspace, tag))
        if operation == "disconnect":
            await response.aclose()
            raise httpx2.ReadError("synthetic disconnect after accepting create")
        return response

    def transport(**kwargs: object) -> httpx2.MockTransport:
        assert kwargs == {"trust_env": False, "retries": 0}
        transports.append(kwargs)
        return httpx2.MockTransport(respond)

    class BeforeProjection(Exception):
        pass

    def interrupt(stage: str, _identity: str) -> None:
        if stage == "after_batch_operation_receipt":
            raise BeforeProjection

    def run(*, waiting: bool, fault: Callable[[str, str], None] | None = None) -> str:
        return asyncio.run(
            _run_bound_batch("001", store, admit, options, waiting=waiting, fault=fault)
        )

    job = BATCH_PATH + "/msgbatch_1"
    monkeypatch.setattr(httpx2, "AsyncHTTPTransport", transport)
    with installed(service), caplog.at_level(logging.DEBUG):
        if operation == "disconnect":
            assert run(waiting=False) == "partial"
            assert run(waiting=True) == "partial"
            with pytest.raises(IntegrityError, match="create requires an unused shard"):
                run(waiting=False)
            assert service.body()
            assert not list((batch / "operations").glob("*.json"))
            assert service.events() == [("POST", BATCH_PATH)]
            assert len(transports) == 1
        elif operation == "collect":
            grants = iter((grant, _CredentialGrant(tag, _BOUND_KEY, None)))

            def changed_grant(_run_id: str, _digest: str) -> _CredentialGrant:
                return next(grants)

            with pytest.raises(
                IntegrityError, match="binding changed under the run lock"
            ):
                asyncio.run(
                    _run_bound_batch(
                        "001", store, changed_grant, options, waiting=False
                    )
                )
            assert not transports and not service.events()
            with pytest.raises(BeforeProjection):
                run(waiting=False, fault=interrupt)
            (receipt,) = (batch / "operations").glob("*.json")
            raw = receipt.read_bytes()
            with ReadOnlyRepository(store, preserve_files=True) as repo:
                assert not repo.connection.execute(
                    "SELECT 1 FROM batch_facts WHERE kind='operation'"
                ).fetchone()
            different = _CredentialGrant("f" * 32, _BOUND_KEY, workspace_id)

            def different_grant(_run_id: str, _digest: str) -> _CredentialGrant:
                return different

            with pytest.raises(IntegrityError, match="binding differs"):
                asyncio.run(
                    _run_bound_batch(
                        "001", store, different_grant, options, waiting=True
                    )
                )
            assert service.events() == [("POST", BATCH_PATH)]
            forward = AnthropicBatchAdapter._forward  # pyright: ignore[reportPrivateUsage]

            async def duplicate_workspace(
                adapter: AnthropicBatchAdapter,
                http: Any,
                delegate: Any,
                request: httpx2.Request,
            ) -> httpx2.Response:
                calls = adapter._calls.get()  # pyright: ignore[reportPrivateUsage]
                if calls and calls[0].stage == "results_prelude":
                    request.headers = httpx2.Headers(
                        [
                            *request.headers.raw,
                            (b"anthropic-workspace-id", workspace_id.encode()),
                        ]
                    )
                return await forward(adapter, http, delegate, request)

            with (
                patch.object(AnthropicBatchAdapter, "_forward", duplicate_workspace),
                pytest.raises(
                    IntegrityError, match="SDK request differs from the admitted wire"
                ),
            ):
                run(waiting=True)
            assert service.events() == [("POST", BATCH_PATH), ("GET", job)]
            assert run(waiting=True) == "ok"
            assert receipt.read_bytes() == raw
            assert [event for event in service.events() if event[0] != "CLOSE"] == [
                ("POST", BATCH_PATH),
                ("GET", job),
                ("GET", job),
                ("GET", job + "/results"),
                ("GET", job),
            ]
            assert records(tmp_path, _SOURCE_CURSORS)[-1]["exhausted"] is True
        else:
            assert run(waiting=False) == "ok"

            def adapter_for(context: AnthropicBatchContextV1) -> AnthropicBatchAdapter:
                return AnthropicBatchAdapter(context, _credential_grant=grant)

            # Use the existing cancellation session with the same credential carrier.
            with patch.object(native_batch, "_admit_anthropic_fixture", adapter_for):
                result = cancel_batch("001", store=store)
            assert result.batch.cancel_all and result.batch.unresolved_operations == 0
            assert service.events() == [("POST", BATCH_PATH), ("POST", job + "/cancel")]
    assert all(record["request_id"] is None for record in records(tmp_path))
    assert _BOUND_KEY not in caplog.text and workspace_id not in caplog.text
    assert_private(tmp_path, extra=(_BOUND_KEY.encode(), workspace_id.encode()))


@pytest.mark.parametrize(
    "fault", ["duplicate-bearer", "duplicate-version", "routing-header", "error-echo"]
)
def test_synthetic_carrier_guards_hidden_prelude_and_evidence(
    tmp_path: Path,
    fault: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from httpx2 import Headers, Request, Response

    from scripts import anthropic_batch_fixture

    store = tmp_path / "store"
    prepare_batch(
        write_case(tmp_path, capture="full", count=1), store=store, run_id="001"
    )
    service = Service(tmp_path / "service.sqlite")
    service.enroll(store, "001", "alpha")
    service.set("request_id", "req_" + _BOUND_SCOPE)
    echo = canonical_bytes(
        {
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                "message": _BOUND_KEY + _BOUND_SCOPE,
            },
        }
    )
    with caplog.at_level(logging.DEBUG):
        if fault == "error-echo":
            service.set("reject", True)
            monkeypatch.setattr(anthropic_batch_fixture, "REJECTION", echo)
            assert _bound_fixture(service, store, waiting=False) == "partial"
            assert _bound_fixture(service, store, waiting=True) == "partial"
            assert service.events() == [("POST", BATCH_PATH), ("CLOSE", BATCH_PATH)]
            header, completion = records(tmp_path)
            assert header["request_id"] is None
            assert (
                completion["disposition"] == "withheld" and completion["body"] is None
            )
        else:
            assert _bound_fixture(service, store, waiting=False) == "ok"
            original = AnthropicBatchAdapter._forward  # pyright: ignore[reportPrivateUsage]
            rejected = 0

            async def inject(
                adapter: AnthropicBatchAdapter,
                http: Any,
                delegate: Any,
                request: Request,
            ) -> Response:
                nonlocal rejected
                calls = adapter._calls.get()  # pyright: ignore[reportPrivateUsage]
                assert calls
                if calls[0].stage == "results_prelude":
                    rejected += 1
                    extra = {
                        "duplicate-bearer": (
                            b"authorization",
                            ("Bearer " + _BOUND_KEY).encode(),
                        ),
                        "duplicate-version": (b"anthropic-version", b"2026-10-21"),
                        "routing-header": (
                            b"anthropic-workspace-id",
                            _BOUND_SCOPE.encode(),
                        ),
                    }[fault]
                    request.headers = Headers([*request.headers.raw, extra])
                return await original(adapter, http, delegate, request)

            monkeypatch.setattr(AnthropicBatchAdapter, "_forward", inject)
            with pytest.raises(
                IntegrityError, match="SDK request differs from the admitted wire"
            ):
                _bound_fixture(service, store, waiting=True)
            assert rejected == 1
            assert service.events() == [
                ("POST", BATCH_PATH),
                ("GET", BATCH_PATH + "/msgbatch_1"),
            ]
            assert all(record["request_id"] is None for record in records(tmp_path))
    assert _BOUND_KEY not in caplog.text and _BOUND_SCOPE not in caplog.text
    assert_private(tmp_path, extra=(_BOUND_KEY.encode(), _BOUND_SCOPE.encode(), echo))


@pytest.mark.parametrize("capture", ["full", "minimal"])
def test_synthetic_carrier_recovers_only_named_create_under_original_grant(
    tmp_path: Path, capture: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = tmp_path / "store"
    prepare_batch(
        write_case(tmp_path, capture=capture, count=1), store=store, run_id="001"
    )
    service = Service(tmp_path / "service.sqlite")
    service.enroll(store, "001", "alpha")
    other_service = Service(tmp_path / "other-service.sqlite")
    other_service.enroll(store, "001", "alpha")
    stopped = child(tmp_path, "bound-submit", "after_batch_operation_receipt")
    assert stopped.returncode == 77, stopped.stderr
    with ReadOnlyRepository(store, preserve_files=True) as repo:
        batch = repo.run_directory("001") / "batch"
        (path,) = (batch / "operations").glob("*.json")
        named = path.read_bytes()
        bound = (batch / "carrier-binding.json").read_bytes()
        assert not repo.connection.execute(
            "SELECT 1 FROM batch_facts WHERE kind='operation'"
        ).fetchone()
    assert service.events() == [("POST", BATCH_PATH)]
    before = {path: path.read_bytes() for path in store.rglob("*") if path.is_file()}

    calls = 0
    enrollment = service.enrollment

    def deny_second(
        run_id: str, manifest_sha: str
    ) -> tuple[_FixtureWorkspace, str] | None:
        nonlocal calls
        calls += 1
        with ReadOnlyRepository(store, preserve_files=True) as repo:
            assert executor_is_active(repo, run_id) is (calls == 2)
        return enrollment(run_id, manifest_sha) if calls == 1 else None

    with patch(
        "judgmentllm.execution.anthropic_batch.Repository",
        side_effect=AssertionError("denied preflight opened the writer"),
    ):
        with pytest.raises(IntegrityError, match="fixture enrollment differs"):
            _bound_fixture(service, store, waiting=True, workspace="beta")
        with pytest.raises(IntegrityError, match="fixture binding differs"):
            _bound_fixture(other_service, store, waiting=True)
        assert other_service.events() == []
        with (
            patch.object(service, "enrollment", side_effect=deny_second),
            pytest.raises(IntegrityError, match="fixture enrollment differs"),
        ):
            _bound_fixture(service, store, waiting=True)
        assert calls == 2
        assert {path: path.read_bytes() for path in before} == before

        with restore_batch_store(store):
            unsafe_receipt = canonical_bytes(
                dict(json.loads(named), remote_id="msgbatch_" + _BOUND_SCOPE)
            )
            path.write_bytes(unsafe_receipt)

            def screened_digest(raw: bytes) -> str:
                assert raw != unsafe_receipt
                return bytes_digest(raw)

            with (
                patch(
                    "judgmentllm.execution.anthropic_batch.bytes_digest",
                    screened_digest,
                ),
                pytest.raises(
                    BatchEvidenceWithheld,
                    match="unsafe Anthropic Batch fixture evidence",
                ),
            ):
                _bound_fixture(service, store, waiting=True)

        with restore_batch_store(store, damaged_name="extra-shard-store"):
            with closing(sqlite3.connect(store / "registry.sqlite3")) as db, db:
                db.execute(
                    "INSERT INTO batches(run_id,batch_uid,provider,mode,membership_sha256,created_at) "
                    "SELECT run_id,'extra-shard',provider,mode,membership_sha256,created_at "
                    "FROM batches WHERE run_id='001'"
                )
            with pytest.raises(
                IntegrityError, match="requires exactly one sealed shard"
            ):
                _bound_fixture(service, store, waiting=True)
    assert service.events() == [("POST", BATCH_PATH)]
    assert {path: path.read_bytes() for path in before} == before

    original = AnthropicBatchSession.accept_receipt
    projected: list[bytes] = []

    def observe(
        session: AnthropicBatchSession,
        intent: BatchOperationIntentV1,
        receipt: BatchOperationReceiptV1,
    ) -> None:
        assert executor_is_active(session.repository, "001") is True
        projected.append(canonical_bytes(receipt))
        original(session, intent, receipt)

    monkeypatch.setattr(AnthropicBatchSession, "accept_receipt", observe)
    assert _bound_fixture(service, store, waiting=True) == "ok"
    settled = service.events()
    assert _bound_fixture(service, store, waiting=True) == "ok"
    assert service.events() == settled
    assert projected == [named]
    assert (
        path.read_bytes() == named
        and (batch / "carrier-binding.json").read_bytes() == bound
    )
    job = BATCH_PATH + "/msgbatch_1"
    assert [event for event in settled if event[0] in ("POST", "GET")] == [
        ("POST", BATCH_PATH),
        ("GET", job),
        ("GET", job),
        ("GET", job + "/results"),
        ("GET", job),
    ]
    with ReadOnlyRepository(store) as repo:
        assert repo.summary("001").successful_results == 2
        (receipt,) = member_receipts(repo)
        assert (receipt.usage.input_tokens, receipt.usage.output_tokens) == (7, 3)
    assert records(tmp_path, _SOURCE_CURSORS)[-1]["exhausted"] is True
    assert_private(tmp_path, extra=(_BOUND_KEY.encode(), _BOUND_SCOPE.encode()))


def test_synthetic_carrier_refuses_named_job_owned_by_another_grant(
    tmp_path: Path,
) -> None:
    store = tmp_path / "store"
    config = write_case(tmp_path, capture="full", count=1)
    service = Service(tmp_path / "service.sqlite")
    for run_id in ("001", "002"):
        prepare_batch(config, store=store, run_id=run_id)
        service.enroll(store, run_id, "alpha")
    assert _bound_fixture(service, store, waiting=False) == "ok"
    service.set("duplicate_create_id", 1)
    assert _bound_fixture(service, store, waiting=False, run_id="002") == "ok"
    job = BATCH_PATH + "/msgbatch_1"
    assert (
        _bound_fixture(
            service,
            store,
            waiting=True,
            run_id="002",
            options=BatchControlOptionsV1(max_polls=1),
        )
        == "partial"
    )
    assert service.events() == [
        ("POST", BATCH_PATH),
        ("POST", BATCH_PATH),
        ("GET", job),
    ]
    with ReadOnlyRepository(store) as repo:
        assert repo.summary("002").results == 0
        header = repo.connection.execute(
            "SELECT json_extract(record_json, '$.http_status') FROM batch_facts "
            "WHERE run_id='002' AND json_extract(record_json, '$.stage')='poll' "
            "AND json_extract(record_json, '$.phase')='headers'"
        ).fetchall()
        assert [row[0] for row in header] == [404]
    assert _bound_fixture(service, store, waiting=True) == "ok"
    assert service.events().count(("GET", job + "/results")) == 1


def _prepare_native_study_fixture(tmp_path: Path, model: str, capture: str) -> Path:
    config = write_case(tmp_path, capture=capture, count=3)
    spec = json.loads(config.read_bytes())
    spec["model"] = model
    spec["prompt"] = {
        "structured_output": "native",
        "native_mechanism": "anthropic.messages.output_config.format",
        "output_order": "together",
    }
    config.write_bytes(canonical_bytes(spec))
    store = tmp_path / "store"
    store.mkdir(mode=0o700)
    prepare_batch(config, store=store, run_id="001")
    return store


@pytest.mark.parametrize(
    ("model", "capture"),
    [("claude-haiku-5-5", "full"), ("claude-sonnet-5-5", "minimal")],
)
def test_native_study_models_recover_with_original_credential_and_no_workspace_header(
    tmp_path: Path, model: str, capture: str
) -> None:
    store = _prepare_native_study_fixture(tmp_path, model, capture)
    service = Service(tmp_path / "service.sqlite")
    service.enroll(store, "001", "alpha")
    Service(tmp_path / "other-service.sqlite").enroll(store, "001", "alpha")

    interrupted = child(tmp_path, "credential-submit", "after_batch_operation_receipt")
    assert interrupted.returncode == 77, interrupted.stderr
    assert service.events() == [("POST", BATCH_PATH)]
    requests = json.loads(service.body())["requests"]
    assert len(requests) == 3
    for request in requests:
        params = request["params"]
        assert params["model"] == model
        assert params["output_config"]["format"]["type"] == "json_schema"
        assert not {"temperature", "top_p", "thinking"}.intersection(params)
    with ReadOnlyRepository(store, preserve_files=True) as repo:
        batch = repo.run_directory("001") / "batch"
        (receipt,) = (batch / "operations").glob("*.json")
        binding = batch / "carrier-binding.json"
        assert not repo.connection.execute(
            "SELECT 1 FROM batch_facts WHERE kind='operation'"
        ).fetchone()
    named, bound = receipt.read_bytes(), binding.read_bytes()
    assert json.loads(named)["remote_id"] == "msgbatch_1"
    assert json.loads(bound)["carrier"] == "anthropic-credential"

    wrong = child(tmp_path, "credential-wait-other")
    assert wrong.returncode == 1 and "binding differs" in wrong.stderr
    assert service.events() == [("POST", BATCH_PATH)]
    rejected = json.dumps({"private": _BOUND_KEY})
    service.set("wire_overrides", {"1": rejected})
    collected = child(tmp_path, "credential-wait")
    assert collected.returncode == 0 and collected.stdout.strip() == "partial", (
        collected.stdout,
        collected.stderr,
    )
    job = BATCH_PATH + "/msgbatch_1"
    events = service.events()
    assert [event for event in events if event[0] in ("POST", "GET")] == [
        ("POST", BATCH_PATH),
        ("GET", job),
        ("GET", job),
        ("GET", job + "/results"),
        ("GET", job),
    ]
    replay = child(tmp_path, "credential-wait")
    assert replay.returncode == 0 and replay.stdout.strip() == "partial", replay.stderr
    assert service.events() == events
    assert receipt.read_bytes() == named and binding.read_bytes() == bound
    assert len(records(tmp_path, "kind='withheld'")) == 1
    cursor = records(tmp_path, _SOURCE_CURSORS)[-1]
    assert cursor["exhausted"] is True and cursor["position"] == 3
    assert get_batch_status("001", store=store).batch.missing_members == 1
    expected = {requests[0]["custom_id"], requests[2]["custom_id"]}
    with ReadOnlyRepository(store) as repo:
        members = member_receipts(repo)
        assert {member.member_key for member in members} == expected
        for member in members:
            assert (member.usage.input_tokens, member.usage.output_tokens) == (7, 3)
        results = tuple(repo.iter_results("001"))
        assert len(results) == 4
        item_ids: set[str] = set()
        for result in results:
            assert isinstance(result, RubricResult)
            assert result.model == model and result.status == "complete"
            item_ids.add(result.item_id)
        assert item_ids == {"001", "003"}
    assert_private(tmp_path, extra=(_BOUND_KEY.encode(), rejected.encode()))


@pytest.mark.skipif(sys.platform != "linux", reason="private Linux study store")
@pytest.mark.parametrize(
    "model,capture,workspace",
    [
        ("claude-haiku-5-5", "full", None),
        ("claude-sonnet-5-5", "minimal", "wrkspc_SyntheticStudy"),
    ],
)
def test_sealed_study_batch_approval_recovers_original_create(
    tmp_path: Path, model: str, capture: str, workspace: str | None
) -> None:
    store = _prepare_native_study_fixture(tmp_path, model, capture)
    service = Service(tmp_path / "service.sqlite")
    service.enroll(store, "001", "alpha")
    if workspace is not None:
        service.set("study_workspace", workspace)

    def denies(action: str, diagnostic: str) -> None:
        before = {p: p.read_bytes() for p in store.rglob("*") if p.is_file()}
        events = service.events()
        denied = child(tmp_path, action)
        assert denied.returncode == 1 and diagnostic in denied.stderr, denied.stderr
        assert "unexpected study resolver call" not in denied.stderr
        assert service.events() == events
        assert {p: p.read_bytes() for p in store.rglob("*") if p.is_file()} == before

    denies("study-submit:unexpected-lookup", "requires its original sealed approval")
    for variant in ("wrong-seal", "wrong-selector"):
        denies(
            "study-approve:" + variant,
            "requires the exact sealed study route and selector",
        )
    denies("study-approve:unsupported-routing", "credential routing or item differs")
    approved = child(tmp_path, "study-approve")
    assert approved.returncode == 0 and approved.stdout.strip() == "ok", approved.stderr
    assert not service.events()
    denies("study-approve:unexpected-lookup", "requires an unused carrier")
    denies("study-submit:wrong-key", "credential differs from its approval")
    with ReadOnlyRepository(store, preserve_files=True) as repo:
        batch = repo.run_directory("001") / "batch"
        assert not repo.connection.execute("SELECT 1 FROM batch_operations").fetchone()
    approval = (batch / "anthropic-study-approval.json").read_bytes()
    carrier = (batch / "carrier-binding.json").read_bytes()
    approval_record = json.loads(approval)
    assert approval_record["operation"] == "submit"
    assert approval_record["selector"] == "provider=anthropic"
    assert json.loads(carrier)["tag"] == bytes_digest(approval)
    assert not list((batch / "operations").glob("*.json"))
    uncommitted = batch / "carrier-binding.unavailable"
    (batch / "carrier-binding.json").rename(uncommitted)
    denies("study-submit:unexpected-lookup", "approval has no committed carrier")
    uncommitted.rename(batch / "carrier-binding.json")

    interrupted = child(tmp_path, "study-submit", "after_batch_operation_receipt")
    assert interrupted.returncode == 77, interrupted.stderr
    (receipt,) = (batch / "operations").glob("*.json")
    named = receipt.read_bytes()
    assert json.loads(named)["remote_id"] == "msgbatch_1"
    assert service.events() == [("POST", BATCH_PATH)]
    assert not records(tmp_path, "kind='operation'")
    proof = batch / "anthropic-study-create.json"
    proof_bytes = proof.read_bytes()
    with ReadOnlyRepository(store, preserve_files=True) as repo:
        ((intent_sha, intent_raw),) = repo.connection.execute(
            "SELECT intent_sha256,record_json FROM batch_operations WHERE kind='create'"
        )
        assert intent_sha == bytes_digest(intent_raw.encode())
        assert json.loads(named)["intent_sha256"] == intent_sha
        assert json.loads(proof_bytes) == {
            "schema_version": 1,
            "carrier_sha256": bytes_digest(carrier),
            "intent_sha256": intent_sha,
            "receipt_sha256": bytes_digest(named),
        }
        artifacts = ArtifactStore(repo.run_directory("001"), create=False)
        assert (
            artifacts.read(repo.get_artifact("001", bytes_digest(proof_bytes)))
            == proof_bytes
        )
    unavailable = proof.with_suffix(".unavailable")
    proof.rename(unavailable)
    denies("study-wait:unexpected-lookup", "receipt lacks its committed create binding")
    unavailable.rename(proof)
    for variant, diagnostic in (
        ("wrong-key", "credential differs from its approval"),
        ("wrong-item", "credential routing or item differs"),
        (
            "wrong-workspace",
            "credential differs from its approval"
            if workspace
            else "credential routing or item differs",
        ),
    ):
        denies("study-wait:" + variant, diagnostic)
    denies("study-submit:unexpected-lookup", "create requires an unused shard")

    requests = json.loads(service.body())["requests"]
    for request in requests:
        params = request["params"]
        assert set(params) == {
            "model",
            "messages",
            "output_config",
            "service_tier",
            "stream",
            "max_tokens",
        }
        assert params["model"] == model and params["max_tokens"] == 4096
        assert params["service_tier"] == "standard_only" and params["stream"] is False
        assert params["output_config"]["format"]["type"] == "json_schema"
    recovered = child(tmp_path, "study-wait")
    assert recovered.returncode == 0 and recovered.stdout.strip() == "ok", (
        recovered.stderr
    )
    job = BATCH_PATH + "/msgbatch_1"
    events = service.events()
    assert [event for event in events if event[0] in ("POST", "GET")] == [
        ("POST", BATCH_PATH),
        ("GET", job),
        ("GET", job),
        ("GET", job + "/results"),
        ("GET", job),
    ]
    replay = child(tmp_path, "study-wait")
    assert replay.returncode == 0 and replay.stdout.strip() == "ok", replay.stderr
    assert service.events() == events
    assert (batch / "anthropic-study-approval.json").read_bytes() == approval
    assert (batch / "carrier-binding.json").read_bytes() == carrier
    assert receipt.read_bytes() == named
    assert proof.read_bytes() == proof_bytes
    with ReadOnlyRepository(store) as repo:
        members = member_receipts(repo)
        assert {member.member_key for member in members} == {
            req["custom_id"] for req in requests
        }
        assert [
            (member.usage.input_tokens, member.usage.output_tokens)
            for member in members
        ] == [(7, 3)] * 3
    unavailable = receipt.with_suffix(".unavailable")
    receipt.rename(unavailable)
    denies("study-wait:unexpected-lookup", "projection lacks its original receipt")
    unavailable.rename(receipt)
    report = export_batch_provenance("001", store=store)
    manifest_path = Path(report.manifest_path)
    export_store = ArtifactStore(manifest_path.parents[2], create=False)
    for exported in [
        manifest_path.read_bytes(),
        *(export_store.read(file.artifact) for file in report.manifest.files),
    ]:
        assert approval_record["key_mac"].encode() not in exported
        assert approval_record["nonce"].encode() not in exported
    extra = (_BOUND_KEY.encode(),) + ((workspace.encode(),) if workspace else ())
    assert_private(tmp_path, extra=extra)


@pytest.mark.skipif(sys.platform != "linux", reason="private Linux study store")
@pytest.mark.parametrize("fault", ["after_batch_intent", "lost_ack"])
def test_sealed_study_batch_uncertainty_cannot_resubmit(
    tmp_path: Path, fault: str
) -> None:
    store = _prepare_native_study_fixture(tmp_path, "claude-haiku-5-5", "full")
    service = Service(tmp_path / "service.sqlite")
    service.enroll(store, "001", "alpha")
    approved = child(tmp_path, "study-approve")
    assert approved.returncode == 0 and approved.stdout.strip() == "ok", approved.stderr
    submitted = child(tmp_path, "study-submit", fault)
    if fault == "lost_ack":
        assert submitted.returncode == 0 and submitted.stdout.strip() == "partial", (
            submitted.stderr
        )
        assert service.events() == [("POST", BATCH_PATH)]
    else:
        assert submitted.returncode == 77, submitted.stderr
        assert not service.events()
    events = service.events()
    before = {p: p.read_bytes() for p in store.rglob("*") if p.is_file()}
    partial = child(tmp_path, "study-wait:unexpected-lookup")
    assert partial.returncode == 0 and partial.stdout.strip() == "partial", (
        partial.stderr
    )
    rejected = child(tmp_path, "study-submit:unexpected-lookup")
    assert (
        rejected.returncode == 1
        and "create requires an unused shard" in rejected.stderr
    )
    assert "unexpected study resolver call" not in (partial.stderr + rejected.stderr)
    assert service.events() == events
    assert {p: p.read_bytes() for p in store.rglob("*") if p.is_file()} == before
    status = get_batch_status("001", store=store)
    assert status.batch.accepted_jobs == 0 and status.batch.unresolved_operations == 1


@pytest.mark.skipif(sys.platform != "linux", reason="private Linux study store")
@pytest.mark.parametrize("interruption", ["unregistered_carrier", "stopped"])
def test_sealed_study_batch_local_denial_never_resolves(
    tmp_path: Path, interruption: str
) -> None:
    store = _prepare_native_study_fixture(tmp_path, "claude-haiku-5-5", "full")
    service = Service(tmp_path / "service.sqlite")
    service.enroll(store, "001", "alpha")
    if interruption == "unregistered_carrier":
        approved = child(
            tmp_path, "study-approve", "after_anthropic_study_carrier_reference"
        )
        assert approved.returncode == 77, approved.stderr
        with ReadOnlyRepository(store, preserve_files=True) as repo:
            carrier = (
                repo.run_directory("001") / "batch/carrier-binding.json"
            ).read_bytes()
            with pytest.raises(NotFoundError):
                repo.get_artifact("001", bytes_digest(carrier))
    else:
        approved = child(tmp_path, "study-approve")
        assert approved.returncode == 0 and approved.stdout.strip() == "ok", (
            approved.stderr
        )
        stop_batch("001", store=store)
    before = {p: p.read_bytes() for p in store.rglob("*") if p.is_file()}
    denied = child(tmp_path, "study-submit:unexpected-lookup")
    if interruption == "unregistered_carrier":
        assert (
            denied.returncode == 1
            and "approval has no committed carrier" in denied.stderr
        )
    else:
        assert denied.returncode == 0 and denied.stdout.strip() == "partial", (
            denied.stderr
        )
    assert "unexpected study resolver call" not in denied.stderr
    assert not service.events()
    assert {p: p.read_bytes() for p in store.rglob("*") if p.is_file()} == before


def test_synthetic_carrier_refuses_create_when_only_named_receipt_remains(
    tmp_path: Path,
) -> None:
    store = tmp_path / "store"
    prepare_batch(
        write_case(tmp_path, capture="minimal", count=1), store=store, run_id="001"
    )
    service = Service(tmp_path / "service.sqlite")
    service.enroll(store, "001", "alpha")
    registry = store / "registry.sqlite3"
    backup = tmp_path / "before-create.sqlite"
    with (
        closing(sqlite3.connect(registry)) as live,
        closing(sqlite3.connect(backup)) as unused,
    ):
        live.backup(unused)
    assert _bound_fixture(service, store, waiting=False) == "ok"
    with (
        closing(sqlite3.connect(registry)) as live,
        closing(sqlite3.connect(backup)) as unused,
    ):
        unused.backup(live)

    with ReadOnlyRepository(store, preserve_files=True) as repo:
        assert not repo.connection.execute("SELECT 1 FROM batch_operations").fetchone()
        batch = repo.run_directory("001") / "batch"
        (receipt_path,) = (batch / "operations").glob("*.json")
        receipt = AnthropicBatchCreateReceiptV1.model_validate_json(
            receipt_path.read_bytes()
        )
        assert receipt.outcome == "accepted" and receipt.remote_id == "msgbatch_1"
    before = {path: path.read_bytes() for path in store.rglob("*") if path.is_file()}
    with (
        patch("judgmentllm.execution.anthropic_batch.Repository") as writer,
        pytest.raises(IntegrityError, match="create already has a named receipt"),
    ):
        _bound_fixture(service, store, waiting=False)
    writer.assert_not_called()
    assert {path: path.read_bytes() for path in before} == before
    assert service.events() == [("POST", BATCH_PATH)]


def test_synthetic_carrier_clean_eof_keeps_missing_members_partial(
    tmp_path: Path,
) -> None:
    store = tmp_path / "store"
    prepare_batch(
        write_case(tmp_path, capture="minimal", count=2), store=store, run_id="001"
    )
    service = Service(tmp_path / "service.sqlite")
    service.enroll(store, "001", "alpha")
    service.set("missing", True)
    assert _bound_fixture(service, store, waiting=False) == "ok"
    assert _bound_fixture(service, store, waiting=True) == "partial"
    cursor = records(tmp_path, _SOURCE_CURSORS)[-1]
    assert cursor["position"] == 1 and cursor["exhausted"]
    detail = get_batch_status("001", store=store).batch
    assert detail.recovery_required and detail.missing_members == 1
    service = Service(service.path)
    events = service.events()
    assert _bound_fixture(service, store, waiting=True) == "partial"
    assert service.events() == events
    with ReadOnlyRepository(store) as repo:
        (receipt,) = member_receipts(repo)
        assert (receipt.usage.input_tokens, receipt.usage.output_tokens) == (7, 3)


@pytest.mark.parametrize(
    ("waiting", "cancel"),
    [
        pytest.param(True, False, id="wait-close-fails"),
        pytest.param(True, True, id="wait-cancelled"),
        pytest.param(False, True, id="create-cancelled"),
    ],
)
def test_synthetic_carrier_attempts_every_cleanup_and_preserves_cancellation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, waiting: bool, cancel: bool
) -> None:
    store = tmp_path / "store"
    prepare_batch(
        write_case(tmp_path, capture="full", count=1), store=store, run_id="001"
    )
    service = Service(tmp_path / "service.sqlite")
    service.enroll(store, "001", "alpha")
    if waiting:
        assert _bound_fixture(service, store, waiting=False) == "ok"

    calls: list[str] = []
    owner_repository: Repository | None = None
    original_adapter = AnthropicBatchAdapter.aclose
    original_prepared = PreparedRun.close
    original_owner = Repository.clear_owner
    original_repository = Repository.close

    def close_sources(prepared: PreparedRun) -> None:
        calls.append("sources")
        original_prepared(prepared)
        raise OSError("synthetic source cleanup failed")

    def clear_owner(repository: Repository, run_id: str, token: str) -> None:
        nonlocal owner_repository
        owner_repository = repository
        calls.append("ownership")
        original_owner(repository, run_id, token)
        raise OSError("synthetic ownership cleanup failed")

    def close_repository(repository: Repository) -> None:
        if repository is owner_repository:
            calls.append("repository")
        original_repository(repository)

    async def run() -> None:
        closing_adapter, release = asyncio.Event(), asyncio.Event()
        loop = asyncio.get_running_loop()
        started = loop.time()
        close_entered: float | None = None
        close_returned: float | None = None

        async def close_adapter(adapter: AnthropicBatchAdapter) -> None:
            nonlocal close_entered, close_returned
            calls.append("adapter")
            close_entered = loop.time() - started
            await original_adapter(adapter)
            close_returned = loop.time() - started
            closing_adapter.set()
            if cancel:
                await release.wait()
            raise OSError("synthetic adapter cleanup failed")

        monkeypatch.setattr(AnthropicBatchAdapter, "aclose", close_adapter)
        invocation = run_bound_fixture(
            "001",
            store,
            service.grant("001", "alpha"),
            BatchControlOptionsV1(),
            waiting=waiting,
        )
        if not cancel:
            with pytest.raises(OSError, match="synthetic ownership cleanup failed"):
                await invocation
            return
        task = asyncio.create_task(invocation)
        close_waiter = asyncio.create_task(closing_adapter.wait())
        try:
            done, _ = await asyncio.wait(
                (close_waiter, task), timeout=5, return_when=asyncio.FIRST_COMPLETED
            )
            if task in done or close_waiter not in done:
                phase = (
                    f"close hook entered={close_entered!r}, "
                    f"real close returned={close_returned!r} (seconds since start)"
                )
                if task in done:
                    try:
                        outcome = task.result()
                    except (Exception, asyncio.CancelledError) as error:
                        error.add_note(f"Carrier finished before cancellation. {phase}")
                        raise
                    pytest.fail(
                        f"Carrier returned {outcome!r} before cancellation. {phase}"
                    )
                pytest.fail(
                    f"Carrier still pending at the five-second deadline. {phase}"
                )
            assert task.cancel("caller cancelled the synthetic carrier")
            await asyncio.sleep(0)
            assert not task.done()
            with ReadOnlyRepository(store, preserve_files=True) as repo:
                assert executor_is_active(repo, "001") is True
            release.set()
            with pytest.raises(
                asyncio.CancelledError, match="caller cancelled the synthetic carrier"
            ):
                await task
        finally:
            release.set()
            for pending in (close_waiter, task):
                if not pending.done():
                    pending.cancel()
            await asyncio.gather(close_waiter, task, return_exceptions=True)

    monkeypatch.setattr(PreparedRun, "close", close_sources)
    monkeypatch.setattr(Repository, "clear_owner", clear_owner)
    monkeypatch.setattr(Repository, "close", close_repository)
    with installed(service):
        asyncio.run(run())
    assert calls == ["adapter", "sources", "ownership", "repository"]
    with ReadOnlyRepository(store) as repo:
        assert executor_is_active(repo, "001") is False
        assert repo.get_owner("001") is None


def test_synthetic_carrier_rejects_index_ordinal_drift_before_writer(
    tmp_path: Path,
) -> None:
    store = tmp_path / "store"
    prepare_batch(
        write_case(tmp_path, capture="minimal", count=1), store=store, run_id="001"
    )
    service = Service(tmp_path / "service.sqlite")
    service.enroll(store, "001", "alpha")
    stopped = child(tmp_path, "bound-submit", "after_batch_operation_receipt")
    assert stopped.returncode == 77, stopped.stderr
    assert service.events() == [("POST", BATCH_PATH)]

    corrupt_row(
        store,
        "batch_preparations",
        "UPDATE batch_preparations SET ordinal=1 WHERE run_id=? AND ordinal=0",
        ("001",),
    )
    before = {path: path.read_bytes() for path in store.rglob("*") if path.is_file()}
    with (
        patch("judgmentllm.execution.anthropic_batch.Repository") as writer,
        patch.object(Repository, "set_owner") as publish_owner,
        patch.object(AnthropicBatchSession, "accept_receipt") as project,
        pytest.raises(IntegrityError, match="shard index differs from its receipt"),
    ):
        _bound_fixture(service, store, waiting=True)
    writer.assert_not_called()
    publish_owner.assert_not_called()
    project.assert_not_called()
    assert {
        path: path.read_bytes() for path in store.rglob("*") if path.is_file()
    } == before
    assert service.events() == [("POST", BATCH_PATH)]


def test_pending_member_receipt_withholds_misbound_replay_artifact(
    tmp_path: Path,
) -> None:
    class MemberCut(BaseException):
        pass

    service = ready(tmp_path, capture="full")
    store = tmp_path / "store"
    requests = json.loads(service.body())["requests"]
    first, second = service.result_rows(1, requests, canceled=False)
    (create,) = records(tmp_path, "kind='operation'")

    def cut(stage: str, identity: str) -> None:
        if stage == "after_batch_member_receipt" and identity == second["custom_id"]:
            raise MemberCut

    with installed(service), pytest.raises(MemberCut):
        collect_batch("001", store=store, _fault=cut)

    (cursor,) = records(tmp_path, _SOURCE_CURSORS)
    assert cursor["position"] == 1 and not cursor.get("exhausted", False)
    with ReadOnlyRepository(store) as repo:
        run_dir = repo.run_directory("001")
        artifacts = ArtifactStore(run_dir, create=False)
        (committed,) = member_receipts(repo)
        prefix = list(repo.iter_results("001"))
        (member_record,) = repo.connection.execute(
            "SELECT record_json FROM batch_prepared_members WHERE run_id=? AND member_key=?",
            ("001", second["custom_id"]),
        ).fetchone()
        member = BatchMemberV1.model_validate_json(member_record)
        assert repo.get_artifact("001", member.prompt.sha256) == member.prompt
        assert member.prompt.relative_path is not None
        with pytest.raises(json.JSONDecodeError):
            json.loads(artifacts.read(member.prompt))
    assert committed.member_key == first["custom_id"] and committed.source_position == 0
    assert len(prefix) == 2 and all(row.status == "complete" for row in prefix)
    assert (committed.usage.input_tokens, committed.usage.output_tokens) == (7, 3)
    reference = run_dir / "batch" / "members" / f"{member.member_key}.json"
    original = reference.read_bytes()
    pending = AnthropicBatchMemberReceiptV1.model_validate_json(original)
    assert pending.member_key == second["custom_id"] and pending.source_position == 1
    assert pending.identity.attempt_id == member.attempt_id
    assert pending.identity.submission_id == create["instance_id"]
    assert pending.source_id == cursor["source_id"]
    assert pending.retained.sha256 != member.prompt.sha256
    changed = pending.model_copy(update={"retained": member.prompt})
    events = service.events()
    admission_where = "entity_id LIKE 'anthropic-admission:%'"
    admitted = records(tmp_path, admission_where)
    assert not records(tmp_path, "kind='withheld'")

    with restore_batch_store(store):
        replacement = artifacts.put(canonical_bytes(changed), "application/json")
        artifacts.publish_reference(replacement, "damaged-reference.json").replace(
            reference
        )
        with installed(Service(service.path)):
            partial = resume_batch(
                "001", store=store, options=BatchControlOptionsV1(max_io_steps=128)
            )
        assert partial.outcome == "partial" and partial.batch.missing_members == 1
        assert partial.collection is not None and partial.collection.selection_pending
        assert partial.collection.codes == ("collection_budget_unfit",)
        assert service.events() == events + [("GET", BATCH_PATH + "/msgbatch_1")]
        assert records(tmp_path, admission_where) == admitted
        assert records(tmp_path, _SOURCE_CURSORS) == [cursor]
        assert records(tmp_path, "kind='operation'") == [create]
        with ReadOnlyRepository(store) as repo:
            ((entity, raw),) = repo.connection.execute(
                "SELECT entity_id,record_json FROM batch_facts WHERE run_id=? AND kind='withheld'",
                ("001",),
            ).fetchall()
            assert entity == f"{pending.source_id}:1"
            assert json.loads(raw)["code"] == "unsafe_evidence"
            assert member_receipts(repo) == [committed]
            assert list(repo.iter_results("001")) == prefix
            assert (
                repo.connection.execute("SELECT count(*) FROM observations").fetchone()[
                    0
                ]
                == 1
            )

    assert reference.read_bytes() == original
    with installed(Service(service.path)):
        recovered = resume_batch("001", store=store)
    assert recovered.outcome == "ok" and not recovered.batch.recovery_required
    exhausted = records(tmp_path, _SOURCE_CURSORS)[-1]
    assert exhausted["position"] == 2 and exhausted["exhausted"]
    with ReadOnlyRepository(store) as repo:
        assert {receipt.member_key: receipt for receipt in member_receipts(repo)} == {
            committed.member_key: committed,
            pending.member_key: pending,
        }
        assert (pending.usage.input_tokens, pending.usage.output_tokens) == (7, 3)
        assert list(repo.iter_results("001"))[: len(prefix)] == prefix
        assert repo.summary("001").successful_results == 4
        assert (
            repo.connection.execute("SELECT count(*) FROM observations").fetchone()[0]
            == 2
        )
    assert [event for event in service.events() if event[0] == "POST"] == [
        ("POST", BATCH_PATH)
    ]


def test_pending_refusal_receipt_withholds_noncanonical_replay(tmp_path: Path) -> None:
    class MemberCut(BaseException):
        pass

    store = tmp_path / "store"
    service = ready(tmp_path, capture="full")
    requests = json.loads(service.body())["requests"]
    first, refused = service.result_rows(1, requests, canceled=False)
    refused["result"]["message"]["stop_reason"] = "refusal"
    service.set("last_wire_row", canonical_bytes(refused).decode())

    def cut(stage: str, identity: str) -> None:
        if stage == "after_batch_member_receipt" and identity == refused["custom_id"]:
            raise MemberCut

    with installed(service), pytest.raises(MemberCut):
        collect_batch("001", store=store, _fault=cut)

    (cursor,) = records(tmp_path, _SOURCE_CURSORS)
    assert cursor["position"] == 1 and not cursor.get("exhausted", False)
    with ReadOnlyRepository(store) as repo:
        artifacts = ArtifactStore(repo.run_directory("001"), create=False)
        (committed,) = member_receipts(repo)
        assert committed.member_key == first["custom_id"]
        prefix = list(repo.iter_results("001"))
        assert [row.status for row in prefix] == ["complete", "complete"]
        reference = artifacts.reference_path(
            f"batch/members/{refused['custom_id']}.json"
        )
        original = reference.read_bytes()
        pending = AnthropicBatchMemberReceiptV1.model_validate_json(original)
        assert (pending.kind, pending.disposition) == ("refusal", "redacted")
        assert pending.original is None and pending.capture == "full"
        assert pending.source_id == cursor["source_id"] and pending.source_position == 1
        assert not repo.get_results_for_attempt("001", pending.identity.attempt_id)
        derivative = artifacts.read(pending.retained)
    screened = ScreenedAnthropicBatchRowV1.model_validate_json(derivative)
    assert screened.kind == "refusal" and canonical_bytes(screened) == derivative
    noncanonical = derivative + b" \n"
    assert ScreenedAnthropicBatchRowV1.model_validate_json(noncanonical) == screened

    events = service.events()
    assert not records(tmp_path, "kind='withheld'")
    with restore_batch_store(store):
        retained = artifacts.put(noncanonical, "application/json")
        with Repository(store) as repo:
            repo.register_artifact("001", retained)
        changed = pending.model_copy(update={"retained": retained})
        replacement = artifacts.put(canonical_bytes(changed), "application/json")
        artifacts.publish_reference(replacement, "damaged-reference.json").replace(
            reference
        )
        with installed(Service(service.path)):
            partial = resume_batch(
                "001", store=store, options=BatchControlOptionsV1(max_io_steps=128)
            )
        assert partial.outcome == "partial" and partial.batch.missing_members == 1
        assert partial.collection is not None
        assert partial.collection.codes == ("collection_budget_unfit",)
        assert service.events() == events + [("GET", BATCH_PATH + "/msgbatch_1")]
        assert records(tmp_path, _SOURCE_CURSORS) == [cursor]
        with ReadOnlyRepository(store) as repo:
            ((entity, raw),) = repo.connection.execute(
                "SELECT entity_id,record_json FROM batch_facts "
                "WHERE run_id=? AND kind='withheld'",
                ("001",),
            ).fetchall()
            assert entity == f"{pending.source_id}:1"
            assert json.loads(raw)["code"] == "unsafe_evidence"
            assert member_receipts(repo) == [committed]
            assert list(repo.iter_results("001")) == prefix

    assert reference.read_bytes() == original
    with installed(Service(service.path)):
        recovered = resume_batch("001", store=store)
    assert recovered.outcome == "ok" and not recovered.batch.recovery_required
    exhausted = records(tmp_path, _SOURCE_CURSORS)[-1]
    assert exhausted["position"] == 2 and exhausted["exhausted"]
    with ReadOnlyRepository(store) as repo:
        receipts = member_receipts(repo)
        assert {receipt.member_key: receipt for receipt in receipts} == {
            committed.member_key: committed,
            pending.member_key: pending,
        }
        assert sum(receipt.usage.input_tokens or 0 for receipt in receipts) == 14
        assert sum(receipt.usage.output_tokens or 0 for receipt in receipts) == 6
        assert (
            repo.connection.execute("SELECT count(*) FROM observations").fetchone()[0]
            == 2
        )
        assert list(repo.iter_results("001"))[: len(prefix)] == prefix
        assert [
            row.status
            for row in repo.get_results_for_attempt("001", pending.identity.attempt_id)
        ] == ["refused", "refused"]
    assert [event for event in service.events() if event[0] == "POST"] == [
        ("POST", BATCH_PATH)
    ]


@pytest.mark.parametrize(
    "stop_reason, kind, provider_outcome, result_status",
    [
        pytest.param("refusal", "refusal", "refusal", "refused", id="refusal"),
        pytest.param(
            "max_tokens", "provider_error", "output_limit", "errored", id="max-tokens"
        ),
    ],
)
def test_typed_text_batch_outcome_survives_receipt_replay(
    tmp_path: Path,
    stop_reason: str,
    kind: str,
    provider_outcome: str,
    result_status: str,
) -> None:
    store = tmp_path / "store"
    service = ready(tmp_path, capture="full")
    requests = json.loads(service.body())["requests"]
    affected, sibling = service.result_rows(1, requests, canceled=False)
    assert affected["result"]["type"] == sibling["result"]["type"] == "succeeded"
    affected["result"]["message"]["stop_reason"] = stop_reason
    service.set("first_wire_row", canonical_bytes(affected).decode())

    stopped = child(tmp_path, "collect", "after_batch_member_receipt")
    assert stopped.returncode == 77, stopped.stderr
    with ReadOnlyRepository(store, preserve_files=True) as repo:
        run_dir = repo.run_directory("001")
        (reference,) = (run_dir / "batch" / "members").glob("*.json")
        pending = AnthropicBatchMemberReceiptV1.model_validate_json(
            reference.read_bytes()
        )
        assert pending.member_key == affected["custom_id"]
        assert pending.source_position == 0
        assert pending.provider_result == "succeeded"
        assert pending.kind == kind
        assert pending.usage.provider_outcome == provider_outcome
        assert pending.disposition == "redacted" and pending.original is None
        artifacts = ArtifactStore(run_dir, create=False)
        derivative = json.loads(artifacts.read(pending.retained))
        assert derivative["record_type"] == "screened_anthropic_batch_row_v1"
        assert repo.summary("001").results == 0
        assert not repo.connection.execute(
            "SELECT 1 FROM batch_member_receipts"
        ).fetchone()

    service.set("interrupt_result_job", 1)
    with installed(service):
        partial = resume_batch("001", store=store)
    assert partial.outcome == "partial" and partial.batch.missing_members == 1
    with ReadOnlyRepository(store) as repo:
        recovered = repo.get_results_for_attempt("001", pending.identity.attempt_id)
        assert [result.status for result in recovered] == [result_status, result_status]
        (row,) = repo.connection.execute(
            "SELECT record_json FROM batch_member_receipts"
        ).fetchall()
        assert AnthropicBatchMemberReceiptV1.model_validate_json(row[0]) == pending

    service.set("interrupt_result_job", None)
    with installed(service):
        finished = resume_batch("001", store=store)
    assert finished.outcome == "ok" and not finished.batch.recovery_required
    with ReadOnlyRepository(store) as repo:
        receipts = [
            AnthropicBatchMemberReceiptV1.model_validate_json(row[0])
            for row in repo.connection.execute(
                "SELECT record_json FROM batch_member_receipts"
            )
        ]
        assert len(receipts) == 2
        by_member = {receipt.member_key: receipt for receipt in receipts}
        assert by_member[affected["custom_id"]] == pending
        accepted = by_member[sibling["custom_id"]]
        assert (accepted.provider_result, accepted.kind) == ("succeeded", "response")
        assert (
            repo.get_results_for_attempt("001", pending.identity.attempt_id)
            == recovered
        )
        successful = repo.get_results_for_attempt("001", accepted.identity.attempt_id)
        assert [result.status for result in successful] == ["complete", "complete"]
        assert repo.summary("001").results == 4
        assert (
            repo.connection.execute("SELECT count(*) FROM observations").fetchone()[0]
            == 2
        )
        assert sum(receipt.usage.input_tokens or 0 for receipt in receipts) == 14
        assert sum(receipt.usage.output_tokens or 0 for receipt in receipts) == 6
    assert service.events().count(("POST", BATCH_PATH)) == 1


@pytest.mark.parametrize("field", ["created_at", "expires_at"])
def test_first_status_cannot_rebind_create_timestamps(
    tmp_path: Path, field: str
) -> None:
    store = tmp_path / "store"
    prepare_batch(write_case(tmp_path, capture="minimal"), store=store, run_id="001")
    service = Service(tmp_path / "service.sqlite")
    with installed(service):
        assert submit_batch("001", store=store).outcome == "ok"
        service.set("time_drift", field)
        assert poll_batch("001", store=store).outcome == "error"
        assert collect_batch("001", store=store).outcome == "error"
    assert not records(tmp_path, "entity_id LIKE 'anthropic-ready:%'")
    assert (
        records(tmp_path, "entity_id LIKE 'anthropic-admission:%'")[-1]["code"]
        == "source_conflict"
    )
    assert not any(
        path.endswith("/results")
        for method, path in service.events()
        if method == "GET"
    )
    assert service.events().count(("POST", BATCH_PATH)) == 1


def test_restart_rejects_moving_a_receipt_ahead_of_the_cursor(tmp_path: Path) -> None:
    service = ready(tmp_path, capture="minimal")
    stopped = child(tmp_path, "collect", "after_batch_member_results")
    assert stopped.returncode == 77, stopped.stderr
    assert not records(
        tmp_path, "kind='cursor' AND json_extract(record_json,'$.position') IS NOT NULL"
    )
    service.set("swap", True)
    with installed(service):
        result = collect_batch("001", store=tmp_path / "store")
    assert result.outcome == "error" and result.batch.missing_members == 1
    assert result.collection is not None and result.collection.codes == (
        "source_conflict",
    )
    assert service.events().count(("POST", BATCH_PATH)) == 1
    with ReadOnlyRepository(tmp_path / "store") as repo:
        assert (
            repo.connection.execute(
                "SELECT count(*) FROM batch_member_receipts"
            ).fetchone()[0]
            == 1
        )


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        pytest.param(
            "ready-object",
            "Anthropic Batch ready projection differs",
            id="ready-object",
        ),
        pytest.param(
            "ready-source",
            "Anthropic Batch ready source differs from the accepted job",
            id="ready-source",
        ),
        pytest.param(
            "create-job",
            "Anthropic Batch job differs from the accepted create",
            id="create-job",
        ),
        pytest.param(
            "cursor-source",
            "Anthropic Batch cursor differs from its source",
            id="cursor-source",
        ),
        pytest.param(
            "member-source",
            "Anthropic Batch member receipt differs from its source",
            id="member-source",
        ),
        pytest.param(
            "receipt-frontier",
            "Anthropic Batch receipt is outside its cursor frontier",
            id="receipt-frontier",
        ),
    ],
)
def test_collection_rejects_damaged_durable_binding(
    tmp_path: Path, fault: str, message: str
) -> None:
    service = ready(tmp_path)
    store = tmp_path / "store"
    with installed(service):
        partial = collect_batch(
            "001", store=store, options=BatchControlOptionsV1(max_result_rows=1)
        )
    assert partial.outcome == "partial" and partial.batch.missing_members == 1
    assert partial.batch.accepted_jobs == 1
    (cursor_record,) = records(tmp_path, _SOURCE_CURSORS)
    cursor = BatchCursorV1.model_validate(cursor_record)
    assert cursor.position == 1 and not cursor.exhausted
    (ready_record,) = records(tmp_path, "entity_id LIKE 'anthropic-ready:%'")
    projection = AnthropicBatchReadyV1.model_validate(ready_record)
    (create_record,) = records(tmp_path, "kind='operation'")
    create = AnthropicBatchCreateReceiptV1.model_validate(create_record)
    assert projection.source_id == cursor.source_id
    assert projection.status.submission_id == cursor.submission_id == create.instance_id
    assert projection.receipt_sha256 == bytes_digest(canonical_bytes(create))
    assert projection.receipt_sha256 != cursor.source_id

    with ReadOnlyRepository(store) as repo:
        (committed,) = member_receipts(repo)
        prefix = list(repo.iter_results("001"))
        run_dir = repo.run_directory("001")
    assert len(prefix) == 2 and all(row.status == "complete" for row in prefix)
    assert committed.source_id == cursor.source_id and committed.source_position == 0
    assert (committed.usage.input_tokens, committed.usage.output_tokens) == (7, 3)
    receipt_path = run_dir / "batch" / "members" / f"{committed.member_key}.json"
    original_receipt = canonical_bytes(committed)
    assert receipt_path.read_bytes() == original_receipt
    events, diagnostics = service.events(), records(tmp_path)

    with restore_batch_store(store):
        if fault in ("member-source", "receipt-frontier"):
            update = (
                {"source_id": projection.receipt_sha256}
                if fault == "member-source"
                else {"source_position": cursor.position + 1}
            )
            damaged = canonical_bytes(committed.model_copy(update=update))
            artifacts = ArtifactStore(run_dir, create=False)
            artifacts.put(damaged, "application/json")
            # Replace only the name, leaving its old content-addressed object intact.
            replacement = tmp_path / "member-replacement.json"
            replacement.write_bytes(damaged)
            replacement.replace(receipt_path)
        else:
            ready_entity = "anthropic-ready:" + create.instance_id
            with Repository(store) as repo, ExecutorOwnership(repo, "001") as owner:
                assert owner.owner is not None
                token = owner.owner.token
                if fault == "ready-object":
                    raw = canonical_bytes(projection)
                    assert bytes_digest(raw) != projection.receipt_sha256
                    with repo.execution_transaction("001", token):
                        repo.connection.execute(
                            "INSERT INTO batch_facts(run_id,kind,entity_id,receipt_sha256,record_json) "
                            "VALUES ('001','cursor',?,?,?)",
                            (ready_entity, projection.receipt_sha256, raw.decode()),
                        )
                elif fault == "ready-source":
                    changed = projection.model_copy(
                        update={"source_id": projection.receipt_sha256}
                    )
                    fact(repo, "001", token, "cursor", ready_entity, changed)
                elif fault == "create-job":
                    assert create.remote_id == "msgbatch_1"
                    changed_create = create.model_copy(
                        update={"remote_id": "msgbatch_other"}
                    )
                    fact(
                        repo,
                        "001",
                        token,
                        "operation",
                        create.instance_id,
                        changed_create,
                    )
                else:
                    assert fault == "cursor-source"
                    changed_cursor = cursor.model_copy(
                        update={"source_id": projection.receipt_sha256}
                    )
                    fact(repo, "001", token, "cursor", cursor.source_id, changed_cursor)

        with (
            installed(Service(service.path)),
            pytest.raises(
                LifecycleError,
                match="^durable run integrity or storage operation failed$",
            ) as raised,
        ):
            resume_batch("001", store=store)
        assert isinstance(raised.value.__context__, IntegrityError)
        assert raised.value.__context__.args == (message,)
        assert service.events() == events and records(tmp_path) == diagnostics
        cursors = records(tmp_path, _SOURCE_CURSORS)
        assert cursors[0] == cursor_record and len(cursors) == 1 + (
            fault == "cursor-source"
        )
        assert not any(row.get("exhausted") for row in cursors)
        with ReadOnlyRepository(store) as repo:
            assert member_receipts(repo) == [committed]
            assert list(repo.iter_results("001")) == prefix
            identity = repo.get_artifact("001", bytes_digest(original_receipt))
            assert (
                ArtifactStore(run_dir, create=False).read(identity) == original_receipt
            )
            assert (
                repo.connection.execute("SELECT count(*) FROM observations").fetchone()[
                    0
                ]
                == 1
            )

    assert receipt_path.read_bytes() == original_receipt
    assert records(tmp_path, _SOURCE_CURSORS) == [cursor_record]
    with installed(Service(service.path)):
        recovered = resume_batch("001", store=store)
    assert recovered.outcome == "ok" and not recovered.batch.recovery_required
    assert recovered.batch.accepted_jobs == 1 and recovered.batch.missing_members == 0
    exhausted = records(tmp_path, _SOURCE_CURSORS)[-1]
    assert exhausted["position"] == 2 and exhausted["exhausted"]
    with ReadOnlyRepository(store) as repo:
        receipts = member_receipts(repo)
        assert committed in receipts
        assert [
            (row.usage.input_tokens, row.usage.output_tokens) for row in receipts
        ] == [
            (7, 3),
            (7, 3),
        ]
        assert list(repo.iter_results("001"))[: len(prefix)] == prefix
        assert repo.summary("001").successful_results == 4
        assert (
            repo.connection.execute("SELECT count(*) FROM observations").fetchone()[0]
            == 2
        )
    assert [event for event in service.events() if event[0] == "POST"] == [
        ("POST", BATCH_PATH)
    ]


def test_explicit_retry_seals_one_selected_task_in_a_new_direct_create(
    tmp_path: Path,
) -> None:
    config = write_case(tmp_path, capture="minimal")
    store = tmp_path / "store"
    service = Service(tmp_path / "service.sqlite")
    service.set("first_result", "errored")
    prepare_batch(config, store=store, run_id="001")
    with installed(service):
        assert resume_batch("001", store=store).outcome == "ok"
    with ReadOnlyRepository(store) as repo:
        parents = list(repo.iter_results("001"))
        failed = next(row for row in parents if row.status == "errored")
    retry = RetrySelection(task_ids=(failed.task_id,), operation_id="retry-01")
    service.set("traits_2", [failed.trait_id])
    with installed(service):
        assert resume_batch("001", store=store, retry=retry).outcome == "ok"
        assert resume_batch("001", store=store, retry=retry).outcome == "ok"
    assert service.events().count(("POST", BATCH_PATH)) == 2
    original = json.loads(service.body())["requests"]
    (child_request,) = json.loads(service.body(2))["requests"]
    assert child_request["custom_id"] not in {r["custom_id"] for r in original}
    assert child_request["params"]["service_tier"] == "standard_only"
    with ReadOnlyRepository(store) as repo:
        results = list(repo.iter_results("001"))
        assert results[: len(parents)] == parents
        (retried,) = results[len(parents) :]
        assert retried.status == "complete" and retried.task_id == failed.task_id
        assert (
            retried.request_uid == failed.request_uid
            and retried.attempt_id != failed.attempt_id
        )


def test_retry_recovery_rejects_changed_child_wire_commitment(tmp_path: Path) -> None:
    class RetryCut(BaseException):
        pass

    config = write_case(tmp_path, capture="minimal")
    store = tmp_path / "store"
    service = Service(tmp_path / "service.sqlite")
    service.set("first_result", "errored")
    prepare_batch(config, store=store, run_id="001")
    with installed(service):
        assert resume_batch("001", store=store).outcome == "ok"
    with ReadOnlyRepository(store) as repo:
        parents = list(repo.iter_results("001"))
        prior_receipts = member_receipts(repo)
        failed = next(row for row in parents if row.status == "errored")
        parent = repo.get_attempt("001", failed.attempt_id)
    assert isinstance(failed, RubricResult)
    assert len(parents) == 4 and len(prior_receipts) == 2
    retry = RetrySelection(
        task_ids=(failed.task_id,), operation_id="retry-wire-binding"
    )
    service.set("traits_2", [failed.trait_id])

    def cut(stage: str, identity: str) -> None:
        if stage == "after_batch_retry_attempt":
            assert identity == retry.operation_id
            raise RetryCut

    before = service.events()
    with installed(service), pytest.raises(RetryCut):
        resume_batch("001", store=store, retry=retry, _fault=cut)
    with ReadOnlyRepository(store) as repo:
        child_attempt = repo.get_attempt_for_request(
            "001", failed.request_uid, attempt_number=2
        )
        assert (
            child_attempt is not None
            and child_attempt.authorization_id == retry.operation_id
        )
        assert repo.attempt_task_ids("001", child_attempt.attempt_id) == retry.task_ids
        assert not repo.connection.execute(
            "SELECT 1 FROM batch_prepared_members WHERE attempt_id=?",
            (child_attempt.attempt_id,),
        ).fetchone()
    assert child_attempt.payload_sha256 != parent.payload_sha256
    assert service.events() == before
    child_id = child_attempt.attempt_id

    def replace_payload(digest: str) -> None:
        # Model a damaged projection using another registered artifact and restore its trigger.
        with Repository(store) as repo, repo.transaction():
            assert repo.get_artifact("001", digest).sha256 == digest
            (trigger,) = repo.connection.execute(
                "SELECT sql FROM sqlite_master WHERE type='trigger' AND name='attempts_identity'"
            ).fetchone()
            repo.connection.execute("DROP TRIGGER attempts_identity")
            assert (
                repo.connection.execute(
                    "UPDATE attempts SET payload_sha256=? WHERE run_id=? AND attempt_id=?",
                    (digest, "001", child_id),
                ).rowcount
                == 1
            )
            repo.connection.execute(trigger)

    replace_payload(parent.payload_sha256)
    with (
        installed(Service(service.path)),
        pytest.raises(
            LifecycleError, match="^durable run integrity or storage operation failed$"
        ) as raised,
    ):
        resume_batch("001", store=store)
    assert isinstance(raised.value.__context__, IntegrityError)
    assert raised.value.__context__.args == ("existing Batch retry wire differs",)
    assert service.events() == before
    with ReadOnlyRepository(store) as repo:
        assert list(repo.iter_results("001")) == parents
        assert member_receipts(repo) == prior_receipts
        assert not repo.connection.execute(
            "SELECT 1 FROM batch_prepared_members WHERE attempt_id=?", (child_id,)
        ).fetchone()

    replace_payload(child_attempt.payload_sha256)
    with installed(Service(service.path)):
        recovered = resume_batch("001", store=store)
        assert recovered.outcome == "ok" and not recovered.batch.recovery_required
        assert resume_batch("001", store=store, retry=retry).outcome == "ok"
    with ReadOnlyRepository(store) as repo:
        final = list(repo.iter_results("001"))
        assert final[:-1] == parents
        retried = final[-1]
        assert isinstance(retried, RubricResult)
        assert (retried.task_id, retried.attempt_id, retried.primary_score) == (
            failed.task_id,
            child_id,
            2,
        )
        receipts = member_receipts(repo)
        assert len(receipts) == 3 and all(
            receipt in receipts for receipt in prior_receipts
        )
        (child_receipt,) = [
            receipt for receipt in receipts if receipt.identity.attempt_id == child_id
        ]
        assert (
            child_receipt.usage.input_tokens,
            child_receipt.usage.output_tokens,
        ) == (7, 3)
    assert [event for event in service.events() if event[0] == "POST"] == [
        ("POST", BATCH_PATH)
    ] * 2


def test_second_shard_cannot_accept_an_already_bound_job(tmp_path: Path) -> None:
    service = ready(tmp_path, capture="minimal")
    store = tmp_path / "store"
    with installed(service):
        assert collect_batch("001", store=store).outcome == "ok"
        with ReadOnlyRepository(store) as repo:
            parent = next(repo.iter_results("001"))
        service.set("duplicate_create_id", 1)
        retry = RetrySelection(
            task_ids=(parent.task_id,),
            operation_id="retry-duplicate",
            allow_completed=True,
        )
        report = resume_batch("001", store=store, retry=retry)
        assert report.outcome == "partial"
        assert report.batch.accepted_jobs == report.batch.unresolved_operations == 1
    restarted = child(tmp_path, "resume")
    assert restarted.returncode == 0, restarted.stderr
    assert json.loads(restarted.stdout)["batch"]["unresolved_operations"] == 1
    assert service.events().count(("POST", BATCH_PATH)) == 2
    with ReadOnlyRepository(store) as repo:
        assert (
            len(
                list(
                    (repo.run_directory("001") / "batch" / "operations").glob("*.json")
                )
            )
            == 1
        )
        assert [
            row[0]
            for row in repo.connection.execute(
                "SELECT remote_id FROM submissions WHERE certainty='accepted'"
            )
        ] == ["msgbatch_1"]
        assert repo.summary("001").successful_results == 4


def test_ready_rotation_picks_another_shard_after_a_stall_and_restart(
    tmp_path: Path,
) -> None:
    service = ready(tmp_path, capture="minimal")
    store = tmp_path / "store"
    with installed(service):
        assert collect_batch("001", store=store).outcome == "ok"
        with ReadOnlyRepository(store) as repo:
            parents = [row for row in repo.iter_results("001") if row.trait_id == "01"]
        service.set("status", "in_progress")
        for ordinal, row in enumerate(parents, start=2):
            service.set(f"traits_{ordinal}", ["01"])
            retry = RetrySelection(
                task_ids=(row.task_id,),
                operation_id=f"retry-{ordinal}",
                allow_completed=True,
            )
            assert (
                resume_batch("001", store=store, retry=retry).batch.accepted_jobs
                == ordinal
            )
        service.set("status", "ended")
        assert poll_batch("001", store=store).outcome == "ok"

        service.set("stall_result_job", 2)
        until_stall = collect_batch(
            "001", store=store, options=BatchControlOptionsV1(deadline_seconds=1.5)
        )
        assert (
            until_stall.outcome == "partial" and until_stall.batch.missing_members == 2
        )
    resumed = child(tmp_path, "resume")
    assert resumed.returncode == 0, resumed.stderr
    assert json.loads(resumed.stdout)["batch"]["missing_members"] == 1
    service.set("stall_result_job", None)
    with installed(service):
        assert not collect_batch("001", store=store).batch.recovery_required
    assert [
        path
        for method, path in service.events()
        if method == "GET" and path.endswith("/results")
    ] == [f"{BATCH_PATH}/msgbatch_{ordinal}/results" for ordinal in (1, 2, 3, 2)]
    assert service.events().count(("POST", BATCH_PATH)) == 3


@pytest.mark.serial
def test_accepted_projection_paginates_and_rewinds_after_reopen(tmp_path: Path) -> None:
    service = ready(tmp_path, capture="minimal", count=129)
    store = tmp_path / "store"
    with installed(service):
        first = collect_batch("001", store=store)
        assert first.outcome == "partial" and first.batch.missing_members == 1
        parent = collect_batch("001", store=store)
    assert parent.outcome == "ok" and not parent.batch.recovery_required

    parent_cursors = records(tmp_path, _SOURCE_CURSORS)
    assert parent_cursors[-1]["position"] == 129 and parent_cursors[-1]["exhausted"]
    ready_where = "kind='cursor' AND entity_id LIKE 'anthropic-ready:%'"
    (parent_ready,) = records(tmp_path, ready_where)
    with ReadOnlyRepository(store) as repo:
        parent_results = list(repo.iter_results("001"))
        parent_receipts = member_receipts(repo)
        terminal_dir = repo.run_directory("001") / "batch" / "anthropic-terminal"
        seal = repo.get_manifest("001").artifact.sha256
    assert len(parent_results) == 258 and len(parent_receipts) == 129
    assert all(row.status == "complete" for row in parent_results)
    parents = [row for row in parent_results if row.trait_id == "01"]
    assert len(parents) == len({row.request_uid for row in parents}) == 129

    spec = load_run_spec(tmp_path / "config.json")

    async def prepare_children() -> None:
        adapter = AnthropicBatchAdapter(batch_context(spec))
        budget = InvocationBudget(BatchControlOptionsV1())
        with AnthropicBatchSession("001", store, adapter, budget) as session:
            session.open_sources(spec, use_frozen_snapshot=False)
            for ordinal, row in enumerate(parents, start=1):
                budget.remaining()
                prepare_batch_retry(
                    session,
                    RetrySelection(
                        task_ids=(row.task_id,),
                        operation_id=f"projection-retry-{ordinal:03}",
                        allow_completed=True,
                    ),
                )
            budget.remaining()

    before = service.events()
    with installed(service):
        asyncio.run(prepare_children())
        assert service.events() == before
        # Populate a full projection page without tying the test to the default
        # submission deadline for 129 durable creates.
        submitted = submit_batch(
            "001", store=store, options=BatchControlOptionsV1(deadline_seconds=120)
        )
    assert submitted.outcome == "ok"
    assert submitted.batch.jobs == submitted.batch.accepted_jobs == 130
    assert submitted.batch.missing_members == 129
    assert submitted.batch.unresolved_operations == 0
    after_submit = service.events()
    assert after_submit == before + [("POST", BATCH_PATH)] * 129
    assert after_submit.count(("POST", BATCH_PATH)) == 130

    with ReadOnlyRepository(store) as repo:
        parent_row, *eligible = [
            tuple(row)
            for row in repo.connection.execute(
                "SELECT rowid,submission_id,batch_uid,remote_id FROM submissions "
                "WHERE run_id=? AND certainty='accepted' AND batch_uid IS NOT NULL "
                "ORDER BY rowid",
                ("001",),
            )
        ]
    _, parent_id, _, parent_job = parent_row
    assert parent_id == parent_ready["status"]["submission_id"]
    assert parent_job == "msgbatch_1"
    assert len(eligible) == 129
    _, late_id, late_shard, late_job = eligible[0]
    assert late_job == "msgbatch_2"
    assert records(tmp_path, ready_where) == [parent_ready]
    parent_name = f"{parent_id}.json"
    assert {path.name for path in terminal_dir.glob("*.json")} == {parent_name}
    create_facts = records(tmp_path, "kind='operation'")
    creates = [
        AnthropicBatchCreateReceiptV1.model_validate(row) for row in create_facts
    ]
    assert [(receipt.instance_id, receipt.remote_id) for receipt in creates] == [
        (row[1], row[3]) for row in (parent_row, *eligible)
    ]
    assert len({receipt.remote_id for receipt in creates}) == 130

    projection_where = "kind='cursor' AND entity_id='anthropic-projection'"
    assert not records(tmp_path, projection_where)
    with installed(Service(service.path)):
        waiting = collect_batch("001", store=store)
    assert waiting.outcome == "partial" and waiting.batch.missing_members == 129
    assert waiting.collection is not None and waiting.collection.selection_pending
    advance = AnthropicBatchSelectionV1(sequence=1, after=eligible[127][0])
    assert records(tmp_path, projection_where) == [advance.model_dump()]
    assert eligible[128][0] > advance.after
    assert service.events() == after_submit

    service.set("traits_2", ["01"])
    stopped = child(tmp_path, "poll", "after_anthropic_terminal_receipt")
    assert stopped.returncode == 77, stopped.stderr
    late_path = f"{BATCH_PATH}/{late_job}"
    after_poll = service.events()
    assert after_poll == after_submit + [
        ("GET", f"{BATCH_PATH}/{parent_job}"),
        ("GET", late_path),
    ]
    assert records(tmp_path, projection_where) == [advance.model_dump()]
    assert records(tmp_path, ready_where) == [parent_ready]
    late_name = f"{late_id}.json"
    assert {path.name for path in terminal_dir.glob("*.json")} == {
        parent_name,
        late_name,
    }
    with ReadOnlyRepository(store, preserve_files=True) as repo:
        late = read_reference(
            repo, "001", f"batch/anthropic-terminal/{late_name}", AnthropicBatchReadyV1
        )
    assert late is not None
    accepted = creates[1]
    assert (late.shard_id, late.manifest_sha256) == (late_shard, seal)
    assert late.receipt_sha256 == bytes_digest(canonical_bytes(accepted))
    assert late.source_id == batch_source_id(seal, late_shard, late_id)
    assert (late.status.submission_id, late.status.remote_id) == (late_id, late_job)
    assert (late.status.created_at, late.status.expires_at) == (
        accepted.created_at,
        accepted.expires_at,
    )
    assert late.status.provider_state == "ended" and late.status.counts.succeeded == 1
    assert late.status.results_url == f"{BATCH_ORIGIN}{late_path}/results"

    # Collect in the coverage process, with a fresh session after the child exits.
    with installed(Service(service.path)):
        recovered = collect_batch("001", store=store)
    assert recovered.outcome == "partial" and recovered.batch.missing_members == 128
    assert recovered.batch.accepted_jobs == 130
    assert recovered.batch.unresolved_operations == 0
    assert (
        recovered.collection is not None and not recovered.collection.selection_pending
    )
    assert service.events() == after_poll + [
        ("GET", late_path),
        ("GET", late_path + "/results"),
        ("CLOSE", "/results"),
        ("GET", late_path),
    ]
    assert records(tmp_path, "kind='operation'") == create_facts
    assert records(tmp_path, ready_where) == [
        parent_ready,
        late.model_dump(mode="json"),
    ]

    rewind = AnthropicBatchSelectionV1(sequence=2, after=0)
    with ReadOnlyRepository(store) as repo:
        late_entity = f"anthropic-ready:{late_id}"
        projected = [
            tuple(row)
            for row in repo.connection.execute(
                "SELECT entity_id,record_json FROM batch_facts WHERE run_id=? AND "
                "((kind='cursor' AND entity_id IN ('anthropic-projection',?)) "
                "OR (kind='status' AND entity_id=?)) ORDER BY fact_seq",
                ("001", late_entity, late_id),
            )
        ]
        assert projected == [
            ("anthropic-projection", canonical_bytes(advance).decode()),
            ("anthropic-projection", canonical_bytes(rewind).decode()),
            (late_id, canonical_bytes(late.status).decode()),
            (late_entity, canonical_bytes(late).decode()),
        ]
        results = list(repo.iter_results("001"))
        assert results[: len(parent_results)] == parent_results
        (new_result,) = results[len(parent_results) :]
        assert isinstance(new_result, RubricResult)
        assert (
            new_result.task_id == parents[0].task_id and new_result.status == "complete"
        )
        assert (new_result.category_label, new_result.primary_score) == ("middle", 2)
        receipts = member_receipts(repo)
        assert [
            r for r in receipts if r.identity.submission_id == parent_id
        ] == parent_receipts
        (receipt,) = [r for r in receipts if r.identity.submission_id != parent_id]
        assert receipt.identity.submission_id == late_id
        assert receipt.identity.attempt_id == new_result.attempt_id
        assert receipt.source_id == late.source_id and receipt.source_position == 0
        assert (receipt.usage.input_tokens, receipt.usage.output_tokens) == (7, 3)
        assert dict(
            repo.connection.execute(
                "SELECT submission_id,count(*) FROM observations WHERE run_id=? "
                "GROUP BY submission_id",
                ("001",),
            )
        ) == {parent_id: 129, late_id: 1}
    cursors = records(tmp_path, _SOURCE_CURSORS)
    assert cursors[: len(parent_cursors)] == parent_cursors
    assert [
        (row["source_id"], row["position"], row.get("exhausted", False))
        for row in cursors[len(parent_cursors) :]
    ] == [(late.source_id, 1, False), (late.source_id, 1, True)]


def test_named_audit_reopen_verifies_retained_diagnostic_body(tmp_path: Path) -> None:
    ready(tmp_path)
    store = tmp_path / "store"
    audit = export_batch_provenance("001", store=store)
    stored = next(r["body"] for r in records(tmp_path) if r["body"])
    run_dir = Path(audit.manifest_path).parents[2]
    (run_dir / stored["relative_path"]).write_bytes(b"damaged synthetic body")
    with pytest.raises(LifecycleError, match="durable run integrity"):
        export_batch_provenance("001", store=store, bundle_id=audit.manifest.bundle_id)


def test_audit_v3_codecs_require_integer_versions(tmp_path: Path) -> None:
    config = write_case(tmp_path, capture="minimal")
    store = tmp_path / "store"
    prepare_batch(config, store=store, run_id="001")
    audit = export_batch_provenance("001", store=store)
    assert isinstance(audit, BatchAuditReportV3)
    for document in (audit, audit.manifest):
        model = type(document)
        raw = canonical_bytes(document)
        assert model.model_validate_json(raw) == document
        payload = json.loads(raw) | {"schema_version": 3.0}
        with pytest.raises(ValidationError, match="Invalid evidence record"):
            model.model_validate_json(canonical_bytes(payload))


def test_audit_rejects_conflicting_http_header_proof(tmp_path: Path) -> None:
    service = ready(tmp_path)
    store = tmp_path / "store"
    with installed(service):
        assert collect_batch("001", store=store).outcome == "ok"
    original = export_batch_provenance("001", store=store)
    path = Path(original.manifest_path)
    manifest_bytes = path.read_bytes()
    artifacts = ArtifactStore(path.parents[2], create=False)
    files = original.manifest.files
    before = tuple(artifacts.read(file.artifact) for file in files)

    header, completion = (
        row for row in records(tmp_path) if row["stage"] == "results_prelude"
    )
    assert (header["phase"], completion["phase"]) == ("headers", "completion")
    assert header["call_id"] == completion["call_id"]
    assert header["request_id"] == completion["request_id"] == "req_fixture"
    conflicting = AnthropicBatchHTTPDiagnosticV1.model_validate(
        header | {"request_id": "req_conflicting"}
    )
    entity = "anthropic-http:" + conflicting.call_id
    with Repository(store) as repo, ExecutorOwnership(repo, "001") as owner:
        assert owner.owner is not None
        token = owner.owner.token
        digest = fact(repo, "001", token, "status", entity, conflicting)
        linked = AnthropicBatchHTTPDiagnosticV1.model_validate(
            completion | {"headers_sha256": digest}
        )
        fact(repo, "001", token, "status", entity, linked)

    with pytest.raises(
        LifecycleError, match="^durable run integrity or storage operation failed$"
    ) as error:
        export_batch_provenance("001", store=store)
    assert isinstance(error.value.__context__, IntegrityError)
    assert error.value.__context__.args == (
        "Anthropic Batch HTTP diagnostic headers differ",
    )
    assert set(path.parent.glob("*.json")) == {path}
    assert path.read_bytes() == manifest_bytes
    assert (
        export_batch_provenance(
            "001", store=store, bundle_id=original.manifest.bundle_id
        )
        == original
    )
    assert tuple(artifacts.read(file.artifact) for file in files) == before
    assert_private(tmp_path)


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        pytest.param(
            "job_id", "Anthropic Batch HTTP diagnostic job differs", id="wrong-job"
        ),
        pytest.param(
            "source_id",
            "Anthropic Batch HTTP diagnostic source differs",
            id="wrong-source",
        ),
        pytest.param(
            "headers_sha256",
            "Anthropic Batch HTTP diagnostic lacks its headers",
            id="missing-header-proof",
        ),
    ],
)
def test_audit_rejects_semantically_misbound_http_diagnostics(
    tmp_path: Path, fault: str, message: str
) -> None:
    service = ready(tmp_path)
    store = tmp_path / "store"
    service.set("request_id", "req_" + SECRET)
    with installed(service):
        assert collect_batch("001", store=store).outcome == "ok"
    original = export_batch_provenance("001", store=store)
    path = Path(original.manifest_path)
    artifacts = ArtifactStore(path.parents[2], create=False)
    files = original.manifest.files
    before = tuple(artifacts.read(file.artifact) for file in files)

    evidence = records(tmp_path)
    payload = next(
        row
        for row in evidence
        if row["stage"] == "results_prelude" and row["phase"] == "completion"
    ).copy()
    if fault == "job_id":
        payload[fault] = "msgbatch_other"
    elif fault == "source_id":
        payload[fault] = bytes_digest(b"unrelated synthetic Batch source")
    else:
        # The digest authenticates a real header from a different physical call.
        content_header = next(
            row
            for row in evidence
            if row["stage"] == "results_content" and row["phase"] == "headers"
        )
        payload[fault] = bytes_digest(canonical_bytes(content_header))
    diagnostic = AnthropicBatchHTTPDiagnosticV1.model_validate(payload)
    with Repository(store) as repo, ExecutorOwnership(repo, "001") as owner:
        assert owner.owner is not None
        fact(
            repo,
            "001",
            owner.owner.token,
            "status",
            "anthropic-http:" + diagnostic.call_id,
            diagnostic,
        )

    with pytest.raises(
        LifecycleError, match="^durable run integrity or storage operation failed$"
    ) as error:
        export_batch_provenance("001", store=store)
    assert isinstance(error.value.__context__, IntegrityError)
    assert error.value.__context__.args == (message,)
    assert set(path.parent.glob("*.json")) == {path}
    assert (
        export_batch_provenance(
            "001", store=store, bundle_id=original.manifest.bundle_id
        )
        == original
    )
    assert tuple(artifacts.read(file.artifact) for file in files) == before
    assert_private(tmp_path)


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        pytest.param(
            "receipt",
            "Anthropic Batch audit receipt differs from its intent",
            id="receipt-intent",
        ),
        pytest.param(
            "orphan",
            "Anthropic Batch operation fact lacks its intent",
            id="orphan-operation",
        ),
        pytest.param(
            "http",
            "Anthropic Batch HTTP diagnostic intent differs",
            id="diagnostic-intent",
        ),
    ],
)
def test_audit_rejects_misbound_durable_mutation_evidence(
    tmp_path: Path, fault: str, message: str
) -> None:
    config = write_case(tmp_path, capture="full")
    store = tmp_path / "store"
    service = Service(tmp_path / "service.sqlite")
    prepare_batch(config, store=store, run_id="001")
    with installed(service):
        assert submit_batch("001", store=store).outcome == "ok"
        cancelled = cancel_batch("001", store=store)
        assert cancelled.batch.cancel_all and cancelled.batch.unresolved_operations == 0
        assert resume_batch("001", store=store).batch.missing_members == 0
    before_events = service.events()
    original = export_batch_provenance("001", store=store)
    path = Path(original.manifest_path)
    manifest_bytes = path.read_bytes()
    artifacts = ArtifactStore(path.parents[2], create=False)
    before = tuple(artifacts.read(file.artifact) for file in original.manifest.files)
    create, cancel = records(tmp_path, "kind='operation'")
    assert create["remote_id"] == cancel["remote_id"] == "msgbatch_1"
    assert create["intent_sha256"] != cancel["intent_sha256"]
    record: AnthropicBatchCreateReceiptV1 | AnthropicBatchHTTPDiagnosticV1
    if fault == "http":
        (header,) = [
            row
            for row in records(tmp_path)
            if row["stage"] == "cancel" and row["phase"] == "headers"
        ]
        assert header["intent_id"] == cancel["instance_id"]
        record = AnthropicBatchHTTPDiagnosticV1.model_validate(
            header | {"intent_id": create["instance_id"]}
        )
        kind, entity = "status", "anthropic-http:" + record.call_id
    else:
        fields = (
            {"intent_sha256": cancel["intent_sha256"]}
            if fault == "receipt"
            else {"instance_id": bytes_digest(b"unissued synthetic Batch operation")}
        )
        record = AnthropicBatchCreateReceiptV1.model_validate(create | fields)
        kind, entity = "operation", record.instance_id

    with Repository(store) as repo, ExecutorOwnership(repo, "001") as owner:
        assert owner.owner is not None
        fact(repo, "001", owner.owner.token, kind, entity, record)
    with pytest.raises(
        LifecycleError, match="^durable run integrity or storage operation failed$"
    ) as raised:
        export_batch_provenance("001", store=store)
    assert isinstance(raised.value.__context__, IntegrityError)
    assert raised.value.__context__.args == (message,)
    assert set(path.parent.glob("*.json")) == {path}
    assert path.read_bytes() == manifest_bytes
    if fault == "receipt":
        cursors = records(tmp_path, _SOURCE_CURSORS)
        assert (cursors[-1]["position"], cursors[-1]["exhausted"]) == (2, True)
        with (
            installed(Service(service.path)),
            pytest.raises(
                LifecycleError,
                match="^durable run integrity or storage operation failed$",
            ) as resume_error,
        ):
            resume_batch("001", store=store)
        context = resume_error.value.__context__
        assert isinstance(context, IntegrityError)
        assert context.args == (
            "Anthropic Batch receipt differs from the original intent",
        )
        assert records(tmp_path, _SOURCE_CURSORS) == cursors
    reopened = export_batch_provenance(
        "001", store=store, bundle_id=original.manifest.bundle_id
    )
    assert reopened == original
    assert (
        tuple(artifacts.read(file.artifact) for file in reopened.manifest.files)
        == before
    )
    assert service.events() == before_events
    posts = [event for event in before_events if event[0] == "POST"]
    assert posts == [("POST", BATCH_PATH), ("POST", BATCH_PATH + "/msgbatch_1/cancel")]
    assert_private(tmp_path)


@pytest.mark.parametrize(
    "fault",
    [
        "header-missing-status",
        "completion-missing-proof",
        "results-missing-source",
        "wrong-call-entity",
        "missing-intent",
        "non-object-status",
    ],
)
def test_fresh_audit_rejects_unbound_diagnostic_evidence(
    tmp_path: Path, fault: str
) -> None:
    service = ready(tmp_path, capture="minimal")
    store = tmp_path / "store"
    with installed(service):
        assert collect_batch("001", store=store).outcome == "ok"
    events = service.events()
    original = export_batch_provenance("001", store=store)
    path = Path(original.manifest_path)
    manifest_bytes = path.read_bytes()
    artifacts = ArtifactStore(path.parents[2], create=False)
    before = tuple(artifacts.read(file.artifact) for file in original.manifest.files)

    evidence = records(tmp_path)
    header, completion = (row for row in evidence if row["stage"] == "results_prelude")
    assert (header["phase"], completion["phase"]) == ("headers", "completion")
    payload = header.copy()
    message = None
    if fault == "header-missing-status":
        payload.update(http_status=None, request_id=None)
    elif fault == "completion-missing-proof":
        payload = completion | {"headers_sha256": None}
    elif fault == "results-missing-source":
        payload["source_id"] = None
    elif fault == "wrong-call-entity":
        message = "Anthropic Batch HTTP diagnostic call differs"
    elif fault == "non-object-status":
        message = "batch control record is invalid"
    else:
        (create,) = [
            row
            for row in evidence
            if row["stage"] == "create" and row["phase"] == "headers"
        ]
        payload = create | {"intent_id": bytes_digest(b"unrecorded synthetic create")}
        message = "Anthropic Batch HTTP diagnostic lacks its intent"
    call_id: object = payload["call_id"]
    assert isinstance(call_id, str) and call_id
    entity = "anthropic-http:" + call_id
    if fault == "wrong-call-entity":
        (other,) = [
            row
            for row in evidence
            if row["stage"] == "results_content" and row["phase"] == "headers"
        ]
        other_call_id: object = other["call_id"]
        assert isinstance(other_call_id, str) and other_call_id
        assert other_call_id != call_id
        entity = "anthropic-http:" + other_call_id

    raw = canonical_bytes([] if fault == "non-object-status" else payload)
    identity = artifacts.put(raw, "application/json")
    with Repository(store) as repo, ExecutorOwnership(repo, "001") as owner:
        assert owner.owner is not None
        with repo.execution_transaction("001", owner.owner.token):
            repo.register_artifact("001", identity)
            repo.connection.execute(
                "INSERT INTO batch_facts(run_id,kind,entity_id,receipt_sha256,record_json) "
                "VALUES ('001','status',?,?,?)",
                (entity, identity.sha256, raw.decode()),
            )

    with pytest.raises(LifecycleError) as raised:
        export_batch_provenance("001", store=store)
    context = raised.value.__context__
    if message is None:
        assert raised.value.category == "validation"
        assert (
            raised.value.message
            == "configuration, source, or recovery inputs are invalid or incompatible"
        )
        assert isinstance(context, ValidationError)
        assert [error["type"] for error in context.errors(include_input=False)] == [
            "evidence_invalid"
        ]
    else:
        assert raised.value.category == "execution"
        assert (
            raised.value.message == "durable run integrity or storage operation failed"
        )
        assert isinstance(context, IntegrityError) and context.args == (message,)
    assert set(path.parent.glob("*.json")) == {path}
    assert path.read_bytes() == manifest_bytes
    assert (
        export_batch_provenance(
            "001", store=store, bundle_id=original.manifest.bundle_id
        )
        == original
    )
    assert (
        tuple(artifacts.read(file.artifact) for file in original.manifest.files)
        == before
    )
    assert service.events() == events
    assert events.count(("POST", BATCH_PATH)) == 1


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        pytest.param(
            "encoding",
            "Anthropic Batch HTTP diagnostic encoding differs",
            id="noncanonical-json",
        ),
        pytest.param(
            "object",
            "Anthropic Batch HTTP diagnostic encoding differs",
            id="wrong-record-object",
        ),
        pytest.param(
            "entity",
            "Anthropic Batch HTTP diagnostic call differs",
            id="wrong-call-entity",
        ),
        pytest.param(
            "hash-only",
            "Anthropic Batch HTTP diagnostic retention differs",
            id="hash-only-identity",
        ),
    ],
)
def test_named_audit_revalidates_in_cut_diagnostic_evidence(
    tmp_path: Path, fault: str, message: str
) -> None:
    service = ready(tmp_path, capture="minimal")
    store = tmp_path / "store"
    with installed(service):
        assert collect_batch("001", store=store).outcome == "ok"
    original = export_batch_provenance("001", store=store)
    bundle_id = original.manifest.bundle_id
    path = Path(original.manifest_path)
    manifest_bytes = path.read_bytes()
    artifacts = ArtifactStore(path.parents[2], create=False)
    before = tuple(artifacts.read(file.artifact) for file in original.manifest.files)

    with ReadOnlyRepository(store) as repo:
        sequence, entity, digest, raw = repo.connection.execute(
            "SELECT fact_seq,entity_id,receipt_sha256,record_json FROM batch_facts "
            "WHERE run_id='001' AND kind='status' "
            "AND json_extract(record_json,'$.stage')='results_prelude' "
            "AND json_extract(record_json,'$.phase')='completion'"
        ).fetchone()
        assert sequence <= original.manifest.cut.fact_high_water_mark
        assert artifacts.read(repo.get_artifact("001", digest)) == raw.encode()
    diagnostic = AnthropicBatchHTTPDiagnosticV1.model_validate_json(raw)
    assert diagnostic.body is not None and diagnostic.body.relative_path is None
    next_entity, next_digest, next_raw = entity, digest, raw
    evidence = records(tmp_path)
    if fault == "encoding":
        next_raw = " " + raw
        assert (
            AnthropicBatchHTTPDiagnosticV1.model_validate_json(next_raw) == diagnostic
        )
    elif fault in ("object", "entity"):
        (other,) = [
            row
            for row in evidence
            if row["stage"] == "results_content" and row["phase"] == "headers"
        ]
        assert other["call_id"] != diagnostic.call_id
        if fault == "object":
            other_raw = canonical_bytes(other)
            next_digest = bytes_digest(other_raw)
            with ReadOnlyRepository(store) as repo:
                assert (
                    artifacts.read(repo.get_artifact("001", next_digest)) == other_raw
                )
        else:
            next_entity = "anthropic-http:" + other["call_id"]
    else:
        with ReadOnlyRepository(store) as repo:
            prior_digests = {identity.sha256 for identity in repo.iter_artifacts("001")}
        service.set("archived", True)
        service.set("pending_url", True)
        with installed(service):
            assert poll_batch("001", store=store).outcome == "ok"
        (_, latest) = records(tmp_path)[len(evidence) :]
        assert (latest["stage"], latest["phase"]) == ("poll", "completion")
        fresh = ArtifactIdentity.model_validate(latest["body"])
        assert fresh.sha256 not in prior_digests and fresh.relative_path is None
        with ReadOnlyRepository(store) as repo:
            assert repo.get_artifact("001", fresh.sha256) == fresh
        assert artifacts.verify(fresh) is None
        wrong_body = fresh.model_dump() | {"byte_length": fresh.byte_length + 1}
        next_raw = canonical_bytes(
            AnthropicBatchHTTPDiagnosticV1.model_validate(
                json.loads(raw) | {"body": wrong_body}
            )
        ).decode()
    if next_raw != raw:
        identity = artifacts.put(next_raw.encode(), "application/json")
        with Repository(store) as repo:
            repo.register_artifact("001", identity)
        next_digest = identity.sha256
    assert (next_entity, next_digest, next_raw) != (entity, digest, raw)

    def replace_fact(entity_id: str, receipt_sha256: str, record_json: str) -> None:
        # Simulate damage inside the published cut while retaining its fact sequence.
        with Repository(store) as repo, repo.transaction():
            (trigger,) = repo.connection.execute(
                "SELECT sql FROM sqlite_master WHERE type='trigger' AND name='batch_facts_immutable_update'"
            ).fetchone()
            repo.connection.execute("DROP TRIGGER batch_facts_immutable_update")
            updated = repo.connection.execute(
                "UPDATE batch_facts SET entity_id=?,receipt_sha256=?,record_json=? "
                "WHERE run_id='001' AND fact_seq=?",
                (entity_id, receipt_sha256, record_json, sequence),
            )
            assert updated.rowcount == 1
            repo.connection.execute(trigger)

    events = service.events()
    assert export_batch_provenance("001", store=store, bundle_id=bundle_id) == original
    replace_fact(next_entity, next_digest, next_raw)
    try:
        with pytest.raises(
            LifecycleError, match="^durable run integrity or storage operation failed$"
        ) as raised:
            export_batch_provenance("001", store=store, bundle_id=bundle_id)
        assert isinstance(raised.value.__context__, IntegrityError)
        assert raised.value.__context__.args == (message,)
    finally:
        replace_fact(entity, digest, raw)
    assert export_batch_provenance("001", store=store, bundle_id=bundle_id) == original
    assert set(path.parent.glob("*.json")) == {path}
    assert path.read_bytes() == manifest_bytes
    assert (
        tuple(artifacts.read(file.artifact) for file in original.manifest.files)
        == before
    )
    assert service.events() == events
    assert events.count(("POST", BATCH_PATH)) == 1


@pytest.mark.parametrize("first", ["errored", "expired", "succeeded"])
def test_outer_tally_is_independent_of_assessment_validity(
    tmp_path: Path, first: str
) -> None:
    config = write_case(tmp_path, capture="full")
    store = tmp_path / "store"
    service = Service(tmp_path / "service.sqlite")
    service.set("first_result", first)
    service.set("invalid_assessment", first == "succeeded")
    prepare_batch(config, store=store, run_id="001")
    with installed(service):
        submit_batch("001", store=store)
        poll_batch("001", store=store)
        assert collect_batch("001", store=store).outcome == "ok"
    with ReadOnlyRepository(store) as repo:
        usage = [
            json.loads(row[0])
            for row in repo.connection.execute(
                "SELECT record_json FROM batch_member_receipts"
            )
        ]
        assert {row["provider_result"] for row in usage} == {first, "succeeded"}
        assert (
            sum(result.status == "complete" for result in repo.iter_results("001")) == 2
        )
        assert sum(row["usage"]["input_tokens"] or 0 for row in usage) == (
            14 if first == "succeeded" else 7
        )
    assert service.events().count(("POST", BATCH_PATH)) == 1


@pytest.mark.parametrize("fault", ["invalid-usage", "malformed-assessment-json"])
def test_row_screening_preserves_sibling_and_usage(tmp_path: Path, fault: str) -> None:
    service = ready(tmp_path)
    store = tmp_path / "store"
    requests = json.loads(service.body())["requests"]
    affected, sibling = service.result_rows(1, requests, canceled=False)
    message = affected["result"]["message"]
    invalid_usage = fault == "invalid-usage"
    if invalid_usage:
        message["usage"]["input_tokens"] = -1
    else:
        message["content"][0]["text"] = '{"scores":'
    service.set("first_wire_row", canonical_bytes(affected).decode())

    with installed(service):
        first = collect_batch(
            "001", store=store, options=BatchControlOptionsV1(max_result_rows=1)
        )
    assert first.outcome == "partial" and first.batch.missing_members == 1
    with ReadOnlyRepository(store) as repo:
        (retained,) = member_receipts(repo)
        affected_results = repo.get_results_for_attempt(
            "001", retained.identity.attempt_id
        )
    assert retained.member_key == affected["custom_id"]
    assert retained.provider_result == "succeeded" and retained.kind == "response"
    expected_result = (
        ("complete", None, "middle", 2)
        if invalid_usage
        else ("invalid", "invalid_output", None, None)
    )
    assert len(affected_results) == 2
    for row in affected_results:
        assert isinstance(row, RubricResult)
        assert (
            row.status,
            row.error_kind,
            row.category_label,
            row.primary_score,
        ) == expected_result
    assert (retained.usage.input_tokens, retained.usage.output_tokens) == (
        (None, None) if invalid_usage else (7, 3)
    )
    assert retained.usage.usage_source == (
        "unknown" if invalid_usage else "anthropic.messages.usage"
    )
    assert retained.disposition == ("redacted" if invalid_usage else "exact")
    assert (retained.original is None) == invalid_usage

    with installed(Service(service.path)):
        final = resume_batch("001", store=store)
    assert final.outcome == "ok" and not final.batch.recovery_required
    assert final.batch.missing_members == 0
    cursor = records(tmp_path, _SOURCE_CURSORS)[-1]
    assert cursor["exhausted"] and cursor["position"] == 2
    with ReadOnlyRepository(store) as repo:
        receipts = {entry.member_key: entry for entry in member_receipts(repo)}
        assert set(receipts) == {affected["custom_id"], sibling["custom_id"]}
        assert receipts[affected["custom_id"]] == retained
        accepted = receipts[sibling["custom_id"]]
        assert accepted.provider_result == "succeeded" and accepted.kind == "response"
        assert (accepted.usage.input_tokens, accepted.usage.output_tokens) == (7, 3)
        assert (
            repo.get_results_for_attempt("001", retained.identity.attempt_id)
            == affected_results
        )
        successful = repo.get_results_for_attempt("001", accepted.identity.attempt_id)
        assert len(successful) == 2
        for row in successful:
            assert isinstance(row, RubricResult)
            assert (row.status, row.category_label, row.primary_score) == (
                "complete",
                "middle",
                2,
            )
        assert (
            repo.connection.execute("SELECT count(*) FROM observations").fetchone()[0]
            == 2
        )
    events = service.events()
    assert events.count(("GET", BATCH_PATH + "/msgbatch_1/results")) == 2
    assert [event for event in events if event[0] == "POST"] == [("POST", BATCH_PATH)]


@pytest.mark.parametrize("capture", ["full", "minimal"])
@pytest.mark.parametrize(
    "error_type",
    [
        pytest.param("invalid_request_error", id="invalid-request"),
        pytest.param("api_error", id="server-error"),
        pytest.param("synthetic-unknown-error-type", id="unknown"),
        pytest.param(None, id="absent"),
    ],
)
def test_anthropic_member_errors_match_historical_generic_evidence(
    tmp_path: Path,
    capture: str,
    error_type: str | None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    run_id, store = "001", tmp_path / "store"
    service = ready(tmp_path, capture=capture, poll=False)
    service.set("first_result", "errored")
    service.set("swap", True)  # Put the failed member at the replay frontier.
    key = json.loads(service.body())["requests"][0]["custom_id"]
    message, private_id = "synthetic-private-error-text", "req_synthetic_private_error"
    error = {"message": message}
    if error_type is not None:
        error["type"] = error_type
    wire = canonical_bytes(
        {
            "custom_id": key,
            "result": {
                "type": "errored",
                "error": {"type": "error", "error": error, "request_id": private_id},
            },
        }
    )
    service.set("first_wire_row", wire.decode())
    # Historical v1 bytes from the base revision, with the original member key.
    historical = (
        b'{"assessment_text":null,"custom_id":"%s","kind":"provider_error",'
        b'"provider_outcome":"provider_failure","provider_result":"errored",'
        b'"record_type":"screened_anthropic_batch_row_v1","remote_response_id":null,'
        b'"reported_model":null,"schema_version":1,"usage":{"breakdown":[],'
        b'"cache_read_tokens":null,"cache_write_tokens":null,"input_tokens":null,'
        b'"output_tokens":null,"reasoning_tokens":null,"reported_cost":null,'
        b'"schema_version":1,"semantics_version":1,"total_tokens":null,'
        b'"usage_source":"unknown"}}'
    ) % key.encode("ascii")
    digest = bytes_digest(historical)
    replay = screen_row(historical, {key: None}, SECRET, replay=True)
    assert replay is not None and replay[3] == historical
    if error_type in ("invalid_request_error", "api_error"):
        enriched = canonical_bytes({**json.loads(historical), "error_type": error_type})
        assert bytes_digest(enriched) != digest
        assert screen_row(enriched, {key: None}, SECRET, replay=True) is None

    with installed(service):
        assert poll_batch(run_id, store=store).outcome == "ok"
        partial = collect_batch(
            run_id, store=store, options=BatchControlOptionsV1(max_result_rows=1)
        )
    assert partial.outcome == "partial" and partial.batch.missing_members == 1
    (cursor,) = records(tmp_path, _SOURCE_CURSORS)
    with ReadOnlyRepository(store, preserve_files=True) as repo:
        (receipt,) = member_receipts(repo)
        (member_json,) = repo.connection.execute(
            "SELECT record_json FROM batch_prepared_members WHERE member_key=?", (key,)
        ).fetchone()
        member = BatchMemberV1.model_validate_json(member_json)
        submission = repo.get_submission_for_attempt(run_id, member.attempt_id)
        assert submission is not None and submission.remote_id == "msgbatch_1"
        assert submission.batch_uid == member.shard_id
        source = batch_source_id(
            repo.get_manifest(run_id).artifact.sha256,
            member.shard_id,
            submission.submission_id,
        )
        observation_id = semantic_digest(
            "batch-observation-id-v1", [submission.submission_id, key]
        )
        assert (receipt.member_key, receipt.source_id, receipt.source_position) == (
            key,
            source,
            0,
        )
        assert (
            receipt.identity.run_id,
            receipt.identity.request_uid,
            receipt.identity.attempt_id,
            receipt.identity.submission_id,
            receipt.identity.observation_id,
        ) == (
            run_id,
            member.request_uid,
            member.attempt_id,
            submission.submission_id,
            observation_id,
        )
        assert receipt.observation_key == semantic_digest(
            "batch-observation-v1", [key, "error"]
        )
        assert (receipt.kind, receipt.provider_result) == ("provider_error", "errored")
        assert receipt.original is None and receipt.disposition == "redacted"
        assert receipt.usage.usage_source == "unknown"
        assert receipt.usage.input_tokens is receipt.usage.output_tokens is None
        assert (
            receipt.retained.sha256
            == repo.get_observation(run_id, observation_id).raw_sha256
            == digest
        )
        assert receipt.retained.byte_length == len(historical)
        assert (receipt.retained.relative_path is None) == (capture == "minimal")
        artifacts = ArtifactStore(repo.run_directory(run_id), create=False)
        if capture == "full":
            assert artifacts.read(receipt.retained) == historical
        reference = artifacts.reference_path(f"batch/members/{key}.json")
        original_receipt = reference.read_bytes()
        assert original_receipt == canonical_bytes(receipt)
        (receipt_digest,) = repo.connection.execute(
            "SELECT receipt_sha256 FROM batch_member_receipts WHERE member_key=?",
            (key,),
        ).fetchone()
        assert receipt_digest == bytes_digest(original_receipt)
        assert (
            artifacts.read(repo.get_artifact(run_id, receipt_digest))
            == original_receipt
        )
        failed = repo.get_results_for_attempt(run_id, member.attempt_id)
    assert len(failed) == 2
    for row in failed:
        assert isinstance(row, RubricResult)
        assert (row.run_id, row.request_uid, row.attempt_id, row.item_id) == (
            run_id,
            member.request_uid,
            member.attempt_id,
            "001",
        )
        assert (row.status, row.error_kind, row.primary_score) == (
            "errored",
            "provider_error",
            None,
        )
    assert (cursor["source_id"], cursor["position"]) == (source, 1)
    assert cursor["prefix_sha256"] == semantic_digest(
        "batch-result-prefix-step-v1",
        [semantic_digest("anthropic-batch-prefix-v1", [source]), 0, digest],
    )

    with installed(Service(service.path)):
        assert resume_batch(run_id, store=store).outcome == "ok"
    assert export_batch_provenance(run_id, store=store).schema_version == 3
    assert reference.read_bytes() == original_receipt
    assert records(tmp_path, _SOURCE_CURSORS)[0] == cursor
    with ReadOnlyRepository(store, preserve_files=True) as repo:
        assert repo.get_results_for_attempt(run_id, member.attempt_id) == failed
    assert [event for event in service.events() if event[0] == "POST"] == [
        ("POST", BATCH_PATH)
    ]
    needles = (
        message.encode(),
        private_id.encode(),
        wire,
        b"synthetic-unknown-error-type",
    )
    assert_private(tmp_path, extra=needles)
    assert not any(needle in caplog.text.encode() for needle in needles)


@pytest.mark.parametrize(
    "fault", ["extra-result-field", "non-object-error", "lone-surrogate", "unknown-key"]
)
def test_row_screening_withholds_unattributable_suffix(
    tmp_path: Path, fault: str
) -> None:
    config = write_case(tmp_path, capture="full")
    store = tmp_path / "store"
    service = Service(tmp_path / "service.sqlite")
    outer = "errored" if fault == "non-object-error" else "succeeded"
    service.set("first_result", outer)
    service.set("track_result_reads", True)
    prepare_batch(config, store=store, run_id="001")
    with installed(service):
        assert submit_batch("001", store=store).outcome == "ok"
        assert poll_batch("001", store=store).outcome == "ok"

    requests = json.loads(service.body())["requests"]
    sibling, affected = service.result_rows(1, requests, canceled=False)
    missing_key = affected["custom_id"]
    assert (
        sibling["result"]["type"] == "succeeded" and affected["result"]["type"] == outer
    )
    if fault == "extra-result-field":
        affected["result"]["debug_detail"] = PRIVATE
    elif fault == "non-object-error":
        affected["result"]["error"] = [PRIVATE]
    elif fault == "lone-surrogate":
        affected["result"]["message"]["content"][0]["text"] = "\ud800"
    else:
        affected["custom_id"] = bytes_digest(b"unknown synthetic Batch member")
        assert affected["custom_id"] not in {row["custom_id"] for row in requests}
    wire = json.dumps(affected, ensure_ascii=True, separators=(",", ":"))
    if fault == "lone-surrogate":
        assert r"\ud800" in wire
    service.set("last_wire_row", wire)
    before = service.events()
    job = BATCH_PATH + "/msgbatch_1"
    with installed(service):
        collected = collect_batch("001", store=store)
    assert service.events() == before + [
        ("GET", job),
        ("GET", job + "/results"),
        ("READ", "/results"),
        ("CLOSE", "/results"),
        ("GET", job),
    ]
    assert collected.outcome == "partial" and collected.batch.missing_members == 1
    assert collected.batch.accepted_jobs == 1 and collected.batch.recovery_required
    assert collected.collection is not None and collected.collection.codes == ()
    cursors = records(tmp_path, _SOURCE_CURSORS)
    assert cursors[-1]["position"] == 2 and cursors[-1]["exhausted"]
    (withheld,) = records(tmp_path, "kind='withheld'")
    assert withheld["code"] == "unsafe_evidence"

    with ReadOnlyRepository(store) as repo:
        (accepted,) = member_receipts(repo)
        assert (
            accepted.member_key,
            accepted.source_position,
            accepted.provider_result,
        ) == (sibling["custom_id"], 0, "succeeded")
        assert (accepted.usage.input_tokens, accepted.usage.output_tokens) == (7, 3)
        results = tuple(repo.iter_results("001"))
        assert len(results) == 2
        for row in results:
            assert isinstance(row, RubricResult)
            assert (
                row.attempt_id,
                row.status,
                row.category_label,
                row.primary_score,
            ) == (accepted.identity.attempt_id, "complete", "middle", 2)
        (missing_attempt,) = repo.connection.execute(
            "SELECT attempt_id FROM batch_prepared_members WHERE member_key=?",
            (missing_key,),
        ).fetchone()
        assert not repo.get_results_for_attempt("001", missing_attempt)
        assert (
            repo.connection.execute("SELECT count(*) FROM observations").fetchone()[0]
            == 1
        )

    with installed(Service(service.path)):
        replay = resume_batch("001", store=store)
    assert replay.outcome == "partial" and replay.batch.missing_members == 1
    assert records(tmp_path, _SOURCE_CURSORS) == cursors
    with ReadOnlyRepository(store) as repo:
        assert member_receipts(repo) == [accepted]
        assert tuple(repo.iter_results("001")) == results
    events = service.events()
    assert events.count(("GET", job + "/results")) == 1
    assert [event for event in events if event[0] == "POST"] == [("POST", BATCH_PATH)]
    assert_private(tmp_path, extra=(wire.encode("ascii"),))


@pytest.mark.parametrize("capture,quota", [("full", 1), ("minimal", 5)])
def test_framed_bad_rows_and_duplicate_dispute_preserve_later_members(
    tmp_path: Path, capture: str, quota: int
) -> None:
    store = tmp_path / "store"
    service = Service(tmp_path / "service.sqlite")
    service.set("first_result", "errored")
    prepare_batch(
        write_case(tmp_path, capture=capture, count=7), store=store, run_id="001"
    )
    with installed(service):
        assert submit_batch("001", store=store).outcome == "ok"
        assert poll_batch("001", store=store).outcome == "ok"
    requests = json.loads(service.body())["requests"]
    accepted, _, unknown, bad, _, later, errored = service.result_rows(
        1, requests, canceled=False
    )
    accepted_key = accepted["custom_id"]
    unknown["custom_id"] = bytes_digest(b"unattributable-row")
    bad["result"]["unexpected"] = PRIVATE
    conflicting = json.loads(canonical_bytes(accepted))
    conflicting["result"]["message"]["usage"]["input_tokens"] = 88
    rejected = {
        "1": '{"secret":"' + SECRET + '"',
        "2": canonical_bytes(unknown).decode(),
        "3": canonical_bytes(bad).decode(),
    }
    service.set(
        "wire_overrides", rejected | {"4": canonical_bytes(conflicting).decode()}
    )

    with installed(service):
        initial = collect_batch(
            "001", store=store, options=BatchControlOptionsV1(max_result_rows=quota)
        )
    assert initial.outcome == "partial" and initial.batch.missing_members == 6
    assert initial.batch.conflicts == (quota == 5)
    with ReadOnlyRepository(store) as repo:
        (receipt,) = member_receipts(repo)
        reference = (
            repo.run_directory("001") / "batch" / "members" / f"{accepted_key}.json"
        )
        first_results = tuple(repo.iter_results("001"))
    original = reference.read_bytes()

    def controls_path(audit: BatchAuditReportV3) -> Path:
        (controls,) = [
            entry.artifact
            for entry in audit.manifest.files
            if entry.name == "controls.jsonl"
        ]
        assert controls.relative_path is not None
        return Path(audit.manifest_path).parents[2] / controls.relative_path

    before = export_batch_provenance("001", store=store)
    assert isinstance(before, BatchAuditReportV3)
    previous_controls = controls_path(before)
    previous_bytes = previous_controls.read_bytes()

    resumed = child(tmp_path, "resume")
    assert resumed.returncode == 0, resumed.stderr
    assert json.loads(resumed.stdout)["outcome"] == "partial"
    status = get_batch_status("001", store=store)
    assert status.batch.conflicts == 1 and status.batch.missing_members == 4
    assert status.batch.recovery_required
    assert status.collection is not None and status.collection.failed_sources == 0
    cursor = records(tmp_path, _SOURCE_CURSORS)[-1]
    assert cursor["exhausted"] is True and cursor["position"] == 7
    assert len(records(tmp_path, "kind='withheld'")) == 3
    assert reference.read_bytes() == original
    with ReadOnlyRepository(store) as repo:
        receipts = {entry.member_key: entry for entry in member_receipts(repo)}
        assert set(receipts) == {accepted_key, later["custom_id"], errored["custom_id"]}
        assert receipts[accepted_key] == receipt
        sibling = receipts[later["custom_id"]]
        failed = receipts[errored["custom_id"]]
        assert (sibling.source_position, sibling.provider_result) == (5, "succeeded")
        assert (failed.source_position, failed.provider_result) == (6, "errored")
        assert (failed.usage.input_tokens, failed.usage.output_tokens) == (None, None)
        assert (receipt.usage.input_tokens, sibling.usage.input_tokens) == (7, 7)
        assert tuple(repo.iter_results("001"))[:2] == first_results
        assert (
            repo.connection.execute("SELECT count(*) FROM observations").fetchone()[0]
            == 3
        )

    audit = export_batch_provenance("001", store=store)
    assert isinstance(audit, BatchAuditReportV3)
    controls = controls_path(audit)
    (dispute,) = [
        value
        for line in controls.read_text().splitlines()
        if (value := json.loads(line))["kind"] == "conflict"
    ]
    assert dispute["entity_id"] == accepted_key
    assert dispute["record"]["code"] == "conflicting_member"
    for published in (before, audit):
        assert (
            export_batch_provenance(
                "001",
                store=store,
                bundle_id=published.manifest.bundle_id,
            ).manifest
            == published.manifest
        )
    assert previous_controls.read_bytes() == previous_bytes
    assert_private(
        tmp_path,
        extra=(
            *[row.encode() for row in rejected.values()],
            canonical_bytes(conflicting),
        ),
    )

    # The provider-local gate rejects dispatch even when the shared selector
    # can still prepare an explicitly selected retry for this request.
    with (
        installed(service),
        pytest.raises(
            LifecycleError, match="durable run integrity or storage operation failed"
        ) as blocked,
    ):
        resume_batch(
            "001",
            store=store,
            retry=RetrySelection(
                operation_id="disputed",
                task_ids=(first_results[0].task_id,),
                allow_completed=True,
            ),
        )
    assert (
        str(blocked.value.__context__)
        == "Anthropic Batch retry would replace disputed evidence"
    )
    assert [event for event in service.events() if event[0] == "POST"] == [
        ("POST", BATCH_PATH)
    ]
    with ReadOnlyRepository(store) as repo:
        assert (
            repo.connection.execute(
                "SELECT count(*) FROM batch_operations WHERE kind='create'"
            ).fetchone()[0]
            == 1
        )


def test_pending_ready_repair_and_archive(tmp_path: Path) -> None:
    config = write_case(tmp_path, capture="full")
    store = tmp_path / "store"
    service = Service(tmp_path / "service.sqlite")
    prepare_batch(config, store=store, run_id="001")
    service.set("pending_url", True)
    with installed(service):
        submit_batch("001", store=store)
        poll_batch("001", store=store)
        assert collect_batch("001", store=store).batch.recovery_required
    assert not any(p.endswith("/results") for m, p in service.events() if m == "GET")
    service.set("pending_url", False)
    stopped = child(tmp_path, "poll", "after_anthropic_terminal_receipt")
    assert stopped.returncode == 77, stopped.stderr
    service.set("archived", True)
    recovered = child(tmp_path, "collect")
    assert recovered.returncode == 0, recovered.stderr
    state = get_batch_status("001", store=store)
    assert state.collection is not None and state.collection.codes == (
        "source_unavailable",
    )
    assert not any(p.endswith("/results") for m, p in service.events() if m == "GET")


def test_resume_rejects_live_membership_drift(tmp_path: Path) -> None:
    config = write_case(tmp_path, capture="minimal", count=2)
    store = tmp_path / "store"
    service = Service(tmp_path / "service.sqlite")
    prepare_batch(config, store=store, run_id="001")
    with installed(service):
        submitted = submit_batch("001", store=store)
    assert submitted.outcome == "ok" and submitted.batch.accepted_jobs == 1
    assert not records(tmp_path, "entity_id LIKE 'anthropic-ready:%'")

    (created,) = records(tmp_path, "kind='operation'")
    receipt = AnthropicBatchCreateReceiptV1.model_validate(created)
    members_sql = (
        "SELECT member_key,attempt_id,position,record_json,receipt_sha256 "
        "FROM batch_prepared_members WHERE run_id=? AND shard_id=? ORDER BY position"
    )
    trigger_sql = (
        "SELECT sql FROM sqlite_master "
        "WHERE type='trigger' AND name='batch_prepared_members_immutable_update'"
    )
    with ReadOnlyRepository(store) as repo:
        accepted = repo.get_submission("001", receipt.instance_id)
        shard_id = accepted.batch_uid
        assert shard_id is not None and accepted.certainty == "accepted"
        first, second = [
            tuple(row)
            for row in repo.connection.execute(members_sql, ("001", shard_id))
        ]
        assert first[0] != second[0]
        raw, digest = first[3:]
        member = BatchMemberV1.model_validate_json(raw)
        artifact = repo.get_artifact("001", digest)
        retained = ArtifactStore(repo.run_directory("001"), create=False).read(artifact)
        assert member.member_key == first[0] and retained == canonical_bytes(member)
        assert retained == raw.encode()
        (trigger,) = repo.connection.execute(trigger_sql).fetchone()
        assert isinstance(trigger, str)

    damaged = False

    def drift(stage: str, identity: str) -> None:
        nonlocal damaged
        if stage != "after_anthropic_terminal_receipt":
            return
        assert identity == receipt.instance_id and not damaged
        # The live prepared connection has already verified the original index.
        corrupt_row(
            store,
            "batch_prepared_members",
            "UPDATE batch_prepared_members SET record_json=?, receipt_sha256=? "
            "WHERE run_id=? AND shard_id=? AND member_key=? AND receipt_sha256=?",
            (raw, digest, "001", shard_id, second[0], second[4]),
        )
        with ReadOnlyRepository(store) as repo:
            assert repo.connection.execute(trigger_sql).fetchone()[0] == trigger
            rows = [
                tuple(row)
                for row in repo.connection.execute(members_sql, ("001", shard_id))
            ]
            assert rows == [first, (*second[:3], raw, digest)]
        damaged = True

    events = service.events()
    with (
        installed(service),
        pytest.raises(
            LifecycleError, match="^durable run integrity or storage operation failed$"
        ) as blocked,
    ):
        resume_batch("001", store=store, _fault=drift)
    cause = blocked.value.__context__
    assert damaged and blocked.value.category == "execution"
    assert isinstance(cause, IntegrityError)
    assert cause.args == ("Anthropic Batch member count differs from the seal",)
    assert service.events() == events + [("GET", f"{BATCH_PATH}/{receipt.remote_id}")]
    assert records(tmp_path, "kind='operation'") == [created]
    assert not records(tmp_path, "entity_id LIKE 'anthropic-admission:%'")
    assert not records(tmp_path, _SOURCE_CURSORS)
    with ReadOnlyRepository(store) as repo:
        assert repo.get_submission("001", receipt.instance_id) == accepted
        assert not member_receipts(repo) and repo.summary("001").results == 0
        assert not list((repo.run_directory("001") / "batch/members").glob("*.json"))
        assert repo.get_owner("001") is None


@pytest.mark.parametrize(
    "exhausted",
    [pytest.param(False, id="before-eof"), pytest.param(True, id="after-eof")],
)
def test_poll_projects_archive_without_replaying_results(
    tmp_path: Path, exhausted: bool
) -> None:
    store = tmp_path / "store"
    service = ready(tmp_path)
    options = None if exhausted else BatchControlOptionsV1(max_result_rows=1)
    with installed(service):
        collected = collect_batch("001", store=store, options=options)
    members = 2 if exhausted else 1
    assert collected.outcome == ("ok" if exhausted else "partial")
    assert collected.batch.missing_members == 2 - members
    cursors = records(tmp_path, _SOURCE_CURSORS)
    assert cursors[-1]["position"] == members
    assert cursors[-1].get("exhausted", False) == exhausted
    admission_where = "entity_id LIKE 'anthropic-admission:%'"
    admitted = records(tmp_path, admission_where)
    with ReadOnlyRepository(store) as repo:
        receipts = member_receipts(repo)
        results = list(repo.iter_results("001"))
    assert len(results) == 2 * members
    assert all(row.status == "complete" for row in results)
    assert [(r.usage.input_tokens, r.usage.output_tokens) for r in receipts] == [
        (7, 3)
    ] * members

    service.set("archived", True)
    service.set("pending_url", True)
    with installed(service):
        archived = poll_batch("001", store=store)
    (projection,) = records(
        tmp_path,
        "kind='status' AND json_extract(record_json,'$.archived_at') IS NOT NULL",
    )
    assert projection["submission_id"] == receipts[0].identity.submission_id
    assert projection["remote_id"] == "msgbatch_1"
    assert projection["provider_state"] == "ended"
    assert projection["archived_at"] == "2026-11-03T01:00:00Z"
    assert projection["results_url"] is None
    assert archived.outcome == ("ok" if exhausted else "error")
    assert archived.batch.missing_members == 2 - members
    assert archived.batch.recovery_required == (not exhausted)
    assert archived.collection is not None
    assert archived.collection.pending_sources == 0
    assert archived.collection.failed_sources == (0 if exhausted else 1)
    assert archived.collection.codes == (() if exhausted else ("source_unavailable",))
    admissions = records(tmp_path, admission_where)
    if exhausted:
        assert admissions == admitted
    else:
        assert admissions[:-1] == admitted
        assert admissions[-1]["code"] == "source_unavailable"
        assert admissions[-1]["frontier"] == members

    with installed(Service(service.path)):
        resumed = resume_batch("001", store=store)
    assert resumed.outcome == archived.outcome
    assert resumed.batch == archived.batch and resumed.collection == archived.collection
    assert records(tmp_path, _SOURCE_CURSORS) == cursors
    assert records(tmp_path, admission_where) == admissions
    with ReadOnlyRepository(store) as repo:
        assert member_receipts(repo) == receipts
        assert list(repo.iter_results("001")) == results
        assert (
            repo.connection.execute("SELECT count(*) FROM observations").fetchone()[0]
            == members
        )
    events = service.events()
    assert events.count(("GET", BATCH_PATH + "/msgbatch_1/results")) == 1
    assert [event for event in events if event[0] == "POST"] == [("POST", BATCH_PATH)]


def test_terminal_confirmation_conflict_keeps_committed_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = ready(tmp_path)
    store = tmp_path / "store"
    original_metadata = service.metadata
    committed = 0
    metadata_frontiers: list[int] = []

    def count_committed(stage: str, _identity: str) -> None:
        nonlocal committed
        if stage == "after_batch_cursor":
            committed += 1

    def change_confirmation(
        ordinal: int, requests: list[dict[str, Any]], status: str, canceled: bool
    ) -> dict[str, Any]:
        document = original_metadata(ordinal, requests, status, canceled)
        metadata_frontiers.append(committed)
        if committed == 2:
            document["ended_at"] = "2026-11-01T01:00:01Z"
        return document

    with installed(service), monkeypatch.context() as fault:
        fault.setattr(service, "metadata", change_confirmation)
        report = collect_batch("001", store=store, _fault=count_committed)
    assert metadata_frontiers == [0, 2]
    completions = [
        (row["stage"], row["interruption"])
        for row in records(tmp_path)
        if row["phase"] == "completion" and row["stage"].startswith("results_")
    ]
    assert completions == [
        ("results_prelude", None),
        ("results_content", None),
        ("results_confirmation", "unsafe_response"),
    ]
    assert report.outcome == "error" and report.batch.missing_members == 0
    assert report.collection is not None and report.collection.codes == (
        "source_conflict",
    )
    cursors = records(tmp_path, _SOURCE_CURSORS)
    assert [row["position"] for row in cursors] == [1, 2]
    assert not any(row.get("exhausted", False) for row in cursors)
    selection = "entity_id='anthropic-selection'"
    selected = records(tmp_path, selection)
    assert len(selected) == 1
    with ReadOnlyRepository(store) as repo:
        receipts = member_receipts(repo)
        results = list(repo.iter_results("001"))
    assert len(results) == 4
    assert [(r.usage.input_tokens, r.usage.output_tokens) for r in receipts] == [
        (7, 3)
    ] * 2

    with installed(Service(service.path)):
        resumed = resume_batch("001", store=store)
    assert resumed.outcome == "error" and resumed.collection == report.collection
    assert records(tmp_path, selection) == selected
    assert records(tmp_path, _SOURCE_CURSORS) == cursors
    with ReadOnlyRepository(store) as repo:
        assert member_receipts(repo) == receipts
        assert list(repo.iter_results("001")) == results
        assert (
            repo.connection.execute("SELECT count(*) FROM observations").fetchone()[0]
            == 2
        )
    events = service.events()
    assert events.count(("GET", BATCH_PATH + "/msgbatch_1/results")) == 1
    assert [event for event in events if event[0] == "POST"] == [("POST", BATCH_PATH)]


def test_terminal_confirmation_url_conflict_preserves_retained_row(
    tmp_path: Path,
) -> None:
    from httpx2 import MockTransport

    service = ready(tmp_path, capture="full", count=1)
    store = tmp_path / "store"
    (raw,) = records(tmp_path, "entity_id LIKE 'anthropic-ready:%'")
    projection = AnthropicBatchReadyV1.model_validate(raw)
    original_url = projection.status.results_url
    assert original_url is not None
    replacement_url = original_url + "?fixture_revision=2"
    (wire_row,) = service.result_rows(1, json.loads(service.body())["requests"], False)
    committed: list[tuple[AnthropicBatchMemberReceiptV1, bytes]] = []

    class ChangedConfirmationURL(AnthropicBatchAdapter):
        async def retrieve(
            self,
            job: AcceptedJob,
            *,
            stage: AnthropicBatchHTTPStage = "poll",
            source_id: str | None = None,
            intent_id: str | None = None,
            check: Callable[[AnthropicBatchStatusV1], None] | None = None,
        ) -> AnthropicBatchStatusV1:
            if stage == "results_confirmation":
                assert check is not None and source_id == projection.source_id
                validate = check

                def change_url(current: AnthropicBatchStatusV1) -> None:
                    assert current == projection.status
                    with ReadOnlyRepository(store) as repo:
                        (member,) = member_receipts(repo)
                        artifacts = ArtifactStore(
                            repo.run_directory("001"), create=False
                        )
                        committed.append((member, artifacts.read(member.retained)))
                    validate(
                        current.model_copy(update={"results_url": replacement_url})
                    )

                check = change_url
            return await super().retrieve(
                job, stage=stage, source_id=source_id, intent_id=intent_id, check=check
            )

    def admit(context: AnthropicBatchContextV1) -> AnthropicBatchAdapter:
        return ChangedConfirmationURL(
            context, fixture_transport=MockTransport(service.request)
        )

    job_path = f"{BATCH_PATH}/{projection.status.remote_id}"
    events = service.events()
    with (
        installed(service),
        patch("judgmentllm.native_batch._admit_anthropic_fixture", admit),
    ):
        report = collect_batch("001", store=store)
    assert report.outcome == "error" and report.batch.missing_members == 0
    assert report.collection is not None
    assert report.collection.codes == ("source_conflict",)
    (cursor,) = records(tmp_path, _SOURCE_CURSORS)
    assert cursor["position"] == 1 and not cursor.get("exhausted", False)
    assert service.events() == events + [
        ("GET", job_path),
        ("GET", job_path + "/results"),
        ("CLOSE", "/results"),
        ("GET", job_path),
    ]
    (confirmation,) = [
        row
        for row in records(tmp_path)
        if (row["stage"], row["phase"]) == ("results_confirmation", "completion")
    ]
    assert confirmation["interruption"] == "unsafe_response"
    assert confirmation["body"] is None
    ((member, retained),) = committed
    assert retained == canonical_bytes(wire_row)
    with ReadOnlyRepository(store) as repo:
        artifacts = ArtifactStore(repo.run_directory("001"), create=False)
        assert member_receipts(repo) == [member]
        assert artifacts.read(member.retained) == retained
        assert repo.summary("001").successful_results == 2
        assert repo.get_owner("001") is None


def test_terminal_poll_conflict_preserves_ready_after_stale_prelude(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = write_case(tmp_path, capture="full")
    store = tmp_path / "store"
    service = Service(tmp_path / "service.sqlite")
    prepare_batch(config, store=store, run_id="001")
    with installed(service):
        assert submit_batch("001", store=store).outcome == "ok"

    metadata = service.metadata
    states = iter(("in_progress", "ended"))

    def progressing(
        ordinal: int, requests: list[dict[str, Any]], _status: str, canceled: bool
    ) -> dict[str, Any]:
        return metadata(ordinal, requests, next(states), canceled)

    with installed(service), monkeypatch.context() as fixture:
        fixture.setattr(service, "metadata", progressing)
        polled = poll_batch(
            "001",
            store=store,
            options=BatchControlOptionsV1(max_polls=2, poll_interval_seconds=0),
        )
    job_path = BATCH_PATH + "/msgbatch_1"
    assert service.events() == [
        ("POST", BATCH_PATH),
        ("GET", job_path),
        ("GET", job_path),
    ]
    assert polled.outcome == "ok"
    assert polled.collection is not None and polled.collection.pending_sources == 1
    status_where = "kind='status' AND json_type(record_json,'$.provider_state')='text'"
    statuses = records(tmp_path, status_where)
    assert [(row["provider_state"], row["state"]) for row in statuses] == [
        ("in_progress", "running"),
        ("ended", "completed"),
    ]
    ready_where = "kind='cursor' AND entity_id LIKE 'anthropic-ready:%'"
    (pinned,) = records(tmp_path, ready_where)
    assert pinned["status"] == statuses[-1]
    with ReadOnlyRepository(store) as repo:
        terminal_dir = repo.run_directory("001") / "batch" / "anthropic-terminal"
    (reference,) = terminal_dir.glob("*.json")
    pinned_bytes = reference.read_bytes()
    assert pinned_bytes == canonical_bytes(pinned)

    before = len(service.events())
    service.set("status", "in_progress")
    with installed(service):
        pending = collect_batch("001", store=store)
    assert pending.outcome == "partial" and pending.batch.missing_members == 2
    assert pending.collection is not None and pending.collection.pending_sources == 1
    assert service.events()[before:] == [("GET", job_path)]
    assert not records(tmp_path, _SOURCE_CURSORS)
    assert not records(tmp_path, "entity_id LIKE 'anthropic-admission:%'")

    service.set("status", "ended")
    with installed(service):
        recovered = resume_batch(
            "001", store=store, options=BatchControlOptionsV1(max_result_rows=1)
        )
    assert recovered.outcome == "partial" and recovered.batch.missing_members == 1
    (cursor,) = records(tmp_path, _SOURCE_CURSORS)
    assert cursor["source_id"] == pinned["source_id"]
    assert cursor["position"] == 1 and not cursor.get("exhausted", False)
    with ReadOnlyRepository(store) as repo:
        (retained,) = member_receipts(repo)
        results = list(repo.iter_results("001"))
    assert len(results) == 2 and all(row.status == "complete" for row in results)
    assert (retained.usage.input_tokens, retained.usage.output_tokens) == (7, 3)

    def conflicting(
        ordinal: int, requests: list[dict[str, Any]], status: str, canceled: bool
    ) -> dict[str, Any]:
        return metadata(ordinal, requests, status, canceled) | {
            "ended_at": "2026-11-01T01:00:01Z"
        }

    with installed(service), monkeypatch.context() as fixture:
        fixture.setattr(service, "metadata", conflicting)
        conflict = poll_batch("001", store=store)
    assert conflict.outcome == "error" and conflict.batch.conflicts == 1
    assert conflict.collection is not None and conflict.collection.codes == (
        "source_conflict",
    )
    with installed(Service(service.path)):
        resumed = resume_batch("001", store=store)
    assert resumed.outcome == "error" and resumed.collection == conflict.collection
    assert resumed.batch == conflict.batch
    assert records(tmp_path, status_where) == statuses
    assert records(tmp_path, ready_where) == [pinned]
    assert list(terminal_dir.glob("*.json")) == [reference]
    assert reference.read_bytes() == pinned_bytes
    assert records(tmp_path, _SOURCE_CURSORS) == [cursor]
    with ReadOnlyRepository(store) as repo:
        assert member_receipts(repo) == [retained]
        assert list(repo.iter_results("001")) == results
        assert (
            repo.connection.execute("SELECT count(*) FROM observations").fetchone()[0]
            == 1
        )
    events = service.events()
    assert events.count(("GET", job_path + "/results")) == 1
    assert [event for event in events if event[0] == "POST"] == [("POST", BATCH_PATH)]


def test_terminal_receipt_reprojects_once_after_interrupted_poll(
    tmp_path: Path,
) -> None:
    config = write_case(tmp_path, capture="full")
    store = tmp_path / "store"
    service = Service(tmp_path / "service.sqlite")
    prepare_batch(config, store=store, run_id="001")
    with installed(service):
        assert submit_batch("001", store=store).outcome == "ok"
    stopped = child(tmp_path, "poll", "after_anthropic_terminal_receipt")
    assert stopped.returncode == 77, stopped.stderr
    projection = "kind='cursor' AND entity_id LIKE 'anthropic-ready:%'"
    with ReadOnlyRepository(store, preserve_files=True) as repo:
        (reference,) = (repo.run_directory("001") / "batch/anthropic-terminal").glob(
            "*.json"
        )
        pending = reference.read_bytes()
    assert not records(tmp_path, projection)
    service.set("archived", True)
    with installed(Service(service.path)):
        recovered = collect_batch("001", store=store)
    assert recovered.batch.missing_members == 2
    (repaired,) = records(tmp_path, projection)
    assert canonical_bytes(repaired) == pending
    state = get_batch_status("001", store=store)
    assert state.collection is not None and state.collection.codes == (
        "source_unavailable",
    )
    assert not any(p.endswith("/results") for m, p in service.events() if m == "GET")
    assert service.events().count(("POST", BATCH_PATH)) == 1


def _pending_terminal_receipt(tmp_path: Path) -> tuple[Service, dict[str, Any]]:
    class TerminalCut(BaseException):
        pass

    store = tmp_path / "store"
    prepare_batch(write_case(tmp_path, capture="minimal"), store=store, run_id="001")
    service = Service(tmp_path / "service.sqlite")
    with installed(service):
        assert submit_batch("001", store=store).outcome == "ok"
        (create_record,) = records(tmp_path, "kind='operation'")
        create = AnthropicBatchCreateReceiptV1.model_validate(create_record)

        def cut(stage: str, identity: str) -> None:
            if stage == "after_anthropic_terminal_receipt":
                assert identity == create.instance_id
                raise TerminalCut

        with pytest.raises(TerminalCut):
            poll_batch("001", store=store, _fault=cut)
    return service, create_record


def test_pending_terminal_receipt_rejects_wrong_submission(tmp_path: Path) -> None:
    service, create_record = _pending_terminal_receipt(tmp_path)
    create = AnthropicBatchCreateReceiptV1.model_validate(create_record)
    store = tmp_path / "store"
    projection = "kind='cursor' AND entity_id LIKE 'anthropic-ready:%'"
    assert not records(tmp_path, projection)
    with ReadOnlyRepository(store) as repo:
        artifacts = ArtifactStore(repo.run_directory("001"), create=False)
        reference = artifacts.reference_path(
            f"batch/anthropic-terminal/{create.instance_id}.json"
        )
        original = reference.read_bytes()
        pending = AnthropicBatchReadyV1.model_validate_json(original)
        assert canonical_bytes(pending) == original
        assert pending.status.submission_id == create.instance_id
        assert pending.status.remote_id == create.remote_id == "msgbatch_1"
        assert pending.receipt_sha256 == bytes_digest(canonical_bytes(create))
        assert pending.receipt_sha256 != create.instance_id
    wrong_status = pending.status.model_copy(
        update={"submission_id": pending.receipt_sha256}
    )
    wrong = pending.model_copy(update={"status": wrong_status})
    events, diagnostics = service.events(), records(tmp_path)
    with restore_batch_store(store):
        replacement = artifacts.put(canonical_bytes(wrong), "application/json")
        artifacts.publish_reference(replacement, "damaged-reference.json").replace(
            reference
        )
        with (
            installed(Service(service.path)),
            pytest.raises(
                LifecycleError,
                match="^durable run integrity or storage operation failed$",
            ) as raised,
        ):
            collect_batch("001", store=store)
        assert isinstance(raised.value.__context__, IntegrityError)
        assert raised.value.__context__.args == (
            "Anthropic Batch ready reference differs",
        )
        assert service.events() == events and records(tmp_path) == diagnostics
        assert not records(tmp_path, projection)
        assert not records(tmp_path, _SOURCE_CURSORS)
        assert not records(tmp_path, "entity_id LIKE 'anthropic-admission:%'")
        assert records(tmp_path, "kind='operation'") == [create_record]
        with ReadOnlyRepository(store) as repo:
            assert repo.summary("001").results == 0 and not member_receipts(repo)

    assert reference.read_bytes() == original
    with installed(Service(service.path)):
        recovered = collect_batch("001", store=store)
    assert recovered.outcome == "ok" and not recovered.batch.recovery_required
    assert recovered.batch.accepted_jobs == 1 and recovered.batch.missing_members == 0
    (projected,) = records(tmp_path, projection)
    assert canonical_bytes(projected) == original
    assert records(tmp_path, "kind='operation'") == [create_record]
    assert service.events().count(("GET", BATCH_PATH + "/msgbatch_1/results")) == 1
    assert [event for event in service.events() if event[0] == "POST"] == [
        ("POST", BATCH_PATH)
    ]


@pytest.mark.parametrize("fault", ["missing-shard", "missing-acceptance"])
def test_collect_rejects_unbound_ready_projection(tmp_path: Path, fault: str) -> None:
    service = ready(tmp_path, capture="minimal", count=1)
    store = tmp_path / "store"
    if fault == "missing-acceptance":
        with installed(service):
            parent = collect_batch("001", store=store)
        assert parent.outcome == "ok" and not parent.batch.recovery_required
        with ReadOnlyRepository(store) as repo:
            task_id = next(repo.iter_results("001")).task_id
        spec = load_run_spec(tmp_path / "config.json")
        events = service.events()

        async def prepare_sibling() -> None:
            adapter = AnthropicBatchAdapter(batch_context(spec))
            budget = InvocationBudget(BatchControlOptionsV1())
            with AnthropicBatchSession("001", store, adapter, budget) as session:
                session.open_sources(spec, use_frozen_snapshot=False)
                prepare_batch_retry(
                    session,
                    RetrySelection(
                        task_ids=(task_id,),
                        operation_id="unaccepted-sibling",
                        allow_completed=True,
                    ),
                )

        with installed(service):
            asyncio.run(prepare_sibling())
        assert service.events() == events

    with Repository(store) as repo:
        sequence, raw = repo.connection.execute(
            "SELECT fact_seq,record_json FROM batch_facts WHERE run_id=? "
            "AND kind='cursor' AND entity_id LIKE 'anthropic-ready:%'",
            ("001",),
        ).fetchone()
        projection = AnthropicBatchReadyV1.model_validate_json(raw)
        accepted = repo.get_submission("001", projection.status.submission_id)
        assert accepted.certainty == "accepted"
        assert accepted.batch_uid == projection.shard_id
        if fault == "missing-shard":
            message = "Anthropic Batch shard proof is unavailable"
            updates = {"shard_id": "unprepared-shard"}
        else:
            message = "Anthropic Batch ready source lacks acceptance"
            (shard_id,) = repo.connection.execute(
                "SELECT shard_id FROM batch_preparations "
                "WHERE run_id=? AND shard_id!=?",
                ("001", projection.shard_id),
            ).fetchone()
            submission = repo.connection.execute(
                "SELECT 1 FROM submissions WHERE run_id=? AND batch_uid=?",
                ("001", shard_id),
            ).fetchone()
            assert submission is None
            # Keep selection on the sibling key after the parent cursor exhausts.
            updates = {
                "shard_id": shard_id,
                "source_id": batch_source_id(
                    projection.manifest_sha256, shard_id, accepted.submission_id
                ),
            }
            assert updates["source_id"] != projection.source_id
        replacement = canonical_bytes(projection.model_copy(update=updates))
        artifact = ArtifactStore(repo.run_directory("001"), create=False).put(
            replacement, "application/json"
        )
        repo.register_artifact("001", artifact)

    corrupt_row(
        store,
        "batch_facts",
        "UPDATE batch_facts SET record_json=?, receipt_sha256=? "
        "WHERE run_id=? AND fact_seq=?",
        (replacement.decode(), artifact.sha256, "001", sequence),
    )
    events = service.events()
    selectors = records(tmp_path, "entity_id='anthropic-selection'")
    facts = records(tmp_path, "entity_id!='anthropic-selection'")
    with ReadOnlyRepository(store) as repo:
        digests = {identity.sha256 for identity in repo.iter_artifacts("001")}
        members, results = member_receipts(repo), list(repo.iter_results("001"))

    with installed(service), pytest.raises(LifecycleError) as raised:
        collect_batch("001", store=store)
    assert raised.value.category == "execution"
    assert isinstance(raised.value.__context__, IntegrityError)
    assert raised.value.__context__.args == (message,)
    assert service.events() == events
    assert records(tmp_path, "entity_id!='anthropic-selection'") == facts
    expected = AnthropicBatchSelectionV1(
        sequence=selectors[-1]["sequence"] + 1 if selectors else 1, after=sequence
    )
    selector = canonical_bytes(expected)
    assert records(tmp_path, "entity_id='anthropic-selection'") == [
        *selectors,
        json.loads(selector),
    ]
    with ReadOnlyRepository(store) as repo:
        assert repo.get_owner("001") is None
        assert repo.get_submission("001", accepted.submission_id) == accepted
        assert member_receipts(repo) == members
        assert list(repo.iter_results("001")) == results
        after = {identity.sha256 for identity in repo.iter_artifacts("001")}
        assert after == digests | {bytes_digest(selector)}


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        pytest.param(
            "shard-model", "Anthropic Batch shard context differs", id="shard-model"
        ),
        pytest.param(
            "create-intent-digest",
            "Anthropic Batch create intent is unavailable",
            id="create-intent-digest",
        ),
    ],
)
def test_pending_terminal_receipt_requires_bound_shard_and_intent(
    tmp_path: Path, fault: str, message: str
) -> None:
    service, create_record = _pending_terminal_receipt(tmp_path)
    create = AnthropicBatchCreateReceiptV1.model_validate(create_record)
    store = tmp_path / "store"
    projection = "entity_id LIKE 'anthropic-ready:%'"
    assert not records(tmp_path, projection)
    with ReadOnlyRepository(store) as repo:
        accepted = repo.get_submission("001", create.instance_id)
        assert accepted.certainty == "accepted"
        assert accepted.remote_id == create.remote_id
        artifacts = ArtifactStore(repo.run_directory("001"), create=False)
        terminal = artifacts.reference_path(
            f"batch/anthropic-terminal/{create.instance_id}.json"
        )
        terminal_bytes = terminal.read_bytes()
        pending = AnthropicBatchReadyV1.model_validate_json(terminal_bytes)
        assert canonical_bytes(pending) == terminal_bytes
        receipt = artifacts.reference_path(
            f"batch/operations/{create.instance_id}.json"
        )
        create_bytes = receipt.read_bytes()
        assert create_bytes == canonical_bytes(create)
        assert pending.receipt_sha256 == bytes_digest(create_bytes)
        assert pending.shard_id == accepted.batch_uid
        shard_json, shard_digest = repo.connection.execute(
            "SELECT record_json,receipt_sha256 FROM batch_preparations "
            "WHERE run_id=? AND shard_id=?",
            ("001", pending.shard_id),
        ).fetchone()
        shard = AnthropicBatchShardV1.model_validate_json(shard_json)
        shard_artifact = repo.get_artifact("001", shard_digest)
        assert artifacts.read(shard_artifact) == shard_json.encode()
        intent_json, intent_digest = repo.connection.execute(
            "SELECT record_json,intent_sha256 FROM batch_operations "
            "WHERE run_id=? AND instance_id=? AND kind='create'",
            ("001", create.instance_id),
        ).fetchone()
        assert bytes_digest(intent_json.encode()) == intent_digest
        assert intent_digest == create.intent_sha256

    events, evidence = service.events(), records(tmp_path, "1=1")
    with restore_batch_store(store):
        if fault == "shard-model":
            context = shard.context.model_copy(update={"model": "claude-haiku-4-5"})
            assert context != shard.context
            raw = canonical_bytes(shard.model_copy(update={"context": context}))
            assert AnthropicBatchShardV1.model_validate_json(raw).context == context
            replacement = artifacts.put(raw, "application/json")
            with Repository(store) as repo:
                repo.register_artifact("001", replacement)
            corrupt_row(
                store,
                "batch_preparations",
                "UPDATE batch_preparations SET record_json=?,receipt_sha256=? "
                "WHERE run_id=? AND shard_id=?",
                (raw.decode(), replacement.sha256, "001", pending.shard_id),
            )
        else:
            assert shard_digest != intent_digest
            corrupt_row(
                store,
                "batch_operations",
                "UPDATE batch_operations SET intent_sha256=? "
                "WHERE run_id=? AND instance_id=? AND kind='create'",
                (shard_digest, "001", create.instance_id),
            )
        with (
            installed(Service(service.path)),
            pytest.raises(
                LifecycleError,
                match="^durable run integrity or storage operation failed$",
            ) as raised,
        ):
            collect_batch("001", store=store)
        assert isinstance(raised.value.__context__, IntegrityError)
        assert raised.value.__context__.args == (message,)
        assert not records(tmp_path, projection)
        assert service.events() == events and records(tmp_path, "1=1") == evidence
        assert terminal.read_bytes() == terminal_bytes
        assert receipt.read_bytes() == create_bytes

    with installed(Service(service.path)):
        recovered = collect_batch("001", store=store)
    assert recovered.outcome == "ok" and not recovered.batch.recovery_required
    assert recovered.batch.accepted_jobs == 1 and recovered.batch.missing_members == 0
    (projected,) = records(tmp_path, projection)
    assert canonical_bytes(projected) == terminal_bytes
    assert records(tmp_path, "kind='operation'") == [create_record]
    assert [event for event in service.events() if event[0] == "POST"] == [
        ("POST", BATCH_PATH)
    ]


def test_cancel_acknowledgment_is_bound_to_post(tmp_path: Path) -> None:
    config = write_case(tmp_path, capture="minimal")
    store = tmp_path / "store"
    service = Service(tmp_path / "service.sqlite")
    prepare_batch(config, store=store, run_id="001")
    with installed(service):
        assert submit_batch("001", store=store).outcome == "ok"
        canceled = cancel_batch("001", store=store)
    assert canceled.batch.cancel_all and canceled.batch.unresolved_operations == 0
    (receipt,) = records(
        tmp_path,
        "kind='operation' AND entity_id IN "
        "(SELECT instance_id FROM batch_operations WHERE kind='cancel')",
    )
    assert (receipt["outcome"], receipt["remote_id"]) == ("accepted", "msgbatch_1")
    (completion,) = [
        row
        for row in records(tmp_path)
        if row["stage"] == "cancel" and row["phase"] == "completion"
    ]
    assert (completion["intent_id"], completion["job_id"]) == (
        receipt["instance_id"],
        receipt["remote_id"],
    )
    assert completion["http_status"] == 200 and completion["interruption"] is None

    with installed(Service(service.path)):
        resumed = resume_batch("001", store=store)
    assert resumed.batch.unresolved_operations == resumed.batch.missing_members == 0
    assert not records(tmp_path, "entity_id LIKE 'anthropic-cancel:%'")
    assert service.events().count(("POST", BATCH_PATH)) == 1
    assert service.events().count(("POST", BATCH_PATH + "/msgbatch_1/cancel")) == 1
    with ReadOnlyRepository(store) as repo:
        path = repo.run_directory("001") / "batch/operations"
        reference = path / f"{receipt['instance_id']}.json"
        assert reference.read_bytes() == canonical_bytes(receipt)
        members = [
            AnthropicBatchMemberReceiptV1.model_validate_json(row[0])
            for row in repo.connection.execute(
                "SELECT record_json FROM batch_member_receipts"
            )
        ]
    assert sorted(member.kind for member in members) == [
        "confirmed_cancellation",
        "response",
    ]
    assert sum(member.usage.input_tokens or 0 for member in members) == 7
    assert sum(member.usage.output_tokens or 0 for member in members) == 3


def test_cancel_recovery_rejects_misbound_observation(tmp_path: Path) -> None:
    class CutAtCancelIntent(BaseException):
        pass

    store = tmp_path / "store"
    prepare_batch(write_case(tmp_path, capture="full"), store=store, run_id="001")
    service = Service(tmp_path / "service.sqlite")

    def cut(stage: str, _identity: str) -> None:
        if stage == "after_batch_intent":
            raise CutAtCancelIntent

    with installed(service):
        assert submit_batch("001", store=store).outcome == "ok"
        with pytest.raises(CutAtCancelIntent):
            cancel_batch("001", store=store, _fault=cut)
    assert service.events() == [("POST", BATCH_PATH)]
    # Model cancellation by the provider without an acknowledgment of our intent.
    with closing(sqlite3.connect(service.path)) as db, db:
        assert db.execute("UPDATE jobs SET canceled=1 WHERE id=1").rowcount == 1
    with installed(Service(service.path)):
        collected = resume_batch("001", store=store)
    assert collected.batch.cancel_all and collected.batch.unresolved_operations == 1
    assert collected.batch.accepted_jobs == 1 and collected.batch.missing_members == 0
    cursors = records(tmp_path, _SOURCE_CURSORS)
    assert cursors[-1]["position"] == 2 and cursors[-1]["exhausted"]
    where = "entity_id LIKE 'anthropic-cancel:%'"
    (observation,) = records(tmp_path, where)
    observed = AnthropicBatchCancelObservedV1.model_validate(observation)
    assert observed.status.cancel_initiated_at is not None
    assert observed.status.created_at == "2026-11-01T00:00:00Z"
    with ReadOnlyRepository(store) as repo:
        (row,) = repo.connection.execute(
            "SELECT record_json FROM batch_operations WHERE run_id='001' AND kind='cancel'"
        ).fetchone()
        intent = BatchOperationIntentV1.model_validate_json(row)
        assert observed.intent_id == intent.instance_id
        assert observed.status.remote_id == intent.remote_id == "msgbatch_1"
        receipts = member_receipts(repo)
        prefix = list(repo.iter_results("001"))
    assert sorted(row.status for row in prefix) == [
        "cancelled",
        "cancelled",
        "complete",
        "complete",
    ]
    assert sorted(receipt.provider_result for receipt in receipts) == [
        "canceled",
        "succeeded",
    ]
    operations = records(tmp_path, "kind='operation'")
    (create,) = operations
    assert create["instance_id"] == observed.status.submission_id
    events, diagnostics = service.events(), records(tmp_path)
    new_status = observed.status.model_copy(
        update={"created_at": "2026-11-01T00:01:00Z"}
    )
    misbound = observed.model_copy(update={"status": new_status})

    with restore_batch_store(store):
        with Repository(store) as repo, ExecutorOwnership(repo, "001") as owner:
            assert owner.owner is not None
            fact(
                repo,
                "001",
                owner.owner.token,
                "cursor",
                "anthropic-cancel:" + intent.instance_id,
                misbound,
            )
        with (
            installed(Service(service.path)),
            pytest.raises(
                LifecycleError,
                match="^durable run integrity or storage operation failed$",
            ) as raised,
        ):
            resume_batch("001", store=store)
        assert isinstance(raised.value.__context__, IntegrityError)
        assert raised.value.__context__.args == (
            "Anthropic Batch cancel observation differs",
        )
        assert service.events() == events and records(tmp_path) == diagnostics
        assert records(tmp_path, "kind='operation'") == operations
        assert records(tmp_path, _SOURCE_CURSORS) == cursors
        with ReadOnlyRepository(store) as repo:
            assert member_receipts(repo) == receipts
            assert list(repo.iter_results("001")) == prefix

    assert records(tmp_path, where) == [observation]
    with installed(Service(service.path)):
        recovered = resume_batch("001", store=store)
    assert recovered.batch == collected.batch
    assert records(tmp_path, _SOURCE_CURSORS) == cursors
    assert records(tmp_path, "kind='operation'") == operations
    with ReadOnlyRepository(store) as repo:
        assert member_receipts(repo) == receipts
        assert list(repo.iter_results("001")) == prefix
        assert (
            repo.connection.execute("SELECT count(*) FROM observations").fetchone()[0]
            == 2
        )
    assert [
        row for row in records(tmp_path) if row["stage"] == "cancel_reconciliation"
    ] == [row for row in diagnostics if row["stage"] == "cancel_reconciliation"]
    assert [event for event in service.events() if event[0] == "POST"] == [
        ("POST", BATCH_PATH)
    ]


def test_cancel_read_does_not_create_post_receipt(tmp_path: Path) -> None:
    config = write_case(tmp_path, capture="minimal")
    store = tmp_path / "store"
    service = Service(tmp_path / "service.sqlite")
    prepare_batch(config, store=store, run_id="001")
    with installed(service):
        submit_batch("001", store=store)
    stopped = child(tmp_path, "cancel", "after_batch_forward")
    assert stopped.returncode == 77, stopped.stderr
    with installed(service):
        result = resume_batch("001", store=store)
    assert result.batch.cancel_all and result.batch.unresolved_operations == 1
    observed = records(tmp_path, "entity_id LIKE 'anthropic-cancel:%'")
    assert (
        len(observed) == 1 and observed[0]["status"]["cancel_initiated_at"] is not None
    )
    with ReadOnlyRepository(store) as repo:
        assert sorted(r.status for r in repo.iter_results("001")) == [
            "cancelled",
            "cancelled",
            "complete",
            "complete",
        ]
    with installed(service):
        resume_batch("001", store=store)
    assert service.events().count(("POST", BATCH_PATH + "/msgbatch_1/cancel")) == 1
    assert (
        len(
            {
                x["call_id"]
                for x in records(tmp_path)
                if x["stage"] == "cancel_reconciliation"
            }
        )
        == 1
    )


def test_cancel_reconciles_lost_response_after_read_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from httpx2 import ReadError, Request, Response

    config = write_case(tmp_path, capture="full")
    store = tmp_path / "store"
    service = Service(tmp_path / "service.sqlite")
    prepare_batch(config, store=store, run_id="001")
    job_path = BATCH_PATH + "/msgbatch_1"
    cancel_path = job_path + "/cancel"
    respond = service.request
    failed_read = False

    async def interrupted(request: Request) -> Response:
        nonlocal failed_read
        response = await respond(request)
        if (request.method, request.url.path) == ("POST", cancel_path):
            await response.aclose()
            raise ReadError("synthetic lost cancel response", request=request)
        if (request.method, request.url.path) == ("GET", job_path) and not failed_read:
            failed_read = True
            await response.aclose()
            return Response(
                response.status_code,
                headers=response.headers,
                stream=Parts(service, [], interrupt=True, path=job_path),
            )
        return response

    monkeypatch.setattr(service, "request", interrupted)
    observed_where = "entity_id LIKE 'anthropic-cancel:%'"
    with installed(service):
        assert submit_batch("001", store=store).outcome == "ok"
        sent = cancel_batch("001", store=store)
        unavailable = cancel_batch("001", store=store)
        assert not records(tmp_path, observed_where)
        collected = resume_batch("001", store=store)
    for report in (sent, unavailable):
        assert report.outcome == "partial" and report.batch.unresolved_operations == 1
        assert report.batch.local_stop and report.batch.cancel_all
        assert report.batch.missing_members == 2
    assert collected.outcome == "partial" and collected.batch.unresolved_operations == 1
    assert collected.batch.local_stop and collected.batch.cancel_all
    assert collected.batch.missing_members == 0
    cursor = records(tmp_path, _SOURCE_CURSORS)[-1]
    assert cursor["position"] == 2 and cursor["exhausted"] is True

    requests = json.loads(service.body())["requests"]
    success_row, canceled_row = service.result_rows(1, requests, canceled=True)
    with ReadOnlyRepository(store) as repo:
        (row,) = repo.connection.execute(
            "SELECT record_json FROM batch_operations WHERE run_id=? AND kind='cancel'",
            ("001",),
        ).fetchall()
        intent = BatchOperationIntentV1.model_validate_json(row[0])
        operations = repo.run_directory("001") / "batch" / "operations"
        assert not (operations / f"{intent.instance_id}.json").exists()
        assert not repo.connection.execute(
            "SELECT 1 FROM batch_facts WHERE run_id=? AND kind='operation' AND entity_id=?",
            ("001", intent.instance_id),
        ).fetchone()
        by_key = {receipt.member_key: receipt for receipt in member_receipts(repo)}
        assert set(by_key) == {success_row["custom_id"], canceled_row["custom_id"]}
        succeeded = by_key[success_row["custom_id"]]
        canceled = by_key[canceled_row["custom_id"]]
        successful = repo.get_results_for_attempt("001", succeeded.identity.attempt_id)
        cancelled = repo.get_results_for_attempt("001", canceled.identity.attempt_id)
        assert [row.status for row in successful] == ["complete", "complete"]
        assert [row.status for row in cancelled] == ["cancelled", "cancelled"]
        assert (
            repo.connection.execute("SELECT count(*) FROM observations").fetchone()[0]
            == 2
        )
    assert (intent.sequence, intent.remote_id) == (1, "msgbatch_1")
    assert (succeeded.provider_result, succeeded.kind) == ("succeeded", "response")
    assert (canceled.provider_result, canceled.kind) == (
        "canceled",
        "confirmed_cancellation",
    )
    assert (succeeded.usage.input_tokens, succeeded.usage.output_tokens) == (7, 3)
    assert (canceled.usage.input_tokens, canceled.usage.output_tokens) == (None, None)
    (observed,) = records(tmp_path, observed_where)
    assert observed["intent_id"] == intent.instance_id
    status = observed["status"]
    assert status["remote_id"] == intent.remote_id
    assert status["submission_id"] == succeeded.identity.submission_id
    assert status["submission_id"] == canceled.identity.submission_id
    assert status["cancel_initiated_at"] is not None

    completions = [
        row
        for row in records(tmp_path)
        if row["phase"] == "completion" and row["stage"].startswith("cancel")
    ]
    assert [
        (row["stage"], row["http_status"], row["interruption"]) for row in completions
    ] == [
        ("cancel", None, "transport_error"),
        ("cancel_reconciliation", 200, "transport_error"),
        ("cancel_reconciliation", 200, None),
    ]
    for row in completions:
        assert (row["intent_id"], row["job_id"]) == (
            intent.instance_id,
            intent.remote_id,
        )
    assert completions[1]["body"] is None
    body = private_body(tmp_path, completions[-1])
    assert body is not None
    assert json.loads(body) == service.metadata(1, requests, "ended", canceled=True)
    events = service.events()
    assert ("CLOSE", job_path) in events
    assert [event for event in events if event[0] == "POST"] == [
        ("POST", BATCH_PATH),
        ("POST", cancel_path),
    ]


def test_cancel_recovery_rejects_misbound_intent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from httpx2 import ReadError, Request, Response

    store = tmp_path / "store"
    prepare_batch(write_case(tmp_path, capture="full"), store=store, run_id="001")
    service = Service(tmp_path / "service.sqlite")
    job_path = BATCH_PATH + "/msgbatch_1"
    cancel_path = job_path + "/cancel"
    respond = service.request

    async def lose_cancel_response(request: Request) -> Response:
        response = await respond(request)
        if (request.method, request.url.path) == ("POST", cancel_path):
            await response.aclose()
            raise ReadError("synthetic lost cancel response", request=request)
        return response

    monkeypatch.setattr(service, "request", lose_cancel_response)
    with installed(service):
        assert submit_batch("001", store=store).outcome == "ok"
        sent = cancel_batch("001", store=store)
    assert sent.outcome == "partial" and sent.batch.unresolved_operations == 1
    assert sent.batch.local_stop and sent.batch.cancel_all
    events, evidence = service.events(), records(tmp_path, "1=1")
    assert events == [("POST", BATCH_PATH), ("POST", cancel_path)]
    assert not records(tmp_path, "entity_id LIKE 'anthropic-ready:%'")
    (create,) = records(tmp_path, "kind='operation'")
    with ReadOnlyRepository(store) as repo:
        raw, digest = repo.connection.execute(
            "SELECT record_json,intent_sha256 FROM batch_operations "
            "WHERE run_id=? AND kind='cancel'",
            ("001",),
        ).fetchone()
        intent = BatchOperationIntentV1.model_validate_json(raw)
        assert canonical_bytes(intent) == raw.encode()
        assert bytes_digest(raw.encode()) == digest
        assert intent.remote_id == create["remote_id"] == "msgbatch_1"
        assert intent.instance_id != create["instance_id"]
        artifacts = ArtifactStore(repo.run_directory("001"), create=False)
        cancel_receipt = artifacts.reference_path(
            f"batch/operations/{intent.instance_id}.json"
        )
        assert not cancel_receipt.exists()

    changed = canonical_bytes(intent.model_copy(update={"remote_id": "msgbatch_other"}))
    replacement_intent = BatchOperationIntentV1.model_validate_json(changed)
    assert replacement_intent.remote_id == "msgbatch_other"
    with restore_batch_store(store):
        replacement = artifacts.put(changed, "application/json")
        with Repository(store) as repo:
            repo.register_artifact("001", replacement)
        corrupt_row(
            store,
            "batch_operations",
            "UPDATE batch_operations SET record_json=?,intent_sha256=? "
            "WHERE run_id=? AND instance_id=? AND kind='cancel'",
            (changed.decode(), replacement.sha256, "001", intent.instance_id),
        )
        with (
            installed(Service(service.path)),
            pytest.raises(
                LifecycleError,
                match="^durable run integrity or storage operation failed$",
            ) as raised,
        ):
            resume_batch("001", store=store)
        assert isinstance(raised.value.__context__, IntegrityError)
        assert raised.value.__context__.args == (
            "Anthropic Batch cancel differs from accepted job",
        )
        assert service.events() == events and records(tmp_path, "1=1") == evidence
        assert not cancel_receipt.exists()

    with installed(Service(service.path)):
        recovered = resume_batch("001", store=store)
    assert recovered.batch.cancel_all and recovered.batch.unresolved_operations == 1
    assert recovered.batch.missing_members == 0
    (observation,) = records(tmp_path, "entity_id LIKE 'anthropic-cancel:%'")
    observed = AnthropicBatchCancelObservedV1.model_validate(observation)
    assert observed.intent_id == intent.instance_id
    assert observed.status.submission_id == create["instance_id"]
    assert observed.status.remote_id == intent.remote_id
    assert observed.status.cancel_initiated_at is not None
    assert not cancel_receipt.exists()
    assert records(tmp_path, "kind='operation'") == [create]
    recovered_events = service.events()
    assert recovered_events[len(events)] == ("GET", job_path)
    assert [event for event in recovered_events if event[0] == "POST"] == [
        ("POST", BATCH_PATH),
        ("POST", cancel_path),
    ]


def test_cancel_without_proof_retains_unresolved_intent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = write_case(tmp_path, capture="full")
    store = tmp_path / "store"
    service = Service(tmp_path / "service.sqlite")
    prepare_batch(config, store=store, run_id="001")
    metadata = service.metadata

    def without_cancel_proof(
        ordinal: int, requests: list[dict[str, Any]], _status: str, _canceled: bool
    ) -> dict[str, Any]:
        return metadata(ordinal, requests, "in_progress", False)

    with installed(service):
        assert submit_batch("001", store=store).outcome == "ok"
        monkeypatch.setattr(service, "metadata", without_cancel_proof)
        sent = cancel_batch("001", store=store)
        reconciled = cancel_batch("001", store=store)
    for report in (sent, reconciled):
        assert report.outcome == "partial"
        assert report.batch.local_stop and report.batch.cancel_all
        assert report.batch.unresolved_operations == 1
        assert report.batch.missing_members == 2
    job_path = BATCH_PATH + "/msgbatch_1"
    assert service.events() == [
        ("POST", BATCH_PATH),
        ("POST", job_path + "/cancel"),
        ("GET", job_path),
    ]

    with ReadOnlyRepository(store) as repo:
        (row,) = repo.connection.execute(
            "SELECT record_json FROM batch_operations WHERE run_id=? AND kind='cancel'",
            ("001",),
        ).fetchall()
        intent = BatchOperationIntentV1.model_validate_json(row[0])
        assert (intent.sequence, intent.remote_id) == (1, "msgbatch_1")
        operations = repo.run_directory("001") / "batch" / "operations"
        assert not (operations / f"{intent.instance_id}.json").exists()
        assert not repo.connection.execute(
            "SELECT 1 FROM batch_facts WHERE run_id=? AND kind='operation' AND entity_id=?",
            ("001", intent.instance_id),
        ).fetchone()
        assert not member_receipts(repo)
        assert not list(repo.iter_results("001"))
    assert not records(tmp_path, "entity_id LIKE 'anthropic-cancel:%'")
    completions = [
        row
        for row in records(tmp_path)
        if row["stage"].startswith("cancel") and row["phase"] == "completion"
    ]
    assert [row["stage"] for row in completions] == ["cancel", "cancel_reconciliation"]
    for completion in completions:
        assert (completion["intent_id"], completion["job_id"]) == (
            intent.instance_id,
            intent.remote_id,
        )
        assert completion["http_status"] == 200 and completion["interruption"] is None
        body = private_body(tmp_path, completion)
        assert body is not None
        document = json.loads(body)
        assert document["processing_status"] == "in_progress"
        assert document["cancel_initiated_at"] is None


@pytest.mark.parametrize("dimension", ["bytes", "steps"])
@pytest.mark.parametrize("fit", [False, True])
def test_collection_reserve_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dimension: str, fit: bool
) -> None:
    service = ready(tmp_path)
    store = tmp_path / "store"
    options = BatchControlOptionsV1()
    if dimension == "steps":
        options = BatchControlOptionsV1(max_io_steps=581 if fit else 580)
    else:
        from httpx2 import Response

        metadata = service.metadata(
            1, json.loads(service.body())["requests"], "ended", False
        )
        total = len(Response(200, json=metadata).content) + 17 * 1_048_576
        monkeypatch.setattr(
            InvocationBudget,
            "byte_limit",
            property(lambda _: total if fit else total - 1),
        )
    with installed(service):
        result = collect_batch("001", store=store, options=options)
    assert result.outcome == ("ok" if fit else "partial")
    assert service.events().count(("GET", BATCH_PATH + "/msgbatch_1/results")) == int(
        fit
    )
    assert len(records(tmp_path, "entity_id LIKE 'anthropic-admission:%'")) == int(fit)


@pytest.mark.parametrize("boundary", ["steps", "deadline"])
def test_offline_wait_reuses_anthropic_ready_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    from batch_clock import batch_clock
    from httpx2 import Request, Response

    from judgmentllm.persistence.hashing import semantic_digest
    from judgmentllm.persistence.native_batch import latest

    service = ready(tmp_path, count=1, poll=False)
    run_id, store = "001", tmp_path / "store"
    assert service.events() == [("POST", BATCH_PATH)]
    with ReadOnlyRepository(store, preserve_files=True) as repo:
        artifacts = ArtifactStore(repo.run_directory(run_id), create=False)
        manifest_ref = repo.get_manifest(run_id).artifact
        (row,) = repo.connection.execute(
            "SELECT record_json FROM batch_prepared_members WHERE run_id=?", (run_id,)
        ).fetchall()
        member = BatchMemberV1.model_validate_json(row[0])
        submission = repo.get_submission_for_attempt(run_id, member.attempt_id)
        assert submission is not None and submission.certainty == "accepted"
        assert submission.batch_uid == member.shard_id
        submission_id = submission.submission_id
        create_ref = AnthropicBatchSession.receipt_reference(submission_id)
        create = read_reference(repo, run_id, create_ref, AnthropicBatchCreateReceiptV1)
        assert create is not None
        assert (create.instance_id, create.remote_id) == (submission_id, "msgbatch_1")
        assert create.remote_id == submission.remote_id
    create_bytes = canonical_bytes(create)
    create_path = artifacts.reference_path(create_ref)
    ready_ref = f"batch/anthropic-terminal/{submission_id}.json"
    ready_key = (run_id, f"anthropic-ready:{submission_id}")
    ready_path = artifacts.reference_path(ready_ref)
    assert not ready_path.exists()
    job_path = f"{BATCH_PATH}/{create.remote_id}"
    options = BatchControlOptionsV1(
        max_polls=1, max_io_steps=582 if boundary == "steps" else 1024
    )

    async def first_wait() -> tuple[str, bool, bool]:
        if boundary == "steps":
            # The buffered poll spends two steps. Selection, stream entry and
            # the hidden prelude spend three more, leaving 577 of 578 required.
            return await _fixture_wait(service, store, options)
        original_request = service.request
        job_reads = 0
        with batch_clock(monkeypatch) as clock, monkeypatch.context() as timing:

            async def expire_after_prelude(request: Request) -> Response:
                nonlocal job_reads
                response = await original_request(request)
                if request.method == "GET" and request.url.path == job_path:
                    assert response.is_stream_consumed
                    job_reads += 1
                    if job_reads == 2:
                        clock.advance(6)
                return response

            timing.setattr(service, "request", expire_after_prelude)
            result = await _fixture_wait(
                service, store, options.model_copy(update={"deadline_seconds": 5})
            )
            (budget,) = clock.budgets
            assert job_reads == 2 and budget.closed and clock.now >= budget.deadline
            return result

    assert asyncio.run(first_wait()) == ("partial", True, boundary == "steps")
    partial_events = [("POST", BATCH_PATH), ("GET", job_path), ("GET", job_path)]
    assert service.events() == partial_events
    admission_where = "entity_id LIKE 'anthropic-admission:%'"
    assert not records(tmp_path, admission_where)
    assert not records(tmp_path, _SOURCE_CURSORS)
    assert create_path.read_bytes() == create_bytes
    ready_bytes = ready_path.read_bytes()
    ready_query = (
        "SELECT receipt_sha256,record_json FROM batch_facts "
        "WHERE run_id=? AND kind='cursor' AND entity_id=?"
    )
    projection = (bytes_digest(ready_bytes), ready_bytes.decode())
    source = batch_source_id(manifest_ref.sha256, member.shard_id, submission_id)
    with ReadOnlyRepository(store, preserve_files=True) as repo:
        assert repo.get_submission(run_id, submission_id) == submission
        projected_create = latest(
            repo,
            run_id,
            "operation",
            submission_id,
            AnthropicBatchCreateReceiptV1,
            require_retained=True,
        )
        assert projected_create == create
        pinned = read_reference(repo, run_id, ready_ref, AnthropicBatchReadyV1)
        assert pinned is not None
        assert [
            tuple(row) for row in repo.connection.execute(ready_query, ready_key)
        ] == [projection]
        assert (pinned.receipt_sha256, pinned.manifest_sha256, pinned.shard_id) == (
            bytes_digest(create_bytes),
            manifest_ref.sha256,
            member.shard_id,
        )
        assert pinned.source_id == source
        assert (pinned.status.submission_id, pinned.status.remote_id) == (
            submission_id,
            create.remote_id,
        )
        assert (pinned.status.created_at, pinned.status.expires_at) == (
            create.created_at,
            create.expires_at,
        )
        assert pinned.status.provider_state == "ended"
        assert pinned.status.counts.succeeded == 1
        assert pinned.status.results_url == f"{BATCH_ORIGIN}{job_path}/results"
        assert not member_receipts(repo) and repo.summary(run_id).results == 0
        assert repo.connection.execute("SELECT 1 FROM observations").fetchone() is None

    original_iter = Parts.__aiter__

    async def observe_eof(stream: Parts) -> AsyncIterator[bytes]:
        async for block in original_iter(stream):
            yield block
        if stream.path == "/results":
            stream.service.record("EOF", stream.path)

    with monkeypatch.context() as wire:
        wire.setattr(Parts, "__aiter__", observe_eof)
        complete = asyncio.run(_fixture_wait(Service(service.path), store, options))
    assert complete == ("ok", False, False)
    assert service.events() == partial_events + [
        ("GET", job_path),
        ("GET", job_path + "/results"),
        ("EOF", "/results"),
        ("CLOSE", "/results"),
        ("GET", job_path),
    ]
    assert create_path.read_bytes() == create_bytes
    assert ready_path.read_bytes() == ready_bytes
    assert len(records(tmp_path, admission_where)) == 1
    with ReadOnlyRepository(store, preserve_files=True) as repo:
        assert repo.get_submission(run_id, submission_id) == submission.model_copy(
            update={"state": "resolved"}
        )
        assert [
            tuple(row) for row in repo.connection.execute(ready_query, ready_key)
        ] == [projection]
        (receipt,) = member_receipts(repo)
        named_receipt = read_reference(
            repo,
            run_id,
            f"batch/members/{member.member_key}.json",
            AnthropicBatchMemberReceiptV1,
        )
        assert named_receipt == receipt
        assert (receipt.member_key, receipt.source_id, receipt.source_position) == (
            member.member_key,
            source,
            0,
        )
        assert (
            receipt.identity.run_id,
            receipt.identity.submission_id,
            receipt.identity.request_uid,
            receipt.identity.attempt_id,
        ) == (run_id, submission_id, member.request_uid, member.attempt_id)
        (observation,) = repo.connection.execute(
            "SELECT observation_id,submission_id,attempt_id,raw_sha256 "
            "FROM observations WHERE run_id=?",
            (run_id,),
        ).fetchall()
        row_digest = bytes_digest(artifacts.read(receipt.retained))
        assert tuple(observation) == (
            receipt.identity.observation_id,
            submission_id,
            member.attempt_id,
            row_digest,
        )
        usage = receipt.usage
        assert (usage.input_tokens, usage.output_tokens) == (7, 3)
        assert usage.total_tokens is None and usage.reported_cost is None
        cursor = BatchCursorV1(
            run_id=run_id,
            submission_id=submission_id,
            source_id=source,
            position=1,
            prefix_sha256=semantic_digest(
                "batch-result-prefix-step-v1",
                [semantic_digest("anthropic-batch-prefix-v1", [source]), 0, row_digest],
            ),
            exhausted=True,
        )
        saved_cursor = latest(
            repo, run_id, "cursor", source, BatchCursorV1, require_retained=True
        )
        assert saved_cursor == cursor
        results = list(repo.iter_results(run_id))
        assert len(results) == 2
        assert {result.trait_id for result in results} == {"01", "02"}
        assert {
            (result.request_uid, result.attempt_id, result.status) for result in results
        } == {(member.request_uid, member.attempt_id, "complete")}
    frontier, exhausted = records(tmp_path, _SOURCE_CURSORS)
    assert BatchCursorV1.model_validate(frontier) == cursor.model_copy(
        update={"exhausted": False}
    )
    assert BatchCursorV1.model_validate(exhausted) == cursor


def test_offline_wait_recovers_named_ready_before_poll(tmp_path: Path) -> None:
    service, create_record = _pending_terminal_receipt(tmp_path)
    store = tmp_path / "store"
    create = AnthropicBatchCreateReceiptV1.model_validate(create_record)
    reference = f"batch/anthropic-terminal/{create.instance_id}.json"
    projection = "kind='cursor' AND entity_id LIKE 'anthropic-ready:%'"
    with ReadOnlyRepository(store, preserve_files=True) as repo:
        pinned = read_reference(repo, "001", reference, AnthropicBatchReadyV1)
        assert pinned is not None and pinned.status.remote_id == create.remote_id
        assert pinned.receipt_sha256 == bytes_digest(canonical_bytes(create))
        path = ArtifactStore(repo.run_directory("001"), create=False).reference_path(
            reference
        )
        ready_bytes = path.read_bytes()
    assert not records(tmp_path, projection)

    before = service.events()
    job_path = f"{BATCH_PATH}/{create.remote_id}"
    assert before == [("POST", BATCH_PATH), ("GET", job_path)]
    diagnostics = len(records(tmp_path))
    reopened = Service(service.path)
    outcome, _, _ = asyncio.run(
        _fixture_wait(reopened, store, BatchControlOptionsV1(max_polls=1))
    )
    assert outcome == "ok"
    assert reopened.events() == before + [
        ("GET", job_path),
        ("GET", job_path + "/results"),
        ("CLOSE", "/results"),
        ("GET", job_path),
    ]
    assert [
        row["stage"]
        for row in records(tmp_path)[diagnostics:]
        if row["phase"] == "completion"
    ] == ["results_prelude", "results_content", "results_confirmation"]
    assert path.read_bytes() == ready_bytes
    (projected,) = records(tmp_path, projection)
    assert canonical_bytes(projected) == ready_bytes
    assert records(tmp_path, "kind='operation'") == [create_record]


def test_offline_wait_stops_on_durable_conflict(tmp_path: Path) -> None:
    from judgmentllm.batch_models import AnthropicBatchAdmissionV1, BatchDiagnosticV1
    from judgmentllm.persistence.native_batch import latest

    service = ready(tmp_path, count=1, poll=False)
    store = tmp_path / "store"
    (record,) = records(tmp_path, "kind='operation'")
    create = AnthropicBatchCreateReceiptV1.model_validate(record)
    service.set("time_drift", "created_at")
    options = BatchControlOptionsV1(max_polls=2)
    error = "^Anthropic Batch wait found a durable source conflict$"
    with pytest.raises(IntegrityError, match=error):
        asyncio.run(_fixture_wait(service, store, options))

    events = [("POST", BATCH_PATH), ("GET", f"{BATCH_PATH}/{create.remote_id}")]
    assert service.events() == events
    with ReadOnlyRepository(store, preserve_files=True) as repo:
        submission = repo.get_submission("001", create.instance_id)
        assert submission.batch_uid is not None
        source = batch_source_id(
            repo.get_manifest("001").artifact.sha256,
            submission.batch_uid,
            submission.submission_id,
        )
        conflict = latest(
            repo,
            "001",
            "conflict",
            submission.submission_id,
            BatchDiagnosticV1,
            require_retained=True,
        )
        assert conflict is not None and conflict.code == "conflicting_terminal"
        admission = latest(
            repo,
            "001",
            "cursor",
            f"anthropic-admission:{source}",
            AnthropicBatchAdmissionV1,
            require_retained=True,
        )
        assert admission is not None and admission.code == "source_conflict"
        status = latest(
            repo, "001", "status", submission.submission_id, AnthropicBatchStatusV1
        )
        assert status is None or status.state == "running"

    reopened = Service(service.path)
    reopened.set("time_drift", None)
    with pytest.raises(IntegrityError, match=error):
        asyncio.run(_fixture_wait(reopened, store, options))
    assert reopened.events() == events
    assert not records(tmp_path, "entity_id LIKE 'anthropic-ready:%'")
    assert not records(tmp_path, _SOURCE_CURSORS)


def test_offline_wait_stops_on_interrupted_archive_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from judgmentllm.batch_models import AnthropicBatchAdmissionV1
    from judgmentllm.evidence._base import EvidenceModel
    from judgmentllm.persistence.native_batch import latest

    class ArchiveCut(BaseException):
        pass

    service = ready(tmp_path, count=1, poll=False)
    store = tmp_path / "store"
    (record,) = records(tmp_path, "kind='operation'")
    create = AnthropicBatchCreateReceiptV1.model_validate(record)
    service.set("archived", True)
    options = BatchControlOptionsV1(max_polls=2)
    write_fact = AnthropicBatchSession.write_fact

    def cut_before_status(
        session: AnthropicBatchSession, kind: str, entity: str, model: EvidenceModel
    ) -> None:
        if (
            kind == "status"
            and isinstance(model, AnthropicBatchStatusV1)
            and model.archived_at is not None
        ):
            assert entity == create.instance_id
            raise ArchiveCut
        write_fact(session, kind, entity, model)

    with monkeypatch.context() as fault:
        fault.setattr(AnthropicBatchSession, "write_fact", cut_before_status)
        with pytest.raises(ArchiveCut):
            asyncio.run(_fixture_wait(service, store, options))

    events = [("POST", BATCH_PATH), ("GET", f"{BATCH_PATH}/{create.remote_id}")]
    assert service.events() == events
    with ReadOnlyRepository(store, preserve_files=True) as repo:
        submission = repo.get_submission("001", create.instance_id)
        assert submission.batch_uid is not None
        source = batch_source_id(
            repo.get_manifest("001").artifact.sha256,
            submission.batch_uid,
            submission.submission_id,
        )
        admission = latest(
            repo,
            "001",
            "cursor",
            f"anthropic-admission:{source}",
            AnthropicBatchAdmissionV1,
            require_retained=True,
        )
        assert admission is not None and admission.code == "source_unavailable"
        assert (
            latest(repo, "001", "status", create.instance_id, AnthropicBatchStatusV1)
            is None
        )

    retained = records(tmp_path, "1=1")
    reopened = Service(service.path)
    reopened.set("archived", False)
    with pytest.raises(
        IntegrityError, match="^Anthropic Batch wait found a durable source failure$"
    ):
        asyncio.run(_fixture_wait(reopened, store, options))
    assert reopened.events() == events
    assert records(tmp_path, "1=1") == retained
    assert not records(tmp_path, _SOURCE_CURSORS)


def test_offline_wait_cancellation_wins_over_stream_close_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from anthropic import AsyncAPIResponse
    from anthropic._response import AsyncResponseContextManager

    from judgmentllm.persistence.ownership import executor_is_active

    service = ready(tmp_path, count=1)
    store = tmp_path / "store"
    before = service.events()
    job_path = f"{BATCH_PATH}/msgbatch_1"
    context_type = cast(
        type[AsyncResponseContextManager[AsyncAPIResponse[object]]],
        AsyncResponseContextManager,
    )
    original_exit = context_type.__aexit__

    async def cancel_during_close() -> None:
        closing, release = asyncio.Event(), asyncio.Event()

        async def fail_close(
            context: AsyncResponseContextManager[AsyncAPIResponse[object]],
            exc_type: type[BaseException] | None,
            exc: BaseException | None,
            traceback: TracebackType | None,
        ) -> None:
            await original_exit(context, exc_type, exc, traceback)
            closing.set()
            await release.wait()
            raise OSError("synthetic SDK results-context close failure")

        with monkeypatch.context() as fault:
            fault.setattr(context_type, "__aexit__", fail_close)
            options = BatchControlOptionsV1(max_polls=1, max_result_rows=1)
            task = asyncio.create_task(_fixture_wait(service, store, options))
            try:
                await asyncio.wait_for(closing.wait(), timeout=5)
                assert task.cancel("caller cancelled the Anthropic wait")
                await asyncio.sleep(0)
                assert not task.done()
                with ReadOnlyRepository(store, preserve_files=True) as repo:
                    assert executor_is_active(repo, "001") is True
                release.set()
                done, _ = await asyncio.wait({task}, timeout=5)
                assert task in done
                with pytest.raises(
                    asyncio.CancelledError,
                    match="^caller cancelled the Anthropic wait$",
                ):
                    await task
            finally:
                release.set()
                if not task.done():
                    task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    asyncio.run(cancel_during_close())
    assert service.events() == before + [
        ("GET", job_path),
        ("GET", job_path + "/results"),
        ("CLOSE", "/results"),
    ]
    assert [
        row["interruption"]
        for row in records(tmp_path)
        if (row["stage"], row["phase"]) == ("results_content", "completion")
    ] == ["cleanup_failed"]
    assert not records(tmp_path, "kind IN ('stop','cancel_all')")
    (cursor,) = records(tmp_path, _SOURCE_CURSORS)
    assert cursor["position"] == 1 and not cursor.get("exhausted", False)
    with ReadOnlyRepository(store, preserve_files=True) as repo:
        assert executor_is_active(repo, "001") is False
        (receipt,) = member_receipts(repo)
        assert receipt.source_id == cursor["source_id"] and receipt.source_position == 0
        assert (receipt.usage.input_tokens, receipt.usage.output_tokens) == (7, 3)
        assert repo.summary("001").successful_results == 2


@pytest.mark.serial
def test_exact_local_source_and_record_limits_replay_over_default_quota(
    tmp_path: Path,
) -> None:
    service = ready(tmp_path, capture="minimal", count=129)
    service.set("frame_size", [1_048_576] + [57_344] * 128)
    with installed(service):
        first = collect_batch("001", store=tmp_path / "store")
        assert first.batch.missing_members == 1 and first.batch.recovery_required
        second = collect_batch("001", store=tmp_path / "store")
    assert not second.batch.recovery_required
    assert service.events().count(("POST", BATCH_PATH)) == 1


def test_only_three_admitted_replays_without_progress(tmp_path: Path) -> None:
    service = ready(tmp_path, capture="minimal")
    store = tmp_path / "store"
    service.set("interrupt", True)
    with installed(service):
        assert collect_batch("001", store=store).batch.missing_members == 1
    for _ in range(4):
        with installed(Service(service.path)):
            collect_batch("001", store=store)
    result = get_batch_status("001", store=store)
    assert result.outcome == "error" and result.batch.missing_members == 1
    assert result.collection is not None and result.collection.codes == (
        "collection_no_progress",
    )
    assert service.events().count(("GET", BATCH_PATH + "/msgbatch_1/results")) == 4
    assert service.events().count(("POST", BATCH_PATH)) == 1


def test_collection_stops_after_three_interrupted_admissions(tmp_path: Path) -> None:
    service = ready(tmp_path, capture="minimal")
    store = tmp_path / "store"
    seal = "kind='operation' OR entity_id LIKE 'anthropic-ready:%'"
    create, pinned = records(tmp_path, seal)
    assert create["outcome"] == "accepted" and create["remote_id"] == "msgbatch_1"
    assert pinned["status"]["submission_id"] == create["instance_id"]
    with ReadOnlyRepository(store, preserve_files=True) as repo:
        accepted = repo.get_submission("001", create["instance_id"])
        assert accepted.certainty == "accepted" and accepted.remote_id == "msgbatch_1"

    def admissions() -> list[tuple[int, int, int, str]]:
        return [
            (entry["sequence"], entry["frontier"], entry["stalls"], entry["code"])
            for entry in records(tmp_path, "entity_id LIKE 'anthropic-admission:%'")
        ]

    before = service.events()
    job_path = f"{BATCH_PATH}/{accepted.remote_id}"
    assert not admissions() and not records(tmp_path, _SOURCE_CURSORS)
    expected: list[tuple[int, int, int, str]] = []
    for attempt in range(1, 4):
        stopped = child(tmp_path, "collect", "after_anthropic_batch_admission")
        assert stopped.returncode == 77, stopped.stderr
        expected.append((attempt, 0, attempt, "admitted"))
        assert admissions() == expected
        assert not records(tmp_path, _SOURCE_CURSORS)
        assert service.events() == before + [("GET", job_path)] * attempt

    with installed(Service(service.path)):
        blocked = collect_batch("001", store=store)
    assert blocked.outcome == "error" and blocked.batch.recovery_required
    assert blocked.batch.jobs == blocked.batch.accepted_jobs == 1
    assert blocked.batch.unresolved_operations == 0
    assert blocked.batch.missing_members == 2
    assert blocked.collection is not None
    assert blocked.collection.codes == ("collection_no_progress",)
    assert blocked.collection.failed_sources == 1
    assert blocked.collection.pending_sources == 0
    assert admissions() == expected + [(3, 0, 3, "collection_no_progress")]

    with installed(Service(service.path)):
        assert collect_batch("001", store=store) == blocked
    assert admissions() == expected + [(3, 0, 3, "collection_no_progress")]
    assert not records(tmp_path, _SOURCE_CURSORS)
    assert records(tmp_path, seal) == [create, pinned]
    with ReadOnlyRepository(store, preserve_files=True) as repo:
        assert repo.get_submission("001", create["instance_id"]) == accepted
        assert not member_receipts(repo) and repo.summary("001").results == 0
        assert repo.connection.execute("SELECT 1 FROM observations").fetchone() is None
    events = service.events()
    assert events == before + [("GET", job_path)] * 3
    assert [event for event in events if event[0] == "POST"] == [("POST", BATCH_PATH)]


@pytest.mark.parametrize(
    "extra", [pytest.param(0, id="exact-limit"), pytest.param(1, id="one-over-limit")]
)
def test_fragmented_unterminated_record_limit(tmp_path: Path, extra: int) -> None:
    service = ready(tmp_path, capture="minimal")
    store = tmp_path / "store"
    final_bytes = 1_048_576 + extra
    # Frame sizes include the newline that the fixture removes before fragmentation.
    service.set("frame_size", [1024, final_bytes + 1])
    service.set("cut_final_newline", True)
    service.set("fragment_bytes", 65_536)
    with installed(service):
        report = collect_batch("001", store=store)
    fits = extra == 0
    committed = 2 if fits else 1
    assert report.outcome == ("ok" if fits else "error")
    assert report.batch.missing_members == 2 - committed
    assert report.batch.recovery_required == (not fits)
    assert report.collection is not None
    assert report.collection.codes == (() if fits else ("source_framing",))
    cursors = records(tmp_path, _SOURCE_CURSORS)
    assert cursors[-1]["position"] == committed
    assert cursors[-1].get("exhausted", False) == fits
    requests = json.loads(service.body())["requests"]
    wire_rows = service.result_rows(1, requests, canceled=False)
    with ReadOnlyRepository(store) as repo:
        receipts = sorted(member_receipts(repo), key=lambda row: row.source_position)
        assert repo.summary("001").successful_results == 2 * committed
        assert (
            repo.connection.execute("SELECT count(*) FROM observations").fetchone()[0]
            == committed
        )
    assert [row.member_key for row in receipts] == [
        row["custom_id"] for row in wire_rows[:committed]
    ]
    assert [(r.usage.input_tokens, r.usage.output_tokens) for r in receipts] == [
        (7, 3)
    ] * committed
    if fits:
        original = receipts[-1].original
        assert original is not None and original.byte_length == final_bytes
    completions = [
        (row["stage"], row["interruption"])
        for row in records(tmp_path)
        if row["phase"] == "completion"
        and row["stage"] in ("results_content", "results_confirmation")
    ]
    assert completions == (
        [("results_content", None), ("results_confirmation", None)]
        if fits
        else [("results_content", "unsafe_response")]
    )
    events = service.events()
    assert events.count(("GET", BATCH_PATH + "/msgbatch_1/results")) == 1
    assert events.count(("CLOSE", "/results")) == 1
    assert [event for event in events if event[0] == "POST"] == [("POST", BATCH_PATH)]


@pytest.mark.parametrize(
    "fault",
    [
        "over_source",
        "false_length",
        "over_declared_length",
        "fragmented_frame",
        "incomplete_json",
        "outer_tally",
        "missing",
        "stalled_eof",
    ],
)
def test_source_failures_do_not_claim_completion(tmp_path: Path, fault: str) -> None:
    service = ready(tmp_path, count=9 if fault == "over_source" else 2)
    options = BatchControlOptionsV1()
    if fault == "over_source":
        service.set("frame_size", [1_048_576] * 8 + [1024])
    elif fault == "false_length":
        service.set("declared_length", 65_536)
    elif fault == "over_declared_length":
        service.set("frame_size", [1024, 1024])
        service.set("declared_length", 2047)
    elif fault == "fragmented_frame":
        service.set("frame_size", [1_048_577, 1024])
        service.set("fragment_bytes", 33_147)
    elif fault == "incomplete_json":
        service.set("last_wire_row", '{"custom_id":')
        service.set("cut_final_newline", True)
        service.set("fragment_bytes", 32)
    elif fault == "outer_tally":
        member = json.loads(service.body())["requests"][0]
        service.set(
            "last_wire_row",
            json.dumps(
                {"custom_id": member["custom_id"], "result": {"type": "expired"}}
            ),
        )
    elif fault == "stalled_eof":
        service.set("stall_eof", True)
        options = BatchControlOptionsV1(deadline_seconds=0.8)
    else:
        service.set("missing", True)
    with installed(service):
        state = collect_batch("001", store=tmp_path / "store", options=options)
    assert state.batch.recovery_required
    assert service.events().count(("POST", BATCH_PATH)) == 1
    if fault in ("incomplete_json", "outer_tally", "over_declared_length"):
        assert state.batch.missing_members == 1
        assert state.collection is not None
        assert state.collection.codes == (
            "source_conflict" if fault == "outer_tally" else "source_framing",
        )
    assert any(
        row["exhausted"]
        for row in records(
            tmp_path, "kind='cursor' AND json_extract(record_json,'$.exhausted')=1"
        )
    ) == (fault == "missing")
