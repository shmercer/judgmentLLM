"""Cold SDK probe using only synthetic HTTP responses."""

from __future__ import annotations

import asyncio
import json
import sys
from base64 import b64encode
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Awaitable,
    Callable,
    Coroutine,
    Iterable,
    Sequence,
)
from contextlib import asynccontextmanager, nullcontext
from dataclasses import dataclass
from hashlib import sha256
from importlib import import_module
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypedDict, cast
from unittest.mock import patch

if TYPE_CHECKING:
    from google.genai.client import AsyncClient
    from httpx2 import Request, Response

    from judgmentllm.batch_models import BatchOperationIntentV1, GeminiBatchShardV1
    from judgmentllm.persistence.repository import Repository


_ORIGIN = "https://gemini-batch.invalid"


class AuthorityStore(TypedDict):
    root: str
    run_id: str
    shard_id: str
    manifest_sha256: str


class AuthorityFixture(TypedDict):
    journal: AuthorityStore
    seal: AuthorityStore
    producer: str
    ledger: str
    create_model: str
    lose_create_ack: bool


class AuthorityReadFixture(AuthorityFixture):
    upload_instance: str
    create_instance: str


class _Forward(TypedDict):
    event: Literal["forward"]
    producer: str
    phase: Literal["produce", "read"]
    instance_id: str
    intent_sha256: str
    method: str
    url: str
    body_length: int
    body_sha256: str


class _Acknowledgment(TypedDict):
    event: Literal["ack"]
    producer: str
    instance_id: str
    name: str


AuthorityEvent = _Forward | _Acknowledgment


@dataclass
class StreamTrace:
    advances: int = 0
    iterator_closed: bool = False
    response_closed: bool = False
    read_cancelled: bool = False


def streamed_fixture(
    chunks: Iterable[bytes],
    *,
    status: int = 200,
    headers: Sequence[tuple[str, str]] = (),
    stall_at: Sequence[Literal["read", "iterator", "response"]] = (),
    observe_event: Callable[[str], None] | None = None,
    before_eof: Callable[[], Awaitable[None]] | None = None,
    before_iterator_close: Callable[[], Awaitable[None]] | None = None,
    after_response_close: Callable[[], None] | None = None,
) -> tuple[Response, StreamTrace]:
    from httpx2 import AsyncByteStream, Response

    from judgmentllm._gemini_batch_wire import CancellationSafeStream

    trace = StreamTrace()

    def observe(event: str) -> None:
        if observe_event is not None:
            observe_event(event)

    class Iterator:
        def __init__(self) -> None:
            self.parts = iter(chunks)

        def __aiter__(self) -> Iterator:
            return self

        async def __anext__(self) -> bytes:
            trace.advances += 1
            if "read" in stall_at:
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    trace.read_cancelled = True
                    raise
            try:
                chunk = next(self.parts)
            except StopIteration:
                if before_eof is not None:
                    await before_eof()
                observe("eof")
                raise StopAsyncIteration from None
            observe("data" if chunk else "empty")
            return chunk

        async def aclose(self) -> None:
            observe("iterator-close")
            try:
                if "iterator" in stall_at:
                    await asyncio.Event().wait()
                if before_iterator_close is not None:
                    await before_iterator_close()
            finally:
                trace.iterator_closed = True
            observe("iterator-closed")

    class Stream(AsyncByteStream, CancellationSafeStream):
        def __aiter__(self) -> AsyncIterator[bytes]:
            return Iterator()

        async def aclose(self) -> None:
            observe("response-close")
            try:
                if "response" in stall_at:
                    await asyncio.Event().wait()
            finally:
                trace.response_closed = True
            observe("response-closed")
            if after_response_close is not None:
                after_response_close()

    return Response(status, headers=headers, stream=Stream()), trace


@asynccontextmanager
async def _fixture_client(
    respond: Callable[[Request], Coroutine[None, None, Response]],
) -> AsyncGenerator[AsyncClient, None]:
    import httpx2
    from google import genai

    assert genai.__version__ == version("google-genai") == "3.5.0"
    assert httpx2.__version__ == version("httpx2") == "2.16.0"
    with httpx2.Client(
        transport=httpx2.MockTransport(_deny_dispatch), trust_env=False
    ) as sync:
        async with httpx2.AsyncClient(
            transport=httpx2.MockTransport(respond),
            trust_env=False,
            follow_redirects=False,
        ) as http:
            async with genai.Client(
                api_key="synthetic-batch-fixture",
                vertexai=False,
                enterprise=False,
                http_options=genai.types.HttpOptions(
                    base_url=_ORIGIN,
                    api_version="v1beta",
                    httpx_client=sync,
                    httpx_async_client=http,
                    retry_options=genai.types.HttpRetryOptions(attempts=1),
                ),
            ).aio as client:
                yield client


def _deny_dispatch(*_args: object, **_kwargs: object) -> Response:
    raise AssertionError("Unexpected Batch fixture dispatch")


def authority_events(fixture: AuthorityFixture) -> list[AuthorityEvent]:
    ledger = Path(fixture["ledger"])
    if not ledger.exists():
        return []
    return [
        cast(AuthorityEvent, json.loads(line))
        for line in ledger.read_text(encoding="utf-8").splitlines()
    ]


def _record(fixture: AuthorityFixture, event: AuthorityEvent) -> None:
    with Path(fixture["ledger"]).open("a", encoding="utf-8") as ledger:
        ledger.write(json.dumps(event) + "\n")


async def _record_forward(
    fixture: AuthorityFixture,
    phase: Literal["produce", "read"],
    intent: BatchOperationIntentV1,
    request: Request,
) -> None:
    from judgmentllm.persistence.hashing import bytes_digest, canonical_bytes

    # The responder's expected path and payload play no part in this witness.
    body = await request.aread()
    _record(
        fixture,
        {
            "event": "forward",
            "producer": fixture["producer"],
            "phase": phase,
            "instance_id": intent.instance_id,
            "intent_sha256": bytes_digest(canonical_bytes(intent)),
            "method": request.method,
            "url": str(request.url),
            "body_length": len(body),
            "body_sha256": bytes_digest(body),
        },
    )


def _retained_intent(
    inspection: Repository, journal: AuthorityStore, instance: str
) -> tuple[BatchOperationIntentV1, bytes]:
    from judgmentllm.batch_models import BatchOperationIntentV1, BatchShardV1
    from judgmentllm.persistence.artifacts import ArtifactStore
    from judgmentllm.persistence.hashing import bytes_digest, canonical_bytes
    from judgmentllm.persistence.native_batch import rows
    from judgmentllm.preparation.manifest import ExecutableRunManifestV12

    run_id = journal["run_id"]
    store = ArtifactStore(inspection.run_directory(run_id), create=False)
    manifest = inspection.get_manifest(run_id).artifact
    assert manifest.sha256 == journal["manifest_sha256"]
    manifest_bytes = store.read(manifest)
    sealed = ExecutableRunManifestV12.model_validate_json(manifest_bytes)
    assert sealed.run_id == run_id and canonical_bytes(sealed) == manifest_bytes
    (shard,) = rows(inspection, "batch_preparations", run_id, BatchShardV1)
    assert (
        shard.shard_id == journal["shard_id"] and shard.context == sealed.batch_context
    )
    row = inspection.connection.execute(
        "SELECT shard_id,kind,sequence,logical_id,intent_sha256,record_json "
        "FROM batch_operations WHERE run_id=? AND instance_id=?",
        (run_id, instance),
    ).fetchone()
    assert row is not None
    intent = BatchOperationIntentV1.model_validate_json(row["record_json"])
    raw = canonical_bytes(intent)
    assert row["record_json"] == raw.decode("utf-8")
    assert row["intent_sha256"] == bytes_digest(raw)
    assert store.read(inspection.get_artifact(run_id, row["intent_sha256"])) == raw
    assert (intent.run_id, intent.shard_id, intent.instance_id, intent.sequence) == (
        run_id,
        shard.shard_id,
        instance,
        1,
    )
    assert (intent.shard_id, intent.kind, intent.sequence, intent.logical_id) == tuple(
        row
    )[:4]
    assert (intent.manifest_sha256, intent.service_id) == (
        manifest.sha256,
        sealed.batch_context.service_id,
    )
    return intent, store.read(inspection.get_artifact(run_id, intent.payload_sha256))


def _sealed_upload(
    inspection: Repository, seal: AuthorityStore
) -> tuple[GeminiBatchShardV1, bytes]:
    from judgmentllm.batch_models import GeminiBatchShardV1
    from judgmentllm.persistence.artifacts import ArtifactStore
    from judgmentllm.persistence.native_batch import rows

    run_id = seal["run_id"]
    assert inspection.get_manifest(run_id).artifact.sha256 == seal["manifest_sha256"]
    (shard,) = rows(inspection, "batch_preparations", run_id, GeminiBatchShardV1)
    assert (shard.run_id, shard.shard_id) == (run_id, seal["shard_id"])
    store = ArtifactStore(inspection.run_directory(run_id), create=False)
    return shard, store.read(shard.input)


async def _exchange(
    rows: bytes,
    *,
    member_key: str | None = None,
    journal_root: Path | None = None,
    lose_create_ack: bool = False,
    authority: AuthorityFixture | None = None,
    repair: bool = False,
) -> None:
    import httpx2
    from google import genai

    from judgmentllm._gemini_batch_wire import (
        CONTROL_LIMIT,
        MEDIA_LIMIT,
        BatchWireError,
        FileWire,
        JobWire,
        project_file,
        project_job,
        project_result_row,
        read_body,
    )
    from judgmentllm.batch_models import (
        BatchControlOptionsV1,
        BatchMockOptions,
        BatchOperationReceiptV1,
        BatchShardV1,
    )
    from judgmentllm.execution.native_batch import BatchSession, InvocationBudget
    from judgmentllm.persistence.artifacts import ArtifactStore
    from judgmentllm.persistence.hashing import bytes_digest, canonical_bytes
    from judgmentllm.persistence.native_batch import detail, latest, read_reference
    from judgmentllm.persistence.native_batch import rows as journal_rows
    from judgmentllm.persistence.repository import ReadOnlyRepository
    from judgmentllm.providers.batch_mock import MockBatchAdapter

    assert authority is not None or (member_key is None) == (journal_root is None)

    origin = _ORIGIN
    upload_path = "/upload/v1beta/files"
    finalize_path = "/upload-fixture"
    model = "models/synthetic-batch"
    create_path = f"/v1beta/{model}:batchGenerateContent"
    file_name = "files/synthetic-input"
    result_file = "files/synthetic-output"
    job_name = "batches/synthetic-job"
    run_id = "001"
    if authority is not None:
        assert journal_root == Path(authority["journal"]["root"])
        producer = authority["producer"]
        run_id = authority["journal"]["run_id"]
        model = authority["create_model"]
        create_path = f"/v1beta/{model}:batchGenerateContent"
        file_name = f"files/synthetic-{producer}-input"
        job_name = f"batches/synthetic-{producer}-job"
    failed_job_name = "batches/synthetic-failure"
    absent_flag_name = "batches/Synthetic_no_flag"
    oversized_name = "files/Synthetic_oversized"
    media_name = (
        result_file if member_key is not None else "files/Synthetic_media_" + "X" * 41
    )
    get_path = f"/v1beta/{job_name}"
    failed_path = f"/v1beta/{failed_job_name}"
    absent_flag_path = f"/v1beta/{absent_flag_name}"
    file_path = f"/v1beta/{file_name}"
    oversized_path = f"/v1beta/{oversized_name}"
    media_path = f"/v1beta/{media_name}:download"
    mime = "application/jsonl"
    result_body = {
        "candidates": [
            {
                "finishReason": "STOP",
                "content": {"parts": [{"text": '{"winner_id":"essay_01"}'}]},
            }
        ],
        "usageMetadata": {"promptTokenCount": 7, "candidatesTokenCount": 3},
        "modelVersion": "synthetic-reported-model",
    }
    media = (
        b"opaque synthetic media\n"
        if member_key is None
        else json.dumps({"key": member_key, "response": result_body}).encode() + b"\n"
    )
    forwards = [("POST", upload_path), ("POST", finalize_path), ("POST", create_path)]
    upload_digest = sha256(rows).digest()
    calls: list[tuple[str, str]] = []
    raw_gets: list[bytes] = []
    jobs: list[JobWire] = []
    files: list[FileWire] = []
    loop = asyncio.get_running_loop()
    active: tuple[BatchOperationIntentV1, Callable[[], None]] | None = None
    forwarded: list[BatchOperationIntentV1] = []

    def verify_forward(
        kind: Literal["upload", "create"], payload: bytes, remote_id: str | None = None
    ) -> None:
        if journal_root is None:
            return
        assert active is not None and calls == forwards[: len(calls)]
        intent, guard = active
        guard()
        assert intent.kind == kind and intent.remote_id == remote_id
        assert intent.payload_sha256 == bytes_digest(payload)
        with ReadOnlyRepository(
            journal_root, preserve_files=authority is not None
        ) as inspection:
            committed = inspection.connection.execute(
                "SELECT intent_sha256,record_json FROM batch_operations WHERE run_id=? AND instance_id=?",
                (run_id, intent.instance_id),
            ).fetchone()
            raw = canonical_bytes(intent)
            assert committed is not None and committed["record_json"] == raw.decode(
                "utf-8"
            )
            assert committed["intent_sha256"] == bytes_digest(raw)
            store = ArtifactStore(inspection.run_directory(run_id), create=False)
            assert (
                store.read(inspection.get_artifact(run_id, committed["intent_sha256"]))
                == raw
            )
            retained_payload = inspection.get_artifact(run_id, intent.payload_sha256)
            assert store.read(retained_payload) == payload
            assert (
                inspection.get_manifest(run_id).artifact.sha256
                == intent.manifest_sha256
            )
            if kind == "create":
                uploaded = latest(
                    inspection,
                    run_id,
                    "operation",
                    forwarded[0].instance_id,
                    BatchOperationReceiptV1,
                )
                assert uploaded is not None and uploaded.outcome == "accepted"
                assert uploaded.remote_id == remote_id
        forwarded.append(intent)

    async def bounded(raw: bytes, byte_limit: int = CONTROL_LIMIT) -> bytes:
        response, trace = streamed_fixture(
            (raw[:1], b"", raw[1:]), headers=[("content-length", str(len(raw)))]
        )
        received = await read_body(
            response, deadline=loop.time() + 5, byte_limit=byte_limit
        )
        assert trace == StreamTrace(4, True, True)
        return received

    def acknowledge(name: str) -> None:
        if authority is not None:
            assert active is not None
            _record(
                authority,
                {
                    "event": "ack",
                    "producer": authority["producer"],
                    "instance_id": active[0].instance_id,
                    "name": name,
                },
            )

    async def respond(request: httpx2.Request) -> httpx2.Response:
        path = request.url.path
        query = "?alt=media" if path == media_path else ""
        assert str(request.url) == origin + path + query
        calls.append((request.method, path))
        if path == upload_path:
            assert request.headers["x-goog-upload-protocol"] == "resumable"
            assert request.headers["x-goog-upload-command"] == "start"
            assert request.headers["x-goog-upload-header-content-length"] == str(
                len(rows)
            )
            assert request.headers["x-goog-upload-header-content-type"] == mime
            verify_forward("upload", rows)
            return httpx2.Response(
                200, headers={"x-goog-upload-url": origin + finalize_path}
            )
        if path == finalize_path:
            assert request.headers["x-goog-upload-command"] == "upload, finalize"
            assert request.headers["x-goog-upload-offset"] == "0"
            payload = await request.aread()
            assert payload == rows
            verify_forward("upload", payload)
            acknowledge(file_name)
            return httpx2.Response(
                200,
                headers={"x-goog-upload-status": "final"},
                json={"file": {"name": file_name}},
            )
        if path == create_path:
            payload = await request.aread()
            assert payload == json.dumps(
                {"batch": {"inputConfig": {"fileName": file_name}}}
            ).encode("utf-8")
            verify_forward("create", payload, file_name)
            if lose_create_ack:
                raise httpx2.ReadTimeout("Synthetic create acknowledgement lost")
            acknowledge(job_name)
            return httpx2.Response(
                200,
                json={"name": job_name, "metadata": {"state": "BATCH_STATE_PENDING"}},
            )
        if path == media_path:
            return httpx2.Response(200, content=await bounded(media, MEDIA_LIMIT))
        if path == oversized_path:
            response, trace = streamed_fixture(
                (json.dumps({"name": oversized_name}).encode("utf-8"),),
                headers=[("content-length", str(CONTROL_LIMIT + 1))],
            )
            try:
                raw = await read_body(response, deadline=loop.time() + 5)
            finally:
                assert trace == StreamTrace(response_closed=True)
            return httpx2.Response(200, content=raw)
        if path == file_path:
            raw = await bounded(
                json.dumps(
                    {
                        "name": file_name,
                        "source": "UPLOADED",
                        "sizeBytes": str(len(rows)),
                        "sha256Hash": b64encode(upload_digest).decode("ascii"),
                    }
                ).encode("utf-8")
            )
            files.append(
                project_file(
                    raw,
                    expected_name=file_name,
                    expected_source="UPLOADED",
                    expected_sha256=upload_digest,
                )
            )
            return httpx2.Response(200, content=raw)

        # Representative synthetic envelopes for testing projection loss.
        metadata = {
            "model": model,
            "inputConfig": {"fileName": file_name},
            "batchStats": {"requestCount": "2" if member_key is None else "1"},
        }
        name: str
        envelope: dict[str, object]
        if path == get_path:
            name = job_name
            output = {"responsesFile": result_file}
            envelope = {
                "name": name,
                "done": True,
                "metadata": {
                    **metadata,
                    "state": "BATCH_STATE_SUCCEEDED",
                    "output": output,
                },
                "response": output,
            }
        elif path == failed_path:
            name = failed_job_name
            envelope = {
                "name": name,
                "done": True,
                "metadata": {**metadata, "state": "BATCH_STATE_FAILED"},
                "error": {"code": 13, "message": "Synthetic failure"},
            }
        else:
            assert path == absent_flag_path
            name = absent_flag_name
            envelope = {"name": name, "metadata": {"state": "BATCH_STATE_SUCCEEDED"}}
        raw = await bounded(json.dumps(envelope).encode("utf-8"))
        jobs.append(
            project_job(
                raw, expected_name=name, expected_model=model, expected_input=file_name
            )
        )
        raw_gets.append(raw)
        return httpx2.Response(200, content=raw)

    async def observe(request: httpx2.Request) -> httpx2.Response:
        if authority is not None:
            assert active is not None
            await _record_forward(authority, "produce", active[0], request)
        return await respond(request)

    async def journaled_get(
        client: AsyncClient | None, root: Path
    ) -> genai.types.BatchJob | None:
        reconciled: list[str] = []

        class FixtureAdapter(MockBatchAdapter):
            async def invoke(
                self,
                intent: BatchOperationIntentV1,
                payload: AsyncIterator[bytes],
                guard: Callable[[], None],
            ) -> bytes:
                nonlocal active
                assert client is not None and not repair
                data = b"".join([part async for part in payload])
                assert active is None and bytes_digest(data) == intent.payload_sha256
                if authority is not None:
                    guard()
                    with ReadOnlyRepository(root, preserve_files=True) as inspection:
                        assert _retained_intent(
                            inspection, authority["journal"], intent.instance_id
                        ) == (intent, data)
                active = intent, guard
                try:
                    if intent.kind == "upload":
                        file = await client.files.upload(
                            file=BytesIO(data), config={"mime_type": mime}
                        )
                        name = file.name
                        assert name == file_name
                    else:
                        assert intent.kind == "create"
                        assert (
                            intent.remote_id is not None
                            and intent.remote_id == file_name
                        )
                        job = await client.batches.create(
                            model=model, src=intent.remote_id
                        )
                        name = job.name
                        assert name == job_name
                except httpx2.ReadTimeout:
                    assert intent.kind == "create" and lose_create_ack
                    raise TimeoutError(
                        "Synthetic create acknowledgement lost"
                    ) from None
                finally:
                    active = None
                return canonical_bytes(
                    BatchOperationReceiptV1(
                        instance_id=intent.instance_id,
                        intent_sha256=bytes_digest(canonical_bytes(intent)),
                        outcome="accepted",
                        remote_id=name,
                    )
                )

            def decode_receipt(
                self, raw: bytes, intent: BatchOperationIntentV1
            ) -> BatchOperationReceiptV1:
                receipt = BatchOperationReceiptV1.model_validate_json(raw)
                assert raw == canonical_bytes(receipt)
                assert intent.service_id == self.identity
                assert intent.kind in ("upload", "create")
                assert receipt.instance_id == intent.instance_id
                assert receipt.intent_sha256 == bytes_digest(canonical_bytes(intent))
                assert receipt.outcome == "accepted"
                assert receipt.remote_id == (
                    file_name if intent.kind == "upload" else job_name
                )
                return receipt

            async def reconcile_operation(
                self, intent: BatchOperationIntentV1
            ) -> bytes | None:
                assert not repair
                assert lose_create_ack and not self.options.reconciliation_available
                reconciled.append(intent.instance_id)
                return None

        class ReceiptCut(Exception):
            pass

        def cut(stage: str, instance_id: str) -> None:
            if (
                stage == "after_batch_operation_receipt"
                and forwarded[-1].kind == "create"
            ):
                assert instance_id == forwarded[-1].instance_id and not lose_create_ack
                raise ReceiptCut

        with ReadOnlyRepository(
            root, preserve_files=authority is not None
        ) as inspection:
            (shard,) = journal_rows(
                inspection, "batch_preparations", run_id, BatchShardV1
            )
            assert shard.member_count == 1
        adapter = FixtureAdapter(
            root / "mock-batch-service.sqlite3",
            BatchMockOptions(reconciliation_available=False),
        )
        options = BatchControlOptionsV1()
        if repair:
            with BatchSession(
                run_id, root, adapter, InvocationBudget(options)
            ) as owner:
                await owner.recover_operations()
            return None

        with BatchSession(
            run_id, root, adapter, InvocationBudget(options), cut
        ) as session:
            uploaded = await session.mutate(shard, "upload", rows)
            assert (
                uploaded is not None
                and uploaded.outcome == "accepted"
                and uploaded.remote_id is not None
            )
            file_id = uploaded.remote_id
            create = json.dumps(
                {"batch": {"inputConfig": {"fileName": file_id}}}
            ).encode("utf-8")
            try:
                created = await session.mutate(shard, "create", create, file_id)
            except ReceiptCut:
                assert not lose_create_ack
            else:
                assert lose_create_ack and created is None

        assert calls == forwards
        start, finalized, intent = forwarded
        assert start == finalized and intent.kind == "create"
        reference = BatchSession.receipt_reference(intent.instance_id)
        with ReadOnlyRepository(
            root, preserve_files=authority is not None
        ) as inspection:
            pending = inspection.get_submission(run_id, intent.instance_id)
            assert (pending.state, pending.certainty, pending.remote_id) == (
                "submitting",
                "unknown",
                None,
            )
            assert (
                pending.payload_sha256 == intent.payload_sha256 == bytes_digest(create)
            )
            published = read_reference(
                inspection, run_id, reference, BatchOperationReceiptV1
            )
            assert (
                latest(
                    inspection,
                    run_id,
                    "operation",
                    intent.instance_id,
                    BatchOperationReceiptV1,
                )
                is None
            )
            assert (published is None) == lose_create_ack
            if published is not None:
                assert (
                    adapter.decode_receipt(canonical_bytes(published), intent)
                    == published
                )

        if authority is not None:
            return None

        with BatchSession(run_id, root, adapter, InvocationBudget(options)) as reopened:
            assert reopened.token != intent.owner_token
            await reopened.recover_operations()
            if lose_create_ack:
                assert await reopened.mutate(shard, "create", create, file_id) is None
            assert calls == forwards
            assert reconciled == ([intent.instance_id] if lose_create_ack else [])
            with ReadOnlyRepository(root) as inspection:
                operations = inspection.connection.execute(
                    "SELECT instance_id,kind,sequence,intent_sha256 FROM batch_operations WHERE run_id=? ORDER BY rowid",
                    (run_id,),
                )
                assert [tuple(row) for row in operations] == [
                    (
                        start.instance_id,
                        "upload",
                        1,
                        bytes_digest(canonical_bytes(start)),
                    ),
                    (
                        intent.instance_id,
                        "create",
                        1,
                        bytes_digest(canonical_bytes(intent)),
                    ),
                ]
                submission = inspection.get_submission(run_id, intent.instance_id)
                assert submission.batch_uid == shard.shard_id
                assert submission.payload_sha256 == pending.payload_sha256
                assert (
                    latest(
                        inspection,
                        run_id,
                        "operation",
                        intent.instance_id,
                        BatchOperationReceiptV1,
                    )
                    == published
                )
                assert (
                    read_reference(
                        inspection, run_id, reference, BatchOperationReceiptV1
                    )
                    == published
                )
                accounting = detail(inspection, run_id, 1)
                assert (accounting.accepted_jobs, accounting.unresolved_operations) == (
                    (0, 1) if lose_create_ack else (1, 0)
                )
            if published is None:
                assert submission == pending
                return None
            assert (submission.state, submission.certainty, submission.remote_id) == (
                "acknowledged",
                "accepted",
                published.remote_id,
            )
            recovered_id = submission.remote_id
            assert recovered_id is not None and client is not None
            return await reopened.budget.call(
                lambda: client.batches.get(name=recovered_id)
            )

    if repair:
        assert authority is not None and journal_root is not None
        await journaled_get(None, journal_root)
        return
    async with _fixture_client(observe) as client:
        if journal_root is None:
            file = await client.files.upload(
                file=BytesIO(rows), config={"mime_type": mime}
            )
            assert file.name is not None and file.name == file_name
            job = await client.batches.create(model=model, src=file.name)
            assert job.name is not None and job.name == job_name
            success = await client.batches.get(name=job.name)
        else:
            recovered = await journaled_get(client, journal_root)
            if authority is not None or lose_create_ack:
                assert recovered is None and calls == forwards
                return
            assert recovered is not None
            success = recovered
        if member_key is not None:
            assert success.name is not None and success.name == job_name
            assert jobs == [
                JobWire(
                    success.name,
                    model,
                    file_name,
                    result_file,
                    True,
                    "BATCH_STATE_SUCCEEDED",
                    "response",
                    1,
                )
            ]
            source = jobs[0].output_file
            assert source is not None
            downloaded = await client.files.download(file=source)
            row, newline, rest = downloaded.partition(b"\n")
            assert newline == b"\n" and not rest
            assert project_result_row(row, expected_keys={member_key}) == (
                member_key,
                result_body,
            )
            assert calls == [*forwards, ("GET", get_path), ("GET", media_path)]
            return
        failure = await client.batches.get(name=failed_job_name)
        absent_flag = await client.batches.get(name=absent_flag_name)
        metadata_file = await client.files.get(name=file_name)
        try:
            await client.files.get(name=oversized_name)
        except BatchWireError as error:
            assert "byte limit" in str(error)
        else:
            raise AssertionError("Oversized fixture reached SDK conversion")

        before_media = len(calls)
        assert await client.files.download(file=media_name) == media
        assert calls[before_media:] == [("GET", media_path)]

    assert calls == [
        *forwards,
        ("GET", get_path),
        ("GET", failed_path),
        ("GET", absent_flag_path),
        ("GET", file_path),
        ("GET", oversized_path),
        ("GET", media_path),
    ]
    raw_success, raw_failure, raw_absent_flag = map(json.loads, raw_gets)
    assert raw_success["response"] == {"responsesFile": result_file}
    assert raw_failure["error"]["code"] == 13
    for raw, job in ((raw_success, success), (raw_failure, failure)):
        assert raw["done"] is True
        assert raw["metadata"]["inputConfig"] == {"fileName": file_name}
        assert raw["metadata"]["batchStats"] == {"requestCount": "2"}
        assert job.name == raw["name"] and job.model == model
        assert job.done  # The SDK derives this property from state.
        assert job.src is None and job.completion_stats is None and job.error is None
        assert {"done", "response", "metadata"}.isdisjoint(job.model_dump())
    assert success.state == genai.types.JobState.JOB_STATE_SUCCEEDED
    assert success.dest is not None and success.dest.file_name == result_file
    assert failure.state == genai.types.JobState.JOB_STATE_FAILED
    assert jobs == [
        JobWire(
            job_name,
            model,
            file_name,
            result_file,
            True,
            "BATCH_STATE_SUCCEEDED",
            "response",
            2,
        ),
        JobWire(
            failed_job_name,
            model,
            file_name,
            None,
            True,
            "BATCH_STATE_FAILED",
            "error",
            2,
        ),
        JobWire(absent_flag_name, state="BATCH_STATE_SUCCEEDED"),
    ]
    assert "done" not in raw_absent_flag and absent_flag.done
    assert files == [FileWire(file_name, "UPLOADED", len(rows), True)]
    assert metadata_file.name == file_name and metadata_file.size_bytes == len(rows)


async def _named_sdk_read(
    respond: Callable[[Request], Awaitable[Response]],
    entered: Callable[[Request], None],
    *,
    job_name: str,
    model: str,
    input_file: str,
    request_count: int,
    request_range: bool,
) -> bytes:
    from httpx2 import Response

    from judgmentllm._gemini_batch_wire import (
        CONTROL_LIMIT,
        MEDIA_LIMIT,
        BatchWireError,
        read_body,
        read_named_result,
    )

    deadline = asyncio.get_running_loop().time() + 10
    expected_url: str | None = None
    media_size: int | None = None
    bounded: bytes | None = None

    async def guard(request: Request) -> Response:
        nonlocal expected_url, bounded
        entered(request)
        if (
            request.method != "GET"
            or str(request.url) != expected_url
            or request.content
            or "range" in request.headers
        ):
            raise BatchWireError("Unexpected Gemini Batch named GET")
        expected_url = None
        bounded = await read_body(
            await respond(request),
            deadline=deadline,
            byte_limit=CONTROL_LIMIT if media_size is None else MEDIA_LIMIT,
            expected_size=media_size,
            deadline_owned_by_caller=True,
        )
        # The SDK may buffer this copy. It never owns the original stream.
        return Response(200, content=bounded)

    async with _fixture_client(guard) as client:

        async def fetch(name: str, size: int | None) -> bytes:
            nonlocal expected_url, media_size, bounded
            suffix = "" if size is None else ":download?alt=media"
            expected_url = f"{_ORIGIN}/v1beta/{name}{suffix}"
            media_size, bounded = size, None
            try:
                if size is not None:
                    media = await client.files.download(
                        file=name,
                        config={"http_options": {"headers": {"Range": "bytes=0-"}}}
                        if request_range
                        else None,
                    )
                    assert media == bounded
                elif name.startswith("files/"):
                    await client.files.get(name=name)
                else:
                    await client.batches.get(name=name)
                assert bounded is not None
                return bounded
            finally:
                expected_url = None

        return await read_named_result(
            fetch,
            job_name=job_name,
            model=model,
            input_file=input_file,
            request_count=request_count,
            deadline=deadline,
        )


async def _check_named_media(
    *, job_name: str, model: str, input_file: str, keys: tuple[str, ...]
) -> None:
    from judgmentllm._gemini_batch_wire import MAX_READS, MEDIA_LIMIT, BatchWireError

    result_file = "files/synthetic-generated-output"
    other_file = "files/synthetic-other-output"
    assert result_file != input_file
    assert len(keys) == 2
    candidate = {
        "content": {"role": "model", "parts": [{"text": "1"}]},
        "finishReason": "STOP",
    }
    rows = tuple(
        json.dumps({"key": key, "response": {"candidates": [candidate]}}).encode()
        + b"\n"
        for key in keys
    )
    payload = b"".join(rows)
    job_url = f"{_ORIGIN}/v1beta/{job_name}"
    file_url = f"{_ORIGIN}/v1beta/{result_file}"
    media_url = file_url + ":download?alt=media"
    route = (job_url, file_url, media_url, file_url, job_url)
    loop = asyncio.get_running_loop()

    async def exercise(
        case: str, forwards: int, error: str | None, media_events: list[str]
    ) -> None:
        events: list[object] = []
        served = 0
        media_trace: StreamTrace | None = None
        ready, release = asyncio.Event(), asyncio.Event()
        deadline_at_eof = case in {"eof-stall", "deadline-close-failure"}
        late_confirmation = case == "late-file-confirmation"
        now = 0
        pinned_size = len(payload) + (case == "short")
        parts = (rows[0], b"", rows[1])
        status = 200
        headers: list[tuple[str, str]] = []
        if case == "empty":
            pinned_size, parts = 0, ()
        elif case == "redirect":
            status, headers = 302, [("location", f"{_ORIGIN}/unexpected")]
        elif case == "partial":
            status, headers = 206, [("content-range", "bytes 0-0/2")]
        elif case == "length-conflict":
            headers = [("content-length", str(pinned_size + 1))]
        elif case == "overrun":
            headers = [("content-length", str(pinned_size))]
            parts += (b"z",)
        elif case == "read-limit":
            parts += (b"",) * (MAX_READS - len(parts))

        async def before_eof() -> None:
            nonlocal now
            if case == "cancel-before-eof" or deadline_at_eof:
                events.append("eof-blocked")
                ready.set()
                if deadline_at_eof:
                    now = 10
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    events.append("final-advance-cancelled")
                    raise

        async def before_iterator_close() -> None:
            if case == "cancel-after-eof":
                ready.set()
                await release.wait()
            if case in {
                "close-failure",
                "deadline-close-failure",
                "cancel-before-eof",
                "cancel-after-eof",
            }:
                events.append("iterator-close-failed")
                raise OSError("Synthetic iterator close failure")

        def after_response_close() -> None:
            nonlocal now
            if late_confirmation:
                now = 8

        def record(phase: str, request: Request) -> None:
            events.append(
                (
                    phase,
                    request.method,
                    str(request.url),
                    request.headers.get("range"),
                    request.content,
                )
            )

        def entered(request: Request) -> None:
            record("entered", request)

        async def respond(request: Request) -> Response:
            nonlocal served, media_trace
            record("forwarded", request)
            served += 1
            url = str(request.url)
            if url == media_url:
                response, media_trace = streamed_fixture(
                    parts,
                    status=status,
                    headers=headers,
                    observe_event=events.append,
                    before_eof=before_eof,
                    before_iterator_close=before_iterator_close,
                    after_response_close=after_response_close,
                )
                if case in {"success", "empty", "short"}:
                    assert "content-length" not in response.headers
                return response
            if url == job_url:
                output = (
                    other_file if case == "job-changed" and served == 5 else result_file
                )
                body: dict[str, object] = {
                    "name": "batches/synthetic-foreign"
                    if case == "wrong-job"
                    else job_name,
                    "done": True,
                    "metadata": {
                        "model": model,
                        "inputConfig": {"fileName": input_file},
                        "state": "BATCH_STATE_SUCCEEDED",
                        "batchStats": {
                            "requestCount": str(len(keys) + (case == "wrong-count"))
                        },
                        "output": {"responsesFile": output},
                    },
                    "response": {
                        "responsesFile": other_file
                        if case == "conflicting-output"
                        else output
                    },
                }
            else:
                assert url == file_url
                confirming = served == 4
                size = (
                    MEDIA_LIMIT + 1
                    if case == "oversize"
                    else pinned_size + (case == "file-changed" and confirming)
                )
                body = {
                    "name": other_file if case == "wrong-file" else result_file,
                    "source": "UPLOADED" if case == "uploaded" else "GENERATED",
                    "sizeBytes": str(size),
                }
                if case == "missing-size":
                    del body["sizeBytes"]
                if late_confirmation and confirming:
                    events.append(("file confirmation waiting", loop.time()))
                    ready.set()
                    try:
                        await release.wait()
                    except asyncio.CancelledError:
                        events.append(("file confirmation cancelled", loop.time()))
                        raise
            response, _ = streamed_fixture((json.dumps(body).encode(),))
            if late_confirmation and url == file_url and served == 4:
                events.append(("file confirmation handed off", loop.time()))
            return response

        pending = asyncio.all_tasks()
        controlled = deadline_at_eof or late_confirmation
        with patch.object(loop, "time", lambda: now) if controlled else nullcontext():
            task = asyncio.create_task(
                _named_sdk_read(
                    respond,
                    entered,
                    job_name=job_name,
                    model=model,
                    input_file=input_file,
                    request_count=len(keys),
                    request_range=case == "range",
                )
            )
            if case.startswith("cancel-") or late_confirmation:
                gate = asyncio.create_task(ready.wait())
                await asyncio.wait((task, gate), return_when=asyncio.FIRST_COMPLETED)
                if late_confirmation and ready.is_set():
                    now = 10
                    checkpoint = loop.create_future()
                    loop.call_at(now, checkpoint.set_result, None)
                    await checkpoint
                    # Let the deadline's cancellation reach the suspended GET.
                    await asyncio.sleep(0)
                    now = 11
                    events.append(("file confirmation ready", loop.time()))
                elif ready.is_set():
                    assert task.cancel()
                    events.append("caller-cancel")
                gate.cancel()
                await asyncio.gather(gate, return_exceptions=True)
                release.set()
            try:
                result = await task
            except BatchWireError as denied:
                assert str(denied) == error, (case, str(denied))
            except asyncio.CancelledError:
                assert error == "caller-cancelled", case
            else:
                assert error is None, case
                assert result == (b"" if case == "empty" else payload)
                events.append("returned")
        assert not asyncio.all_tasks() - pending, case

        timeline: list[object] = []
        for url in route[:forwards]:
            timeline.extend(
                (phase, "GET", url, None, b"") for phase in ("entered", "forwarded")
            )
            if url == media_url:
                timeline.extend(media_events)
        if case == "range":
            timeline.append(("entered", "GET", media_url, "bytes=0-", b""))
        if late_confirmation:
            timeline.extend(
                (
                    ("file confirmation waiting", 8),
                    ("file confirmation cancelled", 10),
                    ("file confirmation ready", 11),
                )
            )
        if error is None:
            timeline.append("returned")
        assert events == timeline, case
        if media_trace is not None:
            assert media_trace.advances == sum(
                step in {"data", "empty", "eof", "eof-blocked"} for step in media_events
            ), case

    data = ["data", "empty", "data"]
    closing = ["response-close", "response-closed"]
    closed = ["iterator-close", "iterator-closed", *closing]
    finished = [*data, "eof", *closed]
    close_failed = ["iterator-close", "iterator-close-failed", *closing]
    caller_cancelled = "caller-cancelled"
    timed_out = "Gemini Batch response read timed out"
    cleanup_failed = "Gemini Batch response cleanup failed"
    invalid_framing = "Invalid Gemini Batch response framing"
    invalid_metadata = "Invalid Gemini Batch wire metadata"
    invalid_file = "Invalid Gemini Batch generated File binding"
    for case, count, error, events in (
        ("success", 5, None, finished),
        ("empty", 5, None, ["eof", *closed]),
        ("wrong-job", 1, invalid_metadata, []),
        ("wrong-count", 1, "Gemini Batch job does not bind the result File", []),
        ("conflicting-output", 1, "Gemini Batch job has conflicting result Files", []),
        ("wrong-file", 2, invalid_metadata, []),
        ("uploaded", 2, invalid_metadata, []),
        ("missing-size", 2, invalid_file, []),
        ("oversize", 2, invalid_file, []),
        ("range", 2, "Unexpected Gemini Batch named GET", []),
        ("redirect", 3, invalid_framing, closing),
        ("partial", 3, invalid_framing, closing),
        (
            "length-conflict",
            3,
            "Gemini Batch Content-Length differs from File size",
            closing,
        ),
        (
            "short",
            3,
            "Gemini Batch response ended before its length",
            finished,
        ),
        (
            "overrun",
            3,
            "Gemini Batch response exceeds its admitted length",
            [*data, "data", *closed],
        ),
        (
            "read-limit",
            3,
            "Gemini Batch response exceeds the read limit",
            data + ["empty"] * (MAX_READS - len(data)) + closed,
        ),
        (
            "eof-stall",
            3,
            timed_out,
            [*data, "eof-blocked", "final-advance-cancelled", *closed],
        ),
        (
            "close-failure",
            3,
            cleanup_failed,
            [*data, "eof", *close_failed],
        ),
        (
            "deadline-close-failure",
            3,
            cleanup_failed,
            [*data, "eof-blocked", "final-advance-cancelled", *close_failed],
        ),
        (
            "cancel-before-eof",
            3,
            caller_cancelled,
            [
                *data,
                "eof-blocked",
                "caller-cancel",
                "final-advance-cancelled",
                *close_failed,
            ],
        ),
        (
            "cancel-after-eof",
            3,
            caller_cancelled,
            [*data, "eof", "iterator-close", "caller-cancel", *close_failed[1:]],
        ),
        (
            "file-changed",
            4,
            "Gemini Batch result File binding changed",
            finished,
        ),
        ("job-changed", 5, "Gemini Batch job binding changed", finished),
        ("late-file-confirmation", 4, timed_out, finished),
    ):
        await exercise(case, count, error, events)


async def _read_authority(
    fixture: AuthorityReadFixture, *, named_media: bool = False
) -> None:
    from httpx2 import Response

    from judgmentllm import preparation
    from judgmentllm.batch_models import BatchOperationReceiptV1
    from judgmentllm.execution.native_batch import BatchSession
    from judgmentllm.gemini_transport import model_path
    from judgmentllm.output_contracts import decode_assessment_output
    from judgmentllm.persistence.hashing import bytes_digest, canonical_bytes
    from judgmentllm.persistence.models import IntegrityError
    from judgmentllm.persistence.native_batch import latest, read_reference
    from judgmentllm.persistence.ownership import ExecutorOwnership
    from judgmentllm.persistence.repository import ReadOnlyRepository, Repository
    from judgmentllm.preparation.batch import members_for
    from judgmentllm.preparation.manifest import ExecutableRunManifestV15

    class PreservingV15Reader(ReadOnlyRepository):
        def __init__(self, root: str | Path) -> None:
            super().__init__(root, preserve_files=True)
            v15_readers.append(self)

    v15_readers: list[PreservingV15Reader] = []
    journal, seal = fixture["journal"], fixture["seal"]
    run_id = journal["run_id"]
    with (
        patch.object(Repository, "__init__", _deny_dispatch),
        patch.object(ExecutorOwnership, "__init__", _deny_dispatch),
        patch.object(BatchSession, "__init__", _deny_dispatch),
        patch.object(preparation, "ReadOnlyRepository", PreservingV15Reader),
    ):
        with ReadOnlyRepository(journal["root"], preserve_files=True) as inspection:
            upload, upload_bytes = _retained_intent(
                inspection, journal, fixture["upload_instance"]
            )
            create, create_bytes = _retained_intent(
                inspection, journal, fixture["create_instance"]
            )
            assert upload.kind == "upload" and upload.remote_id is None
            assert create.kind == "create"
            projected_create = None
            names: list[str] = []
            for intent in (upload, create):
                receipt = read_reference(
                    inspection,
                    run_id,
                    BatchSession.receipt_reference(intent.instance_id),
                    BatchOperationReceiptV1,
                )
                if intent == create and receipt is None:
                    raise IntegrityError("Named Gemini Batch create receipt is missing")
                assert receipt is not None and receipt.outcome == "accepted"
                assert receipt.remote_id is not None
                assert (receipt.instance_id, receipt.intent_sha256) == (
                    intent.instance_id,
                    bytes_digest(canonical_bytes(intent)),
                )
                projected = latest(
                    inspection,
                    run_id,
                    "operation",
                    intent.instance_id,
                    BatchOperationReceiptV1,
                    require_retained=True,
                )
                if intent == create:
                    projected_create = projected
                    assert projected is None or projected == receipt
                else:
                    assert projected == receipt
                names.append(receipt.remote_id)

            file_name, job_name = names
            submission = inspection.get_submission(run_id, create.instance_id)
            assert (
                submission.correlation_id,
                submission.batch_uid,
                submission.payload_sha256,
            ) == (create.instance_id, create.shard_id, create.payload_sha256)
            expected = (
                ("submitting", "unknown", None)
                if projected_create is None
                else ("acknowledged", "accepted", job_name)
            )
            assert (submission.state, submission.certainty, submission.remote_id) == (
                expected
            )
            batch = inspection.connection.execute(
                "SELECT remote_id FROM batches WHERE run_id=? AND batch_uid=?",
                (run_id, journal["shard_id"]),
            ).fetchone()
            if batch is None or batch["remote_id"] != submission.remote_id:
                raise IntegrityError(
                    "Gemini Batch shard remote ID differs from its create projection"
                )

        assert create.remote_id == file_name
        assert decode_assessment_output(create_bytes) == {
            "batch": {"inputConfig": {"fileName": file_name}}
        }
        events = authority_events(fixture)
        assert all(event["producer"] == fixture["producer"] for event in events)
        acknowledgments = [
            (event["instance_id"], event["name"])
            for event in events
            if event["event"] == "ack"
        ]
        assert acknowledgments == [
            (upload.instance_id, file_name),
            (create.instance_id, job_name),
        ]
        acknowledged_job = acknowledgments[1][1]
        start, finalize, submit = [
            event
            for event in events
            if event["event"] == "forward" and event["phase"] == "produce"
        ]
        for request, intent in ((start, upload), (finalize, upload), (submit, create)):
            assert request["method"] == "POST"
            assert (request["instance_id"], request["intent_sha256"]) == (
                intent.instance_id,
                bytes_digest(canonical_bytes(intent)),
            )
        assert start["url"] == f"{_ORIGIN}/upload/v1beta/files"
        assert finalize["url"] == f"{_ORIGIN}/upload-fixture"
        assert (finalize["body_sha256"], finalize["body_length"]) == (
            upload.payload_sha256,
            len(upload_bytes),
        )
        assert (submit["body_sha256"], submit["body_length"]) == (
            create.payload_sha256,
            len(create_bytes),
        )
        prefix, suffix = f"{_ORIGIN}/v1beta/", ":batchGenerateContent"
        actual_model = submit["url"].removeprefix(prefix).removesuffix(suffix)
        assert submit["url"] == prefix + actual_model + suffix
        assert actual_model == model_path(actual_model)

        try:
            with preparation.open_prepared_run(
                seal["run_id"], store=seal["root"]
            ) as opened:
                assert isinstance(opened.repository, PreservingV15Reader)
                assert isinstance(opened.manifest, ExecutableRunManifestV15)
                shard, sealed = _sealed_upload(opened.repository, seal)
                if (finalize["body_sha256"], finalize["body_length"]) != (
                    shard.input.sha256,
                    shard.input.byte_length,
                ):
                    raise IntegrityError(
                        "Gemini Batch upload differs from the V15 shard"
                    )
                assert upload_bytes == sealed
                if actual_model != model_path(opened.manifest.batch_context.model):
                    raise IntegrityError(
                        "Gemini Batch create URL model differs from the V15 seal"
                    )
                crosswalk: dict[str, tuple[str, str, tuple[str, ...]]] = {}
                for member in members_for(opened, shard.shard_id):
                    dependency = opened.dependency_for_request(member.request_uid)
                    tasks = tuple(task.task_id for task in dependency.request.tasks)
                    assert (
                        opened.repository.attempt_task_ids(
                            member.run_id, member.attempt_id
                        )
                        == tasks
                    )
                    crosswalk[member.member_key] = (
                        member.request_uid,
                        member.attempt_id,
                        tasks,
                    )
                keys: list[str] = []
                for line in upload_bytes.splitlines():
                    row = decode_assessment_output(line)
                    assert isinstance(row, dict)
                    fields = cast(dict[str, object], row)
                    key = fields.get("key")
                    assert isinstance(key, str)
                    keys.append(key)
                assert len(crosswalk) == shard.member_count
                assert tuple(keys) == tuple(crosswalk)
        finally:
            assert len(v15_readers) == 2

        if named_media:
            await _check_named_media(
                job_name=job_name,
                model=actual_model,
                input_file=file_name,
                keys=tuple(crosswalk),
            )
            return

        async def respond(request: Request) -> Response:
            await _record_forward(fixture, "read", create, request)
            assert request.method == "GET"
            assert str(request.url) == f"{_ORIGIN}/v1beta/{acknowledged_job}"
            return Response(
                200,
                json={
                    "name": acknowledged_job,
                    "metadata": {"state": "BATCH_STATE_PENDING"},
                },
            )

        async with _fixture_client(respond) as client:
            job = await client.batches.get(name=job_name)
            assert job.name == job_name


def _offline_probe() -> None:
    # Install after the event loop creates its own wakeup sockets.
    def deny_socket(event: str, _args: tuple[object, ...]) -> None:
        if event.startswith("socket.") and event != "socket.gethostname":
            raise AssertionError("Socket activity is forbidden in the Batch probe")

    sys.addaudithook(deny_socket)
    assert "google.genai" not in sys.modules and "httpx2" not in sys.modules
    import_module("judgmentllm._gemini_batch_wire")
    assert "google.genai" not in sys.modules and "httpx2" not in sys.modules


async def _authority_probe(mode: str, config: Path) -> int:
    _offline_probe()
    from judgmentllm.persistence.models import IntegrityError
    from judgmentllm.persistence.repository import ReadOnlyRepository

    raw = json.loads(config.read_bytes())
    if mode in ("authority-read", "authority-media"):
        try:
            await _read_authority(
                cast(AuthorityReadFixture, raw), named_media=mode == "authority-media"
            )
        except IntegrityError as error:
            print(str(error), file=sys.stderr)
            return 2
        return 0
    assert mode in ("authority-produce", "authority-repair")
    fixture = cast(AuthorityFixture, raw)
    seal = fixture["seal"]
    with ReadOnlyRepository(seal["root"], preserve_files=True) as inspection:
        _, upload_bytes = _sealed_upload(inspection, seal)
    await _exchange(
        upload_bytes,
        journal_root=Path(fixture["journal"]["root"]),
        lose_create_ack=fixture["lose_create_ack"],
        authority=fixture,
        repair=mode == "authority-repair",
    )
    return 0


async def probe(
    rows: bytes,
    *,
    sealed_rows: bytes,
    member_key: str,
    sha256_hex: str,
    accepted_root: Path,
    ambiguous_root: Path,
) -> None:
    _offline_probe()
    assert sha256(sealed_rows).hexdigest() == sha256_hex
    row, newline, rest = sealed_rows.partition(b"\n")
    assert newline == b"\n" and not rest
    entry = json.loads(row)
    assert entry.keys() == {"key", "request"} and entry["key"] == member_key
    assert entry["request"].keys() == {"contents", "generationConfig"}
    assert entry["request"]["generationConfig"] == {"candidateCount": 1}
    await _exchange(rows)
    await _exchange(sealed_rows, member_key=member_key, journal_root=accepted_root)
    await _exchange(
        sealed_rows,
        member_key=member_key,
        journal_root=ambiguous_root,
        lose_create_ack=True,
    )


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1].startswith("authority-"):
        sys.exit(asyncio.run(_authority_probe(sys.argv[1], Path(sys.argv[2]))))
    _, seal_path, digest, key, accepted, ambiguous = sys.argv
    asyncio.run(
        probe(
            sys.stdin.buffer.read(),
            sealed_rows=Path(seal_path).read_bytes(),
            member_key=key,
            sha256_hex=digest,
            accepted_root=Path(accepted),
            ambiguous_root=Path(ambiguous),
        )
    )
