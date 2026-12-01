"""Cold SDK probe using only synthetic HTTP responses."""

from __future__ import annotations

import asyncio
import json
import sys
from base64 import b64encode
from collections.abc import AsyncIterator, Callable, Iterable, Sequence
from dataclasses import dataclass
from hashlib import sha256
from importlib import import_module
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from google.genai.client import AsyncClient
    from httpx2 import Response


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
) -> tuple[Response, StreamTrace]:
    from httpx2 import AsyncByteStream, Response

    from judgmentllm._gemini_batch_wire import CancellationSafeStream

    trace = StreamTrace()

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
                return next(self.parts)
            except StopIteration:
                raise StopAsyncIteration from None

        async def aclose(self) -> None:
            try:
                if "iterator" in stall_at:
                    await asyncio.Event().wait()
            finally:
                trace.iterator_closed = True

    class Stream(AsyncByteStream, CancellationSafeStream):
        def __aiter__(self) -> AsyncIterator[bytes]:
            return Iterator()

        async def aclose(self) -> None:
            try:
                if "response" in stall_at:
                    await asyncio.Event().wait()
            finally:
                trace.response_closed = True

    return Response(status, headers=headers, stream=Stream()), trace


async def _exchange(
    rows: bytes,
    *,
    member_key: str | None = None,
    journal_root: Path | None = None,
    lose_create_ack: bool = False,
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
        BatchOperationIntentV1,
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

    assert genai.__version__ == version("google-genai") == "3.5.0"
    assert httpx2.__version__ == version("httpx2") == "2.16.0"
    assert (member_key is None) == (journal_root is None)

    origin = "https://gemini-batch.invalid"
    upload_path = "/upload/v1beta/files"
    finalize_path = "/upload-fixture"
    model = "models/synthetic-batch"
    create_path = f"/v1beta/{model}:batchGenerateContent"
    file_name = "files/synthetic-input"
    result_file = "files/synthetic-output"
    job_name = "batches/synthetic-job"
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
    run_id = "001"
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
        with ReadOnlyRepository(journal_root) as inspection:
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

    def sync_denied(_request: httpx2.Request) -> httpx2.Response:
        raise AssertionError("Unexpected synchronous Batch request")

    async def bounded(raw: bytes, byte_limit: int = CONTROL_LIMIT) -> bytes:
        response, trace = streamed_fixture(
            (raw[:1], b"", raw[1:]), headers=[("content-length", str(len(raw)))]
        )
        received = await read_body(
            response, deadline=loop.time() + 5, byte_limit=byte_limit
        )
        assert trace == StreamTrace(4, True, True)
        return received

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
            return httpx2.Response(
                200,
                headers={"x-goog-upload-status": "final"},
                json={"file": {"name": file_name}},
            )
        if path == create_path:
            payload = await request.aread()
            assert payload == (
                b'{"batch": {"inputConfig": {"fileName": "files/synthetic-input"}}}'
            )
            verify_forward("create", payload, file_name)
            if lose_create_ack:
                raise httpx2.ReadTimeout("Synthetic create acknowledgement lost")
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

    async def journaled_get(
        client: AsyncClient, root: Path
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
                data = b"".join([part async for part in payload])
                assert active is None and bytes_digest(data) == intent.payload_sha256
                active = intent, guard
                try:
                    if intent.kind == "upload":
                        file = await client.files.upload(
                            file=BytesIO(data), config={"mime_type": mime}
                        )
                        name = file.name
                        assert name == file_name
                    else:
                        assert intent.kind == "create" and intent.remote_id == file_name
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

        with ReadOnlyRepository(root) as inspection:
            (shard,) = journal_rows(
                inspection, "batch_preparations", run_id, BatchShardV1
            )
            assert shard.member_count == 1
        adapter = FixtureAdapter(
            root / "mock-batch-service.sqlite3",
            BatchMockOptions(reconciliation_available=False),
        )
        options = BatchControlOptionsV1()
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
        with ReadOnlyRepository(root) as inspection:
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
            assert recovered_id is not None
            return await reopened.budget.call(
                lambda: client.batches.get(name=recovered_id)
            )

    with httpx2.Client(
        transport=httpx2.MockTransport(sync_denied), trust_env=False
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
                    base_url=origin,
                    api_version="v1beta",
                    httpx_client=sync,
                    httpx_async_client=http,
                    retry_options=genai.types.HttpRetryOptions(attempts=1),
                ),
            ).aio as client:
                if journal_root is None:
                    file = await client.files.upload(
                        file=BytesIO(rows), config={"mime_type": mime}
                    )
                    assert file.name == file_name
                    job = await client.batches.create(model=model, src=file.name)
                    assert job.name == job_name
                    success = await client.batches.get(name=job.name)
                else:
                    recovered = await journaled_get(client, journal_root)
                    if lose_create_ack:
                        assert recovered is None and calls == forwards
                        return
                    assert recovered is not None
                    success = recovered
                if member_key is not None:
                    assert success.name == job_name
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


async def probe(
    rows: bytes,
    *,
    sealed_rows: bytes,
    member_key: str,
    sha256_hex: str,
    accepted_root: Path,
    ambiguous_root: Path,
) -> None:
    # Install after the event loop creates its own wakeup sockets.
    def deny_socket(event: str, _args: tuple[object, ...]) -> None:
        if event.startswith("socket.") and event != "socket.gethostname":
            raise AssertionError("Socket activity is forbidden in the Batch probe")

    sys.addaudithook(deny_socket)
    assert "google.genai" not in sys.modules and "httpx2" not in sys.modules
    import_module("judgmentllm._gemini_batch_wire")
    assert "google.genai" not in sys.modules and "httpx2" not in sys.modules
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
