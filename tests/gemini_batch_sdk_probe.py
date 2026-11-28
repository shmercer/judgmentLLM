"""Cold SDK probe using only synthetic HTTP responses."""

from __future__ import annotations

import asyncio
import json
import sys
from base64 import b64encode
from collections.abc import AsyncIterator, Iterable, Sequence
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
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
    rows: bytes, *, member_key: str | None = None, lose_create_ack: bool = False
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

    assert genai.__version__ == version("google-genai") == "3.5.0"
    assert httpx2.__version__ == version("httpx2") == "2.16.0"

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
            return httpx2.Response(
                200, headers={"x-goog-upload-url": origin + finalize_path}
            )
        if path == finalize_path:
            assert request.headers["x-goog-upload-command"] == "upload, finalize"
            assert request.headers["x-goog-upload-offset"] == "0"
            assert await request.aread() == rows
            return httpx2.Response(
                200,
                headers={"x-goog-upload-status": "final"},
                json={"file": {"name": file_name}},
            )
        if path == create_path:
            assert await request.aread() == (
                b'{"batch": {"inputConfig": {"fileName": "files/synthetic-input"}}}'
            )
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
                file = await client.files.upload(
                    file=BytesIO(rows), config={"mime_type": mime}
                )
                assert file.name == file_name
                try:
                    job = await client.batches.create(model=model, src=file.name)
                except httpx2.ReadTimeout:
                    job = None
                if lose_create_ack:
                    # A forwarded create without its acknowledgement identifies no job.
                    assert job is None and calls == forwards
                    return
                assert job is not None and job.name == job_name
                success = await client.batches.get(name=job.name)
                if member_key is not None:
                    assert jobs == [
                        JobWire(
                            job.name,
                            model,
                            file.name,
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
    rows: bytes, *, sealed_rows: bytes, member_key: str, sha256_hex: str
) -> None:
    # Install after the event loop creates its own wakeup sockets.
    def deny_socket(event: str, _args: tuple[object, ...]) -> None:
        if event.startswith("socket."):
            raise AssertionError("Socket activity is forbidden in the Batch probe")

    sys.addaudithook(deny_socket)
    assert "google.genai" not in sys.modules and "httpx2" not in sys.modules
    assert sha256(sealed_rows).hexdigest() == sha256_hex
    row, newline, rest = sealed_rows.partition(b"\n")
    assert newline == b"\n" and not rest
    entry = json.loads(row)
    assert entry.keys() == {"key", "request"} and entry["key"] == member_key
    assert entry["request"].keys() == {"contents", "generationConfig"}
    assert entry["request"]["generationConfig"] == {"candidateCount": 1}
    await _exchange(rows)
    await _exchange(sealed_rows, member_key=member_key)
    await _exchange(sealed_rows, member_key=member_key, lose_create_ack=True)


if __name__ == "__main__":
    _, seal_path, digest, key = sys.argv
    asyncio.run(
        probe(
            sys.stdin.buffer.read(),
            sealed_rows=Path(seal_path).read_bytes(),
            member_key=key,
            sha256_hex=digest,
        )
    )
