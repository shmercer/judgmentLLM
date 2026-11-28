"""Cold SDK probe using only synthetic HTTP responses."""

from __future__ import annotations

import asyncio
import json
import sys
from importlib.metadata import version
from io import BytesIO


async def probe(rows: bytes) -> None:
    # Install after the event loop creates its own wakeup sockets.
    def deny_socket(event: str, _args: tuple[object, ...]) -> None:
        if event.startswith("socket."):
            raise AssertionError("Socket activity is forbidden in the Batch probe")

    sys.addaudithook(deny_socket)
    assert "google.genai" not in sys.modules and "httpx2" not in sys.modules
    import httpx2
    from google import genai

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
    get_path = f"/v1beta/{job_name}"
    failed_path = f"/v1beta/{failed_job_name}"
    mime = "application/jsonl"
    calls: list[tuple[str, str]] = []
    raw_gets: list[bytes] = []

    def sync_denied(_request: httpx2.Request) -> httpx2.Response:
        raise AssertionError("Unexpected synchronous Batch request")

    async def respond(request: httpx2.Request) -> httpx2.Response:
        path = request.url.path
        assert request.url == httpx2.URL(origin + path)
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
            assert json.loads(await request.aread()) == {
                "batch": {"inputConfig": {"fileName": file_name}}
            }
            return httpx2.Response(
                200,
                json={"name": job_name, "metadata": {"state": "BATCH_STATE_PENDING"}},
            )

        # Representative synthetic envelopes for testing projection loss.
        metadata = {
            "model": model,
            "inputConfig": {"fileName": file_name},
            "batchStats": {"requestCount": "2"},
        }
        if path == get_path:
            output = {"responsesFile": result_file}
            response = httpx2.Response(
                200,
                json={
                    "name": job_name,
                    "done": True,
                    "metadata": {
                        **metadata,
                        "state": "BATCH_STATE_SUCCEEDED",
                        "output": output,
                    },
                    "response": output,
                },
            )
        else:
            assert path == failed_path
            response = httpx2.Response(
                200,
                json={
                    "name": failed_job_name,
                    "done": True,
                    "metadata": {**metadata, "state": "BATCH_STATE_FAILED"},
                    "error": {"code": 13, "message": "Synthetic failure"},
                },
            )
        raw_gets.append(response.content)
        return response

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
                job = await client.batches.create(model=model, src=file.name)
                assert job.name == job_name
                success = await client.batches.get(name=job.name)
                failure = await client.batches.get(name=failed_job_name)

    assert calls == [
        ("POST", upload_path),
        ("POST", finalize_path),
        ("POST", create_path),
        ("GET", get_path),
        ("GET", failed_path),
    ]
    raw_success, raw_failure = map(json.loads, raw_gets)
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


if __name__ == "__main__":
    asyncio.run(probe(sys.stdin.buffer.read()))
