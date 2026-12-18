"""Check bounded Developer File transfer against an independent stream peer."""

import asyncio
from collections.abc import AsyncIterator
from hashlib import sha256
from pathlib import Path

import httpx2
import pytest

from judgmentllm._gemini_batch_wire import CancellationSafeStream
from judgmentllm.batch_models import (
    BatchControlOptionsV1,
    BatchOperationIntentV1,
    GeminiStudyExecutionContextV1,
)
from judgmentllm.execution.native_batch import GeminiInvocationBudget
from judgmentllm.gemini_batch_capacity import GeminiBatchStudyCapacityV1
from judgmentllm.persistence.models import ArtifactIdentity
from judgmentllm.providers.batch_protocol import BatchUpload
from judgmentllm.providers.gemini_batch import GeminiBatchAdapter
from scripts.gemini_batch_fixture import (
    HOST,
    INPUT,
    MEDIA,
    OUTPUT,
    UPLOAD,
    Service,
    installed,
)


class Body(httpx2.AsyncByteStream, CancellationSafeStream):
    def __init__(self, data: bytes, count: int = 1):
        self.data, self.count = data, count

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for _ in range(self.count):
            yield self.data

    async def aclose(self) -> None:
        pass


class DeveloperWirePeer(httpx2.AsyncBaseTransport):
    def __init__(self, expected_bytes: int, expected_sha: str):
        self.expected_bytes = expected_bytes
        self.expected_sha = expected_sha
        self.calls: list[str] = []

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        url = str(request.url)
        if url == HOST + "/upload/v1beta/files":
            self.calls.append("start")
            assert request.headers["x-goog-upload-header-content-length"] == str(
                self.expected_bytes
            )
            return httpx2.Response(
                200, headers={"x-goog-upload-url": UPLOAD}, stream=Body(b"")
            )
        if url == UPLOAD:
            self.calls.append("upload")
            total, digest = 0, sha256()
            assert isinstance(request.stream, httpx2.AsyncByteStream)
            async for block in request.stream:
                assert 0 < len(block) <= 65_536
                digest.update(block)
                total += len(block)
            assert (total, digest.hexdigest()) == (
                self.expected_bytes,
                self.expected_sha,
            )
            return httpx2.Response(
                200,
                headers={"x-goog-upload-status": "final"},
                stream=Body(f'{{"file":{{"name":"{INPUT}"}}}}'.encode()),
            )
        assert url == MEDIA and request.method == "GET"
        self.calls.append("download")
        return httpx2.Response(
            200,
            headers={"Content-Length": str(self.expected_bytes)},
            stream=Body(b"x" * 65_536, self.expected_bytes // 65_536),
        )


@pytest.mark.serial
@pytest.mark.parametrize(
    "size",
    [
        pytest.param(1 * 1024**2, id="smoke"),
        pytest.param(128 * 1024**2, marks=pytest.mark.resource, id="128MiB"),
    ],
)
def test_developer_study_wire_streams_exact_input_and_output(
    tmp_path: Path, size: int
) -> None:
    path = tmp_path / "sealed.ndjson"
    digest = sha256()
    prefix = b'{"key":"' + b"a" * 64 + b'","request":{}}'
    frame = prefix.ljust(65_535) + b"\n"
    with path.open("wb") as target:
        for _ in range(size // len(frame)):
            target.write(frame)
            digest.update(frame)
    fingerprint = digest.hexdigest()
    capacity = GeminiBatchStudyCapacityV1(backend="developer", max_input_bytes=size)
    context = GeminiStudyExecutionContextV1(
        model="gemini-3.5-flash-lite",
        study_capacity=capacity,
        limits=capacity.limits,
        max_source_bytes=capacity.max_requests * capacity.limits.max_record_bytes,
    )
    peer = DeveloperWirePeer(size, fingerprint)
    intent = BatchOperationIntentV1(
        run_id="study",
        shard_id="partition",
        logical_id="1" * 64,
        instance_id="2" * 64,
        sequence=1,
        kind="upload",
        service_id=context.service_id,
        manifest_sha256="3" * 64,
        payload_sha256=fingerprint,
        owner_token="fixture",
    )
    identity = ArtifactIdentity(
        sha256=fingerprint,
        byte_length=size,
        media_type="application/x-ndjson",
    )

    async def exercise() -> None:
        # MockTransport buffers the upload before invoking its handler.
        adapter = GeminiBatchAdapter.__new__(GeminiBatchAdapter)
        adapter._configure(context, "developer_wire_fixture", peer)  # pyright: ignore[reportPrivateUsage]
        budget = GeminiInvocationBudget(
            BatchControlOptionsV1(deadline_seconds=60, max_io_steps=20_000),
            waiting=False,
            entered=asyncio.get_running_loop().time(),
        )
        adapter.bind(budget, lambda _: "4" * 64, file_version=2)
        accepted: list[bytes] = []
        try:
            with path.open("rb", buffering=0) as source:
                await adapter.upload(
                    intent,
                    BatchUpload(identity, source),
                    guard=lambda: None,
                    acknowledge=accepted.append,
                )
            assert len(accepted) == 1
            received = sha256()
            expected = sha256()
            for _ in range(size // 65_536):
                expected.update(b"x" * 65_536)
            result = await adapter.read(
                "media",
                "5" * 64,
                OUTPUT,
                size=size,
                provider_sha256=expected.hexdigest(),
                consume=received.update,
            )
            assert not result and received.digest() == expected.digest()
        finally:
            await adapter.aclose()

    with installed(Service(tmp_path), developer_wire=True):
        asyncio.run(exercise())
    assert peer.calls == ["start", "upload", "download"]
