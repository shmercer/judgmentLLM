"""Bounded pre-forward verification of pinned OpenAI SDK file uploads."""

import re
from collections.abc import AsyncIterator
from hashlib import sha256
from typing import Any

from judgmentllm.openai_batch_transport import BATCH_FILES_EXPIRY_SECONDS
from judgmentllm.providers.batch_protocol import BatchUpload
from judgmentllm.providers.protocol import ProviderIntegrityError

_CHUNK_BYTES = 65_536
_MULTIPART_TYPE = re.compile(r"multipart/form-data; boundary=([0-9a-f]{32})")


async def verify_multipart(
    request: Any, filename: str, payload: BatchUpload, budget: Any
) -> AsyncIterator[bytes]:
    """Verify the SDK's framing and digest, then replay the same bytes."""
    match = _MULTIPART_TYPE.fullmatch(request.headers.get("content-type", ""))
    if match is None:
        raise ProviderIntegrityError("OpenAI Batch multipart type differs")
    boundary = b"--" + match[1].encode("ascii")
    fields = (
        (b"purpose", b"batch"),
        (b"expires_after[anchor]", b"created_at"),
        (b"expires_after[seconds]", str(BATCH_FILES_EXPIRY_SECONDS).encode("ascii")),
    )
    prefix = b"".join(
        boundary
        + b'\r\nContent-Disposition: form-data; name="'
        + name
        + b'"\r\n\r\n'
        + value
        + b"\r\n"
        for name, value in fields
    )
    prefix += (
        boundary
        + b'\r\nContent-Disposition: form-data; name="file"; filename="'
        + filename.encode("ascii")
        + b'"\r\nContent-Type: application/jsonl\r\n\r\n'
    )
    suffix = b"\r\n" + boundary + b"--\r\n"
    content_start = len(prefix)
    content_end = content_start + payload.identity.byte_length
    total = content_end + len(suffix)
    if (
        request.headers.get_list("content-length") != [str(total)]
        or "transfer-encoding" in request.headers
    ):
        raise ProviderIntegrityError("OpenAI Batch multipart bound differs")
    digest = sha256()
    offset = 0
    async for chunk in request.stream:
        budget.reconcile_step()
        end = offset + len(chunk)
        if len(chunk) > _CHUNK_BYTES or end > total:
            raise ProviderIntegrityError("OpenAI Batch multipart bound differs")
        prefix_end = min(content_start, end)
        tail_start = max(content_end, offset)
        if (
            offset < prefix_end
            and chunk[: prefix_end - offset] != prefix[offset:prefix_end]
        ) or (
            tail_start < end
            and chunk[tail_start - offset :]
            != suffix[tail_start - content_end : end - content_end]
        ):
            raise ProviderIntegrityError("OpenAI Batch multipart differs from seal")
        start = max(offset, content_start)
        stop = min(end, content_end)
        if start < stop:
            digest.update(memoryview(chunk)[start - offset : stop - offset])
        offset = end
    if offset != total or digest.hexdigest() != payload.identity.sha256:
        raise ProviderIntegrityError("OpenAI Batch multipart differs from seal")

    async def wire() -> AsyncIterator[bytes]:
        payload.stream.seek(0)
        yield prefix
        remaining = payload.identity.byte_length
        while remaining:
            budget.reconcile_step()
            chunk = payload.stream.read(min(_CHUNK_BYTES, remaining))
            if not chunk:
                raise ProviderIntegrityError("OpenAI Batch staged upload changed")
            remaining -= len(chunk)
            yield chunk
        yield suffix

    return wire()
