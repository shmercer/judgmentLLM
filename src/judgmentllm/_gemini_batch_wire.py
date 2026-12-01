"""Private Gemini Developer Batch wire projections for offline fixtures."""

from __future__ import annotations

import asyncio
import re
from base64 import b64encode
from collections.abc import AsyncIterator, Set
from dataclasses import dataclass
from math import isfinite
from typing import Literal, cast

from judgmentllm import gemini_types
from judgmentllm.output_contracts import decode_assessment_output

CONTROL_LIMIT = 1_048_576
MEDIA_LIMIT = 65_536
MAX_READS = 1_024
_CLOSE_SECONDS = 1
_INVALID_METADATA = "Invalid Gemini Batch wire metadata"
_INVALID_RESULT_ROW = "Invalid Gemini Batch result row"
# Local path guard for opaque server IDs. Caller-chosen upload names have a different grammar.
_SERVER_SEGMENT = re.compile(r"[A-Za-z0-9_-]{1,160}")
_BATCH_STATES = frozenset(
    {
        "BATCH_STATE_UNSPECIFIED",
        "BATCH_STATE_PENDING",
        "BATCH_STATE_RUNNING",
        "BATCH_STATE_SUCCEEDED",
        "BATCH_STATE_FAILED",
        "BATCH_STATE_CANCELLED",
        "BATCH_STATE_EXPIRED",
    }
)


class BatchWireError(ValueError):
    """A fixed diagnostic that does not contain remote fields or bytes."""


class CancellationSafeStream:
    """Opt-in for a fixture stream whose iteration and teardown cooperate with timeouts.

    Creating the iterator must be nonblocking, and advances must propagate
    cancellation promptly. Keep potentially blocking teardown in the iterator
    or stream's ``aclose()``, which must also propagate cancellation promptly.
    """


@dataclass(frozen=True)
class JobWire:
    name: str
    model: str | None = None
    input_file: str | None = None
    output_file: str | None = None
    done: bool | None = None
    state: str | None = None
    outcome: Literal["response", "error"] | None = None
    request_count: int | None = None


@dataclass(frozen=True)
class FileWire:
    name: str
    source: str | None = None
    size: int | None = None
    uploaded_digest_matches: Literal[True] | None = None


def _object(value: object) -> dict[str, object]:
    if type(value) is not dict:
        raise BatchWireError(_INVALID_METADATA)
    return cast(dict[str, object], value)


def _metadata(raw: bytes) -> dict[str, object]:
    if type(raw) is not bytes:
        raise BatchWireError(_INVALID_METADATA)
    if len(raw) > CONTROL_LIMIT:
        raise BatchWireError("Gemini Batch metadata exceeds the byte limit")
    try:
        return _object(decode_assessment_output(raw))
    except ValueError:
        raise BatchWireError(_INVALID_METADATA) from None


def _name(value: object, resource: Literal["batches", "files"]) -> str:
    prefix = resource + "/"
    if (
        type(value) is not str
        or not value.startswith(prefix)
        or _SERVER_SEGMENT.fullmatch(value[len(prefix) :]) is None
    ):
        raise BatchWireError(_INVALID_METADATA)
    return value


def _string(fields: dict[str, object], key: str) -> str | None:
    if key not in fields:
        return None
    value = fields[key]
    if type(value) is not str:
        raise BatchWireError(_INVALID_METADATA)
    return value


def _int64(fields: dict[str, object], key: str) -> int | None:
    value = _string(fields, key)
    if value is None:
        return None
    if re.fullmatch(r"0|[1-9][0-9]{0,18}", value) is None:
        raise BatchWireError(_INVALID_METADATA)
    number = int(value)
    if number >= 2**63:
        raise BatchWireError(_INVALID_METADATA)
    return number


def project_job(
    raw: bytes, *, expected_name: str, expected_model: str, expected_input: str
) -> JobWire:
    """Read only the raw fields used by the file-backed fixture."""
    body = _metadata(raw)
    name = _name(body.get("name"), "batches")
    metadata = _object(body.get("metadata", {}))
    source = _object(metadata.get("inputConfig", {}))
    destination = _object(metadata.get("output", {}))
    if (
        name != expected_name
        or {"requests", "inlinedRequests"}.intersection(source)
        or {"inlinedResponses", "inlinedEmbedContentResponses"}.intersection(
            destination
        )
    ):
        raise BatchWireError(_INVALID_METADATA)

    model = _string(metadata, "model")
    input_file = _name(source["fileName"], "files") if "fileName" in source else None
    output_file = (
        _name(destination["responsesFile"], "files")
        if "responsesFile" in destination
        else None
    )
    state = _string(metadata, "state")
    if (
        (model is not None and model != expected_model)
        or (input_file is not None and input_file != expected_input)
        or (state is not None and state not in _BATCH_STATES)
    ):
        raise BatchWireError(_INVALID_METADATA)

    done = body.get("done")
    outcome: Literal["response", "error"] | None = None
    for key in ("response", "error"):
        if key in body:
            if outcome is not None or done is False:
                raise BatchWireError(_INVALID_METADATA)
            _object(body[key])
            outcome = key
    if "done" in body and type(done) is not bool:
        raise BatchWireError(_INVALID_METADATA)
    return JobWire(
        name=name,
        model=model,
        input_file=input_file,
        output_file=output_file,
        done=cast(bool | None, done),
        state=state,
        outcome=outcome,
        request_count=_int64(_object(metadata.get("batchStats", {})), "requestCount"),
    )


def project_file(
    raw: bytes,
    *,
    expected_name: str,
    expected_source: Literal["UPLOADED", "GENERATED"],
    expected_sha256: bytes | None = None,
) -> FileWire:
    """Describe an expected File without granting authority to its media."""
    body = _metadata(raw)
    name = _name(body.get("name"), "files")
    source = _string(body, "source")
    if name != expected_name or source not in (
        None,
        "SOURCE_UNSPECIFIED",
        expected_source,
    ):
        raise BatchWireError(_INVALID_METADATA)
    digest_matches = None
    if source == "UPLOADED" and expected_sha256 is not None and "sha256Hash" in body:
        if len(expected_sha256) != 32 or body["sha256Hash"] not in (
            b64encode(expected_sha256).decode("ascii"),
            b64encode(expected_sha256.hex().encode("ascii")).decode("ascii"),
        ):
            raise BatchWireError(_INVALID_METADATA)
        digest_matches = True
    return FileWire(name, source, _int64(body, "sizeBytes"), digest_matches)


def project_result_row(
    raw: bytes, *, expected_keys: Set[str]
) -> tuple[str, dict[str, object]]:
    """Project one delimiter-free fixture row without assigning an outcome."""
    if (
        type(raw) is not bytes
        or not 0 < len(raw) <= MEDIA_LIMIT
        or b"\r" in raw
        or b"\n" in raw
    ):
        raise BatchWireError(_INVALID_RESULT_ROW)
    try:
        decoded = decode_assessment_output(raw)
    except ValueError:
        raise BatchWireError(_INVALID_RESULT_ROW) from None
    if type(decoded) is not dict:
        raise BatchWireError(_INVALID_RESULT_ROW)
    row = cast(dict[str, object], decoded)
    if row.keys() != {"key", "response"}:
        raise BatchWireError(_INVALID_RESULT_ROW)
    key, response = row["key"], row["response"]
    if (
        type(key) is not str
        or re.fullmatch(r"[0-9a-f]{64}", key) is None
        or key not in expected_keys
        or type(response) is not dict
    ):
        raise BatchWireError(_INVALID_RESULT_ROW)
    body = cast(dict[str, object], response)
    if type(body.get("candidates")) is not list:
        raise BatchWireError(_INVALID_RESULT_ROW)
    return key, body


def _declared_length(response: gemini_types.Response) -> int | None:
    headers = response.headers
    lengths = headers.get_list("content-length")
    encoding = headers.get_list("content-encoding")
    transfer = headers.get_list("transfer-encoding")
    media = headers.get_list("content-type")
    if (
        response.status_code != 200
        or "content-range" in headers
        or [value.lower() for value in encoding] not in ([], ["identity"])
        or (
            transfer
            and (lengths or [value.lower() for value in transfer] != ["chunked"])
        )
        or len(media) > 1
        or any(value.lower().startswith("multipart/") for value in media)
    ):
        raise BatchWireError("Invalid Gemini Batch response framing")
    if not lengths:
        return None
    if len(lengths) != 1 or re.fullmatch(r"[0-9]{1,19}", lengths[0]) is None:
        raise BatchWireError("Invalid Gemini Batch response length")
    return int(lengths[0])


async def _close(
    response: gemini_types.Response, chunks: AsyncIterator[bytes] | None
) -> None:
    try:
        try:
            close_iterator = (
                None
                if chunks is cast(object, response.stream)
                else getattr(chunks, "aclose", None)
            )
            if close_iterator is not None:
                async with asyncio.timeout(_CLOSE_SECONDS):
                    await close_iterator()
        finally:
            async with asyncio.timeout(_CLOSE_SECONDS):
                await response.aclose()
    except TimeoutError:
        raise BatchWireError("Gemini Batch response cleanup timed out") from None
    except Exception:
        raise BatchWireError("Gemini Batch response cleanup failed") from None


async def read_body(
    response: gemini_types.Response, *, deadline: float, byte_limit: int = CONTROL_LIMIT
) -> bytes:
    """Read a fixture response before passing bytes to the SDK.

    Ownership transfers only for streams that opt into the cancellation contract.
    """
    from httpx2 import AsyncByteStream

    stream = response.stream
    if not isinstance(stream, AsyncByteStream) or not isinstance(
        stream, CancellationSafeStream
    ):
        raise BatchWireError("Invalid Gemini Batch response admission")
    chunks: AsyncIterator[bytes] | None = None
    try:
        if (
            response.is_stream_consumed
            or response.is_closed
            or not isfinite(deadline)
            or not 0 < byte_limit <= CONTROL_LIMIT
        ):
            raise BatchWireError("Invalid Gemini Batch response admission")
        length = _declared_length(response)
        if length is not None and length > byte_limit:
            raise BatchWireError("Gemini Batch response exceeds the byte limit")
        cap = byte_limit if length is None else length
        loop = asyncio.get_running_loop()
        async with asyncio.timeout_at(deadline):
            # HTTPX drops empty chunks in aiter_raw. Count raw advances, including EOF.
            chunks = aiter(stream)
            body = bytearray()
            for _ in range(MAX_READS):
                if loop.time() >= deadline:
                    raise TimeoutError
                try:
                    chunk = await anext(chunks)
                except StopAsyncIteration:
                    if loop.time() >= deadline:
                        raise TimeoutError from None
                    if length is not None and len(body) != length:
                        raise BatchWireError(
                            "Gemini Batch response ended before its length"
                        ) from None
                    return bytes(body)
                if type(chunk) is not bytes:
                    raise BatchWireError("Invalid Gemini Batch response chunk")
                if len(chunk) > cap - len(body):
                    raise BatchWireError(
                        "Gemini Batch response exceeds its admitted length"
                    )
                body.extend(chunk)
            raise BatchWireError("Gemini Batch response exceeds the read limit")
    except BatchWireError:
        raise
    except TimeoutError:
        raise BatchWireError("Gemini Batch response read timed out") from None
    except Exception:
        raise BatchWireError("Gemini Batch response read failed") from None
    finally:
        await _close(response, chunks)
