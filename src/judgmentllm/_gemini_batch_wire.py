"""Private Gemini Developer Batch wire projections for offline fixtures."""

from __future__ import annotations

import asyncio
import re
from base64 import b64decode, b64encode
from collections.abc import AsyncIterator, Awaitable, Callable, Set
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import datetime
from math import isfinite
from typing import Literal, cast

from judgmentllm import gemini_types
from judgmentllm.batch_models import GEMINI_STREAM_RESULT_FILE_BYTES
from judgmentllm.output_contracts import decode_assessment_output
from judgmentllm.providers.google_response import contains_credential

CONTROL_LIMIT = 1_048_576
MEDIA_LIMIT = 65_536
MAX_READS = 1_024
UPLOAD_SESSION_PATH = "/upload-fixture/"
_SESSION_DECODE_PASSES = 8
_SESSION_ESCAPE = re.compile(
    rb"\\u[dD][89a-bA-B][0-9a-fA-F]{2}\\u[dD][c-fC-F][0-9a-fA-F]{2}"
    rb'|%[0-9a-fA-F]{2}|\\(?:u[0-9a-fA-F]{4}|["\\/bfnrt])'
)
_JSON_SHORT_ESCAPES = {
    rb"\"": b'"',
    rb"\\": b"\\",
    rb"\/": b"/",
    rb"\b": b"\b",
    rb"\f": b"\f",
    rb"\n": b"\n",
    rb"\r": b"\r",
    rb"\t": b"\t",
}
_CLOSE_SECONDS = 1
_INVALID_METADATA = "Invalid Gemini Batch wire metadata"
_INVALID_RESULT_ROW = "Invalid Gemini Batch result row"
_READ_TIMED_OUT = "Gemini Batch response read timed out"
# Local path guard for opaque server IDs. Caller-chosen upload names have a different grammar.
_SERVER_SEGMENT = re.compile(r"[A-Za-z0-9_-]{1,160}")
_ROW_TOKEN = re.compile(r'"(?:[^"\\]|\\[\s\S])*"|[{}\[\],:"]|[^ \t\r\n{}\[\],:"]+')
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


class BatchWirePending(OSError):
    """A well-formed response or transport failure could not prove the operation."""


class BatchWireCleanupError(BatchWireError):
    """A controlled close failed after the primary work returned."""


def has_private_batch_value(
    raw: bytes,
    credential: str | None,
    *,
    developer: bool = False,
    session_id: str | None = None,
) -> bool:
    """Screen a size-bounded Batch body before deriving evidence."""
    if credential is not None and contains_credential(raw, credential):
        return True
    private_values = (UPLOAD_SESSION_PATH.encode("ascii"),)
    if developer:
        private_values += (
            b"/upload/v1beta/files",
            b"upload_id=",
        )
        if credential is not None:
            private_values += (credential.encode(),)
    if session_id is not None:
        private_values += (session_id.encode("ascii"),)
    return has_escaped_batch_value(raw, private_values)


def has_escaped_batch_value(raw: bytes, private_values: tuple[bytes, ...]) -> bool:
    """Check raw and nested JSON/URL escapes against in-memory private values."""
    if not private_values:
        return False
    for _ in range(_SESSION_DECODE_PASSES):
        if any(value in raw for value in private_values):
            return True
        raw, replacements = _SESSION_ESCAPE.subn(_decode_session_escape, raw)
        if not replacements:
            return False
    # Each pass contracts the view. An escape left at the limit is unclassified.
    return any(value in raw for value in private_values) or (
        _SESSION_ESCAPE.search(raw) is not None
    )


def _decode_session_escape(match: re.Match[bytes]) -> bytes:
    escape = match[0]
    if escape.startswith(b"%"):
        return bytes((int(escape[1:], 16),))
    if escape.startswith(rb"\u"):
        codepoint = int(escape[2:6], 16)
        if len(escape) == 12:
            high = codepoint - 0xD800
            low = int(escape[8:], 16) - 0xDC00
            codepoint = 0x10000 + (high << 10) + low
        return chr(codepoint).encode("utf-8", errors="surrogatepass")
    return _JSON_SHORT_ESCAPES[escape]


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
    provider_sha256: str | None = None
    expires_at: datetime | None = field(default=None, compare=False)


@dataclass(frozen=True)
class ControlledRead:
    step: Callable[[], None]
    settle: Callable[[], None]
    receive: Callable[[int], None]
    eof: Callable[[bytes], None]
    max_reads: int
    cancelling: Callable[[], bool]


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
    return _project_job(
        _metadata(raw),
        expected_name=expected_name,
        expected_model=expected_model,
        expected_input=expected_input,
    )


def _project_job(
    body: dict[str, object],
    *,
    expected_name: str,
    expected_model: str,
    expected_input: str,
) -> JobWire:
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
    return _project_file(
        _metadata(raw), expected_name, expected_source, expected_sha256
    )


def _project_file(
    body: dict[str, object],
    expected_name: str,
    expected_source: Literal["UPLOADED", "GENERATED"],
    expected_sha256: bytes | None,
) -> FileWire:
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
        _require_digest(body["sha256Hash"], expected_sha256)
        digest_matches = True
    return FileWire(name, source, _int64(body, "sizeBytes"), digest_matches)


def _require_digest(value: object, expected: bytes) -> None:
    if len(expected) != 32 or value not in (
        b64encode(expected).decode("ascii"),
        b64encode(expected.hex().encode("ascii")).decode("ascii"),
    ):
        raise BatchWireError(_INVALID_METADATA)


def _result_job(
    raw: bytes, job_name: str, model: str, input_file: str, request_count: int
) -> JobWire:
    body = _metadata(raw)
    job = _project_job(
        body, expected_name=job_name, expected_model=model, expected_input=input_file
    )
    if (
        job.done is not True
        or job.state != "BATCH_STATE_SUCCEEDED"
        or job.outcome != "response"
        or job.model != model
        or job.input_file != input_file
        or job.request_count != request_count
        or job.output_file is None
        or job.output_file == input_file
    ):
        raise BatchWireError("Gemini Batch job does not bind the result File")
    response = _object(body["response"])
    if _name(response.get("responsesFile"), "files") != job.output_file or {
        "inlinedResponses",
        "inlinedEmbedContentResponses",
    }.intersection(response):
        raise BatchWireError("Gemini Batch job has conflicting result Files")
    return job


async def read_named_result(
    fetch: Callable[[str, int | None], Awaitable[bytes]],
    *,
    job_name: str,
    model: str,
    input_file: str,
    request_count: int,
    deadline: float,
) -> bytes:
    """Prove a named read from fixture authority without interpreting its contents.

    ``fetch`` admits an exact named metadata GET for a None size, or media GET
    for a File size. It calls ``read_body`` with this same deadline before SDK
    buffering, and returns only the bounded raw bytes.
    """
    _name(job_name, "batches")
    _name(input_file, "files")
    if not isfinite(deadline):
        raise BatchWireError("Invalid Gemini Batch response admission")
    loop = asyncio.get_running_loop()
    owner = asyncio.current_task()
    assert owner is not None
    cancellation_start = owner.cancelling()

    async def get(name: str, size: int | None = None) -> bytes:
        if loop.time() >= deadline:
            raise TimeoutError
        raw = await fetch(name, size)
        if loop.time() >= deadline:
            raise TimeoutError
        return raw

    async def get_job() -> JobWire:
        return _result_job(
            await get(job_name), job_name, model, input_file, request_count
        )

    async def get_file(name: str) -> FileWire:
        return project_file(
            await get(name), expected_name=name, expected_source="GENERATED"
        )

    try:
        async with asyncio.timeout_at(deadline):
            job = await get_job()
            assert job.output_file is not None
            file = await get_file(job.output_file)
            if (
                file.source != "GENERATED"
                or file.size is None
                or file.size > MEDIA_LIMIT
            ):
                raise BatchWireError("Invalid Gemini Batch generated File binding")
            media = await get(file.name, file.size)
            if await get_file(file.name) != file:
                raise BatchWireError("Gemini Batch result File binding changed")
            if await get_job() != job:
                raise BatchWireError("Gemini Batch job binding changed")
            if loop.time() >= deadline:
                raise TimeoutError
            return media
    except TimeoutError:
        raise BatchWireError(_READ_TIMED_OUT) from None
    finally:
        # The timeout has removed its own cancellation by this point. A caller
        # cancellation still wins if an exception from cleanup masked it.
        if owner.cancelling() > cancellation_start:
            raise asyncio.CancelledError from None


def unambiguous_result_key(
    raw: bytes, *, record_limit: int = MEDIA_LIMIT
) -> str | None:
    """Read the top-level key for conflict detection, without parsing payloads."""
    if not 0 < len(raw) <= record_limit:
        return None
    text = raw.decode("utf-8", errors="surrogateescape")
    tokens = (token[0] for token in _ROW_TOKEN.finditer(text))
    if next(tokens, None) != "{":
        return None
    key = None
    closing = {"{": "}", "[": "]"}
    for name in tokens:
        if len(name) < 2 or not name.startswith('"') or next(tokens, None) != ":":
            return None
        value = next(tokens, None)
        try:
            if decode_assessment_output(name) == "key":
                if key is not None or value is None or not value.startswith('"'):
                    return None
                decoded = decode_assessment_output(value)
                if not isinstance(decoded, str):
                    return None
                key = decoded
        except ValueError:
            return None
        if value is None:
            return key
        if value in (",", ":", "}", "]", '"'):
            return None
        if value in closing:
            # Skip nested syntax, but require unambiguous container boundaries.
            stack = [closing[value]]
            for token in tokens:
                if token in closing:
                    stack.append(closing[token])
                elif token in ("}", "]"):
                    if token != stack.pop():
                        return None
                    if not stack:
                        break
                elif token == '"':
                    return None
            if stack:
                # The row ended while still nested. No later top-level key was read.
                return key
        separator = next(tokens, None)
        if separator is None or separator == "}" and next(tokens, None) is None:
            return key
        if separator != ",":
            return None
    return key


def project_result_row(
    raw: bytes, *, expected_keys: Set[str], record_limit: int = MEDIA_LIMIT
) -> tuple[str, dict[str, object]]:
    """Project one delimiter-free fixture row without assigning an outcome."""
    if (
        type(raw) is not bytes
        or not 0 < len(raw) <= record_limit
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


def _rpc_status(value: object) -> int | None:
    error = _object(value)
    code = error.get("code")
    details = error.get("details")
    if (
        set(error) - {"code", "message", "details"}
        or "code" in error
        and (type(code) is not int or not 1 <= code <= 16)
        or "message" in error
        and type(error["message"]) is not str
        or "details" in error
        and (
            type(details) is not list
            or any(type(detail) is not dict for detail in cast(list[object], details))
        )
    ):
        raise BatchWireError(_INVALID_METADATA)
    return cast(int | None, code)


def rpc_code(value: object) -> int:
    code = _rpc_status(value)
    if code is None:
        raise BatchWireError(_INVALID_METADATA)
    return code


def checked_job(
    raw: bytes,
    *,
    expected_name: str,
    expected_model: str,
    expected_input: str,
    count: int,
    acknowledgement: bool = False,
) -> tuple[JobWire, int | None]:
    body = _metadata(raw)
    original_name = body.get("name")
    projected = _project_job(
        {"name": expected_name, **body},
        expected_name=expected_name,
        expected_model=expected_model,
        expected_input=expected_input,
    )
    state, done = projected.state, projected.done
    running = state in ("BATCH_STATE_PENDING", "BATCH_STATE_RUNNING")
    succeeded = state == "BATCH_STATE_SUCCEEDED"
    failed = state in (
        "BATCH_STATE_FAILED",
        "BATCH_STATE_CANCELLED",
        "BATCH_STATE_EXPIRED",
    )
    result_name = None
    code = _rpc_status(body["error"]) if "error" in body else None
    if "response" in body:
        response = _object(body["response"])
        if {"inlinedResponses", "inlinedEmbedContentResponses"}.intersection(response):
            raise BatchWireError(_INVALID_METADATA)
        if "responsesFile" in response:
            result_name = _name(response["responsesFile"], "files")
    if (
        projected.request_count not in (None, count)
        or expected_input in (projected.output_file, result_name)
        or (
            projected.output_file is not None
            and result_name is not None
            and projected.output_file != result_name
        )
        or running
        and (done is True or projected.outcome is not None)
        or (running or failed)
        and projected.output_file is not None
        or (succeeded or failed)
        and done is False
        or succeeded
        and projected.outcome == "error"
        or failed
        and projected.outcome == "response"
    ):
        raise BatchWireError(_INVALID_METADATA)
    if (
        original_name is None
        or not acknowledgement
        and (
            projected.model is None
            or projected.input_file is None
            or projected.request_count is None
            or not (running or succeeded or failed)
            or succeeded
            and (
                done is not True or result_name is None or projected.output_file is None
            )
            or failed
            and (done is not True or code is None)
        )
    ):
        raise BatchWirePending("Gemini Batch job proof is pending")
    return projected, code


def acknowledged_resource(
    raw: bytes,
    resource: Literal["files", "batches"],
    *,
    size: int | None = None,
    digest: bytes | None = None,
) -> str:
    body = _metadata(raw)
    fields = _object(body.get("file", {})) if resource == "files" else body
    name = _name(fields["name"], resource) if "name" in fields else None
    if resource == "files":
        candidate_name = name or "files/unknown"
        file = _project_file(
            {"name": candidate_name, **fields}, candidate_name, "UPLOADED", None
        )
        if size is not None and file.size not in (None, size):
            raise BatchWireError(_INVALID_METADATA)
        if digest is not None and "sha256Hash" in fields:
            _require_digest(fields["sha256Hash"], digest)
    if name is None:
        raise BatchWirePending("Gemini Batch acknowledgement is pending")
    return name


def checked_file(
    raw: bytes,
    *,
    name: str,
    source: Literal["UPLOADED", "GENERATED"],
    size: int | None = None,
    digest: bytes | None = None,
) -> FileWire:
    body = _metadata(raw)
    projected = _project_file({"name": name, **body}, name, source, None)
    if digest is not None and "sha256Hash" in body:
        _require_digest(body["sha256Hash"], digest)
    if projected.size is not None and (
        size is not None
        and projected.size != size
        or source == "GENERATED"
        and projected.size > MEDIA_LIMIT
    ):
        raise BatchWireError("Gemini Batch File size differs from admission")
    if (
        "name" not in body
        or projected.source != source
        or projected.size is None
        or digest is not None
        and "sha256Hash" not in body
    ):
        raise BatchWirePending("Gemini Batch File proof is pending")
    return FileWire(
        projected.name,
        projected.source,
        projected.size,
        True if digest is not None else None,
    )


def checked_generated_file(
    raw: bytes, name: str, *, max_source_bytes: int = MEDIA_LIMIT
) -> FileWire:
    body = _metadata(raw)
    projected = _project_file({"name": name, **body}, name, "GENERATED", None)
    if "source" in body and projected.source != "GENERATED":
        raise BatchWireError("Gemini Batch generated File source conflicts")
    if "name" not in body or projected.source is None:
        raise BatchWirePending("Gemini Batch generated File identity is pending")
    if projected.size is not None and projected.size > max_source_bytes:
        raise BatchWireError("Gemini Batch File size exceeds the bound")
    digest = _string(body, "sha256Hash")
    if digest is not None:
        try:
            decoded = b64decode(digest, validate=True)
        except ValueError:
            raise BatchWireError("Gemini Batch File digest is invalid") from None
        if b64encode(decoded).decode("ascii") != digest:
            raise BatchWireError("Gemini Batch File digest is invalid")
        if len(decoded) == 32:
            digest = decoded.hex()
        elif re.fullmatch(rb"[0-9a-f]{64}", decoded):
            digest = decoded.decode("ascii")
        else:
            raise BatchWireError("Gemini Batch File digest is invalid")
    expires_at = None
    expiration_time = body.get("expirationTime")
    if isinstance(expiration_time, str):
        try:
            parsed = datetime.fromisoformat(expiration_time)
        except ValueError:
            pass
        else:
            if parsed.utcoffset() is not None:
                expires_at = parsed
    return FileWire(
        name,
        projected.source,
        projected.size,
        provider_sha256=digest,
        expires_at=expires_at,
    )


def response_length(response: gemini_types.Response) -> int | None:
    """Validate framing headers for an admitted success response."""
    headers = response.headers
    lengths = headers.get_list("content-length")
    encoding = headers.get_list("content-encoding")
    transfer = headers.get_list("transfer-encoding")
    media = headers.get_list("content-type")
    if (
        "content-range" in headers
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


async def _drain_close(
    response: gemini_types.Response, chunks: AsyncIterator[bytes] | None
) -> None:
    cleanup = asyncio.create_task(_close(response, chunks))
    interrupted = False
    while not cleanup.done():
        try:
            await asyncio.shield(cleanup)
        except asyncio.CancelledError:
            interrupted = True
    cleanup.result()
    if interrupted:
        raise asyncio.CancelledError


async def drain_controlled_close(
    close: Awaitable[None], cancelling: Callable[[], bool]
) -> None:
    cleanup = asyncio.ensure_future(close)
    interrupted: asyncio.CancelledError | None = None
    while not cleanup.done():
        try:
            await asyncio.shield(cleanup)
        except asyncio.CancelledError as error:
            if cancelling() and interrupted is None:
                interrupted = error
        except Exception:
            break
    try:
        cleanup.result()
    except asyncio.CancelledError:
        raise BatchWireCleanupError("Gemini Batch cleanup was interrupted") from None
    finally:
        # The request can already be pending when close starts. Propagate it
        # even when the shielded close also failed, so the owning timeout
        # context can distinguish expiry from caller cancellation.
        if interrupted is not None or cancelling():
            raise (interrupted or asyncio.CancelledError()) from None


async def close_controlled(
    response: gemini_types.Response,
    chunks: AsyncIterator[bytes] | None,
    *,
    failed: bool,
    cancelling: Callable[[], bool],
) -> None:
    try:
        await drain_controlled_close(_close(response, chunks), cancelling)
    except Exception:
        if not failed:
            raise BatchWireCleanupError(
                "Gemini Batch response cleanup failed"
            ) from None


async def read_body(
    response: gemini_types.Response,
    *,
    deadline: float,
    byte_limit: int = CONTROL_LIMIT,
    expected_size: int | None = None,
    deadline_owned_by_caller: bool = False,
    control: ControlledRead | None = None,
    consume: Callable[[bytes], None] | None = None,
    max_stream_bytes: int = GEMINI_STREAM_RESULT_FILE_BYTES,
) -> bytes:
    """Read a fixture response before passing bytes to the SDK.

    Ownership transfers only for streams that opt into the cancellation contract.
    """
    from httpx2 import AsyncByteStream

    stream = response.stream
    if not isinstance(stream, AsyncByteStream) or not isinstance(
        stream, CancellationSafeStream
    ):
        if control is not None:
            await close_controlled(
                response, None, failed=True, cancelling=control.cancelling
            )
        raise BatchWireError("Invalid Gemini Batch response admission")
    chunks: AsyncIterator[bytes] | None = None
    failed = True
    try:
        if (
            response.is_stream_consumed
            or response.is_closed
            or not isfinite(deadline)
            or not 0
            < byte_limit
            <= (CONTROL_LIMIT if consume is None else max_stream_bytes)
            or (
                expected_size is not None
                and (
                    type(expected_size) is not int
                    or not 0 <= expected_size <= byte_limit
                )
            )
        ):
            raise BatchWireError("Invalid Gemini Batch response admission")
        if response.status_code != 200:
            raise BatchWireError("Invalid Gemini Batch response framing")
        length = response_length(response)
        if expected_size is not None:
            if length is not None and length != expected_size:
                raise BatchWireError(
                    "Gemini Batch Content-Length differs from File size"
                )
            length = expected_size
        if length is not None and length > byte_limit:
            raise BatchWireError("Gemini Batch response exceeds the byte limit")
        cap = byte_limit if length is None else length
        loop = asyncio.get_running_loop()
        timeout = (
            nullcontext() if deadline_owned_by_caller else asyncio.timeout_at(deadline)
        )
        async with timeout:
            # HTTPX drops empty chunks in aiter_raw. Count raw advances, including EOF.
            chunks = aiter(stream)
            body = bytearray()
            received = 0
            for _ in range(MAX_READS if control is None else control.max_reads):
                if loop.time() >= deadline:
                    raise TimeoutError
                if control is not None:
                    control.step()
                try:
                    chunk = await anext(chunks)
                except StopAsyncIteration:
                    if control is not None:
                        control.settle()
                    if loop.time() >= deadline:
                        raise TimeoutError from None
                    if length is not None and received != length:
                        raise BatchWireError(
                            "Gemini Batch response ended before its length"
                        ) from None
                    raw = bytes(body)
                    if control is not None:
                        control.eof(raw)
                    failed = False
                    return raw
                if type(chunk) is not bytes:
                    raise BatchWireError("Invalid Gemini Batch response chunk")
                if control is not None:
                    control.receive(len(chunk))
                    control.settle()
                if len(chunk) > cap - received:
                    raise BatchWireError(
                        "Gemini Batch response exceeds its admitted length"
                    )
                received += len(chunk)
                if consume is None:
                    body.extend(chunk)
                else:
                    consume(chunk)
            raise BatchWireError("Gemini Batch response exceeds the read limit")
    except BatchWireError:
        raise
    except TimeoutError:
        if control is not None:
            raise
        raise BatchWireError(_READ_TIMED_OUT) from None
    except Exception:
        if control is not None:
            raise
        raise BatchWireError("Gemini Batch response read failed") from None
    finally:
        if control is not None:
            await close_controlled(
                response, chunks, failed=failed, cancelling=control.cancelling
            )
        elif deadline_owned_by_caller:
            await _drain_close(response, chunks)
        else:
            await _close(response, chunks)
