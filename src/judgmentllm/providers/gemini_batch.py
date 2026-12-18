"""Guarded Gemini Developer Batch control transport."""

from __future__ import annotations

import asyncio
import json
import re
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Set
from dataclasses import dataclass, field
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from typing import Any, Literal, TypeVar
from urllib.parse import unquote_to_bytes

from judgmentllm._gemini_batch_wire import (
    MEDIA_LIMIT,
    UPLOAD_SESSION_PATH,
    BatchWireCleanupError,
    BatchWireError,
    BatchWirePending,
    CancellationSafeStream,
    ControlledRead,
    acknowledged_resource,
    close_controlled,
    has_escaped_batch_value,
    has_private_batch_value,
    read_body,
)
from judgmentllm.batch_models import (
    GEMINI_DIRECT_RESULT_FILE_BYTES,
    GEMINI_STREAM_RESULT_FILE_BYTES,
    GEMINI_STREAM_RESULT_RECORD_BYTES,
    BatchOperationIntentV1,
    BatchOperationReceiptV1,
    GeminiBatchExecutionContextV1,
    GeminiStudyExecutionContextV1,
    operation_receipt_model,
    parse_gemini_execution_context,
)
from judgmentllm.execution.native_batch import BudgetExhausted, GeminiInvocationBudget
from judgmentllm.gemini_batch_models import (
    CONFIGURED_DEVELOPER_ROUTE,
    BatchRoute,
    GeminiBatchHTTPV1,
    GeminiFileVersion,
    ScreenedBatchRow,
    Stage,
)
from judgmentllm.gemini_transport import model_path
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.persistence.hashing import bytes_digest, canonical_bytes
from judgmentllm.persistence.models import IntegrityError, PersistenceError
from judgmentllm.providers.batch_protocol import BatchUpload
from judgmentllm.providers.gemini import (
    _SDK_LOGGING,  # pyright: ignore[reportPrivateUsage]
    _sdk,  # pyright: ignore[reportPrivateUsage]
    _trusted_tls_context,  # pyright: ignore[reportPrivateUsage]
)
from judgmentllm.providers.gemini_batch_response import parse as parse_row
from judgmentllm.providers.gemini_batch_response import (
    screen_row,
    screened_error_diagnostic,
)
from judgmentllm.providers.protocol import (
    ParsedResponse,
    ProviderError,
    ProviderResponse,
)

FIXTURE_ORIGIN = "https://gemini-batch.invalid"
FIXTURE_KEY = "synthetic-batch-fixture"
_DEVELOPER_ORIGIN = "https://generativelanguage.googleapis.com"
MAX_RESPONSE_ADVANCES = 128
MAX_STREAM_RESPONSE_ADVANCES = 640
UPLOAD_MIME = "application/jsonl"
_SESSION = re.compile(
    re.escape(FIXTURE_ORIGIN + UPLOAD_SESSION_PATH) + r"[A-Za-z0-9_-]{1,80}"
)
_DEVELOPER_SESSION = re.compile(
    re.escape(_DEVELOPER_ORIGIN + "/upload/v1beta/files?upload_id=")
    + r"([A-Za-z0-9_-]{16,512})(?:&upload_protocol=resumable)?"
)
_REQUEST_ID = re.compile(r"req_[A-Za-z0-9_-]{1,80}")
_FILE_NAME = re.compile(r"files/[A-Za-z0-9_-]{1,160}")
_JOB_NAME = re.compile(r"batches/[A-Za-z0-9_-]{1,160}")
_COOKIE_HEADERS = {"cookie", "cookie2", "set-cookie", "set-cookie2"}
_COOKIE_TOKEN = rb"[!#$%&'*+.^_`|~0-9A-Za-z-]+"
_COOKIE_NAME = re.compile(_COOKIE_TOKEN)
_COOKIE_VALUE = re.compile(rb"[\x21\x23-\x2b\x2d-\x3a\x3c-\x5b\x5d-\x7e]*")
_FOLDED_COOKIE = re.compile(rb",\s*" + _COOKIE_TOKEN + rb"=")
_COOKIE_LIMIT = 16_384
_FRAMING_HEADERS = (
    "content-length",
    "content-range",
    "content-type",
    "content-encoding",
    "transfer-encoding",
)
_HEADERS = frozenset(
    {
        "accept",
        "accept-encoding",
        "connection",
        "content-length",
        "content-type",
        "host",
        "user-agent",
        "x-goog-api-client",
        "x-goog-api-key",
        "x-server-timeout",
        "x-goog-upload-command",
        "x-goog-upload-header-content-length",
        "x-goog-upload-header-content-type",
        "x-goog-upload-offset",
        "x-goog-upload-protocol",
    }
)
_Projected = TypeVar("_Projected")


class _RuntimeMismatch(IntegrityError):
    """The loaded Gemini SDK or HTTP client differs from the sealed route."""


def create_body(input_file: str) -> bytes:
    return json.dumps({"batch": {"inputConfig": {"fileName": input_file}}}).encode()


@dataclass
class _Exchange:
    stage: Stage
    scope_id: str
    url: str = field(repr=False)
    body: bytes = field(default=b"", repr=False)
    headers: dict[str, str] = field(default_factory=dict[str, str])
    size: int | None = None
    provider_sha256: str | None = None
    before: Callable[[], None] | None = None
    eof: Callable[[bytes], None] | None = None
    consume: Callable[[bytes], None] | None = None
    forwarded: bool = False
    raw: bytes | None = field(default=None, repr=False)
    session: str | None = field(default=None, repr=False)
    request_stream: object | None = field(default=None, repr=False)
    upload_bytes: int | None = None
    upload_sha256: str | None = None


class GeminiBatchAdapter:
    """Direct construction continues to require a synthetic transport."""

    def __init__(
        self,
        context: GeminiBatchExecutionContextV1,
        *,
        transport: object,
        developer_wire: bool = False,
    ) -> None:
        from httpx2 import MockTransport

        if type(transport) is not MockTransport:
            raise ValueError("Gemini Batch requires a private synthetic transport")
        self._configure(
            context,
            "developer_wire_fixture" if developer_wire else "fixture",
            transport,
        )

    @classmethod
    def _developer_live(
        cls, context: GeminiBatchExecutionContextV1, *, configured: bool = False
    ) -> GeminiBatchAdapter:
        adapter = cls.__new__(cls)
        adapter._configure(
            context,
            CONFIGURED_DEVELOPER_ROUTE if configured else "developer_live",
            None,
        )
        return adapter

    def _configure(
        self, context: GeminiBatchExecutionContextV1, route: BatchRoute, transport: Any
    ) -> None:
        self._context = parse_gemini_execution_context(canonical_bytes(context))
        self.max_source_bytes: int = self._context.max_source_bytes
        self.max_record_bytes = MEDIA_LIMIT
        self.identity = self._context.service_id
        self._route: BatchRoute = route
        self._origin = _DEVELOPER_ORIGIN if route != "fixture" else FIXTURE_ORIGIN
        self._route_label = {
            "developer_live": "Developer",
            CONFIGURED_DEVELOPER_ROUTE: "Developer",
            "developer_wire_fixture": "Developer fixture",
            "fixture": "fixture",
        }[route]
        self._key: str | None = None if self.live else FIXTURE_KEY
        self._live_owner: Callable[[], None] | None = None
        self._transport = transport
        self._session_id: str | None = None
        self._cookie_values: tuple[bytes, ...] = ()
        self._client: Any = None
        self._http: Any = None
        self._sync: Any = None
        self._active: _Exchange | None = None
        self._budget: GeminiInvocationBudget | None = None
        self._diagnostic: Callable[[GeminiBatchHTTPV1], str] | None = None

    def context(self) -> GeminiBatchExecutionContextV1:
        return self._context

    @property
    def route(self) -> BatchRoute:
        return self._route

    @property
    def live(self) -> bool:
        return self._route in ("developer_live", CONFIGURED_DEVELOPER_ROUTE)

    @property
    def developer_wire(self) -> bool:
        return self._origin == _DEVELOPER_ORIGIN

    def bind(
        self,
        budget: GeminiInvocationBudget,
        diagnostic: Callable[[GeminiBatchHTTPV1], str],
        *,
        file_version: GeminiFileVersion = 1,
    ) -> None:
        if file_version > 1 and self.route not in (
            "developer_wire_fixture",
            CONFIGURED_DEVELOPER_ROUTE,
        ):
            raise IntegrityError(
                "Gemini expanded result File requires a supported Developer route"
            )
        if file_version == 3 and self.route != CONFIGURED_DEVELOPER_ROUTE:
            raise IntegrityError(
                "Gemini streamed File requires the configured Developer route"
            )
        self.max_source_bytes = {
            1: self._context.max_source_bytes,
            2: GEMINI_DIRECT_RESULT_FILE_BYTES,
            3: GEMINI_STREAM_RESULT_FILE_BYTES,
        }[file_version]
        self.max_record_bytes = (
            GEMINI_STREAM_RESULT_RECORD_BYTES if file_version == 3 else MEDIA_LIMIT
        )
        if isinstance(self._context, GeminiStudyExecutionContextV1):
            self.max_source_bytes = self._context.max_source_bytes
            self.max_record_bytes = self._context.limits.max_record_bytes
        self._budget = budget
        self._diagnostic = diagnostic

    def _bind_live_key(self, key: str, check_owner: Callable[[], None]) -> None:
        if not self.live or self._key is not None or self._transport is not None:
            raise IntegrityError("Gemini Batch cannot attach a key to this transport")
        check_owner()
        self._live_owner = check_owner
        self._key = key

    def _dispatch_key(self) -> str:
        if self.live:
            if self._live_owner is None:
                raise IntegrityError("Gemini Batch has no owned credential binding")
            self._live_owner()
        if self._key is None:
            raise IntegrityError("Gemini Batch credential is unavailable")
        return self._key

    def screen_member(
        self,
        raw: bytes,
        keys: Set[str],
        *,
        replay: bool = False,
        native_comparative: bool = False,
        committed_rows: Mapping[str, str] | None = None,
    ) -> ScreenedBatchRow:
        return screen_row(
            raw,
            keys,
            credential=self._dispatch_key(),
            replay=replay,
            live=self.live,
            native_comparative=native_comparative,
            committed_rows=committed_rows,
            record_limit=self.max_record_bytes,
        )

    def member_diagnostic(self, raw: bytes, key: str) -> bytes | None:
        return screened_error_diagnostic(raw, key, credential=self._dispatch_key())

    def _prepare_upload(self) -> None:
        """Initialize the local client before registering an upload intent."""
        logging_scope = _SDK_LOGGING.set(True)
        try:
            self._initialize()
        except (
            AttributeError,
            ImportError,
            ProviderError,
            TypeError,
            _RuntimeMismatch,
        ):
            raise LifecycleError(
                "unsupported_capability",
                "Gemini Batch requires compatible google-genai 3.5.0 and httpx2 2.16.0. "
                + (
                    "Install the reviewed Gemini Batch SDK and HTTP versions."
                    if self.route == CONFIGURED_DEVELOPER_ROUTE
                    else "Install the reviewed wheel with the gemini-batch-keyring extra."
                ),
            ) from None
        finally:
            _SDK_LOGGING.reset(logging_scope)
        self._dispatch_key()

    def _initialize(self) -> None:
        key = self._dispatch_key()
        sdk, http = _sdk()
        try:
            supported = (
                sdk.__version__ == version("google-genai") == "3.5.0"
                and http.__version__ == version("httpx2") == "2.16.0"
            )
        except PackageNotFoundError:
            supported = False
        if not supported:
            raise _RuntimeMismatch(
                f"Gemini Batch {self._route_label} runtime differs from its seal"
            )

        adapter = self
        tls = _trusted_tls_context()
        if self.live:
            self._transport = http.AsyncHTTPTransport(
                trust_env=False, retries=0, verify=tls
            )
        delegate = self._transport
        if delegate is None:
            raise IntegrityError("Gemini Batch has no admitted HTTP transport")

        class Guard(http.AsyncBaseTransport):
            async def handle_async_request(self, request: Any) -> Any:
                return await adapter._forward(http, request)

            async def aclose(self) -> None:
                await delegate.aclose()

        def deny_sync(_request: object) -> Any:
            raise IntegrityError("Gemini Batch synchronous transport is unavailable")

        self._http = http.AsyncClient(
            transport=Guard(),
            trust_env=False,
            follow_redirects=False,
            headers={"Accept-Encoding": "identity"},
        )
        self._sync = http.Client(
            transport=http.MockTransport(deny_sync),
            trust_env=False,
            follow_redirects=False,
        )
        from google.genai.client import DebugConfig

        self._client = sdk.Client(
            api_key=key,
            vertexai=False,
            enterprise=False,
            debug_config=DebugConfig(
                client_mode=None,
                replays_directory=None,
                replay_id=None,
            ),
            http_options=sdk.types.HttpOptions(
                base_url=self._origin,
                api_version="v1beta",
                headers={"Accept-Encoding": "identity"},
                httpx_client=self._sync,
                httpx_async_client=self._http,
                client_args={"verify": tls, "trust_env": False},
                async_client_args={"verify": tls, "ssl": tls, "trust_env": False},
                retry_options=sdk.types.HttpRetryOptions(attempts=1),
            ),
        )
        api_client = self._client._api_client
        if (
            self._client.vertexai
            or api_client._credentials is not None
            or api_client.api_key != key
            or api_client._use_aiohttp()
        ):
            raise _RuntimeMismatch(
                f"Gemini Batch client differs from its {self._route_label} route"
            )

    def _unsafe(self, raw: bytes, *, include_key: bool = True) -> bool:
        return has_private_batch_value(
            raw,
            (self._key or FIXTURE_KEY) if include_key else None,
            developer=self._origin == _DEVELOPER_ORIGIN,
            session_id=self._session_id,
        ) or self._echoes_cookie(raw)

    def unsafe_live_media(self, raw: bytes) -> bool:
        return self.live and self._unsafe(raw)

    def check_stream_frame(self, raw: bytes) -> None:
        # Authentication echoes are classified by the member scanner. Other
        # transport secrets invalidate the media transfer, as on older seals.
        if self._unsafe(raw, include_key=False):
            raise BatchWireError("Gemini Batch control evidence is unsafe")

    def _echoes_cookie(self, raw: bytes) -> bool:
        return has_escaped_batch_value(raw, self._cookie_values)

    def _strip_cookies(self, headers: Any) -> None:
        fields = [
            (name.lower(), value)
            for name, value in headers.raw
            if name.lower().decode("ascii") in _COOKIE_HEADERS
        ]
        for name in _COOKIE_HEADERS:
            if name in headers:
                del headers[name]
        # With unclassified cookie values, this invocation cannot safely
        # continue screening later exchanges.
        if sum(len(value) for _, value in fields) > _COOKIE_LIMIT:
            raise IntegrityError("Gemini Batch response cookies exceed admission")
        private = set(self._cookie_values)
        for name, header_value in fields:
            if _FOLDED_COOKIE.search(header_value):
                raise IntegrityError("Gemini Batch response cookie is invalid")
            pairs = header_value.split(b";")
            if name.startswith(b"set-"):
                pairs = pairs[:1]
            for pair in pairs:
                key, equals, value = pair.strip().partition(b"=")
                if value.startswith(b'"') and value.endswith(b'"'):
                    value = value[1:-1]
                if (
                    not equals
                    or not _COOKIE_NAME.fullmatch(key)
                    or not _COOKIE_VALUE.fullmatch(value)
                ):
                    raise IntegrityError("Gemini Batch response cookie is invalid")
                if value:
                    private.update((value, unquote_to_bytes(value)))
        if len(private) > 64 or sum(map(len, private)) > _COOKIE_LIMIT:
            raise IntegrityError("Gemini Batch response cookies exceed admission")
        self._cookie_values = tuple(private)

    def _upload_session(self, url: str) -> bool:
        if self._origin == FIXTURE_ORIGIN:
            return _SESSION.fullmatch(url) is not None
        match = _DEVELOPER_SESSION.fullmatch(url)
        if match is None or self._dispatch_key() in url:
            return False
        self._session_id = match[1]
        return True

    @staticmethod
    def _admit_socket_stream(http: Any, response: Any) -> None:
        from httpx2._transports.default import AsyncResponseStream

        stream = response.stream
        if type(stream) is AsyncResponseStream:
            # The pinned HTTPX stream delegates cancellable socket reads and close.
            class SocketStream(http.AsyncByteStream, CancellationSafeStream):
                def __aiter__(self) -> Any:
                    return aiter(stream)

                async def aclose(self) -> None:
                    await stream.aclose()

            response.stream = SocketStream()

    async def aclose(self) -> None:
        logging_scope = _SDK_LOGGING.set(True)
        try:
            try:
                if self._client is not None:
                    try:
                        await self._client.aio.aclose()
                    finally:
                        self._client.close()
            finally:
                try:
                    if self._http is not None:
                        await self._http.aclose()
                finally:
                    if self._sync is not None:
                        self._sync.close()
        finally:
            if self.live:
                self._key = self._live_owner = None
                self._client = self._http = self._sync = self._transport = None
            _SDK_LOGGING.reset(logging_scope)

    async def _forward(self, http: Any, request: Any) -> Any:
        key = self._dispatch_key()
        exchange, budget, record = self._active, self._budget, self._diagnostic
        delegate = self._transport
        if (
            exchange is None
            or budget is None
            or record is None
            or delegate is None
            or exchange.forwarded
            or str(request.url) != exchange.url
            or request.method
            != ("POST" if exchange.stage in ("start", "finalize", "create") else "GET")
            or (
                request.content != exchange.body
                if exchange.request_stream is None
                else request.stream is not exchange.request_stream
                or "transfer-encoding" in request.headers
            )
            or set(request.headers) - _HEADERS
            or request.headers.get_list("host") != [http.URL(self._origin).host]
            or request.headers.get_list("x-goog-api-key") != [key]
            or request.headers.get_list("accept-encoding") != ["identity"]
            or any(
                request.headers.get_list(name) != [value]
                for name, value in exchange.headers.items()
            )
        ):
            raise BatchWireError(
                f"Gemini Batch {self._route_label} dispatch differs from admission"
            )
        budget.remaining()
        if exchange.before is not None:
            exchange.before()
        budget.physical_step()
        exchange.forwarded = True

        call_id = uuid.uuid4().hex
        headers = None
        header_sha = None
        deferred_headers = None
        outcome: Literal[
            "observed",
            "pending",
            "integrity",
            "budget",
            "cancelled",
            "interrupted",
            "cleanup",
        ] = "interrupted"

        def write_diagnostic(value: GeminiBatchHTTPV1) -> str:
            try:
                return record(value)
            except Exception:
                raise BatchWireError(
                    "Gemini Batch HTTP diagnostic write failed"
                ) from None

        try:
            response = await delegate.handle_async_request(request)
            if self._origin == _DEVELOPER_ORIGIN:
                self._admit_socket_stream(http, response)
            status = response.status_code
            try:
                self._strip_cookies(response.headers)
                request_ids = response.headers.get_list("x-request-id")
                session_urls = response.headers.get_list("x-goog-upload-url")
                request_id = (
                    request_ids[0]
                    if len(request_ids) == 1
                    and _REQUEST_ID.fullmatch(request_ids[0])
                    and not self._unsafe(request_ids[0].encode())
                    and not any(request_ids[0] in url for url in session_urls)
                    else None
                )
                received = GeminiBatchHTTPV1(
                    call_id=call_id,
                    stage=exchange.stage,
                    scope_id=exchange.scope_id,
                    phase="headers",
                    status=status,
                    request_id=request_id,
                )
                if status == 200 and exchange.stage in ("create", "finalize"):
                    # The acknowledgment at EOF can establish a provider mutation
                    # even when publishing its HTTP diagnostics fails.
                    deferred_headers = received
                else:
                    header_sha = write_diagnostic(received)
                    headers = received
                # The pinned response accessor only returns already buffered
                # bytes. It never advances the transport iterator.
                buffered = 0
                if response.is_stream_consumed:
                    try:
                        buffered = len(response.content)
                    except http.ResponseNotRead:
                        pass
                if buffered:
                    budget.receive_bytes(buffered)
                    if buffered > self._context.max_control_bytes:
                        raise BatchWireError(
                            "Gemini Batch buffered response exceeds its limit"
                        )
                budget.read_ready()
                if status != 200:
                    if status in (206, 416):
                        raise BatchWireError("Gemini Batch response is partial")
                    if status < 400:
                        raise BatchWireError(
                            "Gemini Batch response status is unexpected"
                        )
                    if (
                        request.method == "POST"
                        or status in (404, 408, 410, 429)
                        or status >= 500
                    ):
                        raise BatchWirePending("Gemini Batch response is pending")
                    raise BatchWireError("Gemini Batch request was rejected")
                if self._cookie_values and any(
                    self._echoes_cookie(value.encode())
                    for name in _FRAMING_HEADERS
                    for value in response.headers.get_list(name)
                ):
                    raise BatchWireError("Gemini Batch response framing is unsafe")
                if exchange.consume is not None:
                    if (
                        exchange.size is None
                        and exchange.provider_sha256 is None
                        and "content-length" not in response.headers
                    ):
                        raise BatchWireError(
                            "Gemini Batch streamed File lacks a length or checksum"
                        )
                    # A delimiter cannot participate in a private match across
                    # frames. Escaping never deletes the literal JSONL LF.
                    if any(b"\n" in value for value in self._cookie_values):
                        raise BatchWireError("Gemini Batch response cookie is invalid")
                if (
                    self.developer_wire
                    and exchange.stage == "media"
                    and exchange.size is None
                    and exchange.provider_sha256 is None
                    and "content-length" not in response.headers
                    and "transfer-encoding" not in response.headers
                    and response.http_version not in ("HTTP/2", "HTTP/3")
                ):
                    raise BatchWireError(
                        "Gemini Batch media lacks verifiable response framing"
                    )
            except BaseException:
                await close_controlled(
                    response,
                    None,
                    failed=True,
                    cancelling=budget.cancellation_requested,
                )
                raise

            stream_digest = sha256() if exchange.consume is not None else None

            def consume(chunk: bytes) -> None:
                assert stream_digest is not None and exchange.consume is not None
                stream_digest.update(chunk)
                exchange.consume(chunk)

            def at_eof(raw: bytes) -> None:
                if stream_digest is not None:
                    if (
                        exchange.provider_sha256 is not None
                        and stream_digest.hexdigest() != exchange.provider_sha256
                    ):
                        raise BatchWireError(
                            "Gemini Batch media differs from the File checksum"
                        )
                    return
                if (
                    self._echoes_cookie(raw)
                    if exchange.stage == "media" and self._origin == FIXTURE_ORIGIN
                    else self._unsafe(
                        raw, include_key=not (exchange.stage == "media" and self.live)
                    )
                ):
                    raise BatchWireError("Gemini Batch control evidence is unsafe")
                if (
                    exchange.provider_sha256 is not None
                    and bytes_digest(raw) != exchange.provider_sha256
                ):
                    raise BatchWireError(
                        "Gemini Batch media differs from the File checksum"
                    )
                if exchange.stage == "start":
                    if not session_urls and not raw:
                        raise BatchWirePending("Gemini Batch upload session is pending")
                    if (
                        raw
                        or len(session_urls) != 1
                        or self._echoes_cookie(session_urls[0].encode())
                        or not self._upload_session(session_urls[0])
                    ):
                        raise BatchWireError("Gemini Batch upload session is invalid")
                    exchange.session = session_urls[0]
                if exchange.stage == "finalize":
                    flags = response.headers.get_list("x-goog-upload-status")
                    if not flags:
                        assert (
                            exchange.upload_bytes is not None and exchange.upload_sha256
                        )
                        acknowledged_resource(
                            raw,
                            "files",
                            size=exchange.upload_bytes,
                            digest=bytes.fromhex(exchange.upload_sha256),
                        )
                        raise BatchWirePending("Gemini Batch finalize proof is pending")
                    if flags != ["final"] or self._echoes_cookie(b"final"):
                        raise BatchWireError("Gemini Batch finalize status conflicts")
                if exchange.eof is not None:
                    exchange.eof(raw)

            exchange.raw = await read_body(
                response,
                deadline=budget.deadline,
                byte_limit=(
                    self._context.max_control_bytes
                    if exchange.stage != "media"
                    else self.max_source_bytes
                ),
                expected_size=exchange.size,
                deadline_owned_by_caller=True,
                max_stream_bytes=self.max_source_bytes,
                control=ControlledRead(
                    budget.physical_step,
                    budget.read_ready,
                    budget.receive_bytes,
                    at_eof,
                    MAX_RESPONSE_ADVANCES
                    if exchange.consume is None
                    else budget.options.max_io_steps
                    if isinstance(self._context, GeminiStudyExecutionContextV1)
                    else MAX_STREAM_RESPONSE_ADVANCES,
                    budget.cancellation_requested,
                ),
                consume=consume if exchange.consume is not None else None,
            )
            budget.read_ready()
            outcome = "observed"
            return http.Response(200, content=exchange.raw)
        except BatchWirePending:
            outcome = "pending"
            raise
        except BatchWireCleanupError:
            outcome = "cleanup"
            raise
        except BatchWireError:
            outcome = "integrity"
            raise
        except (BudgetExhausted, TimeoutError):
            outcome = "budget"
            raise
        except asyncio.CancelledError:
            outcome = "cancelled"
            raise
        except http.RemoteProtocolError:
            outcome = "integrity"
            raise BatchWireError(
                "Gemini Batch response framing was interrupted"
            ) from None
        except (http.TransportError, OSError):
            outcome = "pending"
            raise BatchWirePending("Gemini Batch transport proof is pending") from None
        finally:
            try:
                if deferred_headers is not None:
                    header_sha = write_diagnostic(deferred_headers)
                    headers = deferred_headers
                write_diagnostic(
                    GeminiBatchHTTPV1(
                        call_id=call_id,
                        stage=exchange.stage,
                        scope_id=exchange.scope_id,
                        phase="completion",
                        status=headers.status if headers is not None else None,
                        request_id=headers.request_id if headers is not None else None,
                        header_sha256=header_sha,
                        outcome=outcome,
                    )
                )
            except BatchWireError:
                if not budget.cancellation_requested():
                    raise

    async def _exchange(
        self,
        exchange: _Exchange,
        call: Callable[[], Awaitable[object]],
    ) -> bytes:
        budget = self._budget
        if budget is None or self._active is not None:
            raise IntegrityError(
                f"Gemini Batch {self._route_label} has no owned invocation"
            )
        logging_scope = _SDK_LOGGING.set(True)
        try:
            budget.read_ready()
            if self._client is None:
                self._initialize()
            self._active = exchange
            await budget.uncharged(call)
            if exchange.raw is None:
                raise IntegrityError(
                    f"Gemini Batch SDK bypassed {self._route_label} transport"
                )
            return exchange.raw
        except (
            BudgetExhausted,
            BatchWireError,
            IntegrityError,
            PersistenceError,
            OSError,
        ):
            raise
        except Exception:
            raise BatchWireError("Gemini Batch SDK exchange failed") from None
        finally:
            self._active = None
            _SDK_LOGGING.reset(logging_scope)

    async def upload(
        self,
        intent: BatchOperationIntentV1,
        payload: bytes | BatchUpload,
        *,
        guard: Callable[[], None],
        acknowledge: Callable[[bytes], None],
    ) -> None:
        # The SDK chunks at 8 MiB and retries internally. Admit one exact
        # finalize for the whole sealed input.
        size, digest = (
            (payload.identity.byte_length, payload.identity.sha256)
            if isinstance(payload, BatchUpload)
            else (len(payload), bytes_digest(payload))
        )
        if (
            intent.kind != "upload"
            or not 0 < size <= self._context.limits.max_input_bytes
            or intent.payload_sha256 != digest
        ):
            raise IntegrityError("Gemini Batch upload differs from its intent")
        headers = {
            "content-type": "application/json",
            "x-goog-upload-protocol": "resumable",
            "x-goog-upload-command": "start",
            "x-goog-upload-header-content-length": str(size),
            "x-goog-upload-header-content-type": UPLOAD_MIME,
        }
        start = _Exchange(
            "start",
            intent.instance_id,
            self._origin + "/upload/v1beta/files",
            json.dumps({"file": {"mimeType": UPLOAD_MIME, "sizeBytes": size}}).encode(),
            headers,
            before=guard,
        )

        async def post(exchange: _Exchange) -> object:
            return await self._http.post(
                exchange.url,
                content=exchange.body,
                headers=exchange.headers | {"x-goog-api-key": self._dispatch_key()},
            )

        await self._exchange(start, lambda: post(start))
        assert start.session is not None
        finalize = _Exchange(
            "finalize",
            intent.instance_id,
            start.session,
            payload if isinstance(payload, bytes) else b"",
            {
                "x-goog-upload-command": "upload, finalize",
                "x-goog-upload-offset": "0",
                "content-length": str(size),
            },
            before=guard,
            eof=acknowledge,
            upload_bytes=size,
            upload_sha256=digest,
        )
        if isinstance(payload, BatchUpload):
            await self._exchange(
                finalize, lambda: self._post_upload_stream(finalize, payload)
            )
        else:
            await self._exchange(finalize, lambda: post(finalize))

    async def _post_upload_stream(
        self, exchange: _Exchange, payload: BatchUpload
    ) -> object:
        budget = self._budget
        assert budget is not None
        payload.stream.seek(0)

        async def chunks() -> AsyncIterator[bytes]:
            remaining = payload.identity.byte_length
            digest = sha256()
            while remaining:
                budget.read_ready()
                chunk = payload.stream.read(min(65_536, remaining))
                if not chunk:
                    raise IntegrityError("Gemini Batch staged upload ended early")
                digest.update(chunk)
                remaining -= len(chunk)
                if not remaining and (
                    payload.stream.read(1)
                    or digest.hexdigest() != payload.identity.sha256
                ):
                    raise IntegrityError(
                        "Gemini Batch staged upload differs from its seal"
                    )
                yield chunk

        request = self._http.build_request(
            "POST",
            exchange.url,
            content=chunks(),
            headers=exchange.headers | {"x-goog-api-key": self._dispatch_key()},
        )
        exchange.request_stream = request.stream
        return await self._http.send(request)

    async def create(
        self,
        intent: BatchOperationIntentV1,
        model: str,
        input_file: str,
        *,
        guard: Callable[[], None],
        acknowledge: Callable[[bytes], None],
    ) -> None:
        body = create_body(input_file)
        if (
            intent.kind != "create"
            or model != model_path(self._context.model)
            or not _FILE_NAME.fullmatch(input_file)
            or intent.remote_id != input_file
            or intent.payload_sha256 != bytes_digest(body)
        ):
            raise IntegrityError("Gemini Batch create differs from its intent")
        await self._exchange(
            _Exchange(
                "create",
                intent.instance_id,
                f"{self._origin}/v1beta/{model}:batchGenerateContent",
                body,
                before=guard,
                eof=acknowledge,
            ),
            lambda: self._client.aio.batches.create(model=model, src=input_file),
        )

    async def read(
        self,
        stage: Literal["input", "job", "file", "media"],
        scope_id: str,
        name: str,
        *,
        size: int | None = None,
        provider_sha256: str | None = None,
        before: Callable[[], None] | None = None,
        verify: Callable[[bytes], object] | None = None,
        consume: Callable[[bytes], None] | None = None,
    ) -> bytes:
        if not (_JOB_NAME if stage == "job" else _FILE_NAME).fullmatch(name):
            raise IntegrityError("Gemini Batch read differs from its named route")
        developer_media = stage == "media" and self.developer_wire
        if not developer_media and (stage == "media") != (size is not None):
            raise IntegrityError("Gemini Batch media requires a bound File size")
        if provider_sha256 is not None and not developer_media:
            raise IntegrityError("Gemini Batch checksum requires Developer media")
        if consume is not None and (
            not developer_media
            or (
                self.max_source_bytes != GEMINI_STREAM_RESULT_FILE_BYTES
                and not isinstance(self._context, GeminiStudyExecutionContextV1)
            )
            or verify is not None
        ):
            raise IntegrityError("Gemini Batch stream differs from its sealed route")
        suffix = ":download?alt=media" if stage == "media" else ""
        prefix = "/download/v1beta/" if developer_media else "/v1beta/"
        url = f"{self._origin}{prefix}{name}{suffix}"

        async def fetch() -> object:
            if stage == "job":
                return await self._client.aio.batches.get(name=name)
            if stage == "media":
                if developer_media:
                    # The pinned SDK omits the REST download prefix.
                    return await self._http.get(
                        url, headers={"x-goog-api-key": self._dispatch_key()}
                    )
                return await self._client.aio.files.download(file=name)
            return await self._client.aio.files.get(name=name)

        def eof(raw: bytes) -> None:
            if verify is not None:
                verify(raw)

        return await self._exchange(
            _Exchange(
                stage,
                scope_id,
                url,
                size=size,
                provider_sha256=provider_sha256,
                before=before,
                eof=eof,
                consume=consume,
            ),
            fetch,
        )

    async def metadata(
        self,
        stage: Literal["input", "job", "file"],
        scope_id: str,
        name: str,
        project: Callable[[bytes], _Projected],
    ) -> _Projected:
        projected: list[_Projected] = []
        await self.read(
            stage, scope_id, name, verify=lambda raw: projected.append(project(raw))
        )
        return projected[0]

    def decode_receipt(
        self, raw: bytes, intent: BatchOperationIntentV1
    ) -> BatchOperationReceiptV1:
        cls = operation_receipt_model(self._context, intent.kind)
        receipt = cls.model_validate_json(raw)
        if (
            canonical_bytes(receipt) != raw
            or receipt.outcome != "accepted"
            or (receipt.instance_id, receipt.intent_sha256)
            != (intent.instance_id, bytes_digest(canonical_bytes(intent)))
            or intent.kind not in ("create", "upload")
            or intent.sequence != 1
            or intent.service_id != self.identity
            or receipt.remote_id is None
            or self._unsafe(receipt.remote_id.encode())
            or intent.kind == "upload"
            and not _FILE_NAME.fullmatch(receipt.remote_id)
        ):
            raise IntegrityError(
                "Gemini Batch receipt differs from its original intent"
            )
        return receipt

    def parse(
        self,
        response: ProviderResponse,
        *,
        strict_output: bool = False,
    ) -> ParsedResponse:
        return parse_row(response)
