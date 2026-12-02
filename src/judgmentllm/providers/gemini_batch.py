"""Guarded Gemini Developer Batch transport for private synthetic fixtures."""

from __future__ import annotations

import asyncio
import json
import re
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version
from typing import Any, Literal, TypeVar

from judgmentllm._gemini_batch_wire import (
    UPLOAD_SESSION_PATH,
    BatchWireCleanupError,
    BatchWireError,
    BatchWirePending,
    ControlledRead,
    acknowledged_resource,
    close_controlled,
    has_private_batch_value,
    read_body,
)
from judgmentllm.batch_models import (
    BatchOperationIntentV1,
    BatchOperationReceiptV1,
    GeminiBatchExecutionContextV1,
)
from judgmentllm.execution.native_batch import BudgetExhausted, GeminiInvocationBudget
from judgmentllm.gemini_batch_models import (
    GeminiBatchCreateReceiptV1,
    GeminiBatchHTTPV1,
    Stage,
)
from judgmentllm.gemini_transport import model_path
from judgmentllm.persistence.hashing import bytes_digest, canonical_bytes
from judgmentllm.persistence.models import IntegrityError, PersistenceError
from judgmentllm.providers.gemini import (
    _SDK_LOGGING,  # pyright: ignore[reportPrivateUsage]
    _sdk,  # pyright: ignore[reportPrivateUsage]
)
from judgmentllm.providers.gemini_batch_response import parse as parse_row
from judgmentllm.providers.protocol import ParsedResponse, ProviderResponse

FIXTURE_ORIGIN = "https://gemini-batch.invalid"
FIXTURE_KEY = "synthetic-batch-fixture"
MAX_RESPONSE_ADVANCES = 128
UPLOAD_MIME = "application/jsonl"
_SESSION = re.compile(
    re.escape(FIXTURE_ORIGIN + UPLOAD_SESSION_PATH) + r"[A-Za-z0-9_-]{1,80}"
)
_REQUEST_ID = re.compile(r"req_[A-Za-z0-9_-]{1,80}")
_FILE_NAME = re.compile(r"files/[A-Za-z0-9_-]{1,160}")
_JOB_NAME = re.compile(r"batches/[A-Za-z0-9_-]{1,160}")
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
    before: Callable[[], None] | None = None
    eof: Callable[[bytes], None] | None = None
    forwarded: bool = False
    raw: bytes | None = field(default=None, repr=False)
    session: str | None = field(default=None, repr=False)


class GeminiBatchAdapter:
    """Require an injected MockTransport even for direct construction."""

    def __init__(self, context: GeminiBatchExecutionContextV1, *, transport: object):
        from httpx2 import MockTransport

        if type(transport) is not MockTransport:
            raise ValueError("Gemini Batch requires a private synthetic transport")
        self._context = GeminiBatchExecutionContextV1.model_validate_json(
            canonical_bytes(context)
        )
        self.identity = self._context.service_id
        self._fixture = transport
        self._client: Any = None
        self._http: Any = None
        self._sync: Any = None
        self._active: _Exchange | None = None
        self._budget: GeminiInvocationBudget | None = None
        self._diagnostic: Callable[[GeminiBatchHTTPV1], str] | None = None

    def context(self) -> GeminiBatchExecutionContextV1:
        return self._context

    def bind(
        self,
        budget: GeminiInvocationBudget,
        diagnostic: Callable[[GeminiBatchHTTPV1], str],
    ) -> None:
        self._budget = budget
        self._diagnostic = diagnostic

    def _initialize(self) -> None:
        sdk, http = _sdk()
        try:
            supported = (
                sdk.__version__ == version("google-genai") == "3.5.0"
                and http.__version__ == version("httpx2") == "2.16.0"
            )
        except PackageNotFoundError:
            supported = False
        if not supported:
            raise IntegrityError("Gemini Batch fixture runtime differs from its seal")

        adapter = self

        class Guard(http.AsyncBaseTransport):
            async def handle_async_request(self, request: Any) -> Any:
                return await adapter._forward(http, request)

            async def aclose(self) -> None:
                await adapter._fixture.aclose()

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
            api_key=FIXTURE_KEY,
            vertexai=False,
            enterprise=False,
            debug_config=DebugConfig(
                client_mode=None,
                replays_directory=None,
                replay_id=None,
            ),
            http_options=sdk.types.HttpOptions(
                base_url=FIXTURE_ORIGIN,
                api_version="v1beta",
                headers={"Accept-Encoding": "identity"},
                httpx_client=self._sync,
                httpx_async_client=self._http,
                retry_options=sdk.types.HttpRetryOptions(attempts=1),
            ),
        )
        api_client = self._client._api_client
        if (
            self._client.vertexai
            or api_client._credentials is not None
            or api_client.api_key != FIXTURE_KEY
            or api_client._use_aiohttp()
        ):
            raise IntegrityError("Gemini Batch client differs from its fixture route")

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
            _SDK_LOGGING.reset(logging_scope)

    async def _forward(self, http: Any, request: Any) -> Any:
        exchange, budget, record = self._active, self._budget, self._diagnostic
        if (
            exchange is None
            or budget is None
            or record is None
            or exchange.forwarded
            or str(request.url) != exchange.url
            or request.method
            != ("POST" if exchange.stage in ("start", "finalize", "create") else "GET")
            or request.content != exchange.body
            or set(request.headers) - _HEADERS
            or request.headers.get_list("x-goog-api-key") != [FIXTURE_KEY]
            or request.headers.get_list("accept-encoding") != ["identity"]
            or any(
                request.headers.get_list(name) != [value]
                for name, value in exchange.headers.items()
            )
        ):
            raise BatchWireError("Gemini Batch fixture dispatch differs from admission")
        budget.remaining()
        if exchange.before is not None:
            exchange.before()
        budget.physical_step()
        exchange.forwarded = True

        call_id = uuid.uuid4().hex
        headers = None
        header_sha = None
        outcome: Literal[
            "observed",
            "pending",
            "integrity",
            "budget",
            "cancelled",
            "interrupted",
            "cleanup",
        ] = "interrupted"
        try:
            response = await self._fixture.handle_async_request(request)
            status = response.status_code
            request_ids = response.headers.get_list("x-request-id")
            request_id = (
                request_ids[0]
                if len(request_ids) == 1
                and _REQUEST_ID.fullmatch(request_ids[0])
                and FIXTURE_KEY not in request_ids[0]
                else None
            )
            try:
                received = GeminiBatchHTTPV1(
                    call_id=call_id,
                    stage=exchange.stage,
                    scope_id=exchange.scope_id,
                    phase="headers",
                    status=status,
                    request_id=request_id,
                )
                header_sha = record(received)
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
            except BaseException:
                await close_controlled(
                    response,
                    None,
                    failed=True,
                    cancelling=budget.cancellation_requested,
                )
                raise

            def at_eof(raw: bytes) -> None:
                if exchange.stage != "media" and has_private_batch_value(
                    raw, FIXTURE_KEY
                ):
                    raise BatchWireError("Gemini Batch control evidence is unsafe")
                if exchange.stage == "start":
                    urls = response.headers.get_list("x-goog-upload-url")
                    if not urls and not raw:
                        raise BatchWirePending("Gemini Batch upload session is pending")
                    if raw or len(urls) != 1 or not _SESSION.fullmatch(urls[0]):
                        raise BatchWireError("Gemini Batch upload session is invalid")
                    exchange.session = urls[0]
                if exchange.stage == "finalize":
                    flags = response.headers.get_list("x-goog-upload-status")
                    if not flags:
                        acknowledged_resource(
                            raw,
                            "files",
                            size=len(exchange.body),
                            digest=bytes.fromhex(bytes_digest(exchange.body)),
                        )
                        raise BatchWirePending("Gemini Batch finalize proof is pending")
                    if flags != ["final"]:
                        raise BatchWireError("Gemini Batch finalize status conflicts")
                if exchange.eof is not None:
                    exchange.eof(raw)

            exchange.raw = await read_body(
                response,
                deadline=budget.deadline,
                byte_limit=(
                    self._context.max_control_bytes
                    if exchange.stage != "media"
                    else self._context.max_source_bytes
                ),
                expected_size=exchange.size,
                deadline_owned_by_caller=True,
                control=ControlledRead(
                    budget.physical_step,
                    budget.read_ready,
                    budget.receive_bytes,
                    at_eof,
                    MAX_RESPONSE_ADVANCES,
                    budget.cancellation_requested,
                ),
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
            record(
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

    async def _exchange(
        self,
        exchange: _Exchange,
        call: Callable[[], Awaitable[object]],
    ) -> bytes:
        budget = self._budget
        if budget is None or self._active is not None:
            raise IntegrityError("Gemini Batch fixture has no owned invocation")
        logging_scope = _SDK_LOGGING.set(True)
        try:
            budget.read_ready()
            if self._client is None:
                self._initialize()
            self._active = exchange
            await budget.uncharged(call)
            if exchange.raw is None:
                raise IntegrityError("Gemini Batch SDK bypassed fixture transport")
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
        payload: bytes,
        *,
        guard: Callable[[], None],
        acknowledge: Callable[[bytes], None],
    ) -> None:
        # The SDK chunks at 8 MiB and retries internally. The fixture protocol
        # admits one exact finalize for the whole sealed input instead.
        if (
            intent.kind != "upload"
            or not 0 < len(payload) <= self._context.limits.max_input_bytes
            or intent.payload_sha256 != bytes_digest(payload)
        ):
            raise IntegrityError("Gemini Batch upload differs from its intent")
        headers = {
            "content-type": "application/json",
            "x-goog-upload-protocol": "resumable",
            "x-goog-upload-command": "start",
            "x-goog-upload-header-content-length": str(len(payload)),
            "x-goog-upload-header-content-type": UPLOAD_MIME,
        }
        start = _Exchange(
            "start",
            intent.instance_id,
            FIXTURE_ORIGIN + "/upload/v1beta/files",
            json.dumps(
                {"file": {"mimeType": UPLOAD_MIME, "sizeBytes": len(payload)}}
            ).encode(),
            headers,
            before=guard,
        )

        async def post(exchange: _Exchange) -> object:
            return await self._http.post(
                exchange.url,
                content=exchange.body,
                headers=exchange.headers | {"x-goog-api-key": FIXTURE_KEY},
            )

        await self._exchange(start, lambda: post(start))
        assert start.session is not None
        finalize = _Exchange(
            "finalize",
            intent.instance_id,
            start.session,
            payload,
            {
                "x-goog-upload-command": "upload, finalize",
                "x-goog-upload-offset": "0",
                "content-length": str(len(payload)),
            },
            before=guard,
            eof=acknowledge,
        )
        await self._exchange(finalize, lambda: post(finalize))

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
                f"{FIXTURE_ORIGIN}/v1beta/{model}:batchGenerateContent",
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
        before: Callable[[], None] | None = None,
        verify: Callable[[bytes], object] | None = None,
    ) -> bytes:
        if not (_JOB_NAME if stage == "job" else _FILE_NAME).fullmatch(name):
            raise IntegrityError("Gemini Batch read differs from its named route")
        if (stage == "media") != (size is not None):
            raise IntegrityError("Gemini Batch media requires a bound File size")
        suffix = ":download?alt=media" if stage == "media" else ""

        async def fetch() -> object:
            if stage == "job":
                return await self._client.aio.batches.get(name=name)
            if stage == "media":
                return await self._client.aio.files.download(file=name)
            return await self._client.aio.files.get(name=name)

        def eof(raw: bytes) -> None:
            if verify is not None:
                verify(raw)

        return await self._exchange(
            _Exchange(
                stage,
                scope_id,
                f"{FIXTURE_ORIGIN}/v1beta/{name}{suffix}",
                size=size,
                before=before,
                eof=eof,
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
        cls = (
            GeminiBatchCreateReceiptV1
            if intent.kind == "create"
            else BatchOperationReceiptV1
        )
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
            or FIXTURE_KEY in receipt.remote_id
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
