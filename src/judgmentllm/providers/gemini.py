"""Gemini nonstreaming adapters over committed production request bytes.

The SDK is loaded only at an explicitly invoked execution boundary. Authentication
headers never enter preparation, response derivatives, or error messages.
"""

from __future__ import annotations

# pyright: reportPrivateUsage=false
import asyncio
import importlib
import logging
import ssl
import sys
import time
from collections import deque
from collections.abc import Awaitable, Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any, Literal, cast

from judgmentllm import gemini_types
from judgmentllm._auth import ExecutionApiKey, _resolve_credentials
from judgmentllm._bulk_dispatch import scoring_forward
from judgmentllm.config import RunSpecification, RunSpecV3
from judgmentllm.evidence.live_retry import LiveRejection
from judgmentllm.evidence.reasoning import ReasoningBlockMetadata
from judgmentllm.evidence.usage import (
    InvocationFailureCode,
)
from judgmentllm.google_sdk import GOOGLE_SDK_RUNTIME
from judgmentllm.output_contracts import decode_assessment_output
from judgmentllm.persistence.hashing import bytes_digest
from judgmentllm.planning import CapabilityProfile, bulk_capabilities, validate_run
from judgmentllm.preparation.session import RequestDependency
from judgmentllm.prompts import RenderedAssessmentPrompt
from judgmentllm.providers.evidence import (
    ProviderEvidence,
    ProviderObservationContext,
    ProviderReasoningBlock,
)
from judgmentllm.providers.gemini_response import (
    _encoded,
    _extract_assessment_component,
    _generate_content_output,
    _mapping,
    _parts,
    _safe_original_envelope,
    _usage,
)
from judgmentllm.providers.google_response import (
    contains_credential as _contains_credential,
)
from judgmentllm.providers.live_retry_evidence import live_rejection
from judgmentllm.providers.protocol import (
    ParsedResponse,
    PreparedRequest,
    ProviderAcknowledgment,
    ProviderError,
    ProviderIntegrityError,
    ProviderInvocationCancelled,
    ProviderResponse,
    ReconciliationEvidence,
    RetrievalUnavailable,
    SubmissionUncertain,
    TransportNotSubmitted,
)
from judgmentllm.service_tiers import (
    observe_service_tier,
    service_policy,
    terminal_rate_rejection,
    validate_service_support,
)

if TYPE_CHECKING:
    from judgmentllm.execution.gemini_cache import (
        GeminiCacheDispatchBinding,
        GeminiCacheIntent,
        GeminiCachePlan,
        GeminiCacheReceipt,
    )


@dataclass(frozen=True)
class GeminiNamedDispatch:
    binding: GeminiCacheDispatchBinding
    receipt: GeminiCacheReceipt
    suffix: str = field(repr=False)
    payload: bytes = field(repr=False)


@dataclass
class _CacheCreateInvocation:
    expected: bytes = field(repr=False)
    authorize_forward: Callable[[], Awaitable[None]] = field(repr=False)
    invoked: bool = False
    raw: bytes | None = field(default=None, repr=False)
    status: int | None = None


_CACHE_CREATE: ContextVar[_CacheCreateInvocation | None] = ContextVar(
    "judgmentllm_gemini_cache_create", default=None
)
_CACHE_BOUND: ContextVar[GeminiNamedDispatch | None] = ContextVar(
    "judgmentllm_gemini_cached_score", default=None
)


@contextmanager
def presenting_gemini_cache(binding: GeminiNamedDispatch | None) -> Generator[None]:
    token = _CACHE_BOUND.set(binding)
    try:
        yield
    finally:
        _CACHE_BOUND.reset(token)


_SDK_LOGGING: ContextVar[bool] = ContextVar(
    "judgmentllm_gemini_sensitive_call", default=False
)
_INVOKING: ContextVar[PreparedRequest | None] = ContextVar(
    "judgmentllm_gemini_request", default=None
)
_SERIALIZATION_STARTED: ContextVar[float] = ContextVar(
    "judgmentllm_gemini_serialization", default=0.0
)
_INVOCATION_STATE: ContextVar[dict[str, Any] | None] = ContextVar(
    "judgmentllm_gemini_invocation", default=None
)
_PROTOCOL = "judgmentllm-gemini-observation-v1"
_MAX_RESPONSE_BYTES = 8_388_608
_MAX_CACHE_RESPONSE_BYTES = 65_536


class GeminiConfigurationError(ProviderError):
    """Actionable fixed field names without provider or assessment text."""

    def __init__(self, fields: tuple[str, ...]) -> None:
        allowed = {
            "schema_version",
            "execution.mode",
            "execution.grouping",
            "execution.explanations",
            "execution.cache_policy",
            "execution.tier",
            "allow_ties",
            "generation",
            "generation.temperature",
            "generation.top_p",
            "generation.max_output_tokens",
            "generation.reasoning",
            "generation.reasoning.effort",
            "generation.reasoning.mode",
            "generation.temperature/top_p",
            "prompt.structured_output",
            "prompt.output_order",
        }
        selected = sorted(
            {field if field in allowed else "configuration" for field in fields}
        )
        super().__init__(
            "Unsupported or unverified Gemini settings: "
            + ", ".join(selected)
            + "; revise these settings or obtain reviewed exact-scope evidence"
        )


class GeminiReadinessError(ProviderError):
    """Fixed actionable errors before creating a run or submitting a request."""

    def __init__(
        self,
        code: Literal["missing_credentials", "missing_extra", "sdk_scope_mismatch"],
    ):
        messages = {
            "missing_credentials": "Set a valid GOOGLE_API_KEY or GEMINI_API_KEY process environment value before execution",
            "missing_extra": "Install judgmentllm[google] before Gemini execution",
            "sdk_scope_mismatch": "The installed Gemini SDK differs from the qualified transport version; use the pinned Google extra for this source or the original environment for historical runs",
        }
        super().__init__(messages[code])
        self.diagnostic_code = code


class GeminiRequestRejected(TransportNotSubmitted):
    """Authoritative HTTP rejection with only a fixed nonsensitive classification."""

    def __init__(
        self, code: InvocationFailureCode, evidence: LiveRejection | None = None
    ) -> None:
        self.live_rejection = evidence
        super().__init__(
            "Gemini rejected the request before assessment acceptance",
            diagnostic_code=code,
        )


class _ExecutionLogFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return _INVOKING.get() is None and not _SDK_LOGGING.get()


def _sdk() -> tuple[Any, Any]:
    try:
        sdk = importlib.import_module("google.genai")
        http = importlib.import_module("httpx2")
    except ImportError:
        raise ProviderError(
            "Install judgmentllm[google] to execute Gemini requests"
        ) from None
    # The SDK can log request options at DEBUG. Suppress them within our calls,
    # without changing logging for unrelated SDK users in this process.
    for name in (
        "google_genai",
        "google.genai",
        "google_genai._api_client",
        "google_genai.models",
        "google_genai.types",
        "google_genai._transformers",
        "google_genai._common",
        "google_genai._extra_utils",
        "google.auth",
        "httpx2",
        "httpcore2",
        "httpcore2.connection",
        "httpcore2.http11",
        "httpcore2.http2",
        "httpcore2.proxy",
        "httpcore2.socks",
    ):
        logger = logging.getLogger(name)
        if not any(isinstance(item, _ExecutionLogFilter) for item in logger.filters):
            logger.addFilter(_ExecutionLogFilter())
    return sdk, http


def gemini_sdk_version() -> str:
    """Read distribution metadata without constructing an SDK client."""
    try:
        return version("google-genai")
    except PackageNotFoundError:
        raise ProviderError(
            "Install judgmentllm[google] to execute Gemini requests"
        ) from None


def _trusted_tls_context() -> ssl.SSLContext:
    import certifi

    # Construct directly so ambient SSLKEYLOGFILE cannot enable key logging.
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    if sys.version_info >= (3, 13):
        tls.verify_flags |= ssl.VERIFY_X509_PARTIAL_CHAIN | ssl.VERIFY_X509_STRICT
    tls.load_verify_locations(cafile=certifi.where())
    return tls


def _protected_client(
    sdk: Any, http: Any, *, key: str, http_client: Any, timeout_ms: int = 60_000
) -> Any:
    """Fixed Developer API only; explicit key, HTTP clients and TLS roots.

    Debug/replay, Vertex/enterprise, ADC, alternate base URLs, ambient proxies,
    certificate paths, aiohttp and HTTP backend choices cannot redirect our I/O.
    Both injected HTTP clients remain owned here; the SDK does not close them.
    """
    from google.genai.client import DebugConfig

    def deny_sync(request: Any) -> Any:
        raise ProviderIntegrityError("Gemini synchronous I/O is unavailable")

    sync_client = http.Client(
        transport=http.MockTransport(deny_sync), trust_env=False, follow_redirects=False
    )
    tls = _trusted_tls_context()
    try:
        client = sdk.Client(
            api_key=key,
            enterprise=False,
            vertexai=False,
            debug_config=DebugConfig(
                client_mode=None, replays_directory=None, replay_id=None
            ),
            http_options=sdk.types.HttpOptions(
                base_url="https://generativelanguage.googleapis.com/",
                api_version="v1beta",
                headers={"User-Agent": "JudgmentLLM/Gemini"},
                timeout=timeout_ms,
                httpx_client=sync_client,
                httpx_async_client=http_client,
                client_args={"verify": tls, "trust_env": False},
                async_client_args={"verify": tls, "ssl": tls, "trust_env": False},
                retry_options=sdk.types.HttpRetryOptions(attempts=1),
            ),
        )
        if (
            client.vertexai
            or client._api_client._credentials is not None
            or client._api_client.api_key != key
            or client._api_client._use_aiohttp()
        ):
            raise ProviderIntegrityError("Gemini authentication source differs")
        client._judgmentllm_sync_client = sync_client
        client._judgmentllm_http_client = http_client
        return client
    except Exception:
        sync_client.close()
        raise ProviderIntegrityError("Gemini client initialization failed") from None


async def _close_client(client: Any) -> None:
    try:
        await client.aio.aclose()
    finally:
        try:
            await client._judgmentllm_http_client.aclose()
        finally:
            client._judgmentllm_sync_client.close()
            client.close()


def _named_wire(prepared: PreparedRequest) -> bytes:
    cached = _CACHE_BOUND.get()
    if (
        not isinstance(prepared, gemini_types.PreparedRequestV6)
        or cached is None
        or cached.binding.dispatch_sha256
        != bytes_digest(prepared.transport_commitment.identity.submission_id.encode())
        or cached.binding.original_payload_sha256 != prepared.payload_sha256
        or cached.binding.final_payload_sha256 != bytes_digest(cached.payload)
    ):
        raise ProviderIntegrityError(
            "Gemini cache dispatch binding differs from the original request."
        )
    return cached.payload


def _sdk_arguments(sdk: Any, prepared: Any) -> dict[str, Any]:
    """Typed SDK inputs regenerated solely from endpoint-owned sealed fields."""
    values: dict[str, Any] = {
        "candidate_count": 1,
        "automatic_continuation": False,
        "automatic_function_calling": sdk.types.AutomaticFunctionCallingConfig(
            disable=True
        ),
        "should_return_http_response": True,
    }
    service = prepared.output_commitment.service_policy
    if service is not None:
        values["service_tier"] = service.wire_tier
        values["http_options"] = sdk.types.HttpOptions(
            timeout=service.read_timeout_seconds * 1000,
            headers={"X-Server-Timeout": str(service.server_timeout_hint_seconds)}
            if service.server_timeout_hint_seconds is not None
            else None,
        )
    if prepared.generation is not None:
        values.update(
            prepared.generation.model_dump(
                mode="json", exclude_none=True, exclude={"reasoning"}
            )
        )
    from judgmentllm.providers.reasoning import wire_controls

    controls = wire_controls(
        prepared.generation, prepared.output_commitment.reasoning_policy
    )
    if controls:
        values["thinking_config"] = sdk.types.ThinkingConfig(
            **controls["thinking_config"]
        )
    fragment = prepared.output_commitment.sdk_config_fragment_text
    if fragment is not None:
        config = _mapping(decode_assessment_output(fragment))
        if "response_schema" in config:
            config["response_schema"] = sdk.types.Schema.model_validate(
                config["response_schema"]
            )
        values.update(config)
    cached = _CACHE_BOUND.get()
    text = prepared.rendered_text
    if cached is not None:
        text = cached.suffix
        values["cached_content"] = cached.receipt.remote_id
    return {
        "model": prepared.model,
        "contents": [sdk.types.Content(role="user", parts=[sdk.types.Part(text=text)])],
        "config": sdk.types.GenerateContentConfig(**values),
    }


def _response_parts(body: dict[str, Any]) -> list[object]:
    return _parts(body)[1]


def _invalid_api_key(raw: bytes | None) -> bool:
    """Recognize Google's documented HTTP-400 credential code, never its prose."""
    if raw is None:
        return False
    try:
        error = _mapping(_mapping(decode_assessment_output(raw)).get("error"))
    except (ValueError, TypeError, RecursionError):
        return False
    details = error.get("details")
    if (
        type(error.get("code")) is not int
        or error["code"] != 400
        or error.get("status") != "INVALID_ARGUMENT"
        or not isinstance(details, list)
    ):
        return False
    for value in cast(list[object], details):
        if not isinstance(value, dict):
            continue
        detail = _mapping(cast(object, value))
        if (
            detail.get("@type") == "type.googleapis.com/google.rpc.ErrorInfo"
            and detail.get("reason") == "API_KEY_INVALID"
            and detail.get("domain") == "googleapis.com"
        ):
            return True
    return False


class GeminiAdapter:
    """One endpoint/model scoped async client; storage and SDK retries disabled.

    ``http_transport`` is an injected HTTP transport for deterministic SDK tests,
    never a configurable base URL or arbitrary request-body escape hatch.
    """

    def __init__(
        self,
        endpoint: str,
        model: str,
        *,
        context: gemini_types.GeminiProductionContext | None = None,
        concurrency: int = 4,
        http_transport: object | None = None,
        submission_guard: Callable[[PreparedRequest], None] | None = None,
    ) -> None:
        if endpoint != "models.generate_content" or concurrency < 1:
            raise ProviderError("Unsupported Gemini endpoint or execution concurrency")
        if context is None:
            from judgmentllm.gemini_transport import production_context_for_identity

            context = production_context_for_identity("gemini", endpoint, model)
        self.endpoint = endpoint
        self.model = model
        self.transport_context = context
        if (context.scope.provider, context.scope.endpoint, context.scope.model) != (
            "gemini",
            endpoint,
            model,
        ):
            raise ProviderIntegrityError(
                "Gemini adapter context differs from requested scope"
            )
        self._concurrency = concurrency
        self._http_transport = http_transport
        self._submission_guard = submission_guard
        self._client: Any = None
        self.original_live_credential = ExecutionApiKey()
        self._responses: dict[str, tuple[str, bytes, ProviderResponse]] = {}
        self._invoked: deque[str] = deque(maxlen=2 * concurrency)
        self.actual_call_count = 0
        self.serialization_seconds = 0.0

    @staticmethod
    def capabilities_for(
        provider: str,
        endpoint: str,
        model: str,
        *,
        mechanism: str | None = None,
        sdk_version: str = GOOGLE_SDK_RUNTIME,
    ) -> CapabilityProfile:
        if (provider, endpoint) != ("gemini", "models.generate_content"):
            raise ProviderError("Unsupported Gemini provider endpoint")
        # Live describes implemented local orchestration. Model assessment
        # behavior remains unknown without reviewed exact-scope evidence.
        from judgmentllm.gemini_registry import (
            _profile_for,
            production_generation_capabilities,
        )
        from judgmentllm.gemini_transport import production_context_for_identity
        from judgmentllm.native_selection import NativeFeature

        scope = production_context_for_identity(provider, endpoint, model).scope
        reviewed = _profile_for(scope, mechanism, sdk_version=sdk_version)

        def support(features: tuple[NativeFeature, ...]) -> bool | None:
            if reviewed is None:
                return None
            if all(feature in reviewed.supported_features for feature in features):
                return True
            if all(feature in reviewed.unsupported_features for feature in features):
                return False
            return None

        return CapabilityProfile(
            # The generic explanations flag covers every layout and task kind;
            # one qualified example cannot authorize all of them.
            explanations=support(
                (
                    "rubric_explanations_together",
                    "rubric_scores_first",
                    "rubric_explanations_first",
                    "pairwise_explanations",
                )
            ),
            grouped=support(("rubric_grouped",)),
            ties=support(("pairwise_ties",)),
            modes=("live",),
            generation=production_generation_capabilities(scope),
        )

    def capabilities(self, spec: RunSpecification) -> CapabilityProfile:
        if self.transport_context.kind == "gemini-study-candidate-v1":
            from judgmentllm.study.admission import guarded_capabilities

            return guarded_capabilities(
                self._submission_guard, self.transport_context, spec
            )

        from judgmentllm.native_capabilities import documented_native_rubric
        from judgmentllm.providers.reasoning import generation_capabilities

        profile = self.capabilities_for(
            spec.provider,
            spec.endpoint,
            spec.model,
            mechanism=getattr(spec.prompt, "native_mechanism", None),
            sdk_version=self.transport_context.required_sdk_version,
        )
        if (
            isinstance(spec, RunSpecV3)
            and self.transport_context.kind == "gemini-production-v1"
            and documented_native_rubric(spec, self.transport_context.capability_scope)
        ):
            profile = profile.model_copy(
                update={
                    "grouped": profile.grouped is not False,
                    "explanations": profile.explanations is not False,
                }
            )
        return bulk_capabilities(spec, profile).model_copy(
            update={
                "generation": generation_capabilities(
                    spec,
                    self.transport_context.scope,
                    profile.generation,
                    ordinary=self.transport_context.kind == "gemini-production-v1",
                )
            }
        )

    def validate(self, spec: RunSpecification) -> None:
        if (spec.provider, spec.endpoint, spec.model) != (
            "gemini",
            self.endpoint,
            self.model,
        ):
            raise ProviderIntegrityError("Gemini adapter configuration scope differs")
        if spec.schema_version != 3 or spec.execution.mode not in ("live", "bulk_live"):
            raise GeminiConfigurationError(("schema_version", "execution.mode"))
        from judgmentllm.gemini_transport import _request_policy

        try:
            _request_policy(spec)
        except ValueError:
            raise GeminiConfigurationError(
                ("execution.cache_policy", "execution.tier")
            ) from None
        report = validate_run(spec, capabilities=self.capabilities(spec))
        if not report.valid:
            raise GeminiConfigurationError(
                tuple(
                    issue.field for issue in report.issues if issue.severity == "error"
                )
            )
        concurrency = spec.execution.concurrency
        if self._client is not None and concurrency != self._concurrency:
            raise ProviderIntegrityError(
                "Gemini client concurrency differs from the sealed run"
            )
        if self._client is None and concurrency != self._concurrency:
            self._concurrency = concurrency
            self._invoked = deque(self._invoked, maxlen=2 * concurrency)

    def validate_new_run(self, spec: RunSpecification) -> None:
        """Check new tier entitlement without changing sealed historical validation."""
        self.validate(spec)
        assert spec.schema_version == 3
        from judgmentllm.gemini_transport import _reviewed_profile

        reviewed = _reviewed_profile(
            self.transport_context, spec.prompt.native_mechanism
        )
        try:
            validate_service_support(
                service_policy(spec),
                () if reviewed is None else reviewed.service_scopes,
                strict=spec.strict_capabilities,
                qualification="qualification" in self.transport_context.kind
                or self.transport_context.kind == "gemini-study-candidate-v1",
            )
        except ValueError:
            raise GeminiConfigurationError(("execution.tier",)) from None

    def prepare(
        self,
        spec: RunSpecification,
        dependency: RequestDependency,
        rendered: RenderedAssessmentPrompt,
    ) -> PreparedRequest:
        raise ProviderIntegrityError(
            "Production preparation requires its durable physical attempt identity"
        )

    def validate_credentials(self) -> None:
        """Explicit execution preflight; never used by offline validation/preview."""
        self._check_authority()
        try:
            _resolve_credentials("gemini")
        except ValueError:
            raise GeminiReadinessError("missing_credentials") from None
        try:
            installed = gemini_sdk_version()
        except ProviderError:
            raise GeminiReadinessError("missing_extra") from None
        if installed != self.transport_context.required_sdk_version:
            raise GeminiReadinessError("sdk_scope_mismatch")

    def _check_authority(
        self, prepared: gemini_types.PreparedRequestV6 | None = None
    ) -> None:
        if self.transport_context.kind == "gemini-study-candidate-v1":
            from judgmentllm.study.admission import guarded_authority

            guarded_authority(self._submission_guard, self.transport_context)
            return

        if self.transport_context.kind == "gemini-qualification-candidate-v1":
            from judgmentllm.gemini_qualification_execution import (
                _QualificationSubmissionGuard,
            )

            if type(self._submission_guard) is not _QualificationSubmissionGuard:
                raise ProviderIntegrityError(
                    "Offline qualification candidates cannot execute without the dedicated Gemini executor authority"
                )
            cast(Any, self._submission_guard).verify_context(self.transport_context)
        elif (
            self.transport_context.kind != "gemini-production-v1"
            or self._submission_guard is not None
        ):
            raise ProviderIntegrityError(
                "Gemini production execution cannot use qualification authority"
            )
        elif (
            prepared is not None
            and prepared.output_commitment.selection.mechanism != "text"
        ):
            from judgmentllm.gemini_transport import (
                _authority_sha256,
                _reviewed_profile,
                _support,
            )
            from judgmentllm.native_capabilities import native_capability_sha256
            from judgmentllm.native_selection import _features

            output = prepared.output_commitment
            selection = output.selection
            features = _features(output.contract)
            if selection.authority_kind == "documented":
                authority = native_capability_sha256(
                    self.transport_context.capability_scope,
                    output.contract,
                    selection.mechanism,
                    output.service_policy,
                    prepared.generation,
                )
                if (
                    authority is None
                    or selection.authority_sha256 != authority
                    or selection.features != features
                    or selection.policy != "native"
                    or output.request_policy.cache not in {"off", "named_explicit"}
                    or _reviewed_profile(self.transport_context, selection.mechanism)
                    is not None
                ):
                    raise ProviderIntegrityError(
                        "Gemini documented native scope differs"
                    )
                return

            if (
                selection.features != features
                or selection.authority_kind != "reviewed"
                or selection.native_support != "supported"
                or selection.authority_sha256
                != _authority_sha256(self.transport_context)
                or _support(
                    self.transport_context,
                    features,
                    selection.mechanism,
                    output.service_policy,
                    prepared.generation,
                )
                != "supported"
            ):
                raise ProviderIntegrityError(
                    "Gemini native execution requires independent reviewed qualification"
                )

    async def _execution_client(self) -> Any:
        self._check_authority()
        if self._client is not None:
            return self._client
        sdk, http = _sdk()
        try:
            key = self.original_live_credential.for_client("gemini")
        except ValueError:
            raise TransportNotSubmitted(
                "Configure a valid GOOGLE_API_KEY or GEMINI_API_KEY environment source"
            ) from None
        adapter = self
        from judgmentllm.gemini_transport import model_path

        underlying: Any = self._http_transport or http.AsyncHTTPTransport(
            retries=0,
            trust_env=False,
            limits=http.Limits(
                max_connections=self._concurrency,
                max_keepalive_connections=self._concurrency,
            ),
        )

        class CommittedHTTPTransport(http.AsyncBaseTransport):
            async def handle_async_request(self, request: Any) -> Any:
                creating = _CACHE_CREATE.get()
                if creating is not None:
                    if (
                        creating.invoked
                        or request.method != "POST"
                        or request.headers.get("x-goog-api-key") != key
                        or request.url
                        != http.URL(
                            "https://generativelanguage.googleapis.com/v1beta/cachedContents"
                        )
                        or request.content != creating.expected
                    ):
                        raise ProviderIntegrityError(
                            "Gemini cache create differs from its checked intent."
                        )
                    await creating.authorize_forward()
                    creating.invoked = True
                    response = await underlying.handle_async_request(request)
                    creating.status = response.status_code
                    body = bytearray()
                    try:
                        async for chunk in response.aiter_bytes():
                            if len(body) + len(chunk) > _MAX_CACHE_RESPONSE_BYTES:
                                raise SubmissionUncertain(
                                    "Gemini cache acknowledgment exceeds its retention bound",
                                    invoked=True,
                                )
                            body.extend(chunk)
                    finally:
                        await response.aclose()
                    raw = bytes(body)
                    if _contains_credential(raw, key):
                        raise SubmissionUncertain(
                            "Gemini cache acknowledgment cannot be retained safely",
                            invoked=True,
                        )
                    creating.raw = raw
                    return http.Response(
                        response.status_code, content=raw, request=request
                    )
                prepared = _INVOKING.get()
                started = _SERIALIZATION_STARTED.get()
                state = _INVOCATION_STATE.get()
                service = (
                    prepared.output_commitment.service_policy
                    if isinstance(prepared, gemini_types.PreparedRequestV6)
                    else None
                )
                checks = {
                    "credential": request.headers.get("x-goog-api-key") == key,
                    "prepared_request": prepared is not None,
                    "method": request.method == "POST",
                    "endpoint": request.url
                    == http.URL(
                        "https://generativelanguage.googleapis.com/v1beta/"
                        + model_path(adapter.model)
                        + ":generateContent"
                    ),
                    "headers": not (
                        set(request.headers)
                        - {
                            "host",
                            "accept",
                            "accept-encoding",
                            "connection",
                            "content-type",
                            "user-agent",
                            "x-goog-api-key",
                            "x-goog-api-client",
                            "content-length",
                            "x-server-timeout",
                        }
                    ),
                    "single_attempt": state is not None and not state.get("invoked"),
                    "server_timeout_hint": service is None
                    or request.headers.get("x-server-timeout")
                    == str(
                        service.server_timeout_hint_seconds
                        or service.read_timeout_seconds
                    ),
                    "body": prepared is not None
                    and request.content
                    == (
                        prepared.payload
                        if _CACHE_BOUND.get() is None
                        else _named_wire(prepared)
                    ),
                }
                if not all(checks.values()):
                    raise ProviderIntegrityError(
                        "Gemini SDK request violates sealed transport: "
                        + ", ".join(name for name, valid in checks.items() if not valid)
                    )
                cached = _CACHE_BOUND.get()
                if (
                    cached is not None
                    and isinstance(prepared, gemini_types.PreparedRequestV6)
                    and cached.receipt.expires_at
                    <= time.time()
                    + prepared.output_commitment.request_policy.operation_deadline_seconds
                ):
                    raise TransportNotSubmitted(
                        "The Gemini cache may expire during this request. No request was sent."
                    )
                assert (
                    isinstance(prepared, gemini_types.PreparedRequestV6)
                    and state is not None
                )
                # The SDK supplies a scalar timeout per request, overriding the
                # client's finer defaults. Enforce the sealed adapter policy at
                # the final transport boundary; these are local I/O settings.
                request.extensions["timeout"] = {
                    "connect": 10.0,
                    "write": 10.0,
                    "pool": 10.0,
                    "read": float(
                        prepared.output_commitment.request_policy.read_timeout_seconds
                    ),
                }
                adapter.serialization_seconds += time.perf_counter() - started
                adapter._check_authority(prepared)
                if adapter._submission_guard is not None:
                    adapter._submission_guard(prepared)
                with scoring_forward(
                    prepared, prepared.transport_commitment.identity.submission_id
                ):
                    state["invoked"] = True
                    adapter.actual_call_count += 1
                    response = await underlying.handle_async_request(request)
                    body = bytearray()
                    try:
                        async for chunk in response.aiter_bytes():
                            if len(body) + len(chunk) > _MAX_RESPONSE_BYTES:
                                raise SubmissionUncertain(
                                    "Gemini response exceeds the bounded retention limit",
                                    invoked=True,
                                )
                            body.extend(chunk)
                    finally:
                        await response.aclose()
                    if _contains_credential(bytes(body), key):
                        raise SubmissionUncertain(
                            "Gemini response cannot be retained safely", invoked=True
                        )
                    state["raw"] = bytes(body)
                    state["live_rejection"] = live_rejection(
                        "models.generate_content",
                        response.status_code,
                        bytes(body),
                        response.headers,
                    )
                    state["served_tier"] = response.headers.get("x-gemini-service-tier")
                    headers = {
                        key: value
                        for key, value in response.headers.items()
                        if key.lower() not in {"content-encoding", "content-length"}
                    }
                    return http.Response(
                        response.status_code,
                        content=bytes(body),
                        headers=headers,
                        request=request,
                    )

            async def aclose(self) -> None:
                await underlying.aclose()

        client = http.AsyncClient(
            transport=CommittedHTTPTransport(),
            timeout=http.Timeout(60.0, connect=10.0, write=10.0, pool=10.0),
            follow_redirects=False,
            trust_env=False,
        )
        try:
            self._client = _protected_client(sdk, http, key=key, http_client=client)
        except Exception:
            await client.aclose()
            raise ProviderIntegrityError(
                "Gemini client initialization failed"
            ) from None
        self.original_live_credential.bind_original(key)
        return self._client

    async def create_named_cache(
        self,
        plan: GeminiCachePlan,
        intent: GeminiCacheIntent,
        *,
        authorize_forward: Callable[[], Awaitable[None]],
    ) -> bytes:
        """Cross only the checked, one-use live named-resource boundary."""
        raw = plan.create_body(intent.ttl_seconds)
        if (
            self.transport_context.kind != "gemini-production-v1"
            or plan.cohort != intent.cohort
            or intent.cohort.model != self.model
            or bytes_digest(raw) != intent.payload_sha256
        ):
            raise ProviderIntegrityError(
                "Gemini cache create requires its original checked intent."
            )
        if gemini_sdk_version() != self.transport_context.required_sdk_version:
            raise GeminiReadinessError("sdk_scope_mismatch")
        invocation = _CacheCreateInvocation(raw, authorize_forward)
        token = _CACHE_CREATE.set(invocation)
        log = _SDK_LOGGING.set(True)
        try:
            client = await self._execution_client()
            sdk, _ = _sdk()
            await asyncio.wait_for(
                client.aio.caches.create(
                    model=self.model,
                    config=sdk.types.CreateCachedContentConfig(
                        contents=[
                            sdk.types.Content(
                                role="user",
                                parts=[
                                    sdk.types.Part(text=plan.prefix),
                                ],
                            )
                        ],
                        ttl=f"{intent.ttl_seconds}s",
                    ),
                ),
                timeout=60,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if (
                invocation.status in {400, 401, 403, 404, 422}
                and invocation.raw is not None
            ):
                raise GeminiRequestRejected("request_rejected") from None
            if not invocation.invoked:
                if isinstance(exc, ProviderIntegrityError):
                    raise
                raise TransportNotSubmitted(
                    "Gemini cache creation did not reach transport."
                ) from None
            raise SubmissionUncertain(
                "Gemini cache creation is unresolved; no request was repeated.",
                invoked=True,
            ) from None
        finally:
            _CACHE_CREATE.reset(token)
            _SDK_LOGGING.reset(log)
        if invocation.raw is None or not invocation.invoked:
            raise ProviderIntegrityError(
                "Gemini cache create returned no original acknowledgment."
            )
        return invocation.raw

    async def submit(
        self, prepared: PreparedRequest, *, submission_id: str, correlation_id: str
    ) -> ProviderAcknowledgment:

        if not isinstance(prepared, gemini_types.PreparedRequestV6) or (
            prepared.provider,
            prepared.endpoint,
            prepared.model,
        ) != ("gemini", self.endpoint, self.model):
            raise ProviderIntegrityError(
                "Gemini submission requires its sealed production request"
            )
        prepared = gemini_types.PreparedRequestV6.model_validate(dict(prepared))
        from judgmentllm.gemini_transport import production_context_digest

        if (
            prepared.transport_commitment.google_wire_runtime
            != self.transport_context.google_wire_runtime
            or prepared.transport_commitment.context_kind != self.transport_context.kind
            or prepared.transport_commitment.context_sha256
            != production_context_digest(self.transport_context)
            or prepared.transport_plan.identity.submission_id != submission_id
            or prepared.transport_plan.identity.correlation_id != correlation_id
        ):
            raise ProviderIntegrityError(
                "Gemini sealed transport scope or invocation identity differs"
            )
        cached = _CACHE_BOUND.get()
        if (cached is None) != (prepared.named_cache_prefix is None):
            raise ProviderIntegrityError(
                "Gemini named cache request lacks its final dispatch binding."
            )
        if cached is not None:
            _named_wire(prepared)
        self._check_authority(prepared)
        if gemini_sdk_version() != self.transport_context.required_sdk_version:
            raise GeminiReadinessError("sdk_scope_mismatch")
        if submission_id in self._invoked or len(self._responses) >= self._concurrency:
            raise ProviderIntegrityError(
                "Gemini invocation identity was reused or handoff capacity exceeded"
            )
        self._invoked.append(submission_id)
        logging_token = _SDK_LOGGING.set(True)
        try:
            client = await self._execution_client()
        finally:
            _SDK_LOGGING.reset(logging_token)
        operation_started = time.perf_counter()
        invocation_state: dict[str, Any] = {"invoked": False}
        invocation_token = _INVOCATION_STATE.set(invocation_state)
        token = _INVOKING.set(prepared)
        serialization_token = _SERIALIZATION_STARTED.set(time.perf_counter())
        try:
            sdk, _ = _sdk()
            await asyncio.wait_for(
                client.aio.models.generate_content(**_sdk_arguments(sdk, prepared)),
                timeout=prepared.output_commitment.request_policy.operation_deadline_seconds,
            )
            raw = cast(bytes, invocation_state["raw"])
        except asyncio.CancelledError:
            raise ProviderInvocationCancelled(
                invoked=invocation_state["invoked"]
            ) from None
        except Exception as error:
            if isinstance(
                error,
                (ProviderIntegrityError, SubmissionUncertain, TransportNotSubmitted),
            ):
                raise
            cause = error.__cause__
            if isinstance(
                cause,
                (ProviderIntegrityError, SubmissionUncertain, TransportNotSubmitted),
            ):
                raise cause from None
            status = getattr(error, "code", None)
            if status in {400, 401, 403, 404, 422, 429} and (
                status != 429
                or prepared.output_commitment.service_policy is None
                or terminal_rate_rejection("gemini", invocation_state.get("raw"))
            ):
                code = {
                    401: "credentials_rejected",
                    403: "permission_denied",
                    404: "model_or_endpoint_unavailable",
                    429: "rate_limited",
                }.get(status, "request_rejected")
                if status == 400 and _invalid_api_key(invocation_state.get("raw")):
                    code = "credentials_rejected"
                raise GeminiRequestRejected(
                    cast(InvocationFailureCode, code),
                    invocation_state.get("live_rejection"),
                ) from None
            # No network exception establishes whether a provider accepted work.
            raise SubmissionUncertain(
                "Gemini acceptance is unresolved; no request was repeated",
                invoked=invocation_state["invoked"],
            ) from None
        finally:
            _INVOKING.reset(token)
            _INVOCATION_STATE.reset(invocation_token)
            _SERIALIZATION_STARTED.reset(serialization_token)
        try:
            document = _mapping(decode_assessment_output(raw))
            remote_id = document.get("responseId")
            if not isinstance(remote_id, str) or not remote_id.strip():
                raise ValueError
            response = self._response(
                raw,
                document,
                remote_id,
                prepared=prepared,
                served_tier=invocation_state.get("served_tier"),
                latency_seconds=time.perf_counter() - operation_started,
            )
        except (ValueError, TypeError):
            raise SubmissionUncertain(
                "Gemini response identity is unavailable", invoked=True
            ) from None
        self._responses[submission_id] = (correlation_id, prepared.payload, response)
        return ProviderAcknowledgment(remote_id=remote_id, observation_key=remote_id)

    def _response(
        self,
        raw: bytes,
        body: dict[str, Any],
        remote_id: str,
        *,
        prepared: PreparedRequest | None = None,
        served_tier: object = None,
        latency_seconds: float | None = None,
    ) -> ProviderResponse:
        try:
            kind, text, completion_status = _generate_content_output(body)
        except (ValueError, TypeError):
            kind, text, completion_status = "provider_error", None, "unsupported_output"
        try:
            usage = _usage(self.endpoint, body.get("usageMetadata"))
        except ValueError:
            # Invalid provider counters cannot invalidate otherwise useful output.
            usage = None
        # Companion evidence is optional for replay of diagnostic-free observations.
        try:
            component = _extract_assessment_component(body, self.endpoint)
        except (ValueError, TypeError):
            component = gemini_types.GeminiAssessmentComponentV3(
                endpoint="models.generate_content",
                extraction_status="unsupported_components",
                unsupported_present=True,
            )
        if component.extraction_status == "oversized":
            kind, text, completion_status = "provider_error", None, "unsupported_output"
        text_bytes = None
        encoding_safe = True
        if text is not None:
            try:
                text_bytes = text.encode("utf-8")
            except UnicodeError:
                # A valid JSON envelope can contain an escaped unpaired
                # surrogate. It is no UTF-8 assessment component: preserve the
                # observation and failure metadata without repairing its text.
                text = None
                encoding_safe = False
        envelope = {
            "protocol": _PROTOCOL,
            "observation_key": remote_id,
            "kind": kind,
            "assessment_text": text,
        }
        try:
            exact_safe = _safe_original_envelope(
                body,
                self.endpoint,
                _mapping(decode_assessment_output(prepared.payload))
                if prepared is not None
                else None,
            )
        except (ValueError, TypeError):
            exact_safe = False
        exact_safe = (
            exact_safe
            and encoding_safe
            and component.extraction_status not in {"oversized", "invalid_utf8"}
        )
        safe = raw if exact_safe else _encoded(envelope)
        reported = (
            body.get("modelVersion")
            if isinstance(body.get("modelVersion"), str)
            else None
        )
        policy = getattr(
            getattr(prepared, "output_commitment", None), "service_policy", None
        )
        return ProviderResponse.model_validate(
            {
                "observation_key": remote_id,
                "kind": kind,
                "raw": raw,
                "evidence": ProviderEvidence(
                    provenance="provider_documented",
                    service_tier=observe_service_tier(
                        policy, served_tier, latency_seconds=latency_seconds
                    )
                    if policy is not None
                    else None,
                    assessment_component=component,
                    usage=usage,
                    reasoning=tuple(
                        ProviderReasoningBlock(
                            metadata=ReasoningBlockMetadata(
                                kind="other_documented",
                                provider_field="gemini.generate_content.thought",
                                block_ordinal=index,
                            )
                        )
                        for index, part in enumerate(_response_parts(body))
                        if isinstance(part, dict)
                        and cast(dict[str, Any], part).get("thought") is True
                    ),
                    output_text=text_bytes,
                    output_source="raw_output_text"
                    if text_bytes is not None
                    else "unavailable",
                    safe_response=safe,
                    original_body_safe=exact_safe,
                    observation_context=ProviderObservationContext(
                        reported_model=reported,
                        sdk_version=gemini_sdk_version(),
                        remote_response_id=remote_id,
                        invocation_kind="live",
                        provider_outcome=cast(Any, completion_status),
                    ),
                ),
            }
        )

    def _received_response_for_cancellation(
        self, prepared: PreparedRequest, *, submission_id: str, correlation_id: str
    ) -> ProviderResponse | None:
        """Take only an already-received bounded handoff; never perform I/O."""
        saved = self._responses.get(submission_id)
        if saved is None:
            return None
        if (saved[0], saved[1]) != (correlation_id, prepared.payload):
            raise ProviderIntegrityError("Gemini retained observation identity differs")
        self._responses.pop(submission_id)
        return saved[2]

    async def retrieve(
        self, prepared: PreparedRequest, *, submission_id: str, correlation_id: str
    ) -> ProviderResponse:
        saved = self._received_response_for_cancellation(
            prepared, submission_id=submission_id, correlation_id=correlation_id
        )
        if saved is None:
            raise RetrievalUnavailable(
                "Gemini non-retrievable response is unavailable; resubmission is prohibited"
            )
        return saved

    async def reconcile(
        self, prepared: PreparedRequest, *, submission_id: str, correlation_id: str
    ) -> ReconciliationEvidence:
        saved = self._responses.get(submission_id)
        if saved is None:
            return ReconciliationEvidence(outcome="unresolved")
        if (saved[0], saved[1]) != (correlation_id, prepared.payload):
            raise ProviderIntegrityError("Gemini reconciliation identity differs")
        return ReconciliationEvidence(
            outcome="observation_available",
            remote_id=saved[2].observation_key,
            observation_key=saved[2].observation_key,
        )

    def parse(
        self, response: ProviderResponse, *, strict_output: bool = False
    ) -> ParsedResponse:
        try:
            if response.evidence is not None:
                safe = response.evidence.safe_response
                if safe is None:
                    raise ValueError
            else:
                safe = response.raw
            body = _mapping(decode_assessment_output(safe))
            if body.get("protocol") == _PROTOCOL:
                if (body.get("observation_key"), body.get("kind")) != (
                    response.observation_key,
                    response.kind,
                ):
                    raise ValueError
                text = body.get("assessment_text")
            else:
                kind, text, _ = _generate_content_output(body)
                if (body.get("responseId"), kind) != (
                    response.observation_key,
                    response.kind,
                ):
                    raise ValueError
            output = (
                decode_assessment_output(text)
                if response.kind == "response" and isinstance(text, (str, bytes))
                else None
            )
            return ParsedResponse.model_validate(
                {"kind": response.kind, "output": output}
            )
        except (ValueError, TypeError, KeyError):
            raise ValueError("Gemini assessment output is invalid") from None

    async def aclose(self) -> None:
        self._responses.clear()
        client, self._client = self._client, None
        self.original_live_credential.clear()
        if client is not None:
            await _close_client(client)
