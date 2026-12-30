"""Offline compilation for the pinned Anthropic Messages Batch route."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from importlib import import_module, metadata
from typing import TYPE_CHECKING, Literal, Self

from pydantic import field_validator

from judgmentllm.anthropic_prompts import (
    RenderedAnthropicPromptV1,
    render_anthropic_request,
)
from judgmentllm.anthropic_registry import production_generation_capabilities
from judgmentllm.anthropic_transport import (
    AnthropicRequestPolicyV1,
    AnthropicSelectionV1,
    OutputCommitmentV5,
    batch_authority_sha256,
    build_anthropic_request_body,
    project_anthropic_schema,
)
from judgmentllm.batch_models import (
    AnthropicBatchContextV1,
    AnthropicOrdinaryPartitionV1,
)
from judgmentllm.cache_policy import ANTHROPIC_EXPLICIT_BATCH_MODELS
from judgmentllm.config import RunSpecification, RunSpecV3, validate_run_spec
from judgmentllm.models import PairTask, ResponseItem
from judgmentllm.native_schema import NativeProjectionScopeV1
from judgmentllm.native_selection import _features
from judgmentllm.output_commitments import ordered_json_bytes
from judgmentllm.output_contracts import (
    decode_assessment_output,
    generate_output_schema,
    serialize_output_schema,
)
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.planning import CapabilityProfile, PlannedRequest, validate_generation
from judgmentllm.preparation.session import RequestDependency
from judgmentllm.providers.protocol import PreparedRequest
from judgmentllm.providers.reasoning import (
    build_reasoning_policy,
    generation_capabilities,
    wire_controls,
)
from judgmentllm.reasoning import ReasoningPolicyV1
from judgmentllm.service_tiers import service_policy
from judgmentllm.transport import _contract

if TYPE_CHECKING:
    from judgmentllm.batch_job_plan import BatchJobSizeV1

# pyright: reportPrivateUsage=false

BATCH_PATH = "/v1/messages/batches"
BATCH_ORIGIN = "https://api.anthropic.com"
HAIKU_SENDER = "anthropic-ordinary-haiku-sender"
SONNET_SENDER = "anthropic-ordinary-sonnet-sender"
ANTHROPIC_BATCH_NATIVE_MODELS = ANTHROPIC_EXPLICIT_BATCH_MODELS
ORDINARY_COMPARATIVE_MAX_MEMBERS = 27
ORDINARY_RUBRIC_MAX_MEMBERS = 128
ORDINARY_MAX_INPUT_BYTES = 100_000
ORDINARY_MAX_JOBS = 32
ORDINARY_RESULT_RECORD_BYTES = 64 * 1024
ORDINARY_RETRY_MAX_REQUESTS = 512
# Clip the shared planner's target to the executable create and read envelope.
PRACTICAL_MAX_REQUESTS = 640
PRACTICAL_MAX_INPUT_BYTES = 32 * 1024**2
PRACTICAL_MAX_RESULT_BYTES = PRACTICAL_MAX_REQUESTS * ORDINARY_RESULT_RECORD_BYTES
PROVIDER_MAX_REQUESTS = 100_000
PROVIDER_MAX_INPUT_BYTES = 256_000_000
STUDY_DEFAULT_REQUESTS = 5_000
STUDY_MAX_REQUESTS = 25_000
STUDY_MAX_INPUT_BYTES = 128 * 1024**2


def pilot_member_limit(*, native_comparative: bool) -> int:
    return (
        ORDINARY_COMPARATIVE_MAX_MEMBERS
        if native_comparative
        else ORDINARY_RUBRIC_MAX_MEMBERS
    )


def ordinary_partition(
    spec: RunSpecification,
    targets: BatchJobSizeV1 | None = None,
    *,
    offline_explicit: bool = False,
) -> AnthropicOrdinaryPartitionV1 | None:
    """Choose job targets within the verified collector and ordinary route."""
    if not (
        isinstance(spec, RunSpecV3)
        and (
            spec.execution.cache_policy == "off"
            or (offline_explicit and spec.cache_policy_version == 3)
        )
        and spec.prompt.structured_output == "native"
        and spec.prompt.native_mechanism == "anthropic.messages.output_config.format"
        and spec.generation is not None
        and spec.generation.max_output_tokens is not None
    ):
        return None
    comparative = is_native_comparative(spec)
    if not comparative and spec.task_kind != "rubric":
        return None
    if spec.generation.max_output_tokens > (2048 if comparative else 8192):
        return None
    max_requests = targets.max_requests if targets else STUDY_DEFAULT_REQUESTS
    max_input_bytes = targets.max_input_bytes if targets else PRACTICAL_MAX_INPUT_BYTES
    if (
        max_requests > PROVIDER_MAX_REQUESTS
        or max_input_bytes > PROVIDER_MAX_INPUT_BYTES
    ):
        raise ValueError("Anthropic Batch targets exceed provider job limits")
    max_requests = min(max_requests, STUDY_MAX_REQUESTS)
    return AnthropicOrdinaryPartitionV1(
        envelope_version=2,
        max_requests=max_requests,
        max_input_bytes=min(max_input_bytes, STUDY_MAX_INPUT_BYTES),
        max_result_source_bytes=max_requests * ORDINARY_RESULT_RECORD_BYTES,
    )


def ordinary_result_limits(
    *,
    native_comparative: bool,
    partition: AnthropicOrdinaryPartitionV1 | None = None,
) -> tuple[int, int]:
    """Return the framed record and source byte ceilings for this seal."""
    source_bytes = partition.max_result_source_bytes if partition else None
    return (
        ORDINARY_RESULT_RECORD_BYTES,
        source_bytes
        or pilot_member_limit(native_comparative=native_comparative)
        * ORDINARY_RESULT_RECORD_BYTES,
    )


def batch_source_id(manifest_sha256: str, shard_id: str, submission_id: str) -> str:
    return semantic_digest(
        "anthropic-batch-source-v1", [manifest_sha256, shard_id, submission_id]
    )


def require_sdk() -> None:
    from judgmentllm.providers.anthropic import AnthropicReadinessError

    for name, pinned in (("anthropic", "2.3.0"), ("httpx2", "2.16.0")):
        try:
            installed = metadata.version(name)
            if (
                installed != pinned
                or getattr(import_module(name), "__version__", None) != pinned
            ):
                raise AnthropicReadinessError("sdk_scope_mismatch")
        except (metadata.PackageNotFoundError, ImportError):
            raise AnthropicReadinessError("missing_extra") from None


def is_native_comparative(spec: RunSpecification) -> bool:
    return (
        isinstance(spec, RunSpecV3)
        and spec.task_kind == "pairwise"
        and spec.prompt.structured_output == "native"
    )


def require_anthropic_batch(
    spec: RunSpecification, *, for_dispatch: bool = False
) -> RunSpecV3:
    if (
        not isinstance(spec, RunSpecV3)
        or (spec.provider, spec.endpoint, spec.execution.mode)
        != ("anthropic", "messages", "batch_native")
        or spec.execution.tier is not None
        or spec.execution.bulk_limits is not None
        or spec.account_scope is not None
        or spec.strict_capabilities
    ):
        raise ValueError(
            "Anthropic Batch requires V3 non-strict Messages and no tier, account or bulk override"
        )
    if spec.execution.cache_policy != "off" and (
        for_dispatch
        or spec.cache_policy_version != 3
        or spec.execution.cache_policy != "explicit"
    ):
        raise ValueError(
            "On this Anthropic Batch route, explicit caching is limited to offline Batch preparation"
        )
    native = spec.prompt.structured_output == "native"
    if (
        native
        and spec.prompt.native_mechanism != "anthropic.messages.output_config.format"
    ):
        raise ValueError(
            "Anthropic Batch native output requires Messages output_config.format"
        )
    if is_native_comparative(spec) and (
        spec.prompt.native_mechanism != "anthropic.messages.output_config.format"
        or spec.allow_ties
        or spec.execution.explanations
        or spec.execution.grouping != "independent"
    ):
        raise ValueError(
            "Anthropic Batch native comparative preparation requires independent forced choices "
            "with anthropic.messages.output_config.format and no explanations"
        )
    settings = spec.generation
    reasoning = settings.reasoning if settings is not None else None
    if for_dispatch and (
        reasoning is not None or (native and spec.prompt.output_order != "together")
    ):
        raise ValueError(
            "Anthropic Batch study controls are limited to offline preparation"
        )
    if settings is not None:
        if settings.temperature is not None or settings.top_p is not None:
            raise ValueError(
                "Anthropic Batch requires temperature and top_p to be omitted"
            )
        if reasoning is not None:
            if not native:
                raise ValueError("Anthropic Batch reasoning requires native output")
            if reasoning.mode in {"disabled", "between_tools"} and (
                not is_native_comparative(spec)
                or spec.execution.cache_policy != "off"
                or spec.model not in {"claude-haiku-5-5", "claude-sonnet-5-5"}
            ):
                raise ValueError(
                    "Anthropic Batch non-adaptive reasoning requires the exact "
                    "cache-off native comparative scope"
                )
            report = validate_generation(
                spec, capabilities=batch_capabilities(spec).generation
            )
            if not report.valid:
                raise ValueError(
                    ". ".join(
                        issue.message
                        for issue in report.issues
                        if issue.severity == "error"
                    )
                )
        limit = settings.max_output_tokens
        if spec.model == "claude-sonnet-4-6" and limit is not None and limit > 128_000:
            raise ValueError(
                "Anthropic Batch output token limit exceeds the exact model bound"
            )
    return spec


def batch_context(spec: RunSpecification) -> AnthropicBatchContextV1:
    return AnthropicBatchContextV1(model=require_anthropic_batch(spec).model)


def scope_for(model: str) -> NativeProjectionScopeV1:
    return NativeProjectionScopeV1(
        provider="anthropic",
        endpoint="messages",
        model=model,
        model_scope="exact",
        sdk_package="anthropic",
        sdk_version="2.3.0",
        api_version="2026-10-21",
    )


def capabilities_for(provider: str, endpoint: str, model: str) -> CapabilityProfile:
    if (provider, endpoint) != ("anthropic", "messages"):
        raise ValueError("unsupported Anthropic Batch route")
    return CapabilityProfile(
        modes=("batch_native",),
        generation=production_generation_capabilities(scope_for(model)),
    )


def batch_capabilities(spec: RunSpecification) -> CapabilityProfile:
    profile = capabilities_for(spec.provider, spec.endpoint, spec.model)
    scope = scope_for(spec.model)
    return CapabilityProfile(
        modes=profile.modes,
        generation=generation_capabilities(
            spec,
            scope,
            profile.generation,
            anthropic_batch=True,
            ordinary=isinstance(spec, RunSpecV3)
            and spec.prompt.structured_output == "native"
            and (
                spec.execution.cache_policy == "off"
                or spec.generation is not None
                and spec.generation.reasoning is not None
            ),
        ),
    )


def _output(spec: RunSpecV3, request: PlannedRequest) -> OutputCommitmentV5:
    contract = _contract(spec, request, presentation_version=2)
    raw = serialize_output_schema(contract)
    authority = batch_authority_sha256(spec.model)
    scope = scope_for(spec.model)
    projection = (
        project_anthropic_schema(contract, scope=scope)
        if spec.prompt.structured_output == "native"
        else None
    )
    limit = spec.generation.max_output_tokens if spec.generation else None
    return OutputCommitmentV5(
        reasoning_policy=build_reasoning_policy(
            spec,
            scope,
            anthropic_batch=True,
            ordinary=projection is not None,
        ),
        scope=scope,
        contract=contract,
        service_policy=service_policy(spec),
        selection=AnthropicSelectionV1(
            kind="text" if projection is None else "qualification_probe",
            policy=spec.prompt.structured_output,
            requested_mechanism=spec.prompt.native_mechanism,
            mechanism="text"
            if projection is None
            else "anthropic.messages.output_config.format",
            native_support="unknown",
            authority_kind="unqualified"
            if projection is None
            else "qualification_probe",
            features=_features(contract),
            authority_sha256=authority,
        ),
        request_policy=AnthropicRequestPolicyV1(
            max_tokens_source="requested"
            if limit is not None
            else "adapter_default_4096",
            effective_max_tokens=4096 if limit is None else limit,
            service_tier="standard_only",
            cache="explicit_semantic" if spec.cache_policy_version == 3 else "off",
            cache_ttl=(spec.prompt.anthropic_cache_ttl or "5m")
            if spec.cache_policy_version == 3
            else None,
        ),
        cache_breakpoints=tuple(spec.prompt.cache_breakpoints or ()) or None,
        schema_text=raw.decode("utf-8"),
        schema_sha256=bytes_digest(raw),
        neutral_semantic_sha256=semantic_digest(
            "neutral-schema-semantics-v1", generate_output_schema(contract)
        ),
        projection=projection,
        sdk_config_fragment_text=None
        if projection is None
        else projection.format_fragment_text,
        repetition="canonical_neutral" if projection is None else "omit",
        context_sha256=authority,
    )


class PreparedAnthropicBatchRequest(PreparedRequest):
    preparation_version: Literal[11] = 11
    output_commitment: OutputCommitmentV5

    @field_validator("preparation_version", mode="before")
    @classmethod
    def exact_version(cls, value: object) -> object:
        if type(value) is not int or value != 11:
            raise ValueError("Anthropic Batch preparation version must be integer 11")
        return value


def encode_row(member_key: str, wire: PreparedAnthropicBatchRequest) -> bytes:
    return frame_member(member_key, wire.payload)


def frame_member(member_key: str, payload: bytes) -> bytes:
    return (
        b'{"custom_id":' + canonical_bytes(member_key) + b',"params":' + payload + b"}"
    )


def compile_request(
    spec: RunSpecification,
    dependency: RequestDependency,
    rendered: RenderedAnthropicPromptV1,
) -> PreparedAnthropicBatchRequest:
    checked = require_anthropic_batch(spec)
    require_sdk()
    output = _output(checked, dependency.request)
    if rendered.output_commitment != output:
        raise ValueError("Anthropic Batch prompt/output commitment differs")
    payload = build_anthropic_request_body(
        endpoint=checked.endpoint,
        model=checked.model,
        prompt=rendered.text,
        output=output,
        generation=checked.generation,
        cache_prefixes=rendered.cache_prefixes,
    )
    return PreparedAnthropicBatchRequest(
        request_uid=dependency.request.request_uid,
        task_ids=tuple(task.task_id for task in dependency.request.tasks),
        dependency_sha256=dependency.dependency_sha256,
        prompt_sha256=bytes_digest(rendered.text.encode("utf-8")),
        payload_sha256=bytes_digest(payload),
        provider="anthropic",
        endpoint=checked.endpoint,
        model=checked.model,
        generation=checked.generation,
        payload=payload,
        output_commitment=output,
    )


def render_request(
    spec: RunSpecification,
    template: str | None,
    request: PlannedRequest,
    lookup: Callable[[Literal["response", "pair"], str], ResponseItem | PairTask],
) -> RenderedAnthropicPromptV1:
    checked = require_anthropic_batch(spec)
    require_sdk()
    return render_anthropic_request(
        checked, template, request, lookup, _output(checked, request)
    )


@dataclass(frozen=True)
class AnthropicBatchWireFixture:
    """Private in-memory wire probe, with no dispatch or durable codec."""

    scope: NativeProjectionScopeV1
    request_policy: AnthropicRequestPolicyV1
    reasoning_policy: ReasoningPolicyV1 | None
    params: bytes = field(repr=False)

    @classmethod
    def compile(
        cls,
        spec: RunSpecification,
        request: PlannedRequest,
        *,
        prompt: str,
        allow_explicit_cache: bool = False,
    ) -> Self:
        checked = validate_run_spec(spec)
        if (
            not isinstance(checked, RunSpecV3)
            or (checked.provider, checked.endpoint, checked.execution.mode)
            != ("anthropic", "messages", "batch_native")
            or checked.prompt.structured_output != "native"
            or checked.prompt.cache_breakpoints is not None
            or checked.execution.tier is not None
            or checked.account_scope is not None
        ):
            raise ValueError("Anthropic Batch wire fixture requires V3 native Messages")

        cache = checked.execution.cache_policy
        if cache != "off" and not (
            cache == "explicit"
            and allow_explicit_cache
            and checked.model == "claude-sonnet-4-6"
        ):
            raise ValueError(
                "Explicit caching requires the exact Anthropic Batch fixture scope"
            )

        scope = scope_for(checked.model)
        capabilities = generation_capabilities(
            checked, scope, production_generation_capabilities(scope)
        )
        report = validate_generation(checked, capabilities=capabilities)
        if not report.valid:
            reasons = ". ".join(
                issue.message for issue in report.issues if issue.severity == "error"
            )
            raise ValueError(
                f"Anthropic Batch fixture preflight (API {scope.api_version}) failed. "
                f"{reasons}"
            )

        require_sdk()
        settings = checked.generation
        limit = settings.max_output_tokens if settings else None
        policy = AnthropicRequestPolicyV1(
            max_tokens_source="adapter_default_4096" if limit is None else "requested",
            effective_max_tokens=4096 if limit is None else limit,
            cache="explicit_whole_text_5m" if cache == "explicit" else "off",
        )
        # Batch reasoning is independent of the live service-tier commitment.
        reasoning = build_reasoning_policy(checked, scope)
        controls = wire_controls(settings, reasoning)
        contract = _contract(checked, request, presentation_version=2)
        projection = project_anthropic_schema(contract, scope=scope)
        content: object = prompt
        if policy.cache == "explicit_whole_text_5m":
            content = [
                {
                    "type": "text",
                    "text": prompt,
                    "cache_control": {"type": "ephemeral", "ttl": "5m"},
                }
            ]
        params: dict[str, object] = {
            "max_tokens": policy.effective_max_tokens,
            "messages": [{"role": "user", "content": content}],
            "model": checked.model,
            "output_config": {
                "format": {
                    "type": "json_schema",
                    "schema": decode_assessment_output(projection.native_schema_text),
                },
                **controls.get("output_config", {}),
            },
            "stream": False,
        }
        if "thinking" in controls:
            params["thinking"] = controls["thinking"]
        return cls(scope, policy, reasoning, ordered_json_bytes(params))
