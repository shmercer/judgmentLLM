"""Internal compiler for Gemini Developer Batch input file rows."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from judgmentllm.batch_models import (
    GeminiBatchContextV1,
    GeminiBatchExecutionContextV1,
    GeminiStudyExecutionContextV1,
)
from judgmentllm.config import RunSpecification, RunSpecV3, validate_run_spec
from judgmentllm.gemini_batch_capacity import GeminiBatchStudyCapacityV1
from judgmentllm.gemini_prompts import RenderedGeminiPromptV1, render_gemini_request
from judgmentllm.gemini_transport import (
    GEMINI_BATCH_CACHE_DEFAULT_SECONDS,
    GEMINI_BATCH_CACHE_REQUIRED_SECONDS,
    GeminiBatchReasoningPolicyV1,
    GeminiRequestPolicyV1,
    GeminiSelectionV1,
    OutputCommitmentV6,
    _gemini_request_values,  # pyright: ignore[reportPrivateUsage]
    model_path,
    named_cache_model_incompatible,
    project_gemini_schema,
    validate_sampling,
)
from judgmentllm.generation import GenerationCapabilities, GenerationParameterCapability
from judgmentllm.google_sdk import GOOGLE_SDK_RUNTIME
from judgmentllm.models import PairTask, ResponseItem
from judgmentllm.native_schema import NativeProjectionScopeV1
from judgmentllm.native_selection import _features  # pyright: ignore[reportPrivateUsage]
from judgmentllm.output_contracts import generate_output_schema, serialize_output_schema
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.planning import PlannedRequest, validate_generation
from judgmentllm.production_transport import CachePrefixV1
from judgmentllm.providers.google_schema import GOOGLE_SDK_VERSION
from judgmentllm.reasoning import ReasoningCapabilities
from judgmentllm.transport import _contract  # pyright: ignore[reportPrivateUsage]

_JSON_SCHEMA: Literal["gemini.generate_content.response_json_schema"] = (
    "gemini.generate_content.response_json_schema"
)
GEMINI_BATCH_NATIVE_MODELS = frozenset({"gemini-3.5-flash-lite", "gemini-3.8-flash"})
_THINKING_LEVEL_FIELD = "generationConfig.thinkingConfig.thinkingLevel"


def batch_generation_capabilities(
    spec: RunSpecification,
) -> GenerationCapabilities | None:
    """Documented GenerateContent levels for explicit native Batch thinking."""
    if (
        not isinstance(spec, RunSpecV3)
        or (spec.provider, spec.endpoint, spec.execution.mode)
        != ("gemini", "models.generate_content", "batch_native")
        or (spec.prompt.structured_output, spec.prompt.native_mechanism)
        != ("native", _JSON_SCHEMA)
        or spec.generation is None
        or spec.generation.reasoning is None
        or spec.execution.cache_policy not in {"off", "explicit"}
        or spec.execution.tier is not None
        or spec.account_scope is not None
    ):
        return None
    return GenerationCapabilities(
        provider=spec.provider,
        endpoint=spec.endpoint,
        model=spec.model,
        temperature=GenerationParameterCapability(supported=False),
        top_p=GenerationParameterCapability(supported=False),
        max_output_tokens=GenerationParameterCapability(
            supported=True, minimum=1, maximum=65536
        ),
        reasoning=_batch_reasoning_facts(spec.model),
    )


def _batch_reasoning_facts(model: str) -> ReasoningCapabilities:
    lite = model == "gemini-3.5-flash-lite"
    documented = model in GEMINI_BATCH_NATIVE_MODELS
    return ReasoningCapabilities(
        sdk_package="google-genai",
        sdk_version=GOOGLE_SDK_RUNTIME,
        api_version="v1beta",
        native_mechanism=_JSON_SCHEMA,
        account_scope=None,
        requested_tier=None,
        efforts=(
            ("minimal", "low", "medium", "high", "xhigh")
            if not documented
            else ("minimal", "low", "medium", "high")
            if lite
            else ("low", "medium", "high")
        ),
        modes=(),
        documented_default_effort=("minimal" if lite else "medium")
        if documented
        else None,
        documented_default_mode=None,
        api_effort_field=_THINKING_LEVEL_FIELD,
        # The SDK uploads these file bytes verbatim, without serializing the row.
        sdk_effort_field=_THINKING_LEVEL_FIELD,
        sampling_efforts=(),
        documentation_urls=(
            "https://aistudio.google.com/docs/thinking?generate-content=true",
            *(
                (f"https://aistudio.google.com/docs/models/{model}",)
                if documented
                else ()
            ),
            "https://aistudio.google.com/docs/batch-api#input-file",
        ),
        sdk_shape_only=not documented,
    )


def _batch_projection_scope(model: str) -> NativeProjectionScopeV1:
    # The existing schema projection profile and Batch SDK runtime differ.
    return NativeProjectionScopeV1(
        provider="gemini",
        endpoint="models.generate_content",
        model=model,
        model_scope="exact",
        sdk_package="google-genai",
        sdk_version=GOOGLE_SDK_VERSION,
        api_version="v1beta",
    )


def _batch_output_context(scope: NativeProjectionScopeV1) -> str:
    return semantic_digest(
        "gemini-developer-native-batch-v1", [scope, GOOGLE_SDK_RUNTIME]
    )


def verify_batch_reasoning_policy(
    output: OutputCommitmentV6, policy: GeminiBatchReasoningPolicyV1
) -> None:
    scope = output.scope
    selection = output.selection
    effort = policy.requested.effort
    if (
        (policy.provider, policy.endpoint, policy.model)
        != (scope.provider, scope.endpoint, scope.model)
        or scope.model is None
        or scope != _batch_projection_scope(scope.model)
        or output.service_policy is not None
        or output.request_policy.cache not in {"off", "named_explicit"}
        or (
            selection.kind,
            selection.policy,
            selection.mechanism,
            selection.requested_mechanism,
            selection.native_support,
        )
        != ("qualification_probe", "native", _JSON_SCHEMA, _JSON_SCHEMA, "unknown")
        or output.context_sha256 != selection.authority_sha256
        or output.context_sha256 != _batch_output_context(scope)
        or policy.capabilities != _batch_reasoning_facts(scope.model)
        or effort is None
        or policy.thinking_level != effort.upper()
    ):
        raise ValueError(
            "Gemini Batch reasoning policy scope or REST interpretation differs"
        )


def is_native_comparative(spec: RunSpecification) -> bool:
    return (
        isinstance(spec, RunSpecV3)
        and spec.task_kind == "pairwise"
        and spec.prompt.structured_output == "native"
    )


def _validate_native_output(spec: RunSpecV3, *, ordinary: bool) -> None:
    if spec.prompt.native_mechanism != _JSON_SCHEMA:
        raise ValueError(
            "Gemini Batch native output requires the JSON Schema mechanism"
        )
    if not ordinary and spec.model not in GEMINI_BATCH_NATIVE_MODELS:
        raise ValueError(
            "Gemini Batch native output is available offline with "
            "gemini-3.5-flash-lite or gemini-3.8-flash"
        )
    if spec.execution.grouping == "auto":
        raise ValueError("Gemini Batch native output requires explicit grouping")
    if spec.generation is not None and (
        spec.generation.temperature is not None or spec.generation.top_p is not None
    ):
        raise ValueError(
            "Gemini Batch native output requires omitted temperature and top_p"
        )
    if is_native_comparative(spec) and (
        spec.allow_ties
        or spec.execution.explanations
        or spec.execution.grouping != "independent"
        or spec.execution.bulk_limits is not None
    ):
        raise ValueError(
            "Gemini Batch native comparative output requires independent forced choices "
            "without explanations or bulk limits"
        )


def require_gemini_batch(
    spec: RunSpecification, *, native_fixture: bool = False, ordinary: bool = False
) -> RunSpecV3:
    """Admit only the local file-backed compiler scope."""
    checked = validate_run_spec(spec)
    if not isinstance(checked, RunSpecV3) or (
        checked.provider,
        checked.endpoint,
        checked.execution.mode,
    ) != ("gemini", "models.generate_content", "batch_native"):
        raise ValueError(
            "Gemini Developer Batch requires V3 generateContent and batch_native"
        )
    named = checked.cache_policy_version == 3
    ttl = checked.prompt.gemini_cache_ttl_seconds or GEMINI_BATCH_CACHE_DEFAULT_SECONDS
    if checked.execution.cache_policy != ("explicit" if named else "off"):
        raise ValueError("Unsupported Gemini Developer Batch cache policy")
    if named and (
        named_cache_model_incompatible(checked.model)
        or (checked.prompt.structured_output, checked.prompt.native_mechanism)
        != ("native", _JSON_SCHEMA)
        or ttl <= GEMINI_BATCH_CACHE_REQUIRED_SECONDS
    ):
        raise ValueError(
            "Gemini Batch named caching requires native JSON Schema on a compatible "
            "model and a selected lifetime exceeding 25 hours"
        )
    if checked.execution.tier is not None or checked.account_scope is not None:
        raise ValueError(
            "Gemini Developer Batch does not accept tier or account overrides"
        )
    if checked.strict_capabilities:
        raise ValueError("Gemini Developer Batch serving capabilities are unverified")

    policy = checked.prompt.structured_output
    requested = checked.prompt.native_mechanism
    reasoning = (
        checked.generation is not None and checked.generation.reasoning is not None
    )
    if native_fixture and (policy, requested) != ("native", _JSON_SCHEMA):
        raise ValueError(
            "Gemini Batch native fixture requires the JSON Schema mechanism"
        )
    if policy == "native" and (not native_fixture or reasoning):
        _validate_native_output(checked, ordinary=ordinary)
    if reasoning:
        capabilities = batch_generation_capabilities(checked)
        if capabilities is None:
            raise ValueError(
                "Gemini Batch reasoning requires native JSON Schema output"
            )
        report = validate_generation(checked, capabilities=capabilities)
        if not report.valid:
            raise ValueError(
                ", ".join(
                    issue.message
                    for issue in report.issues
                    if issue.severity == "error"
                )
            )
    model_path(checked.model)
    validate_sampling(checked.generation)
    return checked


def batch_context(
    spec: RunSpecification, *, ordinary: bool = False
) -> GeminiBatchContextV1:
    return GeminiBatchContextV1(
        model=require_gemini_batch(spec, ordinary=ordinary).model
    )


def has_study_controls(spec: RunSpecV3) -> bool:
    return spec.prompt.output_order != "together" or (
        spec.generation is not None and spec.generation.reasoning is not None
    )


def batch_specification_bytes(spec: RunSpecification, *, study: bool = False) -> bytes:
    """Keep the existing specification bytes for each Batch settings scope."""
    if (
        isinstance(spec, RunSpecV3)
        and spec.exemplars
        and spec.prompt.structured_output == "native"
        and (study or has_study_controls(spec))
    ):
        return spec.model_dump_json().encode("utf-8")
    return canonical_bytes(spec)


def execution_context(
    spec: RunSpecification, *, ordinary: bool = False
) -> GeminiBatchExecutionContextV1:
    checked = require_gemini_batch(spec, ordinary=ordinary)
    native = checked.prompt.structured_output == "native"
    if (
        checked.prompt.native_mechanism
        != (None if checked.prompt.structured_output == "text" else _JSON_SCHEMA)
        or checked.cache_policy_version != 3
        and checked.prompt.cache_breakpoints is not None
        or checked.execution.bulk_limits is not None
        or checked.execution.concurrency != 4
        or checked.execution.grouping == "auto"
        or (checked.execution.explanations and not native)
        or checked.allow_ties
        or checked.generation is not None
        and (
            checked.generation.temperature is not None
            or checked.generation.top_p is not None
        )
    ):
        raise ValueError("Gemini Batch execution intent has unsupported settings")
    return GeminiBatchExecutionContextV1(model=checked.model)


def study_execution_context(
    spec: RunSpecification,
    capacity: GeminiBatchStudyCapacityV1,
    *,
    ordinary: bool = False,
) -> GeminiStudyExecutionContextV1:
    context = execution_context(spec, ordinary=ordinary)
    if not isinstance(spec, RunSpecV3) or spec.prompt.structured_output != "native":
        raise ValueError("Gemini Developer study Batch requires native JSON Schema")
    limits = capacity.limits
    return GeminiStudyExecutionContextV1(
        model=context.model,
        study_capacity=capacity,
        limits=limits,
        max_source_bytes=limits.max_members * limits.max_record_bytes,
    )


def _render(
    checked: RunSpecV3,
    template: str | None,
    request: PlannedRequest,
    lookup: Callable[[Literal["response", "pair"], str], ResponseItem | PairTask],
) -> RenderedGeminiPromptV1:
    scope = _batch_projection_scope(checked.model)
    context = _batch_output_context(scope)
    contract = _contract(checked, request, presentation_version=2)
    schema = serialize_output_schema(contract)
    native = checked.prompt.structured_output == "native"
    projection = (
        project_gemini_schema(contract, scope=scope, mechanism=_JSON_SCHEMA)
        if native
        else None
    )
    reasoning = checked.generation.reasoning if checked.generation is not None else None
    reasoning_policy = None
    if reasoning is not None:
        assert reasoning.effort is not None
        reasoning_policy = GeminiBatchReasoningPolicyV1(
            provider=checked.provider,
            endpoint=checked.endpoint,
            model=checked.model,
            requested=reasoning,
            capabilities=_batch_reasoning_facts(checked.model),
            thinking_level=reasoning.effort.upper(),
        )
    named = checked.cache_policy_version == 3
    boundary = checked.prompt.cache_breakpoints
    output = OutputCommitmentV6(
        cache_policy_version=3 if named else 1,
        named_cache_boundary=boundary[0] if named and boundary is not None else None,
        named_cache_ttl_seconds=(
            checked.prompt.gemini_cache_ttl_seconds
            or GEMINI_BATCH_CACHE_DEFAULT_SECONDS
        )
        if named
        else None,
        reasoning_policy=reasoning_policy,
        scope=scope,
        contract=contract,
        selection=GeminiSelectionV1(
            kind="qualification_probe" if native else "text",
            policy=checked.prompt.structured_output,
            requested_mechanism=checked.prompt.native_mechanism,
            mechanism=_JSON_SCHEMA if native else "text",
            native_support="unknown",
            authority_kind="qualification_probe" if native else "unqualified",
            features=_features(contract),
            authority_sha256=context,
        ),
        request_policy=GeminiRequestPolicyV1(
            cache="named_explicit" if named else "off"
        ),
        schema_text=schema.decode("utf-8"),
        schema_sha256=bytes_digest(schema),
        neutral_semantic_sha256=semantic_digest(
            "neutral-schema-semantics-v1", generate_output_schema(contract)
        ),
        projection=projection,
        sdk_config_fragment_text=(
            projection.sdk_config_fragment_text if projection else None
        ),
        repetition="omit" if native else "canonical_neutral",
        context_sha256=context,
    )
    return render_gemini_request(checked, template, request, lookup, output)


def render_request(
    spec: RunSpecification,
    template: str | None,
    request: PlannedRequest,
    lookup: Callable[[Literal["response", "pair"], str], ResponseItem | PairTask],
    *,
    ordinary: bool = False,
) -> RenderedGeminiPromptV1:
    return _render(
        require_gemini_batch(spec, ordinary=ordinary), template, request, lookup
    )


@dataclass(frozen=True)
class GeminiCompiledMember:
    prompt: bytes
    payload: bytes
    row: bytes
    output_commitment_sha256: str | None
    named_cache_prefix: CachePrefixV1 | None = None


def compile_member(
    spec: RunSpecification,
    request: PlannedRequest,
    lookup: Callable[[Literal["response", "pair"], str], ResponseItem | PairTask],
    *,
    member_key: str,
    template: str | None = None,
    native_fixture: bool = False,
    ordinary: bool = False,
) -> GeminiCompiledMember:
    """Compile the wire row and the output commitment for explicit thinking."""
    checked = require_gemini_batch(
        spec, native_fixture=native_fixture, ordinary=ordinary
    )
    if re.fullmatch(r"[0-9a-f]{64}", member_key) is None:
        raise ValueError("Gemini Developer Batch requires a sealed member key")
    rendered = _render(checked, template, request, lookup)
    values = _gemini_request_values(
        endpoint=checked.endpoint,
        model=checked.model,
        prompt=rendered.text,
        output=rendered.output_commitment,
        generation=checked.generation,
        batch=True,
    )
    payload = json.dumps(values, ensure_ascii=True, allow_nan=False).encode("utf-8")
    row = b'{"key":"' + member_key.encode("ascii") + b'","request":' + payload + b"}\n"
    output = rendered.output_commitment
    return GeminiCompiledMember(
        prompt=rendered.text.encode("utf-8"),
        payload=payload,
        row=row,
        output_commitment_sha256=output.commitment_sha256
        if output.reasoning_policy is not None
        or rendered.named_cache_prefix is not None
        else None,
        named_cache_prefix=rendered.named_cache_prefix,
    )


def compile_row(
    spec: RunSpecification,
    request: PlannedRequest,
    lookup: Callable[[Literal["response", "pair"], str], ResponseItem | PairTask],
    *,
    member_key: str,
    template: str | None = None,
    native_fixture: bool = False,
) -> bytes:
    """Compile one planned member. The native fixture describes offline bytes only."""
    return compile_member(
        spec,
        request,
        lookup,
        member_key=member_key,
        template=template,
        native_fixture=native_fixture,
    ).row
