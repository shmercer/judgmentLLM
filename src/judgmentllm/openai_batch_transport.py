"""Credential-free OpenAI Batch compilation using the shared generative body."""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module, metadata
from typing import Literal

from pydantic import field_validator

from judgmentllm.batch_models import (
    OPENAI_ORDINARY_RESULT_RECORD_BYTES,
    OPENAI_STUDY_MAX_INPUT_BYTES,
    OPENAI_STUDY_MAX_REQUESTS,
    OpenAIBatchContextV1,
    OpenAIJobOptionsV1,
    OpenAIOrdinaryPartitionV1,
)
from judgmentllm.cache_policy import (
    OPENAI_CACHE_MECHANISM,
    OPENAI_RESPONSES_BATCH_NATIVE_MODELS,
    validate_openai_explicit_scope,
    validate_openai_off,
)
from judgmentllm.config import RunSpecification, RunSpecV3
from judgmentllm.models import PairTask, ResponseItem
from judgmentllm.native_schema import NativeProjectionScopeV1
from judgmentllm.native_selection import _features
from judgmentllm.output_contracts import generate_output_schema, serialize_output_schema
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.planning import PlannedRequest
from judgmentllm.preparation.session import RequestDependency
from judgmentllm.production_prompts import RenderedProductionPromptV1
from judgmentllm.production_transport import (
    OutputCommitmentV4,
    ProductionSelectionV1,
    build_openai_request_body,
)
from judgmentllm.providers.openai_schema import project_openai_schema
from judgmentllm.providers.protocol import PreparedRequest
from judgmentllm.providers.reasoning import build_reasoning_policy
from judgmentllm.service_tiers import service_policy
from judgmentllm.transport import _contract

# Shared pure builders preserve numeric values, omission and prompt protections.
# pyright: reportPrivateUsage=false

SDK_VERSION = "3.42.1"
ROUTES = {"responses": "/v1/responses", "chat.completions": "/v1/chat/completions"}
BATCH_FILES_EXPIRY_SECONDS = 2_592_000


def require_sdk() -> None:
    """Check actual distribution AND loaded module, before wire work or secrets."""
    from judgmentllm.providers.openai import OpenAIReadinessError

    try:
        installed = metadata.version("openai")
    except metadata.PackageNotFoundError:
        raise OpenAIReadinessError("missing_extra") from None
    if installed != SDK_VERSION:
        raise OpenAIReadinessError("sdk_scope_mismatch")
    if getattr(import_module("openai"), "__version__", None) != SDK_VERSION:
        raise OpenAIReadinessError("sdk_scope_mismatch")


def is_native_comparative(spec: RunSpecification) -> bool:
    return (
        isinstance(spec, RunSpecV3)
        and spec.task_kind == "pairwise"
        and spec.prompt.structured_output == "native"
    )


def require_openai_batch(spec: RunSpecification) -> RunSpecV3:
    if (
        not isinstance(spec, RunSpecV3)
        or spec.provider != "openai"
        or spec.endpoint not in ROUTES
        or spec.execution.mode != "batch_native"
        or spec.execution.tier is not None
        or spec.execution.bulk_limits is not None
    ):
        raise ValueError("OpenAI Batch requires V3 generative and no tier/bulk limits")
    if spec.prompt.structured_output == "native" and (
        spec.endpoint != "responses"
        or spec.prompt.native_mechanism != OPENAI_CACHE_MECHANISM
    ):
        raise ValueError(
            "OpenAI Batch native output requires Responses with openai.responses.text.format"
        )
    if is_native_comparative(spec):
        if spec.model not in OPENAI_RESPONSES_BATCH_NATIVE_MODELS:
            from judgmentllm.lifecycle_models import LifecycleError

            raise LifecycleError(
                "unsupported_capability",
                "The OpenAI native comparative Batch seal supports "
                "gpt-6-luna and gpt-6.1-terra",
            )
        if (
            spec.allow_ties
            or spec.execution.explanations
            or spec.execution.grouping != "independent"
        ):
            raise ValueError(
                "OpenAI native comparative Batch requires independent forced choices "
                "and explanations disabled"
            )
        if spec.generation is not None and (
            spec.generation.temperature is not None or spec.generation.top_p is not None
        ):
            raise ValueError(
                "OpenAI native comparative Batch requires generation.temperature "
                "and generation.top_p to be omitted"
            )
    if spec.prompt.structured_output == "auto" and spec.strict_capabilities:
        raise ValueError(
            "OpenAI Batch strict auto requires serving capability evidence"
        )
    scope = scope_for(spec.endpoint, spec.model)
    if spec.cache_policy_version == 3 and spec.execution.cache_policy == "explicit":
        validate_openai_explicit_scope(scope)
    elif spec.execution.cache_policy == "off" and spec.prompt.cache_breakpoints is None:
        validate_openai_off(scope)
    else:
        raise ValueError(
            "OpenAI Batch requires cache OFF or the explicit study candidate"
        )
    return spec


def ordinary_partition(
    spec: RunSpecification, *, offline_explicit: bool = False
) -> OpenAIOrdinaryPartitionV1 | None:
    if (
        isinstance(spec, RunSpecV3)
        and spec.provider == "openai"
        and spec.endpoint == "responses"
        and spec.prompt.structured_output == "native"
        and (
            spec.execution.cache_policy == "off"
            or (offline_explicit and spec.cache_policy_version == 3)
        )
        and spec.capture == "full"
        and spec.generation is not None
        and spec.generation.max_output_tokens is not None
        and spec.generation.temperature is None
        and spec.generation.top_p is None
    ):
        return _ordinary_job_partition(spec.model, OpenAIJobOptionsV1())
    return None


def _ordinary_job_partition(
    model: str, options: OpenAIJobOptionsV1
) -> OpenAIOrdinaryPartitionV1:
    # Lowest documented eligible paid tier, checked 2026-12-14.
    # https://developers.openai.com/api/docs/models/gpt-6-luna
    # https://developers.openai.com/api/docs/models/gpt-6.1-terra
    baseline = {"gpt-6-luna": 20_000_000, "gpt-6.1-terra": 3_000_000}
    requests = min(options.max_requests, OPENAI_STUDY_MAX_REQUESTS)
    queue_tokens = options.queue_input_tokens or baseline.get(model)
    return OpenAIOrdinaryPartitionV1(
        envelope_version=3,
        max_requests=requests,
        max_input_bytes=min(options.max_input_bytes, OPENAI_STUDY_MAX_INPUT_BYTES),
        max_result_source_bytes=requests * OPENAI_ORDINARY_RESULT_RECORD_BYTES,
        queue_input_tokens=queue_tokens,
        utilization_percent=options.utilization_percent
        if queue_tokens is not None
        else None,
        queue_source=(
            "caller" if options.queue_input_tokens else "openai_build_2026_12"
        )
        if queue_tokens is not None
        else None,
        original_admission="provider_capacity" if queue_tokens is None else None,
        requested=options,
    )


def ordinary_partition_override(
    spec: RunSpecification,
    options: OpenAIJobOptionsV1,
    *,
    offline_explicit: bool = False,
) -> OpenAIOrdinaryPartitionV1:
    if ordinary_partition(spec, offline_explicit=offline_explicit) is None:
        raise ValueError(
            "OpenAI job options require native Responses Batch, full capture and an output cap"
        )
    return _ordinary_job_partition(spec.model, options)


def scope_for(endpoint: str, model: str) -> NativeProjectionScopeV1:
    return NativeProjectionScopeV1(
        provider="openai",
        endpoint=endpoint,
        model=model,
        model_scope="exact",
        sdk_package="openai",
        sdk_version=SDK_VERSION,
    )


def batch_context(spec: RunSpecification) -> OpenAIBatchContextV1:
    checked = require_openai_batch(spec)
    return OpenAIBatchContextV1.model_validate(
        dict(endpoint=checked.endpoint, model=checked.model)
    )


def native_responses_authority(context: OpenAIBatchContextV1) -> str:
    return semantic_digest("openai-responses-batch-schema-v1", context)


def build_output(spec: RunSpecification, request: PlannedRequest) -> OutputCommitmentV4:
    checked = require_openai_batch(spec)
    require_sdk()
    context = batch_context(checked)
    scope = scope_for(checked.endpoint, checked.model)
    contract = _contract(checked, request, presentation_version=2)
    raw = serialize_output_schema(contract)
    native = checked.prompt.structured_output == "native"
    projection = project_openai_schema(contract, scope=scope) if native else None
    authority = (
        native_responses_authority(context)
        if native
        else semantic_digest("openai-batch-authority-v1", context)
    )
    return OutputCommitmentV4(
        cache_policy_version=checked.cache_policy_version,
        cache_breakpoints=(
            tuple(checked.prompt.cache_breakpoints)
            if checked.prompt.cache_breakpoints is not None
            else None
        ),
        reasoning_policy=build_reasoning_policy(
            checked,
            scope,
            ordinary=ordinary_partition(checked) is not None,
        ),
        service_policy=service_policy(checked),
        scope=scope,
        contract=contract,
        selection=ProductionSelectionV1(
            kind="qualification_probe" if native else "text",
            policy=checked.prompt.structured_output,
            requested_mechanism=checked.prompt.native_mechanism,
            mechanism=OPENAI_CACHE_MECHANISM if native else "text",
            native_support="unknown",
            authority_kind="qualification_probe" if native else "unqualified",
            features=_features(contract),
            authority_sha256=authority,
        ),
        schema_text=raw.decode("utf-8"),
        schema_sha256=bytes_digest(raw),
        neutral_semantic_sha256=semantic_digest(
            "neutral-schema-semantics-v1", generate_output_schema(contract)
        ),
        projection=projection,
        sdk_config_fragment_text=(
            projection.format_fragment_text if projection is not None else None
        ),
        repetition="omit" if native else "canonical_neutral",
        context_sha256=authority,
    )


class PreparedOpenAIBatchRequest(PreparedRequest):
    preparation_version: Literal[10] = 10
    output_commitment: OutputCommitmentV4

    @field_validator("preparation_version", mode="before")
    @classmethod
    def exact_version(cls, value: object) -> object:
        if type(value) is not int or value != 10:
            raise ValueError("OpenAI Batch preparation version must be integer 10")
        return value


def row_framing(member_key: str, endpoint: str) -> tuple[bytes, bytes]:
    return (
        b'{"custom_id":'
        + canonical_bytes(member_key)
        + b',"method":"POST","url":'
        + canonical_bytes(ROUTES[endpoint])
        + b',"body":',
        b"}\n",
    )


def encode_row(member_key: str, wire: PreparedOpenAIBatchRequest) -> bytes:
    # Splice the exact shared body bytes, preserving integer/float representation.
    prefix, suffix = row_framing(member_key, wire.endpoint)
    return prefix + wire.payload + suffix


def compile_request(
    spec: RunSpecification,
    dependency: RequestDependency,
    rendered: RenderedProductionPromptV1,
    *,
    payload_byte_limit: int | None = None,
) -> PreparedOpenAIBatchRequest:
    checked = require_openai_batch(spec)
    require_sdk()
    output = build_output(checked, dependency.request)
    if rendered.output_commitment != output:
        raise ValueError("Batch prompt/output commitment differs")
    payload = build_openai_request_body(
        endpoint=checked.endpoint,
        model=checked.model,
        prompt=rendered.text,
        output=output,
        generation=checked.generation,
        cache=rendered.explicit_cache,
        byte_limit=payload_byte_limit,
    )
    return PreparedOpenAIBatchRequest(
        request_uid=dependency.request.request_uid,
        task_ids=tuple(task.task_id for task in dependency.request.tasks),
        dependency_sha256=dependency.dependency_sha256,
        prompt_sha256=bytes_digest(rendered.text.encode("utf-8")),
        payload_sha256=bytes_digest(payload),
        provider="openai",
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
) -> RenderedProductionPromptV1:
    from judgmentllm.production_prompts import render_production_request

    return render_production_request(
        require_openai_batch(spec),
        template,
        request,
        lookup,
        build_output(spec, request),
    )
