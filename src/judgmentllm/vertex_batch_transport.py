"""Compile the exact Vertex GenerateContent body and BigQuery member row."""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Literal, cast

from judgmentllm.config import RunSpecification, RunSpecV3, validate_run_spec
from judgmentllm.gemini_batch_transport import GeminiCompiledMember
from judgmentllm.models import PairTask, ResponseItem
from judgmentllm.native_schema import NativeProjectionScopeV1
from judgmentllm.native_selection import _features
from judgmentllm.output_contracts import (
    decode_assessment_output,
    generate_output_schema,
    serialize_output_schema,
)
from judgmentllm.persistence.hashing import bytes_digest, semantic_digest
from judgmentllm.planning import PlannedRequest
from judgmentllm.transport import _contract
from judgmentllm.vertex_batch_evidence import VertexBatchScope, encode_member
from judgmentllm.vertex_config import runtime_configuration
from judgmentllm.vertex_prompts import RenderedVertexPromptV1, render_vertex_request
from judgmentllm.vertex_registry import (
    VERTEX_API_VERSION,
    VERTEX_PRODUCTION_SDK_VERSION,
)
from judgmentllm.vertex_transport import (
    OutputCommitmentV7,
    VertexRequestPolicyV1,
    VertexSelectionV1,
    build_vertex_request_body,
    model_path,
    project_vertex_schema,
)

# The existing Vertex renderer consumes the same contracts for Batch and live.
# pyright: reportPrivateUsage=false

_SCHEMA = "vertex.generate_content.response_json_schema"


def configured_scope() -> VertexBatchScope:
    """Read nonsecret regional resource configuration without loading ADC."""
    runtime = runtime_configuration()
    number = os.environ.get("JUDGMENTLLM_VERTEX_BATCH_PROJECT_NUMBER", "")
    dataset = os.environ.get("JUDGMENTLLM_VERTEX_BATCH_DATASET", "")
    if runtime.project.isdecimal():
        raise ValueError("Set GOOGLE_CLOUD_PROJECT to the Cloud project ID")
    if not number or not dataset:
        raise ValueError(
            "Set JUDGMENTLLM_VERTEX_BATCH_PROJECT_NUMBER and JUDGMENTLLM_VERTEX_BATCH_DATASET"
        )
    return VertexBatchScope(runtime, number, dataset)


def require_vertex_batch(spec: RunSpecification) -> RunSpecV3:
    checked = validate_run_spec(spec)
    if not isinstance(checked, RunSpecV3) or (
        checked.provider,
        checked.endpoint,
        checked.execution.mode,
    ) != ("vertex", "models.generate_content", "batch_native"):
        raise ValueError(
            "Vertex Batch requires a Vertex GenerateContent V3 configuration"
        )
    if (
        checked.strict_capabilities
        or checked.account_scope is not None
        or checked.execution.tier is not None
        or checked.execution.cache_policy != "off"
        or checked.execution.grouping == "auto"
        or checked.prompt.cache_breakpoints is not None
        or (checked.prompt.structured_output, checked.prompt.native_mechanism)
        != ("native", _SCHEMA)
        or checked.generation is not None
        and checked.generation.reasoning is not None
    ):
        raise ValueError(
            "Vertex Batch requires explicit native JSON Schema and grouping"
        )
    if checked.task_kind == "pairwise" and (
        checked.allow_ties
        or checked.execution.explanations
        or checked.execution.grouping != "independent"
    ):
        raise ValueError("Vertex comparative Batch requires independent forced choices")
    model_path(checked.model)
    return checked


def render_request(
    spec: RunSpecification,
    scope: VertexBatchScope,
    template: str | None,
    request: PlannedRequest,
    lookup: Callable[[Literal["response", "pair"], str], ResponseItem | PairTask],
) -> RenderedVertexPromptV1:
    checked = require_vertex_batch(spec)
    contract = _contract(checked, request, presentation_version=2)
    identity = NativeProjectionScopeV1(
        provider="vertex",
        endpoint=checked.endpoint,
        model=checked.model,
        model_scope="exact",
        sdk_package="google-genai",
        sdk_version=VERTEX_PRODUCTION_SDK_VERSION,
        api_version=VERTEX_API_VERSION,
    )
    authority = semantic_digest(
        "vertex-native-batch-output-scope-v1", [scope.scope_sha256, identity]
    )
    schema = serialize_output_schema(contract)
    projection = project_vertex_schema(contract, scope=identity, mechanism=_SCHEMA)
    output = OutputCommitmentV7(
        scope=identity,
        route_sha256=scope.scope_sha256,
        contract=contract,
        selection=VertexSelectionV1(
            kind="qualification_probe",
            policy="native",
            requested_mechanism=_SCHEMA,
            mechanism=_SCHEMA,
            authority_kind="qualification_probe",
            features=_features(contract),
            authority_sha256=authority,
        ),
        request_policy=VertexRequestPolicyV1(cache="off"),
        schema_text=schema.decode("utf-8"),
        schema_sha256=bytes_digest(schema),
        neutral_semantic_sha256=semantic_digest(
            "neutral-schema-semantics-v1", generate_output_schema(contract)
        ),
        projection=projection,
        sdk_config_fragment_text=projection.sdk_config_fragment_text,
        repetition="omit",
        context_sha256=authority,
    )
    return render_vertex_request(checked, template, request, lookup, output)


def compile_member(
    spec: RunSpecification,
    scope: VertexBatchScope,
    request: PlannedRequest,
    lookup: Callable[[Literal["response", "pair"], str], ResponseItem | PairTask],
    *,
    member_key: str,
    template: str | None = None,
) -> GeminiCompiledMember:
    """Keep the scalar scientific key outside the body Vertex gives the model."""
    rendered = render_request(spec, scope, template, request, lookup)
    output = rendered.output_commitment
    payload = build_vertex_request_body(
        endpoint=spec.endpoint,
        model=spec.model,
        prompt=rendered.text,
        output=output,
        generation=spec.generation,
    )
    row = encode_member(
        member_key, cast(dict[str, object], decode_assessment_output(payload))
    )
    return GeminiCompiledMember(
        prompt=rendered.text.encode("utf-8"),
        payload=payload,
        row=row,
        output_commitment_sha256=output.commitment_sha256,
    )
