"""Internal compiler for Gemini Developer Batch input file rows."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Literal

from judgmentllm.batch_models import GeminiBatchContextV1, GeminiBatchExecutionContextV1
from judgmentllm.config import RunSpecification, RunSpecV3, validate_run_spec
from judgmentllm.gemini_prompts import RenderedGeminiPromptV1, render_gemini_request
from judgmentllm.gemini_transport import (
    GeminiRequestPolicyV1,
    GeminiSelectionV1,
    OutputCommitmentV6,
    build_gemini_request_body,
    model_path,
    project_gemini_schema,
    validate_sampling,
)
from judgmentllm.google_sdk import GOOGLE_SDK_RUNTIME
from judgmentllm.models import PairTask, ResponseItem
from judgmentllm.native_schema import NativeProjectionScopeV1
from judgmentllm.native_selection import _features  # pyright: ignore[reportPrivateUsage]
from judgmentllm.output_contracts import generate_output_schema, serialize_output_schema
from judgmentllm.persistence.hashing import bytes_digest, semantic_digest
from judgmentllm.planning import PlannedRequest
from judgmentllm.providers.google_schema import GOOGLE_SDK_VERSION
from judgmentllm.transport import _contract  # pyright: ignore[reportPrivateUsage]

_JSON_SCHEMA: Literal["gemini.generate_content.response_json_schema"] = (
    "gemini.generate_content.response_json_schema"
)
GEMINI_BATCH_NATIVE_MODELS = frozenset({"gemini-3.5-flash-lite", "gemini-3.8-flash"})


def is_native_comparative(spec: RunSpecification) -> bool:
    return (
        isinstance(spec, RunSpecV3)
        and spec.task_kind == "pairwise"
        and spec.prompt.structured_output == "native"
    )


def _validate_native_output(spec: RunSpecV3) -> None:
    if spec.prompt.native_mechanism != _JSON_SCHEMA:
        raise ValueError(
            "Gemini Batch native output requires the JSON Schema mechanism"
        )
    if spec.model not in GEMINI_BATCH_NATIVE_MODELS:
        raise ValueError(
            "Gemini Batch native output is available offline with "
            "gemini-3.5-flash-lite or gemini-3.8-flash"
        )
    if spec.execution.grouping == "auto" or spec.prompt.output_order != "together":
        raise ValueError(
            "Gemini Batch native output requires explicit grouping and "
            "output_order: together"
        )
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
        or spec.prompt.cache_breakpoints is not None
    ):
        raise ValueError(
            "Gemini Batch native comparative output requires independent forced choices "
            "without explanations, bulk limits or cache breakpoints"
        )


def require_gemini_batch(
    spec: RunSpecification, *, native_fixture: bool = False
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
    if checked.execution.cache_policy != "off":
        raise ValueError("Gemini Developer Batch requires cache off")
    if checked.execution.tier is not None or checked.account_scope is not None:
        raise ValueError(
            "Gemini Developer Batch does not accept tier or account overrides"
        )
    if checked.generation is not None and checked.generation.reasoning is not None:
        raise ValueError("Gemini Developer Batch does not accept generation.reasoning")
    if checked.strict_capabilities:
        raise ValueError("Gemini Developer Batch serving capabilities are unverified")

    policy = checked.prompt.structured_output
    requested = checked.prompt.native_mechanism
    if native_fixture:
        if (policy, requested) != ("native", _JSON_SCHEMA):
            raise ValueError(
                "Gemini Batch native fixture requires the JSON Schema mechanism"
            )
    elif policy == "native":
        _validate_native_output(checked)
    model_path(checked.model)
    validate_sampling(checked.generation)
    return checked


def batch_context(spec: RunSpecification) -> GeminiBatchContextV1:
    return GeminiBatchContextV1(model=require_gemini_batch(spec).model)


def execution_context(spec: RunSpecification) -> GeminiBatchExecutionContextV1:
    checked = require_gemini_batch(spec)
    native = checked.prompt.structured_output == "native"
    if (
        checked.prompt.native_mechanism
        != (None if checked.prompt.structured_output == "text" else _JSON_SCHEMA)
        or checked.prompt.cache_breakpoints is not None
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


def _render(
    checked: RunSpecV3,
    template: str | None,
    request: PlannedRequest,
    lookup: Callable[[Literal["response", "pair"], str], ResponseItem | PairTask],
) -> RenderedGeminiPromptV1:
    # The existing projection profile and the Batch SDK runtime have separate identities.
    scope = NativeProjectionScopeV1(
        provider=checked.provider,
        endpoint=checked.endpoint,
        model=checked.model,
        model_scope="exact",
        sdk_package="google-genai",
        sdk_version=GOOGLE_SDK_VERSION,
        api_version="v1beta",
    )
    context = semantic_digest(
        "gemini-developer-native-batch-v1", [scope, GOOGLE_SDK_RUNTIME]
    )
    contract = _contract(checked, request, presentation_version=2)
    schema = serialize_output_schema(contract)
    native = checked.prompt.structured_output == "native"
    projection = (
        project_gemini_schema(contract, scope=scope, mechanism=_JSON_SCHEMA)
        if native
        else None
    )
    output = OutputCommitmentV6(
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
        request_policy=GeminiRequestPolicyV1(cache="off"),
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
) -> RenderedGeminiPromptV1:
    return _render(require_gemini_batch(spec), template, request, lookup)


def compile_member(
    spec: RunSpecification,
    request: PlannedRequest,
    lookup: Callable[[Literal["response", "pair"], str], ResponseItem | PairTask],
    *,
    member_key: str,
    template: str | None = None,
    native_fixture: bool = False,
) -> tuple[bytes, bytes, bytes]:
    """Return the exact prompt, request payload, and keyed upload row."""
    checked = require_gemini_batch(spec, native_fixture=native_fixture)
    if re.fullmatch(r"[0-9a-f]{64}", member_key) is None:
        raise ValueError("Gemini Developer Batch requires a sealed member key")
    rendered = _render(checked, template, request, lookup)
    payload = build_gemini_request_body(
        endpoint=checked.endpoint,
        model=checked.model,
        prompt=rendered.text,
        output=rendered.output_commitment,
        generation=checked.generation,
    )
    row = b'{"key":"' + member_key.encode("ascii") + b'","request":' + payload + b"}\n"
    return rendered.text.encode("utf-8"), payload, row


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
    _, _, row = compile_member(
        spec,
        request,
        lookup,
        member_key=member_key,
        template=template,
        native_fixture=native_fixture,
    )
    return row
