"""Documented native assessment support, separate from study acceptance."""

from typing import Literal

from judgmentllm.config import GenerationSpec, RunSpecV3
from judgmentllm.generation import GenerationCapabilities, GenerationParameterCapability
from judgmentllm.models import StrictModel
from judgmentllm.native_schema import NativeProjectionScopeV1
from judgmentllm.native_selection import NativeFeature, _features  # pyright: ignore[reportPrivateUsage]
from judgmentllm.output_contracts import AssessmentOutputContract, RubricOutputContract
from judgmentllm.persistence.hashing import semantic_digest
from judgmentllm.service_tiers import ServicePolicyV2

# The SDK/API route determines whether the request can be projected. A model
# identifier is preserved on the wire and may be rejected by the provider.
_ROUTES: dict[tuple[str | None, ...], str] = {
    ("openai", "responses", "openai", "3.42.1", None): "openai.responses.text.format",
    (
        "anthropic",
        "messages",
        "anthropic",
        "2.3.0",
        "2026-10-21",
    ): "anthropic.messages.output_config.format",
    (
        "gemini",
        "models.generate_content",
        "google-genai",
        "3.5.0",
        "v1beta",
    ): "gemini.generate_content.response_json_schema",
}
# Keep Package G's exact documentary hash for every previously admitted scope.
_LEGACY_OUTPUT_LIMITS: dict[tuple[str, str | None], int] = {
    ("openai", "gpt-6-luna"): 128_000,
    ("anthropic", "claude-haiku-5-5"): 128_000,
    ("gemini", "gemini-3.5-flash-lite"): 65_536,
}
_LEGACY_FEATURES = (
    ("rubric_scores", "rubric_grouped", "assessment_presentation_v2"),
    ("pairwise_forced_choice", "assessment_presentation_v2"),
)
_FEATURES: frozenset[NativeFeature] = frozenset(
    {
        "assessment_presentation_v2",
        "rubric_scores",
        "rubric_grouped",
        "rubric_explanations_together",
        "rubric_scores_first",
        "rubric_explanations_first",
        "pairwise_forced_choice",
    }
)


class ExecutionCapabilitiesV1(StrictModel):
    """Offline discovery for clients that defer admission to the backend."""

    capability_contract_version: Literal[1] = 1
    features: tuple[str, ...] = (
        "ordinary-native-live",
        "ordinary-native-batch",
        "managed-execution-controls-v1",
        "managed-native-batch-openai-cancel-v1",
        "managed-native-batch-anthropic-cancel-v1",
        "bound-openai-independent-choice-v1",
        "openai-explicit-cache-live",
        "anthropic-explicit-cache-live",
        "openai-explicit-cache-batch",
        "anthropic-explicit-cache-batch",
        "gemini-explicit-cache-live",
        "gemini-explicit-cache-batch",
    )


def ordinary_native_output_defaults() -> dict[str, dict[str, str]]:
    """Unique mechanism defaults for the coordinated ordinary R workflow."""
    defaults: dict[str, dict[str, str]] = {}
    for (provider, endpoint, *_), mechanism in _ROUTES.items():
        modes = (
            ("batch_native",)
            if provider == "gemini"
            else (
                "live",
                "bulk_live",
                "batch_native",
            )
        )
        defaults[f"{provider}/{endpoint}"] = dict.fromkeys(modes, mechanism)
    return defaults


def _route(scope: NativeProjectionScopeV1) -> str | None:
    if scope.model_scope != "exact":
        return None
    return _ROUTES.get(
        (
            scope.provider,
            scope.endpoint,
            scope.sdk_package,
            scope.sdk_version,
            scope.api_version,
        )
    )


def _ordinary_native_request(spec: RunSpecV3) -> bool:
    return (
        spec.execution.mode in {"live", "bulk_live"}
        and spec.prompt.structured_output == "native"
        and (
            spec.execution.cache_policy == "off"
            or spec.provider in {"anthropic", "gemini"}
            and spec.cache_policy_version == 3
        )
        and spec.account_scope is None
    )


def documented_native_rubric(spec: RunSpecV3, scope: NativeProjectionScopeV1) -> bool:
    """Recognize a native rubric route before the exact schema is projected."""
    route = _route(scope)
    return (
        route is not None
        and spec.prompt.native_mechanism == route
        and _ordinary_native_request(spec)
        and spec.rubric is not None
    )


def ordinary_native_authority(
    spec: RunSpecV3,
    scope: NativeProjectionScopeV1,
    contract: AssessmentOutputContract,
    service: ServicePolicyV2 | None,
) -> str | None:
    if not _ordinary_native_request(spec):
        return None
    return native_capability_sha256(
        scope, contract, spec.prompt.native_mechanism, service, spec.generation
    )


def native_capability_sha256(
    scope: NativeProjectionScopeV1,
    contract: AssessmentOutputContract,
    mechanism: str | None,
    service: ServicePolicyV2 | None,
    generation: GenerationSpec | None,
) -> str | None:
    route = _route(scope)
    features = _features(contract)
    max_output_tokens = _LEGACY_OUTPUT_LIMITS.get((scope.provider, scope.model))
    if (
        route is None
        or mechanism != route
        or contract.presentation_version != 2
        or not _FEATURES.issuperset(features)
        or service is None
        or service.provider != scope.provider
        or service.account_scope is not None
        or (
            generation is not None
            and generation.max_output_tokens is not None
            and max_output_tokens is not None
            and generation.max_output_tokens > max_output_tokens
        )
    ):
        return None
    commitment = {
        "scope": scope.model_dump(mode="json"),
        "mechanism": mechanism,
        "features": list(features),
        "max_output_tokens": max_output_tokens,
    }
    if (
        max_output_tokens is not None
        and features in _LEGACY_FEATURES
        and service.requested_tier is None
        and (
            generation is None
            or generation.reasoning is None
            and generation.temperature is None
            and generation.top_p is None
        )
        and (
            not isinstance(contract, RubricOutputContract) or len(contract.traits) <= 12
        )
    ):
        return semantic_digest(
            "documented-native-assessment-capability-v1",
            {**commitment, "grouped_trait_limit": 12},
        )
    return semantic_digest(
        "documented-native-assessment-capability-v2",
        {
            **commitment,
            "service": service,
            "generation": generation,
        },
    )


def openai_native_generation_capabilities(
    spec: RunSpecV3,
    scope: NativeProjectionScopeV1,
) -> GenerationCapabilities | None:
    """Supply the documented output cap for strict OpenAI native validation."""
    route = _route(scope)
    if (
        scope.provider != "openai"
        or route is None
        or not _ordinary_native_request(spec)
        or spec.prompt.native_mechanism != route
    ):
        return None
    known_default_reasoning = (
        scope.provider,
        scope.model,
    ) in _LEGACY_OUTPUT_LIMITS and (
        spec.generation is None or spec.generation.reasoning is None
    )
    sampling = GenerationParameterCapability(
        supported=False if known_default_reasoning else None
    )
    return GenerationCapabilities(
        provider=scope.provider,
        endpoint=scope.endpoint,
        model=spec.model,
        temperature=sampling,
        top_p=sampling,
        max_output_tokens=GenerationParameterCapability(
            supported=True,
            minimum=1,
            maximum=_LEGACY_OUTPUT_LIMITS.get((scope.provider, scope.model)),
        ),
        source="openai.responses.documented-native-assessment-v1",
        fixture_tested=True,
        live_qualified=False,
    )
