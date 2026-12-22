"""Documented native assessment support, separate from study acceptance."""

from judgmentllm.config import GenerationSpec, RunSpecV3
from judgmentllm.generation import GenerationCapabilities, GenerationParameterCapability
from judgmentllm.native_schema import NativeProjectionScopeV1
from judgmentllm.native_selection import _features  # pyright: ignore[reportPrivateUsage]
from judgmentllm.output_contracts import AssessmentOutputContract, RubricOutputContract
from judgmentllm.persistence.hashing import semantic_digest
from judgmentllm.service_tiers import ServicePolicyV2

# Ordinary V3 live and bulk-live use the same provider request schema. These
# are the pinned SDK/API scopes checked against the provider documentation and
# offline wire fixtures. Study acceptance is recorded separately.
_ROUTES: dict[tuple[str | None, ...], tuple[str, int]] = {
    ("openai", "responses", "gpt-6-luna", "openai", "3.42.1", None): (
        "openai.responses.text.format",
        128_000,
    ),
    ("anthropic", "messages", "claude-haiku-5-5", "anthropic", "2.3.0", "2026-10-21"): (
        "anthropic.messages.output_config.format",
        128_000,
    ),
    (
        "gemini",
        "models.generate_content",
        "gemini-3.5-flash-lite",
        "google-genai",
        "3.5.0",
        "v1beta",
    ): ("gemini.generate_content.response_json_schema", 65_536),
}
_FEATURES = (
    ("rubric_scores", "rubric_grouped", "assessment_presentation_v2"),
    ("pairwise_forced_choice", "assessment_presentation_v2"),
)
_GROUPED_TRAIT_LIMIT = 12


def _route(scope: NativeProjectionScopeV1) -> tuple[str, int] | None:
    return _ROUTES.get(
        (
            scope.provider,
            scope.endpoint,
            scope.model,
            scope.sdk_package,
            scope.sdk_version,
            scope.api_version,
        )
    )


def _ordinary_native_request(spec: RunSpecV3) -> bool:
    return (
        spec.execution.mode in {"live", "bulk_live"}
        and spec.prompt.structured_output == "native"
        and spec.execution.cache_policy == "off"
        and spec.execution.tier is None
        and spec.account_scope is None
    )


def documented_native_grouping(spec: RunSpecV3, scope: NativeProjectionScopeV1) -> bool:
    """Recognize grouping in structural planning; projection checks the full contract."""
    route = _route(scope)
    return (
        route is not None
        and spec.prompt.native_mechanism == route[0]
        and _ordinary_native_request(spec)
        and spec.rubric is not None
        and 2 <= len(spec.rubric.traits) <= _GROUPED_TRAIT_LIMIT
        and not spec.execution.explanations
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
    if (
        route is None
        or mechanism != route[0]
        or features not in _FEATURES
        or service is None
        or service.provider != scope.provider
        or service.requested_tier is not None
        or service.account_scope is not None
        or service.tier != "standard"
        or (
            isinstance(contract, RubricOutputContract)
            and len(contract.traits) > _GROUPED_TRAIT_LIMIT
        )
        or (
            generation is not None
            and (
                generation.reasoning is not None
                or generation.temperature is not None
                or generation.top_p is not None
                or (
                    generation.max_output_tokens is not None
                    and not 1 <= generation.max_output_tokens <= route[1]
                )
            )
        )
    ):
        return None
    return semantic_digest(
        "documented-native-assessment-capability-v1",
        {
            "scope": scope.model_dump(mode="json"),
            "mechanism": mechanism,
            "features": list(features),
            "grouped_trait_limit": _GROUPED_TRAIT_LIMIT,
            "max_output_tokens": route[1],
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
        or spec.prompt.native_mechanism != route[0]
    ):
        return None
    return GenerationCapabilities(
        provider=scope.provider,
        endpoint=scope.endpoint,
        model=spec.model,
        temperature=GenerationParameterCapability(supported=False),
        top_p=GenerationParameterCapability(supported=False),
        max_output_tokens=GenerationParameterCapability(
            supported=True, minimum=1, maximum=route[1]
        ),
        source="openai.responses.documented-native-assessment-v1",
        fixture_tested=True,
        live_qualified=False,
    )
