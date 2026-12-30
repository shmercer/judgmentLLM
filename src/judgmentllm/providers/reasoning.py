"""Adapter-owned reasoning mappings for documented models and ordinary SDK routes."""

from __future__ import annotations

from typing import Any

from judgmentllm.config import GenerationSpec, RunSpecification, RunSpecV3
from judgmentllm.generation import GenerationCapabilities, GenerationParameterCapability
from judgmentllm.native_schema import NativeProjectionScopeV1
from judgmentllm.reasoning import (
    ReasoningCapabilities,
    ReasoningEffort,
    ReasoningMode,
    ReasoningPolicyV1,
    ReasoningQualificationScopeV1,
    control_errors,
)
from judgmentllm.service_tiers import ServicePolicyV2

_OPENAI = ("gpt-6-luna", "gpt-6.1-terra")
_ANTHROPIC = ("claude-haiku-5-5", "claude-sonnet-5-5")
_GEMINI = ("gemini-3.5-flash-lite", "gemini-3.8-flash")


def documented_controls(
    spec: RunSpecification,
    scope: NativeProjectionScopeV1,
    *,
    anthropic_batch: bool = False,
) -> ReasoningCapabilities | None:
    """Exact route/SDK facts; never infer support from a model family."""
    identity = (spec.provider, spec.endpoint, spec.model)
    requested = spec.generation.reasoning if spec.generation is not None else None
    return _documented_controls(
        identity,
        scope,
        getattr(spec.prompt, "native_mechanism", None),
        getattr(spec, "account_scope", None),
        spec.execution.tier,
        anthropic_batch=anthropic_batch,
        requested_mode=requested.mode if requested is not None else None,
    )


def _documented_controls(
    identity: tuple[str, str, str],
    scope: NativeProjectionScopeV1,
    mechanism: str | None,
    account_scope: str | None,
    requested_tier: str | None,
    *,
    anthropic_batch: bool = False,
    requested_mode: ReasoningMode | None = None,
) -> ReasoningCapabilities | None:
    if identity != (scope.provider, scope.endpoint, scope.model):
        raise ValueError("reasoning capability scope differs")
    provider, _, model = identity
    efforts: tuple[ReasoningEffort, ...]
    modes: tuple[ReasoningMode, ...]
    restricted: tuple[ReasoningMode, ...] = ()
    if identity[:2] == ("openai", "responses") and model in _OPENAI:
        expected = ("openai", "3.42.1", None)
        api = "openai-v1"
        efforts = ("none", "low", "medium", "high", "xhigh", "max")
        modes = ("standard", "pro")
        default_effort: ReasoningEffort = "medium"
        default_mode: ReasoningMode | None = "standard"
        sampling: tuple[ReasoningEffort, ...] = ("none",)
        api_field = sdk_field = "reasoning.effort"
        urls = (
            "https://developers.openai.com/api/docs/models/" + model,
            "https://developers.openai.com/api/docs/guides/reasoning",
            "https://developers.openai.com/api/docs/guides/latest-model",
        )
    elif identity[:2] == ("anthropic", "messages") and model in _ANTHROPIC:
        expected = ("anthropic", "2.3.0", "2026-10-21")
        api = "2026-10-21"
        efforts = ("low", "medium", "high", "xhigh", "max")
        modes = ("adaptive",)
        alternate_mode: ReasoningMode = (
            "disabled" if model == _ANTHROPIC[0] else "between_tools"
        )
        # The original adaptive Batch policy remains byte-for-byte verifiable.
        # The alternate capability is carried only by an exact new explicit intent.
        if not anthropic_batch or requested_mode == alternate_mode:
            modes += (alternate_mode,)
        restricted = modes[1:]
        default_effort = "medium" if model == _ANTHROPIC[0] else "high"
        default_mode = "adaptive"
        sampling = ()
        api_field = sdk_field = "output_config.effort"
        urls = (
            "https://platform.claude.com/docs/en/build-with-claude/effort",
            "https://platform.claude.com/docs/en/build-with-claude/thinking",
            "https://platform.claude.com/docs/en/api/messages/create",
        )
    elif identity[:2] == ("gemini", "models.generate_content") and model in _GEMINI:
        expected = (
            "google-genai",
            "3.5.0" if scope.sdk_version == "3.5.0" else "2.34.0",
            "v1beta",
        )
        api = "v1beta"
        efforts = (
            ("minimal", "low", "medium", "high")
            if model == _GEMINI[0]
            else ("low", "medium", "high")
        )
        modes = ()
        default_effort = "minimal" if model == _GEMINI[0] else "medium"
        default_mode = None
        sampling = efforts
        api_field = "generationConfig.thinkingConfig.thinkingLevel"
        sdk_field = "generationConfig.thinkingConfig.thinking_level"
        urls = (
            "https://ai.google.dev/gemini-api/docs/thinking?generate-content=true",
            "https://ai.google.dev/gemini-api/docs/gemini-3",
            "https://protobuf.dev/programming-guides/json/#field-names-as-json-keys",
        )
    else:
        return None
    if (scope.sdk_package, scope.sdk_version, scope.api_version) != expected:
        return None
    allowed = {
        "openai": (None, "openai.responses.text.format"),
        "anthropic": (None, "anthropic.messages.output_config.format"),
        "gemini": (
            None,
            "gemini.generate_content.response_schema",
            "gemini.generate_content.response_json_schema",
        ),
    }
    if mechanism not in allowed[provider]:
        return None
    return ReasoningCapabilities(
        sdk_package=expected[0],
        sdk_version=expected[1],
        api_version=api,
        native_mechanism=mechanism,
        account_scope=account_scope,
        requested_tier=requested_tier,
        efforts=efforts,
        modes=modes,
        documented_default_effort=default_effort,
        documented_default_mode=default_mode,
        api_effort_field=api_field,
        sdk_effort_field=sdk_field,
        sampling_efforts=sampling,
        restricted_modes=restricted,
        documentation_urls=urls,
    )


def _sdk_controls(
    scope: NativeProjectionScopeV1,
    mechanism: str | None,
    requested_tier: str | None,
    *,
    anthropic_batch: bool = False,
) -> ReasoningCapabilities | None:
    """Describe fields the installed route can encode without asserting a model default."""
    route = (
        scope.provider,
        scope.endpoint,
        scope.sdk_package,
        scope.sdk_version,
        scope.api_version,
    )
    efforts: tuple[ReasoningEffort, ...]
    modes: tuple[ReasoningMode, ...]
    if route == ("openai", "responses", "openai", "3.42.1", None):
        native = "openai.responses.text.format"
        api = "openai-v1"
        efforts = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
        modes = ("standard", "pro")
        api_field = sdk_field = "reasoning.effort"
        url = "https://developers.openai.com/api/docs/guides/reasoning"
    elif route == ("anthropic", "messages", "anthropic", "2.3.0", "2026-10-21"):
        native = "anthropic.messages.output_config.format"
        api = "2026-10-21"
        efforts = ("low", "medium", "high", "xhigh", "max")
        modes = (
            ("adaptive",)
            if anthropic_batch
            else ("adaptive", "disabled", "between_tools")
        )
        api_field = sdk_field = "output_config.effort"
        url = "https://platform.claude.com/docs/en/api/messages/create"
    elif (
        route[:3] == ("gemini", "models.generate_content", "google-genai")
        and route[3] in {"2.34.0", "3.5.0"}
        and route[4] == "v1beta"
    ):
        # The retained projection scope is 2.34.0. The current SDK projects
        # the same thinkingConfig field on the ordinary GenerateContent path.
        native = "gemini.generate_content.response_json_schema"
        api = "v1beta"
        efforts = ("minimal", "low", "medium", "high", "xhigh")
        modes = ()
        api_field = "generationConfig.thinkingConfig.thinkingLevel"
        sdk_field = "generationConfig.thinkingConfig.thinking_level"
        url = "https://aistudio.google.com/docs/thinking?generate-content=true"
    else:
        return None
    if mechanism not in (None, native) or scope.model_scope != "exact":
        return None
    assert scope.sdk_package is not None and scope.sdk_version is not None
    return ReasoningCapabilities(
        sdk_package=scope.sdk_package,
        sdk_version=scope.sdk_version,
        api_version=api,
        native_mechanism=mechanism,
        account_scope=None,
        requested_tier=requested_tier,
        efforts=efforts,
        modes=modes,
        documented_default_effort=None,
        documented_default_mode=None,
        api_effort_field=api_field,
        sdk_effort_field=sdk_field,
        sampling_efforts=(),
        documentation_urls=(url,),
        sdk_shape_only=True,
    )


def _ordinary_sdk_controls(
    spec: RunSpecification,
    scope: NativeProjectionScopeV1,
    *,
    anthropic_batch: bool = False,
) -> ReasoningCapabilities | None:
    if (
        not isinstance(spec, RunSpecV3)
        or spec.execution.mode not in {"live", "bulk_live", "batch_native"}
        or spec.account_scope is not None
        or (spec.provider, spec.endpoint, spec.model)
        != (scope.provider, scope.endpoint, scope.model)
    ):
        return None
    return _sdk_controls(
        scope,
        spec.prompt.native_mechanism,
        spec.execution.tier,
        anthropic_batch=anthropic_batch,
    )


def generation_capabilities(
    spec: RunSpecification,
    scope: NativeProjectionScopeV1,
    existing: GenerationCapabilities | None,
    *,
    anthropic_batch: bool = False,
    ordinary: bool = False,
) -> GenerationCapabilities | None:
    """Augment only requests involving the new control or conditional sampling.

    Omitted-control requests retain their original capability serialization.
    Native feature/account/tier authority is checked independently.
    """
    settings = spec.generation
    if settings is None:
        return existing
    sdk = (
        _ordinary_sdk_controls(spec, scope, anthropic_batch=anthropic_batch)
        if ordinary
        else None
    )
    reasoning_or_sampling = any(
        value is not None
        for value in (settings.reasoning, settings.temperature, settings.top_p)
    )
    facts = (
        documented_controls(spec, scope, anthropic_batch=anthropic_batch)
        if reasoning_or_sampling
        else None
    )
    if facts is None:
        facts = sdk if settings.reasoning is not None else None
    if facts is None and (
        sdk is None
        or not any(
            getattr(settings, name) is not None
            for name in ("temperature", "top_p", "max_output_tokens")
        )
    ):
        return existing
    data: dict[str, Any] = (
        dict(existing)
        if existing is not None
        else dict(provider=spec.provider, endpoint=spec.endpoint, model=spec.model)
    )
    if facts is not None:
        data["reasoning"] = facts
    if (
        settings.reasoning is not None
        and facts is not None
        and not facts.sdk_shape_only
    ):
        documented = {
            "max_output_tokens": GenerationParameterCapability(
                supported=True,
                minimum=1,
                maximum=65536 if spec.provider == "gemini" else 128000,
            ),
            "temperature": GenerationParameterCapability(
                supported=spec.provider != "anthropic", minimum=0, maximum=2
            ),
            "top_p": GenerationParameterCapability(
                supported=spec.provider != "anthropic", minimum=0, maximum=1
            ),
        }
        for name, parameter in documented.items():
            previous = (
                getattr(existing, name)
                if existing is not None
                else GenerationParameterCapability()
            )
            data[name] = GenerationParameterCapability(
                supported=False if previous.supported is False else parameter.supported,
                minimum=max(
                    (
                        value
                        for value in (previous.minimum, parameter.minimum)
                        if value is not None
                    ),
                    default=None,
                ),
                maximum=min(
                    (
                        value
                        for value in (previous.maximum, parameter.maximum)
                        if value is not None
                    ),
                    default=None,
                ),
            )
    if sdk is not None:
        bounds = {
            "max_output_tokens": (1, None),
            "temperature": (0, 1 if spec.provider == "anthropic" else 2),
            "top_p": (0, 1),
        }
        for name, (minimum, maximum) in bounds.items():
            previous = data.get(name)
            if getattr(settings, name) is not None and (
                previous is None or previous.supported is None
            ):
                data[name] = GenerationParameterCapability(
                    minimum=previous.minimum
                    if previous and previous.minimum is not None
                    else minimum,
                    maximum=previous.maximum
                    if previous and previous.maximum is not None
                    else maximum,
                    sdk_shape_only=True,
                )
    return GenerationCapabilities.model_validate(data)


def build_reasoning_policy(
    spec: RunSpecV3,
    scope: NativeProjectionScopeV1,
    *,
    anthropic_batch: bool = False,
    ordinary: bool = False,
) -> ReasoningPolicyV1 | None:
    requested = spec.generation.reasoning if spec.generation else None
    if requested is None:
        return None
    facts = documented_controls(spec, scope, anthropic_batch=anthropic_batch)
    if facts is None and ordinary:
        facts = _ordinary_sdk_controls(spec, scope, anthropic_batch=anthropic_batch)
    if facts is None:
        raise ValueError("generation.reasoning support is unknown for the exact scope")
    return ReasoningPolicyV1(
        provider=spec.provider,
        endpoint=spec.endpoint,
        model=spec.model,
        requested=requested,
        capabilities=facts,
    )


def wire_controls(
    settings: GenerationSpec | None, policy: ReasoningPolicyV1 | None
) -> dict[str, Any]:
    """Frozen V1 mapping, used solely by adapter-owned SDK/body builders."""
    requested = settings.reasoning if settings else None
    if requested is None:
        if policy is not None:
            raise ValueError("unexpected reasoning policy")
        return {}
    if policy is None or requested != policy.requested:
        raise ValueError("reasoning controls differ from the sealed policy")
    if control_errors(
        requested,
        policy.capabilities,
        sampling=bool(
            settings
            and (settings.temperature is not None or settings.top_p is not None)
        ),
    ):
        raise ValueError("incompatible reasoning controls")
    effort, mode = requested.effort, requested.mode
    if policy.provider == "openai":
        return {"reasoning": requested.model_dump(mode="json")}
    if policy.provider == "anthropic":
        result: dict[str, Any] = {}
        if effort is not None:
            result["output_config"] = {"effort": effort}
        if mode is not None:
            result["thinking"] = {"type": mode}
        return result
    if policy.provider == "gemini":
        if mode is not None or effort is None:
            raise ValueError("Gemini requires a thinking level without a mode")
        return {"thinking_config": {"thinking_level": effort.upper()}}
    raise ValueError("unsupported reasoning provider")


def verify_policy_scope(
    policy: ReasoningPolicyV1 | None,
    scope: NativeProjectionScopeV1,
    service: ServicePolicyV2 | None,
    mechanism: str | None,
    *,
    anthropic_batch: bool = False,
    ordinary: bool = False,
) -> None:
    """Reconstruct frozen V1 facts; rehashed caller data cannot widen support."""
    if policy is None:
        return
    if service is None:
        raise ValueError("reasoning controls require an explicit service policy")
    identity = (policy.provider, policy.endpoint, policy.model)
    facts = _documented_controls(
        identity,
        scope,
        mechanism,
        service.account_scope,
        service.requested_tier,
        anthropic_batch=anthropic_batch,
        requested_mode=policy.requested.mode,
    )
    if facts is None and ordinary and service.account_scope is None:
        facts = _sdk_controls(
            scope,
            mechanism,
            service.requested_tier,
            anthropic_batch=anthropic_batch,
        )
    if facts is None or policy.capabilities != facts:
        raise ValueError("reasoning policy scope or interpretation differs")


def qualified_reasoning(
    scopes: tuple[ReasoningQualificationScopeV1, ...],
    settings: GenerationSpec | None,
    service: ServicePolicyV2 | None,
    features: tuple[str, ...],
) -> bool:
    """Default native evidence never authorizes an untested explicit control."""
    if settings is None or (
        settings.reasoning is None
        and settings.temperature is None
        and settings.top_p is None
    ):
        return True
    return service is not None and any(
        scope.account_scope == service.account_scope
        and scope.tier == service.tier
        and scope.reasoning == settings.reasoning
        and scope.temperature == settings.temperature
        and scope.top_p == settings.top_p
        and set(features) <= set(scope.features)
        for scope in scopes
    )
