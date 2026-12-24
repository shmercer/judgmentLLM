"""Deterministic structural plans. No requests are sent or tokens estimated."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator
from importlib.metadata import PackageNotFoundError, version
from typing import Literal

from pydantic import Field

from judgmentllm.cache_policy import OPENAI_CACHE_TTL
from judgmentllm.config import (
    RunSpecification,
    RunSpecV2,
    RunSpecV3,
    RunSpecV4,
    validate_run_spec,
)
from judgmentllm.generation import GenerationCapabilities
from judgmentllm.io import _revalidate_record, read_pairs, read_responses  # pyright: ignore[reportPrivateUsage]
from judgmentllm.models import PairTask, ResponseItem, StrictModel, VersionedModel
from judgmentllm.reasoning import control_errors


def stable_id(kind: str, *parts: object) -> str:
    """Hash versioned canonical JSON; IDs do not depend on Python hash state."""
    payload = json.dumps(
        [1, kind, *parts],
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return f"{kind}-{hashlib.sha256(payload).hexdigest()}"


class CapabilityProfile(StrictModel):
    """Caller-supplied facts, with None meaning unknown rather than supported."""

    explanations: bool | None = None
    grouped: bool | None = None
    ties: bool | None = None
    modes: tuple[Literal["live", "bulk_live", "batch_native"], ...] | None = None
    max_levels: int | None = Field(default=None, ge=2)
    max_traits_per_request: int | None = Field(default=None, ge=1)
    generation: GenerationCapabilities | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class ValidationIssue(StrictModel):
    """An actionable structural preflight diagnostic."""

    code: str
    field: str
    message: str
    severity: Literal["warning", "error"]


class ValidationReport(StrictModel):
    """Local errors and explicit capability unknowns."""

    issues: tuple[ValidationIssue, ...] = ()

    @property
    def valid(self) -> bool:
        return not any(issue.severity == "error" for issue in self.issues)


class PreflightError(ValueError):
    """A requested structural plan cannot satisfy its declared constraints."""


def _offline_generation_capabilities(
    spec: RunSpecification,
) -> GenerationCapabilities | None:
    if spec.provider == "gemini" and spec.execution.mode == "batch_native":
        from judgmentllm.gemini_batch_transport import batch_generation_capabilities

        return batch_generation_capabilities(spec)
    return None


def validate_generation(
    spec: RunSpecification, *, capabilities: GenerationCapabilities | None = None
) -> ValidationReport:
    """Check explicit controls only; this is not complete submission preflight.

    Call again with current applicable facts before submission or resumption.
    A previously recorded capability snapshot is audit evidence, not permission
    to bypass newly known restrictions or source-integrity verification.
    """
    if spec.generation is None:
        return ValidationReport()
    spec = _revalidate_record(spec)
    assert spec.generation is not None
    if capabilities is None and spec.generation.reasoning is not None:
        capabilities = _offline_generation_capabilities(spec)
    if capabilities is not None:
        capabilities = _revalidate_record(capabilities)
        if (capabilities.provider, capabilities.endpoint, capabilities.model) != (
            spec.provider,
            spec.endpoint,
            spec.model,
        ):
            return ValidationReport(
                issues=(
                    ValidationIssue(
                        code="capability_scope_mismatch",
                        field="generation",
                        message="Generation capability facts must match the exact provider, endpoint, and model",
                        severity="error",
                    ),
                )
            )
    issues: list[ValidationIssue] = []
    reasoning = spec.generation.reasoning
    facts = capabilities.reasoning if capabilities else None
    if reasoning is not None and facts is None:
        issues.append(
            ValidationIssue(
                code="unknown_capability",
                field="generation.reasoning",
                message="generation.reasoning requires exact provider/endpoint/model/SDK control evidence",
                severity="error",
            )
        )
    if facts is not None:
        if reasoning is not None and facts.sdk_shape_only:
            issues.append(
                ValidationIssue(
                    code="sdk_shape_validated",
                    field="generation.reasoning",
                    message="The SDK accepts this parameter shape. The provider determines model-specific reasoning support.",
                    severity="warning",
                )
            )
        if (
            facts.native_mechanism != getattr(spec.prompt, "native_mechanism", None)
            or facts.account_scope != getattr(spec, "account_scope", None)
            or facts.requested_tier != spec.execution.tier
        ):
            issues.append(
                ValidationIssue(
                    code="capability_scope_mismatch",
                    field="generation.reasoning",
                    message="Reasoning evidence must match the exact mechanism, account and requested tier",
                    severity="error",
                )
            )
        for field in control_errors(
            reasoning,
            facts,
            sampling=spec.generation.temperature is not None
            or spec.generation.top_p is not None,
        ):
            issues.append(
                ValidationIssue(
                    code="incompatible_generation",
                    field=field,
                    message=(
                        f"{field} cannot be represented by this provider SDK"
                        if facts.sdk_shape_only
                        else f"{field} is incompatible with the exact model's reasoning/sampling controls"
                    ),
                    severity="error",
                )
            )
    requested = spec.generation.model_dump()
    for name in ("temperature", "top_p", "max_output_tokens"):
        value = getattr(spec.generation, name)
        if value is None:
            continue
        rule = getattr(capabilities, name) if capabilities is not None else None
        support = rule.supported if rule is not None else None
        if rule is not None and rule.sdk_shape_only:
            issues.append(
                ValidationIssue(
                    code="sdk_shape_validated",
                    field=f"generation.{name}",
                    message=f"The SDK accepts generation.{name}. The provider determines model-specific support.",
                    severity="warning",
                )
            )
        elif support is not True:
            unknown = support is None
            issues.append(
                ValidationIssue(
                    code="unknown_capability" if unknown else "unsupported",
                    field=f"generation.{name}",
                    message=(
                        f"generation.{name} support is unknown; no provider qualification was inferred"
                        if unknown
                        else f"generation.{name} is unsupported for this provider, endpoint, and model"
                    ),
                    severity=(
                        "warning"
                        if unknown and not spec.strict_capabilities
                        else "error"
                    ),
                )
            )
        if rule is not None and (
            (rule.minimum is not None and value < rule.minimum)
            or (rule.maximum is not None and value > rule.maximum)
        ):
            bounds = ", ".join(
                f"{bound}={limit}"
                for bound, limit in (
                    ("minimum", rule.minimum),
                    ("maximum", rule.maximum),
                )
                if limit is not None
            )
            issues.append(
                ValidationIssue(
                    code="generation_out_of_range",
                    field=f"generation.{name}",
                    message=f"generation.{name} is outside the known inclusive capability bounds ({bounds}); revise the requested value explicitly",
                    severity="error",
                )
            )
    if capabilities is not None:
        for combination in capabilities.incompatible_combinations:
            if all(name in requested for name in combination):
                issues.append(
                    ValidationIssue(
                        code="incompatible_generation",
                        field="generation",
                        message=f"These generation controls cannot be requested together: {', '.join(combination)}",
                        severity="error",
                    )
                )
    return ValidationReport(issues=tuple(issues))


class RunPlan(VersionedModel):
    """Small reusable grouping plan, independent of response count."""

    task_kind: Literal["rubric", "pairwise"]
    trait_groups: tuple[tuple[str, ...], ...]
    exemplar_ids: tuple[str, ...]
    report: ValidationReport


class AssessmentTask(VersionedModel):
    """One desired output unit, not an execution attempt."""

    task_id: str
    trait_id: str
    item_id: str | None = None
    pair_uid: str | None = None
    pair_id: str | None = None


class PlannedRequest(VersionedModel):
    """Ordered logical membership and input context; never provider wire JSON."""

    request_uid: str
    tasks: tuple[AssessmentTask, ...]
    trait_ids: tuple[str, ...]
    exemplar_ids: tuple[str, ...]
    response: ResponseItem | None = None
    pair: PairTask | None = None


def _groups(
    spec: RunSpecification, capabilities: CapabilityProfile
) -> tuple[tuple[str, ...], ...]:
    if isinstance(spec, RunSpecV4):
        raise PreflightError(
            "V4 source-specific grouping requires estimate_run or prepare_run"
        )
    if spec.task_kind == "pairwise":
        return tuple((criterion.trait_id,) for criterion in spec.criteria)
    assert spec.rubric is not None
    trait_ids = tuple(trait.trait_id for trait in spec.rubric.traits)
    execution = spec.execution
    limits = [
        value
        for value in (
            execution.max_traits_per_request,
            capabilities.max_traits_per_request,
        )
        if value is not None
    ]
    limit = min(limits) if limits else None
    if execution.grouping == "independent":
        return tuple((trait,) for trait in trait_ids)
    if execution.grouping == "auto":
        if limit is None:
            raise PreflightError(
                "execution.grouping: auto requires a known max_traits_per_request"
            )
        return tuple(
            trait_ids[start : start + limit]
            for start in range(0, len(trait_ids), limit)
        )
    groups = (
        tuple(tuple(group) for group in execution.groups)
        if execution.groups is not None
        else (trait_ids,)
    )
    flattened = [trait for group in groups for trait in group]
    if (
        not groups
        or any(not group for group in groups)
        or len(flattened) != len(set(flattened))
        or set(flattened) != set(trait_ids)
    ):
        raise PreflightError(
            "execution.groups must partition all trait IDs exactly once, without empty groups"
        )
    if limit is not None and any(len(group) > limit for group in groups):
        raise PreflightError(
            f"execution.groups exceed known max_traits_per_request={limit}; fixed groups cannot be split"
        )
    return groups


_BULK_GENERATIVE_ROUTES = {
    ("openai", "responses"),
    ("openai", "chat.completions"),
    ("anthropic", "messages"),
    ("gemini", "models.generate_content"),
    ("vertex", "models.generate_content"),
}


def bulk_execution_issue(spec: RunSpecification) -> ValidationIssue | None:
    if spec.execution.mode != "bulk_live":
        return None
    route = (spec.provider, spec.endpoint)
    synthetic = route == ("mock", "synthetic")
    if not (
        isinstance(spec, RunSpecV4)
        or isinstance(spec, RunSpecV3)
        and route in _BULK_GENERATIVE_ROUTES
        or isinstance(spec, RunSpecV2)
        and synthetic
    ):
        return ValidationIssue(
            code="unsupported",
            field="execution.mode",
            message="bulk_live is unavailable for this RunSpec version or route",
            severity="error",
        )
    limits = spec.execution.bulk_limits
    if not synthetic and limits is not None and limits.tokens_per_minute is not None:
        return ValidationIssue(
            code="unsupported",
            field="execution.bulk_limits.tokens_per_minute",
            message="production bulk-live has no verified token bound; use requests_per_minute",
            severity="error",
        )
    return None


def bulk_capabilities(
    spec: RunSpecification, profile: CapabilityProfile
) -> CapabilityProfile:
    """Advertise the new mode for a bulk spec without changing historical profiles."""
    if spec.execution.mode == "bulk_live" and bulk_execution_issue(spec) is None:
        return profile.model_copy(update={"modes": ("live", "bulk_live")})
    return profile


def validate_run(
    spec: RunSpecification, *, capabilities: CapabilityProfile | None = None
) -> ValidationReport:
    """Validate known compatibility, preserving unknowns as explicit diagnostics."""
    if isinstance(spec, RunSpecV4):
        checked = validate_run_spec(spec)
        assert isinstance(checked, RunSpecV4)
        bulk_issue = bulk_execution_issue(checked)
        issues = [bulk_issue] if bulk_issue is not None else []
        if (checked.provider, checked.endpoint) == ("openai", "decisions"):
            issues.append(
                ValidationIssue(
                    code="unknown_context_limit",
                    field="model",
                    message="OpenAI Decisions context ceiling and token counter are unestablished; no fit or cost estimate is claimed",
                    severity="error" if checked.strict_capabilities else "warning",
                )
            )
        if (checked.provider, checked.endpoint) == ("gemini", "decisions"):
            from judgmentllm.decisions.records import GEMINI_DECISIONS_CONTEXT_WARNING

            issues.append(
                ValidationIssue(
                    code="context_fit_unverified",
                    field="strict_capabilities",
                    message=GEMINI_DECISIONS_CONTEXT_WARNING,
                    severity="error" if checked.strict_capabilities else "warning",
                )
            )
        if (checked.provider, checked.endpoint) == ("typesafe", "systemone"):
            from judgmentllm.decisions.records import (
                TYPESAFE_CONTEXT_WARNING,
                TYPESAFE_MODEL,
            )

            issues.append(
                ValidationIssue(
                    code="context_fit_unverified",
                    field="strict_capabilities",
                    message=TYPESAFE_CONTEXT_WARNING,
                    severity="error" if checked.strict_capabilities else "warning",
                )
            )
            if checked.model != TYPESAFE_MODEL or checked.execution.tier is not None:
                issues.append(
                    ValidationIssue(
                        code="unsupported",
                        field="model"
                        if checked.model != TYPESAFE_MODEL
                        else "execution.tier",
                        message="TypeSafe Jev requires exact model jev-1.14.0 and the default service.",
                        severity="error",
                    )
                )
            if checked.rubric is not None and any(
                len(trait.levels) > 10 for trait in checked.rubric.traits
            ):
                issues.append(
                    ValidationIssue(
                        code="unsupported",
                        field="rubric",
                        message="TypeSafe Jev supports at most ten score levels per trait.",
                        severity="error",
                    )
                )
        if (
            capabilities is not None
            and checked.rubric is not None
            and capabilities.max_levels is not None
        ):
            if any(
                len(t.levels) > capabilities.max_levels for t in checked.rubric.traits
            ):
                issues.append(
                    ValidationIssue(
                        code="unsupported",
                        field="rubric",
                        message="ordered scale exceeds independently known endpoint limit",
                        severity="error",
                    )
                )
        if (
            capabilities is not None
            and capabilities.modes is not None
            and checked.execution.mode not in capabilities.modes
        ):
            issues.append(
                ValidationIssue(
                    code="unsupported",
                    field="execution.mode",
                    message=f"{checked.execution.mode} execution is unsupported",
                    severity="error",
                )
            )
        return ValidationReport(issues=tuple(issues))
    if isinstance(spec, (RunSpecV2, RunSpecV3)):
        spec = validate_run_spec(spec)
    if (
        capabilities is None
        and isinstance(spec, RunSpecV2)
        and (spec.provider, spec.endpoint) == ("mock", "synthetic")
    ):
        from judgmentllm.providers.mock import MockAdapter

        capabilities = bulk_capabilities(
            spec, MockAdapter.capabilities_for(spec.provider, spec.endpoint, spec.model)
        )
    profile = capabilities or CapabilityProfile()
    bulk_issue = bulk_execution_issue(spec)
    issues: list[ValidationIssue] = [bulk_issue] if bulk_issue is not None else []

    def issue(code: str, field: str, message: str, *, unknown: bool = False) -> None:
        severity: Literal["warning", "error"] = (
            "warning" if unknown and not spec.strict_capabilities else "error"
        )
        issues.append(
            ValidationIssue(code=code, field=field, message=message, severity=severity)
        )

    def required(name: str, support: bool | None) -> None:
        if support is False:
            issue(
                "unsupported",
                name,
                f"{name} is not supported by the supplied capability profile",
            )
        elif support is None:
            issue(
                "unknown_capability",
                name,
                f"{name} support is unknown; no provider capability was inferred",
                unknown=True,
            )

    if spec.cache_policy_version == 3:
        pins = {
            "anthropic": (("anthropic", "2.3.0"), ("httpx2", "2.16.0")),
            "gemini": (("google-genai", "3.5.0"), ("httpx2", "2.16.0")),
        }.get(spec.provider, (("openai", "3.42.1"),))
        for package, pinned in pins:
            try:
                installed = version(package)
            except PackageNotFoundError:
                installed = None
            if installed != pinned:
                issue(
                    "unsupported_cache_policy",
                    "execution.cache_policy",
                    f"explicit caching requires installed {package} SDK {pinned}",
                )
    elif spec.cache_policy_version == 2:
        if spec.execution.cache_policy == "explicit":
            issue(
                "unsupported_cache_policy",
                "execution.cache_policy",
                "explicit prompt caching requires the version-3 semantic breakpoint configuration",
            )
        elif spec.provider == "openai" and spec.model not in {
            # These private protocol fixtures cannot enter production transport.
            "judgmentllm-synthetic-native-v1",
            "judgmentllm-synthetic-native-v2",
        }:
            from judgmentllm.cache_policy import validate_openai_off
            from judgmentllm.native_schema import NativeProjectionScopeV1

            try:
                validate_openai_off(
                    NativeProjectionScopeV1(
                        provider=spec.provider,
                        endpoint=spec.endpoint,
                        model=spec.model,
                        model_scope="exact",
                        sdk_package="openai",
                        sdk_version=version("openai"),
                    )
                )
            except (ValueError, PackageNotFoundError):
                issue(
                    "unsupported_cache_policy",
                    "execution.cache_policy",
                    "off requires a supported OpenAI endpoint and openai==3.42.1",
                )
        elif spec.provider == "gemini":
            issues.append(
                ValidationIssue(
                    code="implicit_cache_uncontrollable",
                    field="execution.cache_policy",
                    message="off disables application-managed cached_content; Gemini provider-managed implicit caching cannot be disabled",
                    severity="warning",
                )
            )

    if profile.modes is None:
        issue(
            "unknown_capability",
            "execution.mode",
            "Execution mode support is unknown; this is an offline structural plan",
            unknown=True,
        )
    elif spec.execution.mode not in profile.modes:
        issue(
            "unsupported",
            "execution.mode",
            f"mode {spec.execution.mode!r} is not supported",
        )
    if spec.execution.explanations:
        score_only = (spec.provider == "openai" and spec.endpoint == "decisions") or (
            spec.provider == "typesafe" and spec.endpoint in {"jev", "systemone"}
        )
        if score_only:
            issue(
                "score_only",
                "execution.explanations",
                f"{spec.provider}/{spec.endpoint} is score-only; disable explanations or explicitly choose a compatible endpoint",
            )
        else:
            required("execution.explanations", profile.explanations)
    if spec.allow_ties:
        required("allow_ties", profile.ties)
    try:
        groups = _groups(spec, profile)
        if any(len(group) > 1 for group in groups):
            required("execution.grouping", profile.grouped)
    except PreflightError as error:
        issue("invalid_grouping", "execution.grouping", str(error))
    if spec.rubric is not None:
        for trait in spec.rubric.traits:
            # Verified 2026-11-02: the Decisions score contract is 2–10 levels.
            # https://developers.openai.com/api/docs/guides/decisions#score-against-a-rubric
            # This endpoint bound cannot be widened by caller-supplied capabilities.
            if (
                spec.provider == "openai"
                and spec.endpoint == "decisions"
                and not 2 <= len(trait.levels) <= 10
            ):
                issue(
                    "incompatible_levels",
                    f"rubric.{trait.trait_id}.levels",
                    f"openai/decisions requires 2–10 ordered score levels; "
                    f"received {len(trait.levels)}. Choose a compatible endpoint or "
                    "revise the rubric explicitly; categories cannot be collapsed",
                )
            elif (
                profile.max_levels is not None
                and len(trait.levels) > profile.max_levels
            ):
                issue(
                    "too_many_levels",
                    f"rubric.{trait.trait_id}.levels",
                    f"{len(trait.levels)} levels exceed known limit {profile.max_levels}; categories cannot be collapsed",
                )
            if trait.coding_kind == "indices":
                for index, level in enumerate(trait.levels):
                    try:
                        value = float(level.label)
                    except ValueError:
                        continue
                    if value != index:
                        issues.append(
                            ValidationIssue(
                                code="mixed_label_code",
                                field=f"rubric.{trait.trait_id}.levels",
                                message=f"Label {level.label!r} receives index code {index}; supply an explicit mapping if unintended",
                                severity="warning",
                            )
                        )
    if isinstance(spec, RunSpecV2):
        from judgmentllm.output_commitments import resolve_schema_selection

        try:
            selection = resolve_schema_selection(spec, profile)
        except PreflightError as error:
            issue(
                "unsupported_schema_mechanism", "prompt.structured_output", str(error)
            )
        else:
            if selection.policy == "auto":
                issues.append(
                    ValidationIssue(
                        code=selection.reason,
                        field="prompt.structured_output",
                        message="Native schema enforcement is unavailable; textual schema presentation was selected before request commitment.",
                        severity="warning",
                    )
                )
    issues.extend(validate_generation(spec, capabilities=profile.generation).issues)
    return ValidationReport(issues=tuple(issues))


def plan_run(
    spec: RunSpecification, *, capabilities: CapabilityProfile | None = None
) -> RunPlan:
    """Return structural trait groups without reading/materializing response files."""
    report = validate_run(spec, capabilities=capabilities)
    if not report.valid:
        raise PreflightError(
            "; ".join(
                issue.message for issue in report.issues if issue.severity == "error"
            )
        )
    return RunPlan(
        task_kind=spec.task_kind,
        trait_groups=_groups(spec, capabilities or CapabilityProfile()),
        exemplar_ids=tuple(exemplar.exemplar_id for exemplar in spec.exemplars),
        report=report,
    )


def iter_tasks(
    spec: RunSpecification, records: Iterable[ResponseItem | PairTask] | None = None
) -> Iterator[AssessmentTask]:
    """Stream logical tasks; retain IDs only for duplicate detection."""
    if records is None:
        if spec.task_kind == "rubric":
            records = read_responses(spec.input)
        else:
            assert spec.pairs is not None
            records = read_pairs(spec.pairs)
    seen: set[str] = set()
    for record in records:
        if spec.task_kind == "rubric" and isinstance(record, ResponseItem):
            if record.item_id in seen:
                raise ValueError(f"Duplicate response item_id {record.item_id!r}")
            seen.add(record.item_id)
            assert spec.rubric is not None
            for trait in spec.rubric.traits:
                yield AssessmentTask(
                    task_id=stable_id("task", "rubric", record.item_id, trait.trait_id),
                    item_id=record.item_id,
                    trait_id=trait.trait_id,
                )
        elif spec.task_kind == "pairwise" and isinstance(record, PairTask):
            if record.pair_uid in seen:
                raise ValueError(f"Duplicate pair_uid {record.pair_uid!r}")
            seen.add(record.pair_uid)
            if record.trait_id not in {
                criterion.trait_id for criterion in spec.criteria
            }:
                raise ValueError(f"Unknown pair criterion {record.trait_id!r}")
            yield AssessmentTask(
                task_id=stable_id("task", "pairwise", record.pair_uid, record.trait_id),
                trait_id=record.trait_id,
                pair_uid=record.pair_uid,
                pair_id=record.pair_id,
            )
        else:
            raise ValueError(
                f"Expected {spec.task_kind} input record, received {type(record).__name__}"
            )


def iter_requests(
    spec: RunSpecification,
    records: Iterable[ResponseItem | PairTask] | None = None,
    *,
    capabilities: CapabilityProfile | None = None,
) -> Iterator[PlannedRequest]:
    """Stream request groups without execution, billing, or provider formatting."""
    plan = plan_run(spec, capabilities=capabilities)
    if records is None:
        if spec.task_kind == "rubric":
            records = read_responses(spec.input)
        else:
            assert spec.pairs is not None
            records = read_pairs(spec.pairs)
    template_text = (
        spec.prompt.file.read_text(encoding="utf-8") if spec.prompt.file else None
    )
    fingerprint = request_context_fingerprint(spec, template_text=template_text)
    seen: set[str] = set()
    for record in records:
        record_id = (
            record.item_id if isinstance(record, ResponseItem) else record.pair_uid
        )
        if record_id in seen:
            raise ValueError(f"Duplicate input ID {record_id!r}")
        seen.add(record_id)
        yield from _requests_for_record(spec, record, plan, fingerprint)


def request_context_fingerprint(
    spec: RunSpecification, *, template_text: str | None
) -> str:
    """Commit the established request context without reopening template files."""
    if isinstance(spec, RunSpecV4):
        raise PreflightError("V4 uses independently versioned Decisions commitments")
    context_parts: list[object] = [
        spec.rubric.model_dump(mode="json")
        if spec.rubric
        else [c.model_dump(mode="json") for c in spec.criteria],
        [e.model_dump(mode="json") for e in spec.exemplars],
        spec.prompt.preset,
        template_text,
        spec.prompt.advanced,
        spec.execution.explanations,
        spec.allow_ties,
        spec.provider,
        spec.endpoint,
        spec.model,
        spec.execution.tier,
        spec.execution.mode,
    ]
    if spec.generation is not None:
        # Leave every legacy context argument unchanged for unspecified controls.
        context_parts.append({"generation": spec.generation.model_dump(mode="json")})
    if isinstance(spec, RunSpecV2):
        context_parts.append(
            {
                "run_spec_version": 2,
                "renderer_version": 2,
                "output_contract_version": 2,
                "output_order": spec.prompt.output_order,
                "structured_output": spec.prompt.structured_output,
            }
        )
    if isinstance(spec, RunSpecV3):
        context_parts.append(
            {
                "run_spec_version": 3,
                "renderer_version": 3,
                "output_contract_version": 2,
                "output_order": spec.prompt.output_order,
                "structured_output": spec.prompt.structured_output,
                "native_mechanism": spec.prompt.native_mechanism,
            }
        )
        if spec.cache_policy_version == 3:
            assert spec.prompt.cache_breakpoints is not None
            ttl: str | int = OPENAI_CACHE_TTL
            if spec.provider == "anthropic":
                ttl = spec.prompt.anthropic_cache_ttl or "5m"
            elif spec.provider == "gemini":
                from judgmentllm.gemini_transport import (
                    GEMINI_BATCH_CACHE_DEFAULT_SECONDS,
                )

                default = (
                    GEMINI_BATCH_CACHE_DEFAULT_SECONDS
                    if spec.execution.mode == "batch_native"
                    else 3600
                )
                ttl = spec.prompt.gemini_cache_ttl_seconds or default
            context_parts.append(
                {
                    "cache_policy_version": 3,
                    "cache_identity_version": 1,
                    "effective_ttl": ttl,
                    "breakpoints": [
                        selector.model_dump(mode="json")
                        for selector in spec.prompt.cache_breakpoints
                    ],
                }
            )
    return stable_id("context", *context_parts)


def plan_record(
    spec: RunSpecification,
    record: ResponseItem | PairTask,
    *,
    template_text: str | None = None,
    capabilities: CapabilityProfile | None = None,
) -> Iterator[PlannedRequest]:
    """Plan one verified input without file I/O or a dataset-sized ID set.

    Source preparation supplies verified template text and input records. This
    keeps structural IDs identical to iter_requests while leaving response-text
    dependencies for pairwise requests to the separate dependency commitment.
    """
    plan = plan_run(spec, capabilities=capabilities)
    fingerprint = request_context_fingerprint(spec, template_text=template_text)
    yield from _requests_for_record(spec, record, plan, fingerprint)


def _requests_for_record(
    spec: RunSpecification,
    record: ResponseItem | PairTask,
    plan: RunPlan,
    fingerprint: str,
) -> Iterator[PlannedRequest]:
    tasks = tuple(iter_tasks(spec, (record,)))
    by_trait = {task.trait_id: task for task in tasks}
    groups = (
        plan.trait_groups if isinstance(record, ResponseItem) else ((record.trait_id,),)
    )
    for group in groups:
        members = tuple(by_trait[trait] for trait in group)
        yield _request_for_group(
            record, group, plan.exemplar_ids, fingerprint, members=members
        )


def _request_for_group(
    record: ResponseItem | PairTask,
    group: tuple[str, ...],
    exemplar_ids: tuple[str, ...],
    fingerprint: str,
    *,
    members: tuple[AssessmentTask, ...] | None = None,
) -> PlannedRequest:
    """Build one known group, reusing already planned members when available.

    Unlike full record planning, selected-request verification needs only its
    own tasks. Keep these exact version-one identities aligned with iter_tasks.
    """
    if members is not None:
        tasks = members
    elif isinstance(record, ResponseItem):
        tasks = tuple(
            AssessmentTask(
                task_id=stable_id("task", "rubric", record.item_id, trait_id),
                item_id=record.item_id,
                trait_id=trait_id,
            )
            for trait_id in group
        )
    else:
        if group != (record.trait_id,):
            raise ValueError("selected group differs from the pair criterion")
        tasks = (
            AssessmentTask(
                task_id=stable_id("task", "pairwise", record.pair_uid, record.trait_id),
                trait_id=record.trait_id,
                pair_uid=record.pair_uid,
                pair_id=record.pair_id,
            ),
        )
    return PlannedRequest(
        request_uid=stable_id(
            "request",
            [task.task_id for task in tasks],
            fingerprint,
            record.model_dump(mode="json"),
        ),
        tasks=tasks,
        trait_ids=group,
        exemplar_ids=exemplar_ids,
        response=record if isinstance(record, ResponseItem) else None,
        pair=record if isinstance(record, PairTask) else None,
    )


def prepare_pairs(
    pairs: Iterable[PairTask],
    *,
    repetitions: int = 1,
    include_reversals: bool = False,
    seed: int | None = None,
) -> Iterator[PairTask]:
    """Expand pairs in input/repetition order using portable seeded presentation."""
    if type(repetitions) is not int or repetitions < 1:
        raise ValueError("repetitions must be a positive integer")
    if seed is not None and (type(seed) is not int):
        raise ValueError("seed must be an integer or None")
    if type(include_reversals) is not bool:
        raise ValueError("include_reversals must be boolean")
    seen: set[str] = set()
    for pair in pairs:
        if (
            pair.is_reversal
            or pair.repetition_index != 0
            or pair.source_pair_uid is not None
            or pair.reversal_group is not None
        ):
            raise ValueError(
                "prepare_pairs requires unscheduled source occurrences; existing repetition/reversal metadata cannot be overwritten"
            )
        if pair.pair_uid in seen:
            raise ValueError(f"Duplicate source pair_uid {pair.pair_uid!r}")
        seen.add(pair.pair_uid)
        for repetition in range(repetitions):
            order = pair.presented_order
            if seed is not None:
                decision = stable_id(
                    "orientation", seed, pair.pair_uid, pair.pair_id, repetition
                )
                order = (
                    pair.original_order
                    if int(decision[-1], 16) % 2 == 0
                    else list(reversed(pair.original_order))
                )
            reversal_group = stable_id("reversal", pair.pair_uid, repetition)
            for reversed_occurrence in (False, True) if include_reversals else (False,):
                data = pair.model_dump()
                data.update(
                    pair_uid=stable_id(
                        "pair",
                        pair.pair_uid,
                        pair.pair_id,
                        pair.left_item_id,
                        pair.right_item_id,
                        pair.trait_id,
                        repetition,
                        reversed_occurrence,
                    ),
                    source_pair_uid=pair.pair_uid,
                    repetition_index=repetition,
                    is_reversal=reversed_occurrence,
                    reversal_group=reversal_group,
                    presented_order=list(reversed(order))
                    if reversed_occurrence
                    else order,
                )
                yield PairTask.model_validate(data)
