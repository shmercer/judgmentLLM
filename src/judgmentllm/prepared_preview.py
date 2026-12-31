"""Offline inspection of initial requests committed by the local preparers."""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
from collections import Counter, defaultdict
from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import dataclass
from io import BytesIO
from itertools import chain
from pathlib import Path
from typing import Literal, cast

from pydantic import Field

from judgmentllm._lifecycle_store import discover_store, status_repository
from judgmentllm.cache_policy import (
    ANTHROPIC_CACHE_MECHANISM,
    OPENAI_CACHE_MECHANISM,
    CacheBreakpoint,
)
from judgmentllm.config import (
    InputSpec,
    RunSpecification,
    RunSpecV3,
    RunSpecV4,
    _load_run_spec,  # pyright: ignore[reportPrivateUsage]
    parse_document,
    parse_json,
    read_document,
)
from judgmentllm.decisions.records import QuestionCommitmentV1
from judgmentllm.decisions.transport import DecisionsCommitmentV1
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.models import PairTask, ResponseItem, StrictModel, VersionedModel
from judgmentllm.output_commitments import WireByteLimitError, ordered_json_bytes
from judgmentllm.persistence.hashing import bytes_digest, semantic_digest
from judgmentllm.persistence.models import SHA256, ArtifactIdentity, IntegrityError
from judgmentllm.planning import (
    AssessmentTask,
    CapabilityProfile,
    RunPlan,
    plan_record,
    plan_run,
    stable_id,
)
from judgmentllm.preparation.batch import (
    batch_wire,
    encode_row,
    initial_batch_member_ids,
    iter_verified_batch_shards,
    render_batch_request,
    shard_framing,
)
from judgmentllm.preparation.decisions import (
    DecisionsPreparedRun,
    prepare_decisions_run,
)
from judgmentllm.preparation.freezing import FileSignature, require_signature, signature
from judgmentllm.preparation.index import iter_records
from judgmentllm.preparation.manifest import (
    ExecutableRunManifestV4,
    configuration_digest,
)
from judgmentllm.preparation.session import (
    PreparedRun,
    RequestDependency,
    _request_dependency,  # pyright: ignore[reportPrivateUsage]
)
from judgmentllm.presentation import ESSAY_ALIASES
from judgmentllm.prompts import PromptError, validate_prompt_template
from judgmentllm.providers.protocol import ProviderError
from judgmentllm.storage import StorageEstimateV1, estimate_storage

_PREVIEW_RUN_ID = "preview"
_PREVIEW_BYTE_LIMIT = 16 * 1024 * 1024
_BATCH_SOURCE_LIMIT = 1024 * 1024
_BATCH_RENDER_LIMIT = 16 * 1024 * 1024
_BATCH_ARTIFACT_LIMIT = 16 * 1024 * 1024
_BATCH_SCHEMA_LIMIT = 1024 * 1024
_PRIVACY_CHAR_LIMIT = 16 * 1024 * 1024
_UNSUPPORTED_ROUTE = (
    "Prepared request preview supports production V4 Decisions and supported V3 "
    "native Batch rubric scoring and forced-choice comparisons on OpenAI Responses, "
    "Anthropic Messages, and Gemini Developer, including supported explicit-cache candidates."
)
_DECISIONS_ROUTES = (
    ("openai", "decisions"),
    ("typesafe", "systemone"),
    ("gemini", "decisions"),
)
_PATH_START = r"""\s"'`“”‘’„‚‟‛«»‹›「」『』<>=({\["""
_PRIVATE_TEXT = re.compile(
    r"(?<![A-Za-z0-9_])sk-[A-Za-z0-9_-]{8,}|AIza[A-Za-z0-9_-]{16,}|ya29\.[A-Za-z0-9_-]+|"
    r"(?:AKIA|ASIA)[A-Z0-9]{16}|gh[pousr]_[A-Za-z0-9_]+|github_pat_[A-Za-z0-9_]+|"
    r"xox[baprs]-[A-Za-z0-9-]+|PROHIBITED_[A-Z_]+|"
    r"(?i:\bBearer\s+\S+|-----BEGIN [A-Z ]*PRIVATE KEY-----|"
    # Test the field suffix directly at a word boundary or underscore. A
    # repeated prefix here rescans overlapping tails of ordinary compound words.
    r"(?:\b|(?<=_))(?:api[_ -]?key|authorization|password|"
    r"(?:access|refresh)[_ -]?token|client[_ -]?secret)"
    r"""["']?\s*[:=]\s*["']?[^\s"']+|\bfile:/)|"""
    rf"""(?:^|[:{_PATH_START}])(?:[A-Za-z]:[\\/]|\\\\)[^\s"'<>]+|"""
    rf"""(?:^|[{_PATH_START}])(?://|~[\\/]|\.{{1,2}}[\\/])[^\s"'<>]+|"""
    rf"""(?:^|[:{_PATH_START}])/(?!/)[^\s"'<>]+"""
)
_SECRET_FIELD = re.compile(
    r"(?:authorization|(?:x[-_])?(?:goog[-_])?api[-_]?key|password|"
    r"(?:access|refresh)[-_]?token|client[-_]?secret)",
    re.IGNORECASE,
)


def private_preview_content(value: object) -> bool:
    """Screen offline display values without resolving credentials or paths."""
    remaining = _PRIVACY_CHAR_LIMIT
    pending = [value]
    while pending:
        value = pending.pop()
        remaining -= 1 + (len(value) if isinstance(value, str) else 0)
        if remaining < 0:
            return True
        if isinstance(value, str) and _PRIVATE_TEXT.search(value) is not None:
            return True
        if isinstance(value, dict):
            for key, item in cast(dict[object, object], value).items():
                if isinstance(key, str) and _SECRET_FIELD.fullmatch(key) is not None:
                    return True
                pending.extend((key, item))
        elif isinstance(value, (list, tuple)):
            pending.extend(cast(tuple[object, ...], value))
    return False


class ByteCommitment(StrictModel):
    sha256: SHA256
    byte_length: int = Field(ge=0)


class DecisionsPreviewPartition(StrictModel):
    commitment_version: int
    commitment_sha256: SHA256
    source_presentation_id: str | None
    presentation_id: str | None
    shared_input: ByteCommitment
    questions: tuple[QuestionCommitmentV1, ...]
    choice_aliases: tuple[str, str] | None


class BatchPreviewMember(StrictModel):
    shard_id: str
    member_key: SHA256
    position: int = Field(ge=0)
    row_sha256: SHA256
    row_bytes: int = Field(gt=0)


class BatchChoicePreview(StrictModel):
    original_order: tuple[str, str]
    presented_order: tuple[str, str]
    choice_aliases: tuple[str, str]


PreparedCacheWarning = Literal[
    "unknown_tokens",
    "below_minimum",
    "near_minimum",
    "disagreement",
    "multiple_cohorts",
]


class PreparedCachePrefixV1(StrictModel):
    marker: CacheBreakpoint
    prefix: ByteCommitment
    cohort_sha256: SHA256
    matching_requests: int = Field(ge=1)
    estimated_tokens: int | None = Field(default=None, ge=0)
    wire_block_estimated_tokens: int | None = Field(
        default=None, ge=0, exclude_if=lambda value: value is None
    )
    warnings: tuple[PreparedCacheWarning, ...]


class PreparedBatchCacheV1(StrictModel):
    version: Literal[1] = 1
    policy: Literal["explicit"] = "explicit"
    qualification: Literal["offline_candidate"] = "offline_candidate"
    effective_ttl: Literal["5m", "30m", "1h"]
    provider_reference_tokens: Literal[512, 1024]
    prefixes: tuple[PreparedCachePrefixV1, ...] = Field(min_length=1, max_length=4)


class GeminiNamedCachePreview(StrictModel):
    version: Literal[1] = 1
    protected_prefix: ByteCommitment
    ttl_seconds: int = Field(gt=0)
    final_provider_wire: Literal["deferred_until_cache_binding"] = (
        "deferred_until_cache_binding"
    )


class PreparedRequestEntry(StrictModel):
    request_uid: str
    attempt_id: str
    dependency_sha256: SHA256
    membership_sha256: SHA256
    response_sha256: SHA256 | None
    left_response_sha256: SHA256 | None
    right_response_sha256: SHA256 | None
    tasks: tuple[AssessmentTask, ...]
    exemplar_ids: tuple[str, ...]
    prompt: ByteCommitment
    payload: ByteCommitment
    payload_text: str = Field(repr=False)
    output_format: Literal["native_questions", "native_json_schema", "text"]
    batch_member: BatchPreviewMember | None
    decisions: DecisionsPreviewPartition | None
    batch_choice: BatchChoicePreview | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    cache: PreparedBatchCacheV1 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    gemini_named_cache: GeminiNamedCachePreview | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    prompt_text: str | None = Field(
        default=None, repr=False, exclude_if=lambda value: value is None
    )


class PreparedRequestPreviewV1(VersionedModel):
    prepared_request_preview_version: Literal[1] = 1
    availability: Literal["exact", "minimal_capture", "withheld"]
    preparation_run_id: str | None = None
    provider: str | None = None
    endpoint: str | None = None
    model: str | None = None
    mode: str | None = None
    task_kind: str | None = None
    wire_format: str | None = None
    requests: tuple[PreparedRequestEntry, ...] = ()
    storage_estimate: StorageEstimateV1 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class PreparedPreviewSelector(StrictModel):
    item_id: str | None = Field(default=None, min_length=1, max_length=256)
    trait_id: str | None = Field(default=None, min_length=1, max_length=256)
    pair_uid: str | None = Field(default=None, min_length=1, max_length=256)


class PreparedPreviewSelection(StrictModel):
    selectors: tuple[PreparedPreviewSelector, ...] = Field(min_length=1, max_length=16)


class PreparedPreviewReports(VersionedModel):
    prepared_preview_selection_version: Literal[1] = 1
    reports: tuple[PreparedRequestPreviewV1, ...]


def _selected(
    prepared: PreparedRun,
    item_id: str | None,
    trait_id: str | None,
    pair_uid: str | None,
) -> Iterator[RequestDependency]:
    return (
        dependency
        for dependency in prepared.iter_request_dependencies()
        if any(
            (
                task.item_id == item_id
                if item_id is not None
                else task.pair_uid == pair_uid
            )
            and (trait_id is None or task.trait_id == trait_id)
            for task in dependency.request.tasks
        )
    )


class _Withheld(Exception):
    pass


class _PreviewLimitError(ValueError):
    pass


@dataclass(frozen=True)
class _SelectedArtifacts:
    entry: PreparedRequestEntry
    prompt: ArtifactIdentity
    payload: ArtifactIdentity


def _entry(
    dependency: RequestDependency,
    *,
    attempt_id: str,
    membership_sha256: str,
    prompt: ByteCommitment,
    payload: ByteCommitment,
    decisions: DecisionsPreviewPartition | None = None,
    batch_member: BatchPreviewMember | None = None,
    batch_choice: BatchChoicePreview | None = None,
    output_format: Literal["native_questions", "native_json_schema", "text"]
    | None = None,
) -> PreparedRequestEntry:
    return PreparedRequestEntry(
        request_uid=dependency.request.request_uid,
        attempt_id=attempt_id,
        dependency_sha256=dependency.dependency_sha256,
        membership_sha256=membership_sha256,
        response_sha256=dependency.response_sha256,
        left_response_sha256=dependency.left_sha256,
        right_response_sha256=dependency.right_sha256,
        tasks=dependency.request.tasks,
        exemplar_ids=dependency.request.exemplar_ids,
        prompt=prompt,
        payload=payload,
        payload_text="",
        output_format=(
            output_format
            or ("native_questions" if batch_member is None else "native_json_schema")
        ),
        decisions=decisions,
        batch_member=batch_member,
        batch_choice=batch_choice,
        prompt_text="",
    )


def _read_entry(
    prepared: PreparedRun, artifacts: _SelectedArtifacts
) -> PreparedRequestEntry:
    prompt_text = prepared.retained_content.read(artifacts.prompt).decode("utf-8")
    payload_text = prepared.retained_content.read(artifacts.payload).decode("utf-8")
    body = parse_json(payload_text)
    if private_preview_content(prompt_text) or private_preview_content(body):
        raise _Withheld
    return artifacts.entry.model_copy(
        update={"prompt_text": prompt_text, "payload_text": payload_text}
    )


def _decisions_entries(
    prepared: DecisionsPreparedRun,
    selected: Iterator[RequestDependency],
) -> Iterator[_SelectedArtifacts]:
    run_id = prepared.manifest.run_id
    for dependency in selected:
        first = prepared.repository.get_attempt_for_request(
            run_id, dependency.request.request_uid, attempt_number=1
        )
        if first is None:
            raise IntegrityError("prepared request has no initial attempt")
        receipt = prepared.transport_for_attempt(first.attempt_id)
        prompt = prepared.repository.get_artifact(run_id, receipt.prompt_sha256)
        payload = prepared.repository.get_artifact(run_id, receipt.payload_sha256)
        if (
            receipt.dependency_sha256,
            receipt.prompt_byte_length,
            receipt.payload_byte_length,
        ) != (
            dependency.dependency_sha256,
            prompt.byte_length,
            payload.byte_length,
        ):
            raise IntegrityError(
                "prepared artifacts differ from the Decisions commitment"
            )
        entry = _entry(
            dependency,
            attempt_id=first.attempt_id,
            membership_sha256=receipt.membership_sha256,
            prompt=ByteCommitment(sha256=prompt.sha256, byte_length=prompt.byte_length),
            payload=ByteCommitment(
                sha256=payload.sha256, byte_length=payload.byte_length
            ),
            decisions=DecisionsPreviewPartition(
                commitment_version=receipt.decisions_commitment_version,
                commitment_sha256=receipt.commitment_sha256,
                source_presentation_id=receipt.source_presentation_id,
                presentation_id=receipt.presentation_id,
                shared_input=ByteCommitment(
                    sha256=receipt.shared_input_sha256,
                    byte_length=receipt.shared_input_byte_length,
                ),
                questions=receipt.questions,
                choice_aliases=ESSAY_ALIASES
                if prepared.spec.task_kind == "pairwise"
                else None,
            ),
        )
        yield _SelectedArtifacts(entry, prompt, payload)


def is_gemini_developer_batch(spec: RunSpecification) -> bool:
    return isinstance(spec, RunSpecV3) and (
        spec.provider,
        spec.endpoint,
        spec.execution.mode,
    ) == ("gemini", "models.generate_content", "batch_native")


def prepare_preview_run(
    spec: RunSpecV4,
    *,
    store: str,
    capabilities: CapabilityProfile | None = None,
) -> DecisionsPreparedRun:
    try:
        return prepare_decisions_run(
            spec, store=store, run_id=_PREVIEW_RUN_ID, capabilities=capabilities
        )
    except ProviderError as error:
        from judgmentllm.providers.openai import OpenAIConfigurationError
        from judgmentllm.providers.openai_decisions import (
            OpenAIDecisionsConfigurationError,
        )

        if (spec.provider, spec.endpoint) == ("openai", "decisions") and isinstance(
            error, (OpenAIConfigurationError, OpenAIDecisionsConfigurationError)
        ):
            raise LifecycleError("validation", str(error)) from None
        raise


_REPORT_LIMIT = (
    "Prepared preview exceeds the 16 MiB report read and output budget. "
    "For a rubric item, narrow the selection with --trait. If one request "
    "exceeds the budget, use a smaller request group or input."
)
_BATCH_LIMIT = "Prepared preview exceeds the 16 MiB Batch artifact budget."
_BATCH_RUBRIC_LIMIT = "Prepared preview allows up to 64 requests and 768 rubric tasks."


def _read_source(path: Path, limit: int, sources: dict[Path, FileSignature]) -> bytes:
    try:
        if path.stat().st_size > limit:
            raise _PreviewLimitError("Source exceeds its byte bound.")
        expected = signature(path)
        if expected.size > limit:
            raise _PreviewLimitError("Source exceeds its byte bound.")
        with path.open("rb") as stream:
            require_signature(path, expected, stream)
            data = stream.read(expected.size + 1)
            require_signature(path, expected, stream)
    except OSError:
        raise ValueError("Required preview source is unavailable.") from None
    if len(data) != expected.size:
        raise IntegrityError("Source size differs from its inspected bytes.")
    if sources.setdefault(path, expected) != expected:
        raise IntegrityError("Preview source changed during inspection.")
    return data


def _report(spec: RunSpecification, protocol: str) -> PreparedRequestPreviewV1:
    return PreparedRequestPreviewV1(
        availability="exact",
        preparation_run_id=_PREVIEW_RUN_ID,
        provider=spec.provider,
        endpoint=spec.endpoint,
        model=spec.model,
        mode=spec.execution.mode,
        task_kind=spec.task_kind,
        wire_format=protocol,
    )


def _bound_batch_schemas(spec: RunSpecV3, groups: tuple[tuple[str, ...], ...]) -> None:
    assert spec.rubric is not None
    traits = {trait.trait_id: trait for trait in spec.rubric.traits}
    for group in groups:
        # The neutral rubric schema has one fixed root and one fixed object
        # per score alternative. Trait IDs occur at most twice and each level
        # label occurs once. JSON escapes use at most six bytes per UTF-8 byte.
        size = 512
        for trait_id in group:
            size += 512 + 12 * len(trait_id.encode("utf-8"))
            for level in traits[trait_id].levels:
                size += 3 + 6 * len(level.label.encode("utf-8"))
                if size > _BATCH_SCHEMA_LIMIT:
                    raise _PreviewLimitError(
                        "Batch preview exceeds its 1 MiB neutral schema byte allowance."
                    )


def _batch_sources(
    spec: RunSpecV3, source_bytes: int, sources: dict[Path, FileSignature]
) -> tuple[str | None, int]:
    # Configuration paths participate in the dependency digest. They are never
    # screened as assessment content, returned, or written to a preview store.
    content = spec.model_dump(
        mode="json",
        exclude={"input": True, "pairs": True, "output_path": True, "prompt": {"file"}},
    )
    template = None
    if spec.prompt.file is not None:
        raw = _read_source(spec.prompt.file, source_bytes, sources)
        source_bytes -= len(raw)
        template = raw.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
    if private_preview_content(content) or private_preview_content(template):
        raise _Withheld
    return template, source_bytes


def _validate_batch_templates(
    spec: RunSpecV3, template: str | None, plan: RunPlan
) -> None:
    for group in plan.trait_groups:
        validate_prompt_template(
            presentation_version=2,
            renderer_version=2,
            kind=spec.task_kind,
            trait_ids=group,
            exemplar_ids=plan.exemplar_ids,
            preset=spec.prompt.preset,
            template=template,
            advanced=spec.prompt.advanced,
            explanations=spec.execution.explanations,
            allow_ties=spec.allow_ties,
            limits=spec.prompt.limits,
        )


def _rubric_response_limit(spec: RunSpecV3, plan: RunPlan, max_members: int) -> int:
    assert spec.rubric is not None
    return min(
        min(64, max_members) // len(plan.trait_groups),
        768 // len(spec.rubric.traits),
    )


def _openai_batch_preview(
    spec: RunSpecV3,
    source_bytes: int,
    sources: dict[Path, FileSignature],
    item_id: str,
    trait_id: str | None,
) -> PreparedRequestPreviewV1:
    from judgmentllm.openai_batch_transport import (
        batch_context,
        compile_request,
        render_request,
        row_framing,
    )
    from judgmentllm.providers.openai import OpenAIReadinessError
    from judgmentllm.providers.openai_batch import OpenAIBatchAdapter

    context = batch_context(spec)
    adapter = OpenAIBatchAdapter(context)
    try:
        adapter.validate(spec)
    except OpenAIReadinessError:
        raise LifecycleError(
            "unsupported_capability",
            "Batch prepared preview requires the installed OpenAI SDK 3.42.1.",
        ) from None

    template, source_bytes = _batch_sources(spec, source_bytes, sources)
    profile = adapter.capabilities(spec)
    plan = plan_run(spec, capabilities=profile)
    _bound_batch_schemas(spec, plan.trait_groups)
    assert spec.rubric is not None
    max_records = _rubric_response_limit(spec, plan, context.limits.max_members)
    responses: dict[str, ResponseItem] = {}
    with BytesIO(_read_source(spec.input.path, source_bytes, sources)) as stream:
        for located in iter_records(stream, spec.input, kind="response"):
            if len(responses) >= max_records:
                raise _PreviewLimitError(_BATCH_RUBRIC_LIMIT)
            record = located.record
            assert isinstance(record, ResponseItem)
            if private_preview_content(record.model_dump(mode="json")):
                raise _Withheld
            if record.item_id in responses:
                raise ValueError("Duplicate response ID.")
            responses[record.item_id] = record

    _validate_batch_templates(spec, template, plan)
    if item_id not in responses or (
        trait_id is not None
        and not any(trait_id in group for group in plan.trait_groups)
    ):
        raise LifecycleError(
            "not_found", "Selection is absent from prepared membership."
        )

    def lookup(kind: Literal["response", "pair"], identifier: str) -> ResponseItem:
        if kind != "response":
            raise IntegrityError("Batch preview received a non-rubric lookup.")
        return responses[identifier]

    report = _report(spec, context.protocol)
    report_remaining = (
        _PREVIEW_BYTE_LIMIT - 1024 - len(json.dumps(report.model_dump(mode="json")))
    )
    remaining = min(_BATCH_ARTIFACT_LIMIT, context.limits.max_input_bytes)
    # The complete admitted plan fits the first shard by both bytes and count.
    # Use the same identity and framing as Batch preparation without creating a store.
    shard_id = stable_id("native-batch-shard", _PREVIEW_RUN_ID, 0)
    config_digest = configuration_digest(spec)
    requests = chain.from_iterable(
        plan_record(spec, record, template_text=template, capabilities=profile)
        for record in responses.values()
    )
    entries: list[PreparedRequestEntry] = []
    for position, request in enumerate(requests):
        assert request.response is not None
        selected = (
            spec.capture == "full"
            and request.response.item_id == item_id
            and (trait_id is None or trait_id in request.trait_ids)
        )
        if selected:
            # Charge the variable arrays without serializing the repeated
            # item ID. Each rubric task has under 256 fixed JSON bytes,
            # including its generated task ID, quotes, and separator.
            report_remaining -= len(request.tasks) * (
                256 + 6 * len(item_id.encode("utf-8"))
            )
            report_remaining -= 6 * sum(
                len(identifier.encode("utf-8")) for identifier in request.trait_ids
            )
            report_remaining -= sum(
                4 + 6 * len(identifier.encode("utf-8"))
                for identifier in request.exemplar_ids
            )
            if report_remaining < 0:
                raise _PreviewLimitError(_REPORT_LIMIT)
        attempt_id, key = initial_batch_member_ids(_PREVIEW_RUN_ID, request.request_uid)
        prefix, suffix = row_framing(key, context.endpoint)
        framing_bytes = len(prefix) + len(suffix)
        # Even before escaping, the prompt contributes once on its own and
        # twice in the body and row. Preserve the configured renderer limit too.
        prompt_limit = min(
            spec.prompt.limits.max_output_bytes, (remaining - framing_bytes) // 3
        )
        if prompt_limit <= 0:
            raise _PreviewLimitError(_BATCH_LIMIT)
        limits = spec.prompt.limits.model_copy(
            update={"max_output_bytes": prompt_limit}
        )
        render_spec = spec.model_copy(
            update={"prompt": spec.prompt.model_copy(update={"limits": limits})}
        )
        try:
            rendered = render_request(render_spec, template, request, lookup)
        except PromptError:
            raise LifecycleError(
                "validation",
                "Batch preview could not render within its prompt and Batch byte limits.",
            ) from None
        if private_preview_content(rendered.text):
            raise _Withheld
        prompt_raw = rendered.text.encode("utf-8")
        prompt_bytes = len(prompt_raw)
        payload_limit = (remaining - framing_bytes - prompt_bytes) // 2
        dependency = _request_dependency(config_digest, request, request.response)
        entry = None
        limit_message = _BATCH_LIMIT
        if selected:
            # Digests have fixed widths. Reserve up to eight digits for both
            # unknown wire sizes before compiling the selected body.
            pending = ByteCommitment(sha256="0" * 64, byte_length=16_777_216)
            entry = _entry(
                dependency,
                attempt_id=attempt_id,
                membership_sha256=semantic_digest(
                    "attempt-membership", [task.task_id for task in request.tasks]
                ),
                prompt=ByteCommitment(
                    sha256=bytes_digest(prompt_raw),
                    byte_length=prompt_bytes,
                ),
                payload=pending,
                batch_member=BatchPreviewMember(
                    shard_id=shard_id,
                    member_key=key,
                    position=position,
                    row_sha256=pending.sha256,
                    row_bytes=pending.byte_length,
                ),
            )
            fixed_metadata = entry.model_dump(
                mode="json", exclude={"tasks", "exemplar_ids"}
            )
            report_remaining -= (
                1
                + len(', "tasks": [], "exemplar_ids": []')
                + len(json.dumps(fixed_metadata))
            )
            report_remaining -= 8 * prompt_bytes
            if report_remaining // 8 < payload_limit:
                payload_limit = report_remaining // 8
                limit_message = _REPORT_LIMIT

        # Check the escaped prompt in small pieces before the encoder can
        # materialize a full JSON string token for it.
        escaped_room = payload_limit - 2
        for start in range(0, len(rendered.text), 4096):
            escaped_room -= (
                len(ordered_json_bytes(rendered.text[start : start + 4096])) - 2
            )
            if escaped_room < 0:
                raise _PreviewLimitError(limit_message)
        try:
            wire = compile_request(
                spec, dependency, rendered, payload_byte_limit=payload_limit
            )
        except WireByteLimitError:
            raise _PreviewLimitError(limit_message) from None
        payload_bytes = len(wire.payload)
        remaining -= prompt_bytes + 2 * payload_bytes + framing_bytes
        if entry is None:
            continue
        report_remaining -= 8 * payload_bytes
        payload_text = wire.payload.decode("utf-8")
        if private_preview_content(parse_json(payload_text)):
            raise _Withheld
        assert entry.batch_member is not None
        row_digest = hashlib.sha256(prefix)
        row_digest.update(wire.payload)
        row_digest.update(suffix)
        entries.append(
            entry.model_copy(
                update={
                    "prompt_text": rendered.text,
                    "payload_text": payload_text,
                    "payload": ByteCommitment(
                        sha256=wire.payload_sha256, byte_length=payload_bytes
                    ),
                    "batch_member": entry.batch_member.model_copy(
                        update={
                            "row_bytes": framing_bytes + payload_bytes,
                            "row_sha256": row_digest.hexdigest(),
                        }
                    ),
                }
            )
        )
    for path, generation in sources.items():
        require_signature(path, generation)
    if spec.capture == "minimal":
        return PreparedRequestPreviewV1(availability="minimal_capture")
    return report.model_copy(update={"requests": tuple(entries)})


def _charge_batch_report_entry(entry: PreparedRequestEntry, remaining: int) -> int:
    assert entry.prompt_text is not None
    # Reserve space for the separately counted fields, task separators,
    # and cohort warnings and counts added to the marker records later.
    remaining -= 64 + 2 * len(entry.tasks)
    if entry.cache is not None:
        remaining -= 32 * len(entry.cache.prefixes)
    encoder = json.JSONEncoder()
    metadata = entry.model_dump(
        mode="json", exclude={"tasks", "prompt_text", "payload_text"}
    )
    # Count each task independently so repeated item IDs never materialize
    # as a single serialized tasks array before the budget check.
    for part in chain(
        encoder.iterencode(metadata),
        chain.from_iterable(
            encoder.iterencode(task.model_dump(mode="json")) for task in entry.tasks
        ),
    ):
        remaining -= len(part)
        if remaining < 0:
            raise _PreviewLimitError(_REPORT_LIMIT)
    # Account for escaping in small pieces of the two potentially large fields.
    for value in (entry.prompt_text, entry.payload_text):
        for start in range(0, len(value), 4096):
            remaining -= len(encoder.encode(value[start : start + 4096])) - 2
            if remaining < 0:
                raise _PreviewLimitError(_REPORT_LIMIT)
    return remaining


def _responses_or_messages_batch_preview(
    spec: RunSpecV3,
    source_bytes: int,
    sources: dict[Path, FileSignature],
    item_id: str | None,
    pair_uid: str | None,
    trait_id: str | None,
) -> PreparedRequestPreviewV1:
    from judgmentllm.anthropic_batch_transport import batch_context as anthropic_context
    from judgmentllm.anthropic_prompts import RenderedAnthropicPromptV1
    from judgmentllm.cache_advisory import (
        WarningCode,
        _estimator,  # pyright: ignore[reportPrivateUsage]
        estimate_prefix_tokens,
        prefix_token_warnings,
    )
    from judgmentllm.openai_batch_transport import batch_context as openai_context
    from judgmentllm.production_prompts import (
        CacheBoundaryError,
        RenderedProductionPromptV1,
    )
    from judgmentllm.providers.anthropic import AnthropicReadinessError
    from judgmentllm.providers.anthropic_batch import AnthropicBatchAdapter
    from judgmentllm.providers.openai import OpenAIReadinessError
    from judgmentllm.providers.openai_batch import OpenAIBatchAdapter

    if spec.provider == "anthropic":
        context = anthropic_context(spec)
        adapter = AnthropicBatchAdapter(context)
    else:
        context = openai_context(spec)
        adapter = OpenAIBatchAdapter(context)
    try:
        adapter.validate(spec)
    except (AnthropicReadinessError, OpenAIReadinessError):
        raise LifecycleError(
            "unsupported_capability", "Prepared preview requires the pinned Batch SDK."
        ) from None
    template, source_bytes = _batch_sources(spec, source_bytes, sources)
    profile = adapter.capabilities(spec)
    plan = plan_run(spec, capabilities=profile)
    _validate_batch_templates(spec, template, plan)
    max_responses = None
    if spec.rubric is not None:
        _bound_batch_schemas(spec, plan.trait_groups)
        max_responses = _rubric_response_limit(spec, plan, context.limits.max_members)

    def records(
        source: InputSpec, kind: Literal["response", "pair"]
    ) -> Iterator[ResponseItem | PairTask]:
        nonlocal source_bytes
        raw = _read_source(source.path, source_bytes, sources)
        source_bytes -= len(raw)
        with BytesIO(raw) as stream:
            for located in iter_records(stream, source, kind=kind):
                record = located.record
                if private_preview_content(record.model_dump(mode="json")):
                    raise _Withheld
                yield record

    responses: dict[str, ResponseItem] = {}
    for response in records(spec.input, "response"):
        assert isinstance(response, ResponseItem)
        if max_responses is not None and len(responses) >= max_responses:
            raise _PreviewLimitError(_BATCH_RUBRIC_LIMIT)
        if response.item_id in responses:
            raise ValueError("Duplicate response ID.")
        responses[response.item_id] = response

    def lookup(
        kind: Literal["response", "pair"], identifier: str
    ) -> ResponseItem | PairTask:
        if (
            kind == "pair"
            and isinstance(record, PairTask)
            and record.pair_uid == identifier
        ):
            return record
        if kind != "response" or identifier not in responses:
            raise ValueError("Assessment references a missing input.")
        return responses[identifier]

    report = _report(spec, context.protocol)
    shard_id = stable_id("native-batch-shard", _PREVIEW_RUN_ID, 0)
    config_digest = configuration_digest(spec)
    header, separator, trailer, _ = shard_framing(context)
    remaining = (
        min(_BATCH_ARTIFACT_LIMIT, context.limits.max_input_bytes)
        - len(header)
        - len(trailer)
    )
    report_remaining = (
        _PREVIEW_BYTE_LIMIT - 1024 - len(json.dumps(report.model_dump(mode="json")))
    )
    explicit = spec.execution.cache_policy == "explicit"
    _, estimate = (
        _estimator()
        if explicit and spec.provider == "openai" and spec.capture == "full"
        else (None, None)
    )
    preview_warnings: dict[WarningCode, PreparedCacheWarning] = {
        "unknown": "unknown_tokens",
        "short": "below_minimum",
        "borderline": "near_minimum",
        "disagreement": "disagreement",
    }
    counts: Counter[str] = Counter()
    cohorts: dict[CacheBreakpoint, set[str]] = defaultdict(set)
    position = 0
    seen: set[str] = set()
    selected: list[PreparedRequestEntry] = []
    found_selection = False
    inputs = responses.values() if spec.pairs is None else records(spec.pairs, "pair")
    for record in inputs:
        pair = record if isinstance(record, PairTask) else None
        if pair is not None:
            if pair.pair_uid in seen:
                raise ValueError("Duplicate presented pair UID.")
            seen.add(pair.pair_uid)
        for request in plan_record(
            spec, record, template_text=template, capabilities=profile
        ):
            if position >= min(64, context.limits.max_members):
                raise _PreviewLimitError("Prepared preview allows up to 64 requests.")
            prompt_limit = min(
                spec.prompt.limits.max_output_bytes, (remaining - 1024) // 13
            )
            if prompt_limit <= 0:
                raise _PreviewLimitError(_BATCH_LIMIT)
            limits = spec.prompt.limits.model_copy(
                update={"max_output_bytes": prompt_limit}
            )
            bounded = spec.model_copy(
                update={"prompt": spec.prompt.model_copy(update={"limits": limits})}
            )
            try:
                rendered = render_batch_request(bounded, template, request, lookup)
            except CacheBoundaryError as error:
                raise LifecycleError("validation", str(error)) from None
            left = None if pair is None else responses[pair.left_item_id]
            right = None if pair is None else responses[pair.right_item_id]
            dependency = _request_dependency(
                config_digest, request, record, left, right
            )
            attempt_id, key = initial_batch_member_ids(
                _PREVIEW_RUN_ID, request.request_uid
            )
            if isinstance(adapter, AnthropicBatchAdapter):
                if not isinstance(rendered, RenderedAnthropicPromptV1):
                    raise IntegrityError("Messages preview compiler differs.")
                wire = adapter.prepare(spec, dependency, rendered)
            else:
                wire = adapter.prepare(spec, dependency, rendered)
            if not batch_wire(wire):
                raise IntegrityError("Batch preview requires a native commitment.")
            row = encode_row(key, wire)
            raw = rendered.text.encode("utf-8")
            remaining -= len(raw) + len(wire.payload) + len(row) + len(separator)
            if remaining < 0:
                raise _PreviewLimitError(_BATCH_LIMIT)
            payload = wire.payload.decode("utf-8")
            if private_preview_content(rendered.text) or private_preview_content(
                parse_json(payload)
            ):
                raise _Withheld

            matches = (
                isinstance(record, ResponseItem)
                and record.item_id == item_id
                or pair is not None
                and pair.pair_uid == pair_uid
            ) and (trait_id is None or trait_id in request.trait_ids)
            found_selection |= matches
            if spec.capture == "minimal":
                position += 1
                continue

            cache = None
            if explicit:
                wire_blocks: tuple[str, ...] = ()
                if (
                    isinstance(rendered, RenderedProductionPromptV1)
                    and rendered.explicit_cache
                ):
                    prefixes = rendered.explicit_cache.prefixes
                    ttl, minimum = rendered.explicit_cache.effective_ttl, 1024
                    if estimate is not None:
                        wire_blocks = rendered.explicit_cache.blocks(rendered.text)[:-1]
                elif (
                    isinstance(rendered, RenderedAnthropicPromptV1)
                    and rendered.cache_prefixes
                ):
                    prefixes = rendered.cache_prefixes
                    ttl, minimum = (
                        rendered.output_commitment.request_policy.cache_ttl,
                        512,
                    )
                else:
                    raise IntegrityError(
                        "Explicit Batch preview lacks protected prefixes."
                    )
                assert ttl is not None and spec.prompt.cache_breakpoints is not None
                marks: list[PreparedCachePrefixV1] = []
                history: list[str] = []
                for index, (selector, prefix) in enumerate(
                    zip(spec.prompt.cache_breakpoints, prefixes, strict=True), 1
                ):
                    history.append(prefix.prefix_sha256)
                    cohort = semantic_digest(
                        "batch-explicit-cache-cohort-v1",
                        [
                            context,
                            ttl,
                            rendered.output_commitment.sdk_config_fragment_text,
                            rendered.output_commitment.reasoning_policy,
                            spec.generation,
                            history,
                        ],
                    )
                    counts[cohort] += 1
                    cohorts[selector].add(cohort)
                    joined, separate = estimate_prefix_tokens(
                        wire_blocks[:index], estimate
                    )
                    marks.append(
                        PreparedCachePrefixV1(
                            marker=selector,
                            prefix=ByteCommitment(
                                sha256=prefix.prefix_sha256,
                                byte_length=prefix.prefix_bytes,
                            ),
                            cohort_sha256=cohort,
                            matching_requests=1,
                            estimated_tokens=joined,
                            wire_block_estimated_tokens=separate,
                            warnings=tuple(
                                preview_warnings[warning]
                                for warning in prefix_token_warnings(joined, separate)
                            ),
                        )
                    )
                cache = PreparedBatchCacheV1(
                    effective_ttl=ttl,
                    provider_reference_tokens=minimum,
                    prefixes=tuple(marks),
                )
            if matches:
                entry = _entry(
                    dependency,
                    attempt_id=attempt_id,
                    membership_sha256=semantic_digest(
                        "attempt-membership", list(wire.task_ids)
                    ),
                    prompt=ByteCommitment(
                        sha256=wire.prompt_sha256, byte_length=len(raw)
                    ),
                    payload=ByteCommitment(
                        sha256=wire.payload_sha256, byte_length=len(wire.payload)
                    ),
                    batch_member=BatchPreviewMember(
                        shard_id=shard_id,
                        member_key=key,
                        position=position,
                        row_sha256=bytes_digest(row),
                        row_bytes=len(row),
                    ),
                    batch_choice=None
                    if pair is None
                    else BatchChoicePreview(
                        original_order=(pair.left_item_id, pair.right_item_id),
                        presented_order=(
                            pair.presented_order[0],
                            pair.presented_order[1],
                        ),
                        choice_aliases=ESSAY_ALIASES,
                    ),
                )
                selected_entry = entry.model_copy(
                    update={
                        "prompt_text": rendered.text,
                        "payload_text": payload,
                        "cache": cache,
                    }
                )
                report_remaining = _charge_batch_report_entry(
                    selected_entry, report_remaining
                )
                selected.append(selected_entry)
            position += 1

    for path, generation in sources.items():
        require_signature(path, generation)
    if not found_selection:
        raise LifecycleError(
            "not_found", "Selection is absent from prepared membership."
        )
    if spec.capture == "minimal":
        return PreparedRequestPreviewV1(availability="minimal_capture")
    entries: list[PreparedRequestEntry] = []
    for entry in selected:
        if entry.cache is None:
            entries.append(entry)
            continue
        cache = entry.cache.model_copy(
            update={
                "prefixes": tuple(
                    mark.model_copy(
                        update={
                            "matching_requests": counts[mark.cohort_sha256],
                            "warnings": (*mark.warnings, "multiple_cohorts")
                            if len(cohorts[mark.marker]) > 1
                            else mark.warnings,
                        }
                    )
                    for mark in entry.cache.prefixes
                )
            }
        )
        entries.append(entry.model_copy(update={"cache": cache}))
    return report.model_copy(update={"requests": tuple(entries)})


def _gemini_batch_preview(
    spec: RunSpecV3,
    source_bytes: int,
    sources: dict[Path, FileSignature],
    item_id: str | None,
    pair_uid: str | None,
    trait_id: str | None,
) -> PreparedRequestPreviewV1:
    from judgmentllm.gemini_batch_transport import (
        batch_context,
        compile_member,
        execution_context,
    )
    from judgmentllm.gemini_transport import GEMINI_BATCH_CACHE_DEFAULT_SECONDS

    execution_context(spec, ordinary=True)
    context = batch_context(spec, ordinary=True)
    template, source_bytes = _batch_sources(spec, source_bytes, sources)
    plan = plan_run(spec)
    _validate_batch_templates(spec, template, plan)
    max_responses = None
    if spec.rubric is not None:
        _bound_batch_schemas(spec, plan.trait_groups)
        max_responses = _rubric_response_limit(spec, plan, context.limits.max_members)

    def read_records(
        source: InputSpec, kind: Literal["response", "pair"]
    ) -> Iterator[ResponseItem | PairTask]:
        nonlocal source_bytes
        raw = _read_source(source.path, source_bytes, sources)
        source_bytes -= len(raw)
        with BytesIO(raw) as stream:
            for located in iter_records(stream, source, kind=kind):
                record = located.record
                if private_preview_content(record.model_dump(mode="json")):
                    raise _Withheld
                yield record

    responses: dict[str, ResponseItem] = {}
    for response in read_records(spec.input, "response"):
        assert isinstance(response, ResponseItem)
        if max_responses is not None and len(responses) >= max_responses:
            raise _PreviewLimitError(_BATCH_RUBRIC_LIMIT)
        if response.item_id in responses:
            raise ValueError("Duplicate response ID.")
        responses[response.item_id] = response

    criteria = {criterion.trait_id for criterion in spec.criteria}
    seen: set[str] = set()
    report = _report(spec, context.protocol)
    config_digest = configuration_digest(spec)
    shard_id = stable_id("native-batch-shard", _PREVIEW_RUN_ID, 0)
    remaining = min(_BATCH_ARTIFACT_LIMIT, context.limits.max_input_bytes)
    report_remaining = (
        _PREVIEW_BYTE_LIMIT - 1024 - len(json.dumps(report.model_dump(mode="json")))
    )
    entries: list[PreparedRequestEntry] = []
    found = False
    position = 0
    inputs = (
        responses.values() if spec.pairs is None else read_records(spec.pairs, "pair")
    )
    for record in inputs:
        pair = record if isinstance(record, PairTask) else None
        if pair is not None:
            if pair.pair_uid in seen:
                raise ValueError("Duplicate presented pair UID.")
            seen.add(pair.pair_uid)
            if pair.trait_id not in criteria:
                raise ValueError("Pair references an unknown criterion.")
            if (
                pair.left_item_id not in responses
                or pair.right_item_id not in responses
            ):
                raise ValueError("Pair references a missing response.")

        def lookup(
            kind: Literal["response", "pair"],
            identifier: str,
            record: PairTask | ResponseItem = record,
        ) -> ResponseItem | PairTask:
            if (
                kind == "pair"
                and isinstance(record, PairTask)
                and identifier == record.pair_uid
            ):
                return record
            if kind != "response" or identifier not in responses:
                raise ValueError("Assessment references a missing input.")
            return responses[identifier]

        matches_input = (
            pair.pair_uid == pair_uid
            if pair is not None
            else isinstance(record, ResponseItem) and record.item_id == item_id
        )
        for request in plan_record(spec, record, template_text=template):
            if position >= min(64, context.limits.max_members):
                raise _PreviewLimitError(
                    "Gemini Batch preview allows up to 64 requests."
                )
            attempt_id, key = initial_batch_member_ids(
                _PREVIEW_RUN_ID, request.request_uid
            )
            # Account for initial framing and potential JSON escaping in both body and row.
            prompt_limit = min(
                spec.prompt.limits.max_output_bytes, (remaining - 1024) // 13
            )
            if prompt_limit <= 0:
                raise _PreviewLimitError(_BATCH_LIMIT)
            bounded = spec.model_copy(
                update={
                    "prompt": spec.prompt.model_copy(
                        update={
                            "limits": spec.prompt.limits.model_copy(
                                update={"max_output_bytes": prompt_limit}
                            ),
                        }
                    ),
                }
            )
            try:
                compiled = compile_member(
                    bounded,
                    request,
                    lookup,
                    member_key=key,
                    template=template,
                    ordinary=True,
                )
            except PromptError:
                raise _PreviewLimitError(
                    "Batch preview could not render within its prompt and Batch byte limits."
                ) from None
            remaining -= (
                len(compiled.prompt) + len(compiled.payload) + len(compiled.row)
            )
            if remaining < 0:
                raise _PreviewLimitError(_BATCH_LIMIT)
            prompt_text = compiled.prompt.decode("utf-8")
            payload_text = compiled.payload.decode("utf-8")
            if private_preview_content(prompt_text) or private_preview_content(
                parse_json(payload_text)
            ):
                raise _Withheld

            member_position = position
            position += 1
            if not matches_input or (
                trait_id is not None and trait_id not in request.trait_ids
            ):
                continue
            found = True
            if spec.capture == "minimal":
                continue
            dependency = _request_dependency(
                config_digest,
                request,
                record,
                None if pair is None else responses[pair.left_item_id],
                None if pair is None else responses[pair.right_item_id],
            )
            entry = _entry(
                dependency,
                attempt_id=attempt_id,
                membership_sha256=semantic_digest(
                    "attempt-membership", [task.task_id for task in request.tasks]
                ),
                prompt=ByteCommitment(
                    sha256=bytes_digest(compiled.prompt),
                    byte_length=len(compiled.prompt),
                ),
                payload=ByteCommitment(
                    sha256=bytes_digest(compiled.payload),
                    byte_length=len(compiled.payload),
                ),
                batch_member=BatchPreviewMember(
                    shard_id=shard_id,
                    member_key=key,
                    position=member_position,
                    row_sha256=bytes_digest(compiled.row),
                    row_bytes=len(compiled.row),
                ),
                batch_choice=None
                if pair is None
                else BatchChoicePreview(
                    original_order=(pair.left_item_id, pair.right_item_id),
                    presented_order=(pair.presented_order[0], pair.presented_order[1]),
                    choice_aliases=ESSAY_ALIASES,
                ),
            ).model_copy(
                update={"prompt_text": prompt_text, "payload_text": payload_text}
            )
            if compiled.named_cache_prefix is not None:
                entry = entry.model_copy(
                    update={
                        "gemini_named_cache": GeminiNamedCachePreview(
                            protected_prefix=ByteCommitment(
                                sha256=compiled.named_cache_prefix.prefix_sha256,
                                byte_length=compiled.named_cache_prefix.prefix_bytes,
                            ),
                            ttl_seconds=spec.prompt.gemini_cache_ttl_seconds
                            or GEMINI_BATCH_CACHE_DEFAULT_SECONDS,
                        )
                    }
                )
            report_remaining = _charge_batch_report_entry(entry, report_remaining)
            entries.append(entry)

    for path, generation in sources.items():
        require_signature(path, generation)
    if not found:
        raise LifecycleError(
            "not_found", "Selection is absent from prepared membership."
        )
    if spec.capture == "minimal":
        return PreparedRequestPreviewV1(availability="minimal_capture")
    return report.model_copy(update={"requests": tuple(entries)})


def _bounded_artifacts(
    report: PreparedRequestPreviewV1, entries: Iterator[_SelectedArtifacts]
) -> list[_SelectedArtifacts]:
    # Count ASCII JSON metadata and allow space for the CLI envelope and framing.
    used = 1024 + len(json.dumps(report.model_dump(mode="json")))
    selected: list[_SelectedArtifacts] = []
    for artifacts in entries:
        used += (
            len(json.dumps(artifacts.entry.model_dump(mode="json")))
            + 1  # Array delimiter.
            # Store reads verify then reopen. JSON can escape one byte as six.
            + 8 * (artifacts.prompt.byte_length + artifacts.payload.byte_length)
        )
        if used > _PREVIEW_BYTE_LIMIT:
            raise _PreviewLimitError(_REPORT_LIMIT)
        selected.append(artifacts)
    return selected


def _root_scope(
    document: object,
) -> Literal[
    "openai_batch", "gemini_batch", "responses_or_messages_batch", "decisions"
]:
    if not isinstance(document, dict):
        raise ValueError("Prepared preview configuration must contain a mapping.")
    fields = cast(dict[str, object], document)
    execution = fields.get("execution", {})
    if not isinstance(execution, dict):
        raise ValueError("execution must contain a mapping.")
    execution = cast(dict[str, object], execution)
    mode = execution.get("mode", "live")
    route = (fields.get("provider"), fields.get("endpoint"))
    version = fields.get("schema_version")
    if type(version) is int and version == 4 and route in _DECISIONS_ROUTES:
        if mode in ("live", "bulk_live"):
            return "decisions"
        raise LifecycleError("unsupported_capability", _UNSUPPORTED_ROUTE)
    if type(version) is not int or version != 3 or mode != "batch_native":
        raise LifecycleError("unsupported_capability", _UNSUPPORTED_ROUTE)

    prompt = fields.get("prompt")
    if not isinstance(prompt, dict):
        raise LifecycleError("unsupported_capability", _UNSUPPORTED_ROUTE)
    prompt = cast(dict[str, object], prompt)
    if prompt.get("structured_output") != "native":
        raise LifecycleError("unsupported_capability", _UNSUPPORTED_ROUTE)
    kind = fields.get("task_kind")
    if kind not in ("rubric", "pairwise"):
        raise LifecycleError("unsupported_capability", _UNSUPPORTED_ROUTE)

    policy = execution.get("cache_policy")
    model = fields.get("model")
    openai = (
        route == ("openai", "responses")
        and isinstance(model, str)
        and prompt.get("native_mechanism") == OPENAI_CACHE_MECHANISM
    )
    anthropic = (
        route == ("anthropic", "messages")
        and isinstance(model, str)
        and prompt.get("native_mechanism") == ANTHROPIC_CACHE_MECHANISM
    )
    markers = prompt.get("cache_breakpoints")
    if route == ("gemini", "models.generate_content"):
        scope = "gemini_batch"
    elif (
        (openai or anthropic)
        and execution.get("tier") is None
        and execution.get("bulk_limits") is None
        and prompt.get("advanced", False) is False
    ):
        if (
            policy == "explicit"
            and isinstance(markers, list)
            and 1 <= len(cast(list[object], markers)) <= 4
        ):
            scope = "responses_or_messages_batch"
        elif policy in (None, "off") and markers is None:
            scope = (
                "openai_batch"
                if openai and kind == "rubric"
                else "responses_or_messages_batch"
            )
        else:
            raise LifecycleError("unsupported_capability", _UNSUPPORTED_ROUTE)
    else:
        raise LifecycleError("unsupported_capability", _UNSUPPORTED_ROUTE)

    limits = prompt.get("limits")
    if isinstance(limits, dict):
        maximum = cast(dict[str, object], limits).get("max_output_bytes")
        if type(maximum) is int and maximum > _BATCH_RENDER_LIMIT:
            raise _PreviewLimitError(
                "Batch preview requires prompt.limits.max_output_bytes at most 16 MiB."
            )
    return scope


def _preview_spec(
    origin: Path, sources: dict[Path, FileSignature]
) -> tuple[RunSpecV3 | RunSpecV4, int]:
    root = _read_source(origin, _PREVIEW_BYTE_LIMIT, sources)
    document = parse_document(
        root.decode("utf-8"), origin, max_yaml_expansion=_PREVIEW_BYTE_LIMIT
    )
    scope = _root_scope(document)
    remaining = _BATCH_SOURCE_LIMIT - len(root)
    if scope != "decisions" and remaining < 0:
        raise _PreviewLimitError("Source exceeds its byte bound.")

    def read_config(path: Path) -> object:
        nonlocal remaining
        if path == origin:
            return document
        if scope == "decisions":
            return read_document(path)
        limit = remaining
        content = _read_source(path, limit, sources)
        remaining -= len(content)
        return parse_document(content.decode("utf-8"), path, max_yaml_expansion=limit)

    spec = _load_run_spec(origin, document_reader=read_config)
    assert isinstance(spec, (RunSpecV3, RunSpecV4))
    return spec, remaining


def _inspect_decisions(
    prepared: DecisionsPreparedRun,
    item_id: str | None,
    trait_id: str | None,
    pair_uid: str | None,
) -> PreparedRequestPreviewV1:
    selection = _selected(prepared, item_id, trait_id, pair_uid)
    first = next(selection, None)
    if first is None:
        raise LifecycleError(
            "not_found", "Selection is absent from prepared membership."
        )
    if prepared.manifest.capture == "minimal":
        return PreparedRequestPreviewV1(availability="minimal_capture")
    report = _report(prepared.spec, prepared.context().protocol)
    entries = _decisions_entries(prepared, chain((first,), selection))
    artifacts = _bounded_artifacts(report, entries)
    if private_preview_content(report.model_dump()) or any(
        private_preview_content(a.entry.model_dump()) for a in artifacts
    ):
        raise _Withheld
    return report.model_copy(
        update={"requests": tuple(_read_entry(prepared, a) for a in artifacts)}
    )


def preview_prepared_request(
    config: Path,
    *,
    item_id: str | None = None,
    trait_id: str | None = None,
    pair_uid: str | None = None,
    store: str | Path | None = None,
) -> PreparedRequestPreviewV1:
    """Expose selected, screened artifacts from offline initial preparation."""
    try:
        return _preview(config, item_id, trait_id, pair_uid, store)
    except _Withheld:
        return PreparedRequestPreviewV1(availability="withheld")
    except _PreviewLimitError as error:
        raise LifecycleError("validation", str(error)) from None
    except RecursionError:
        raise LifecycleError(
            "validation", "Prepared preview input is too deeply nested."
        ) from None
    except IntegrityError:
        raise LifecycleError(
            "validation", "Local preparation or artifact verification failed."
        ) from None


def preview_original_live_request(
    run_id: str,
    *,
    store: Path,
    seal: str,
    item_id: str | None = None,
    trait_id: str | None = None,
    pair_uid: str | None = None,
) -> PreparedRequestPreviewV1:
    """Read selected original live payloads from a verified preparation."""
    return _preview_original_live(
        run_id, store, seal, ((item_id, trait_id, pair_uid),), multiple=False
    )[0]


def preview_original_live_requests(
    run_id: str, *, store: Path, seal: str, selection: PreparedPreviewSelection
) -> PreparedPreviewReports:
    """Read several selections against the same sealed generative preparation."""
    selectors = tuple(
        (entry.item_id, entry.trait_id, entry.pair_uid) for entry in selection.selectors
    )
    return PreparedPreviewReports(
        reports=_preview_original_live(run_id, store, seal, selectors, multiple=True)
    )


_PreviewSelector = tuple[str | None, str | None, str | None]


def _preview_original_live(
    run_id: str,
    store: Path,
    seal: str,
    selectors: tuple[_PreviewSelector, ...],
    *,
    multiple: bool,
) -> tuple[PreparedRequestPreviewV1, ...]:
    from judgmentllm.config import load_run_spec

    # Reuse lifecycle error translation and adapter selection for read-only
    # preview without going through a start or resume service.
    from judgmentllm.lifecycle import (
        _errors,  # pyright: ignore[reportPrivateUsage]
        _managed_live_adapter,  # pyright: ignore[reportPrivateUsage]
        _production_context,  # pyright: ignore[reportPrivateUsage]
        _profile,  # pyright: ignore[reportPrivateUsage]
    )
    from judgmentllm.preparation import (
        _load_manifest,  # pyright: ignore[reportPrivateUsage]
        _reopen_prepared_run,  # pyright: ignore[reportPrivateUsage]
        open_prepared_run,
    )

    with _errors(run_id, store), ExitStack() as inspection:
        repository = inspection.enter_context(status_repository(store))
        run = repository.get_run(run_id)
        manifest = _load_manifest(repository, run_id, unsealed=False)
        live = (
            manifest.managed_live_retry is not None
            if repository.managed_authority
            else manifest.original_live_store_sha256 is not None
        )
        if (
            run.manifest_sha256 != seal
            or not live
            or manifest.configuration_location is None
        ):
            raise ValueError(
                "preview requires the exact original live preparation seal"
            )
        for item_id, trait_id, pair_uid in selectors:
            if (
                run.task_kind == "rubric"
                and (item_id is None or pair_uid is not None)
                or run.task_kind == "pairwise"
                and (
                    pair_uid is None
                    or item_id is not None
                    or (multiple and trait_id is not None)
                )
            ):
                raise ValueError(
                    "select item_id for rubric or an exact pair_uid for pairwise"
                )
        if manifest.capture == "minimal":
            return tuple(
                PreparedRequestPreviewV1(availability="minimal_capture")
                for _ in selectors
            )
        spec = load_run_spec(manifest.configuration_location)
        if not isinstance(spec, RunSpecV3):
            raise IntegrityError("Original live preview requires a V3 specification.")
        from judgmentllm.providers.openai import OpenAIAdapter

        original_context_sha256 = (
            manifest.transport_context_sha256
            if isinstance(manifest, ExecutableRunManifestV4)
            else None
        )
        if repository.managed_authority:
            adapter = _managed_live_adapter(
                spec,
                automatic_retry=bool(
                    manifest.managed_live_retry
                    and manifest.managed_live_retry.automatic_retry
                ),
                original_context_sha256=original_context_sha256,
            )
            capabilities = (
                adapter.capabilities(
                    spec, original_context_sha256=original_context_sha256
                )
                if isinstance(adapter, OpenAIAdapter)
                else adapter.capabilities(spec)
            )
            prepared = _reopen_prepared_run(
                repository,
                run_id,
                scope=None,
                spec=spec,
                capabilities=capabilities,
                transport_context=adapter.transport_context,
            )
        else:
            inspection.close()
            if isinstance(manifest, ExecutableRunManifestV4) and (
                spec.provider,
                spec.endpoint,
            ) == ("openai", "responses"):
                adapter = OpenAIAdapter(spec.endpoint, spec.model)
                capabilities = adapter.capabilities(
                    spec, original_context_sha256=original_context_sha256
                )
            else:
                capabilities = _profile(spec, None)
            prepared = open_prepared_run(
                run_id,
                store=store,
                spec=spec,
                capabilities=capabilities,
                transport_context=_production_context(spec),
            )
        with prepared:
            if prepared.manifest_sha256 != seal:
                raise IntegrityError("original live preparation changed before preview")
            protocol = {
                "openai": "openai-responses-live-v1",
                "anthropic": "anthropic-messages-live-v1",
                "gemini": "gemini-developer-live-v1",
            }[spec.provider]
            report = _report(spec, protocol).model_copy(
                update={"preparation_run_id": run_id}
            )
            selections = (
                _preview_selections(prepared, selectors)
                if multiple
                else (_selected(prepared, *selectors[0]),)
            )
            reports: list[PreparedRequestPreviewV1] = []
            available = _PREVIEW_BYTE_LIMIT - 2048
            location = store.resolve()
            for selected in selections:
                selected_report = _original_live_report(
                    prepared, report, selected, spec, location
                )
                if multiple:
                    available -= (
                        len(selected_report.model_dump_json().encode("utf-8")) + 1
                    )
                    if available < 0:
                        raise _PreviewLimitError(_REPORT_LIMIT)
                reports.append(selected_report)
            return tuple(reports)


def _preview_selections(
    prepared: PreparedRun, selectors: tuple[_PreviewSelector, ...]
) -> tuple[Iterator[RequestDependency], ...]:
    by_selector: dict[_PreviewSelector, list[RequestDependency]] = {
        selector: [] for selector in selectors
    }
    matched = 0
    for dependency in prepared.iter_request_dependencies():
        keys: set[_PreviewSelector] = set()
        for task in dependency.request.tasks:
            if task.item_id is not None:
                keys.add((task.item_id, task.trait_id, None))
                keys.add((task.item_id, None, None))
            if task.pair_uid is not None:
                keys.add((None, None, task.pair_uid))
        for key in keys.intersection(by_selector):
            matched += 1
            if matched > 512:
                raise _PreviewLimitError(_REPORT_LIMIT)
            by_selector[key].append(dependency)
    return tuple(iter(by_selector[selector]) for selector in selectors)


def _original_live_report(
    prepared: PreparedRun,
    report: PreparedRequestPreviewV1,
    selected: Iterator[RequestDependency],
    spec: RunSpecV3,
    location: Path,
) -> PreparedRequestPreviewV1:
    artifacts = _bounded_artifacts(report, _original_live_entries(prepared, selected))
    if not artifacts:
        raise LifecycleError(
            "not_found", "Selection is absent from prepared membership."
        )
    try:
        if private_preview_content(report.model_dump()) or any(
            private_preview_content(a.entry.model_dump()) for a in artifacts
        ):
            raise _Withheld
        selected_report = report.model_copy(
            update={
                "requests": tuple(
                    _read_entry(prepared, artifact) for artifact in artifacts
                )
            }
        )
        return _with_storage(selected_report, spec, location)
    except _Withheld:
        return PreparedRequestPreviewV1(availability="withheld")


def preview_original_batch_request(
    run_id: str,
    *,
    store: Path,
    seal: str,
    item_id: str | None = None,
    trait_id: str | None = None,
    pair_uid: str | None = None,
) -> PreparedRequestPreviewV1:
    """Read the committed provider member from the original managed Batch."""
    return _preview_original_batch(
        run_id, store, seal, ((item_id, trait_id, pair_uid),), multiple=False
    )[0]


def preview_original_batch_requests(
    run_id: str, *, store: Path, seal: str, selection: PreparedPreviewSelection
) -> PreparedPreviewReports:
    """Resolve ordered selectors in one verified preparation and membership scan."""
    selectors = tuple(
        (entry.item_id, entry.trait_id, entry.pair_uid) for entry in selection.selectors
    )
    return PreparedPreviewReports(
        reports=_preview_original_batch(run_id, store, seal, selectors, multiple=True)
    )


def _preview_original_batch(
    run_id: str,
    store: Path,
    seal: str,
    selectors: tuple[_PreviewSelector, ...],
    *,
    multiple: bool,
) -> tuple[PreparedRequestPreviewV1, ...]:
    from judgmentllm.lifecycle import _errors  # pyright: ignore[reportPrivateUsage]

    # Keep the seal check and artifact reads in the same checked repository.
    from judgmentllm.preparation import (
        _load_manifest,  # pyright: ignore[reportPrivateUsage]
        _reopen_prepared_run,  # pyright: ignore[reportPrivateUsage]
    )
    from judgmentllm.preparation.manifest import (
        ExecutableRunManifestV13,
        ExecutableRunManifestV14,
        NativeBatchManifest,
    )

    with _errors(run_id, store), status_repository(store) as repository:
        manifest = _load_manifest(repository, run_id, unsealed=False)
        if (
            not repository.managed_authority
            or not isinstance(manifest, NativeBatchManifest)
            or repository.get_manifest(run_id).artifact.sha256 != seal
        ):
            raise ValueError(
                "preview requires the exact original managed Batch preparation seal"
            )
        for item_id, trait_id, pair_uid in selectors:
            if (
                manifest.task_kind == "rubric"
                and (item_id is None or pair_uid is not None)
                or manifest.task_kind == "pairwise"
                and (
                    pair_uid is None
                    or item_id is not None
                    or (multiple and trait_id is not None)
                )
            ):
                raise ValueError(
                    "select item_id for rubric or an exact pair_uid for pairwise"
                )
        if manifest.capture == "minimal":
            return tuple(
                PreparedRequestPreviewV1(availability="minimal_capture")
                for _ in selectors
            )
        capability_resolver = None
        if isinstance(manifest, ExecutableRunManifestV13):
            from judgmentllm.providers.openai_batch import OpenAIBatchAdapter

            capability_resolver = OpenAIBatchAdapter(
                manifest.batch_context
            ).capabilities
        elif isinstance(manifest, ExecutableRunManifestV14):
            from judgmentllm.anthropic_batch_transport import batch_capabilities

            capability_resolver = batch_capabilities
        with _reopen_prepared_run(
            repository, run_id, scope=None, capability_resolver=capability_resolver
        ) as prepared:
            if prepared.manifest_sha256 != seal:
                raise IntegrityError(
                    "original Batch preparation changed before preview"
                )
            report = _report(prepared.spec, manifest.batch_context.protocol).model_copy(
                update={"preparation_run_id": run_id}
            )
            try:
                selections = (
                    _preview_selections(prepared, selectors)
                    if multiple
                    else (_selected(prepared, *selectors[0]),)
                )
            except _PreviewLimitError as error:
                raise LifecycleError("validation", str(error)) from None
            ordered = [
                {dependency.request.request_uid: dependency for dependency in selection}
                for selection in selections
            ]
            chosen = {
                uid: member
                for selection in ordered
                for uid, member in selection.items()
            }

            def entries() -> Iterator[_SelectedArtifacts]:
                for _, members in iter_verified_batch_shards(
                    repository,
                    manifest,
                    through=manifest.batch_shard_count - 1,
                    bounded_reads=True,
                ):
                    for member in members:
                        dependency = chosen.pop(member.request_uid, None)
                        if dependency is None:
                            continue
                        attempt = repository.get_attempt_for_request(
                            run_id, member.request_uid, attempt_number=1
                        )
                        if attempt is None or (
                            attempt.attempt_id,
                            dependency.dependency_sha256,
                            attempt.membership_sha256,
                        ) != (
                            member.attempt_id,
                            member.dependency_sha256,
                            member.membership_sha256,
                        ):
                            raise IntegrityError(
                                "Batch preview differs from committed membership"
                            )
                        entry = _entry(
                            dependency,
                            attempt_id=member.attempt_id,
                            membership_sha256=member.membership_sha256,
                            prompt=ByteCommitment(
                                sha256=member.prompt.sha256,
                                byte_length=member.prompt.byte_length,
                            ),
                            payload=ByteCommitment(
                                sha256=member.payload.sha256,
                                byte_length=member.payload.byte_length,
                            ),
                            batch_member=BatchPreviewMember(
                                shard_id=member.shard_id,
                                member_key=member.member_key,
                                position=member.position,
                                row_sha256=member.row_sha256,
                                row_bytes=member.row_bytes,
                            ),
                        )
                        yield _SelectedArtifacts(entry, member.prompt, member.payload)

            try:
                artifacts = _bounded_artifacts(report, entries())
                if any(not selection for selection in ordered) or chosen:
                    raise LifecycleError(
                        "not_found", "Selection is absent from prepared membership."
                    )
                if private_preview_content(report.model_dump()):
                    return tuple(
                        PreparedRequestPreviewV1(availability="withheld")
                        for _ in selectors
                    )
                # Each committed artifact is verified and read once, including
                # when two rubric selectors share a request group.
                emitted: dict[str, PreparedRequestEntry | None] = {}
                for artifact in artifacts:
                    uid = artifact.entry.request_uid
                    try:
                        if private_preview_content(artifact.entry.model_dump()):
                            raise _Withheld
                        emitted[uid] = _read_entry(prepared, artifact)
                    except _Withheld:
                        emitted[uid] = None
                reports: list[PreparedRequestPreviewV1] = []
                available = _PREVIEW_BYTE_LIMIT - 2048
                for selection in ordered:
                    matched = tuple(
                        entry for uid, entry in emitted.items() if uid in selection
                    )
                    selected_report = (
                        PreparedRequestPreviewV1(availability="withheld")
                        if any(entry is None for entry in matched)
                        else report.model_copy(update={"requests": matched})
                    )
                    if multiple:
                        available -= (
                            len(selected_report.model_dump_json().encode("utf-8")) + 1
                        )
                        if available < 0:
                            raise _PreviewLimitError(_REPORT_LIMIT)
                    reports.append(selected_report)
                return tuple(reports)
            except _PreviewLimitError as error:
                raise LifecycleError("validation", str(error)) from None


def _original_live_entries(
    prepared: PreparedRun, selected: Iterator[RequestDependency]
) -> Iterator[_SelectedArtifacts]:
    run_id = prepared.manifest.run_id
    assert isinstance(prepared.spec, RunSpecV3)
    for dependency in selected:
        first = prepared.repository.get_attempt_for_request(
            run_id, dependency.request.request_uid, attempt_number=1
        )
        if first is None:
            raise IntegrityError("prepared request has no initial attempt")
        receipt = prepared.transport_for_attempt(first.attempt_id)
        if isinstance(receipt, DecisionsCommitmentV1):
            raise IntegrityError(
                "original generative request has a Decisions commitment"
            )
        prompt = prepared.repository.get_artifact(run_id, receipt.prompt_sha256)
        payload = prepared.repository.get_artifact(run_id, receipt.payload_sha256)
        if (
            receipt.dependency_sha256,
            receipt.prompt_bytes,
            receipt.payload_bytes,
        ) != (dependency.dependency_sha256, prompt.byte_length, payload.byte_length):
            raise IntegrityError(
                "original live preview differs from the sealed payload"
            )
        entry = _entry(
            dependency,
            attempt_id=first.attempt_id,
            membership_sha256=first.membership_sha256,
            prompt=ByteCommitment(sha256=prompt.sha256, byte_length=prompt.byte_length),
            payload=ByteCommitment(
                sha256=payload.sha256, byte_length=payload.byte_length
            ),
            output_format="text"
            if receipt.mechanism == "text"
            else "native_json_schema",
        )
        from judgmentllm.gemini_types import TransportCommitmentV4 as GeminiReceipt

        if (
            isinstance(receipt, GeminiReceipt)
            and receipt.named_cache_prefix is not None
        ):
            assert receipt.named_cache_ttl_seconds is not None
            entry = entry.model_copy(
                update={
                    "gemini_named_cache": GeminiNamedCachePreview(
                        protected_prefix=ByteCommitment(
                            sha256=receipt.named_cache_prefix.prefix_sha256,
                            byte_length=receipt.named_cache_prefix.prefix_bytes,
                        ),
                        ttl_seconds=receipt.named_cache_ttl_seconds,
                    )
                }
            )
        yield _SelectedArtifacts(entry, prompt, payload)


def _with_storage(
    report: PreparedRequestPreviewV1, spec: RunSpecification, location: Path
) -> PreparedRequestPreviewV1:
    if report.availability != "exact":
        return report
    body_bytes = sum(entry.payload.byte_length for entry in report.requests)
    estimate = estimate_storage(
        location,
        scope="selection",
        requests=len(report.requests),
        tasks=sum(len(entry.tasks) for entry in report.requests),
        capture=spec.capture,
        output_tokens=spec.generation.max_output_tokens if spec.generation else None,
        explanations=spec.execution.explanations,
        prepared_input_bytes=body_bytes,
        unprepared_input_bytes=body_bytes,
    )
    return report.model_copy(update={"storage_estimate": estimate})


def _preview(
    config: Path,
    item_id: str | None,
    trait_id: str | None,
    pair_uid: str | None,
    store: str | Path | None,
) -> PreparedRequestPreviewV1:
    sources: dict[Path, FileSignature] = {}
    spec, source_bytes = _preview_spec(config.resolve(), sources)
    if (
        spec.task_kind == "rubric"
        and (item_id is None or pair_uid is not None)
        or spec.task_kind == "pairwise"
        and (pair_uid is None or item_id is not None)
    ):
        raise ValueError("select item_id for rubric or an exact pair_uid for pairwise")
    if isinstance(spec, RunSpecV3):
        if is_gemini_developer_batch(spec):
            report = _gemini_batch_preview(
                spec, source_bytes, sources, item_id, pair_uid, trait_id
            )
        elif (
            spec.provider == "openai"
            and spec.task_kind == "rubric"
            and spec.execution.cache_policy == "off"
        ):
            assert item_id is not None
            report = _openai_batch_preview(
                spec, source_bytes, sources, item_id, trait_id
            )
        else:
            report = _responses_or_messages_batch_preview(
                spec, source_bytes, sources, item_id, pair_uid, trait_id
            )
    else:
        with tempfile.TemporaryDirectory(
            prefix="judgmentllm-prepared-preview-"
        ) as temporary:
            prepared = prepare_preview_run(spec, store=temporary)
            with prepared:
                report = _inspect_decisions(prepared, item_id, trait_id, pair_uid)
    return _with_storage(report, spec, discover_store(store, spec))
