"""Offline inspection of initial requests committed by the local preparers."""

from __future__ import annotations

import json
import re
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import Literal, cast

from pydantic import Field

from judgmentllm.cache_policy import OPENAI_CACHE_MECHANISM
from judgmentllm.config import (
    RunSpecification,
    RunSpecV3,
    RunSpecV4,
    _load_run_spec,  # pyright: ignore[reportPrivateUsage]
    parse_document,
    parse_json,
    read_document,
)
from judgmentllm.decisions.records import QuestionCommitmentV1
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.models import StrictModel, VersionedModel
from judgmentllm.persistence.models import SHA256, ArtifactIdentity, IntegrityError
from judgmentllm.planning import AssessmentTask, CapabilityProfile
from judgmentllm.preparation import prepare_run
from judgmentllm.preparation.batch import iter_verified_batch_shards
from judgmentllm.preparation.decisions import (
    DecisionsPreparedRun,
    prepare_decisions_run,
)
from judgmentllm.preparation.freezing import PreparationLimitError, signature
from judgmentllm.preparation.manifest import ExecutableRunManifestV13
from judgmentllm.preparation.session import PreparedRun, RequestDependency
from judgmentllm.presentation import ESSAY_ALIASES
from judgmentllm.providers.protocol import ProviderError

_PREVIEW_RUN_ID = "preview"
_PREVIEW_BYTE_LIMIT = 16 * 1024 * 1024
_TERRA_SOURCE_LIMIT = 1024 * 1024
_TERRA_RENDER_LIMIT = 16 * 1024 * 1024
_UNSUPPORTED_ROUTE = (
    "Prepared request preview supports production V4 Decisions and V3 Terra "
    "Responses native Batch rubric scoring with native output, cache OFF, "
    "and built-in or simple templates."
)
_DECISIONS_ROUTES = {
    ("openai", "decisions"),
    ("typesafe", "systemone"),
    ("gemini", "decisions"),
}
_PATH_START = r"""\s"'`“”‘’„‚‟‛«»‹›「」『』<>=({\["""
_PRIVATE_TEXT = re.compile(
    r"(?<![A-Za-z0-9_])sk-[A-Za-z0-9_-]{8,}|AIza[A-Za-z0-9_-]{16,}|ya29\.[A-Za-z0-9_-]+|"
    r"(?:AKIA|ASIA)[A-Z0-9]{16}|gh[pousr]_[A-Za-z0-9_]+|github_pat_[A-Za-z0-9_]+|"
    r"xox[baprs]-[A-Za-z0-9-]+|PROHIBITED_[A-Z_]+|"
    r"(?i:\bBearer\s+\S+|-----BEGIN [A-Z ]*PRIVATE KEY-----|"
    r"\b(?:[A-Z0-9]+[_-])*(?:api[_ -]?key|authorization|password|"
    r"(?:access|refresh)[_ -]?token|client[_ -]?secret)"
    r"""["']?\s*[:=]\s*["']?[^\s"']+|\bfile:/)|"""
    rf"""(?:^|[{_PATH_START}])(?:[A-Za-z]:[\\/]|\\\\|//|~[\\/]|\.{{1,2}}[\\/])[^\s"'<>]+|"""
    rf"""(?:^|[:{_PATH_START}])/(?!/)[^\s"'<>]+"""
)
_SECRET_FIELD = re.compile(
    r"(?:authorization|(?:x[-_])?(?:goog[-_])?api[-_]?key|password|"
    r"(?:access|refresh)[-_]?token|client[-_]?secret)",
    re.IGNORECASE,
)


def private_preview_content(value: object) -> bool:
    """Screen offline display values without resolving credentials or paths."""
    if isinstance(value, str):
        return _PRIVATE_TEXT.search(value) is not None
    if isinstance(value, dict):
        return any(
            (isinstance(key, str) and _SECRET_FIELD.fullmatch(key) is not None)
            or private_preview_content(key)
            or private_preview_content(item)
            for key, item in cast(dict[object, object], value).items()
        )
    if isinstance(value, (list, tuple)):
        return any(
            private_preview_content(item) for item in cast(tuple[object, ...], value)
        )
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
    output_format: Literal["native_questions", "native_json_schema"]
    batch_member: BatchPreviewMember | None
    decisions: DecisionsPreviewPartition | None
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
    prompt: ArtifactIdentity,
    payload: ArtifactIdentity,
    decisions: DecisionsPreviewPartition | None = None,
    batch_member: BatchPreviewMember | None = None,
) -> _SelectedArtifacts:
    entry = PreparedRequestEntry(
        request_uid=dependency.request.request_uid,
        attempt_id=attempt_id,
        dependency_sha256=dependency.dependency_sha256,
        membership_sha256=membership_sha256,
        response_sha256=dependency.response_sha256,
        left_response_sha256=dependency.left_sha256,
        right_response_sha256=dependency.right_sha256,
        tasks=dependency.request.tasks,
        exemplar_ids=dependency.request.exemplar_ids,
        prompt=ByteCommitment(sha256=prompt.sha256, byte_length=prompt.byte_length),
        payload=ByteCommitment(sha256=payload.sha256, byte_length=payload.byte_length),
        payload_text="",
        output_format=(
            "native_questions" if batch_member is None else "native_json_schema"
        ),
        decisions=decisions,
        batch_member=batch_member,
        prompt_text=None if batch_member is None else "",
    )
    return _SelectedArtifacts(entry, prompt, payload)


def _read_entry(
    prepared: PreparedRun, artifacts: _SelectedArtifacts
) -> PreparedRequestEntry:
    prompt_text = prepared.store.read(artifacts.prompt).decode("utf-8")
    payload_text = prepared.store.read(artifacts.payload).decode("utf-8")
    body = parse_json(payload_text)
    if private_preview_content(prompt_text) or private_preview_content(body):
        raise _Withheld
    return artifacts.entry.model_copy(
        update={
            "payload_text": payload_text,
            "prompt_text": prompt_text if artifacts.entry.batch_member else None,
        }
    )


def _batch_entries(
    prepared: PreparedRun,
    manifest: ExecutableRunManifestV13,
    selected: Iterator[RequestDependency],
) -> Iterator[_SelectedArtifacts]:
    remaining = {d.request.request_uid: d for d in selected}
    for _, members in iter_verified_batch_shards(prepared.repository, manifest):
        for member in members:
            dependency = remaining.pop(member.request_uid, None)
            if dependency is None:
                continue
            yield _entry(
                dependency,
                attempt_id=member.attempt_id,
                membership_sha256=member.membership_sha256,
                prompt=member.prompt,
                payload=member.payload,
                batch_member=BatchPreviewMember(
                    shard_id=member.shard_id,
                    member_key=member.member_key,
                    position=member.position,
                    row_sha256=member.row_sha256,
                    row_bytes=member.row_bytes,
                ),
            )
    if remaining:
        raise IntegrityError("selected request is missing from the Batch seal")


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
        yield _entry(
            dependency,
            attempt_id=first.attempt_id,
            membership_sha256=receipt.membership_sha256,
            prompt=prompt,
            payload=payload,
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


def _prepare_terra_preview(
    spec: RunSpecV3, store: str, source_bytes: int
) -> PreparedRun:
    from judgmentllm.openai_batch_transport import batch_context
    from judgmentllm.providers.openai import OpenAIReadinessError
    from judgmentllm.providers.openai_batch import OpenAIBatchAdapter

    adapter = OpenAIBatchAdapter(batch_context(spec))
    try:
        adapter.validate(spec)
    except OpenAIReadinessError:
        raise LifecycleError(
            "unsupported_capability",
            "Terra prepared preview requires the installed OpenAI SDK 3.42.1.",
        ) from None
    return prepare_run(
        spec,
        store=store,
        run_id=_PREVIEW_RUN_ID,
        capabilities=adapter.capabilities(spec),
        exhaustive_rendering=True,
        _batch_adapter=adapter,
        _batch_preview_source_bytes=source_bytes,
    )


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
            + 2 * artifacts.prompt.byte_length
            + 8 * artifacts.payload.byte_length
            + (
                6 * artifacts.prompt.byte_length if artifacts.entry.batch_member else 0
            )
        )
        if used > _PREVIEW_BYTE_LIMIT:
            raise LifecycleError(
                "validation",
                "Prepared preview exceeds the 16 MiB report read and output budget. "
                "For a rubric item, narrow the selection with --trait. If one "
                "request exceeds the budget, use a smaller request group or input.",
            )
        selected.append(artifacts)
    return selected


def _preview_spec(origin: Path) -> tuple[RunSpecification, int]:
    source_bytes = _TERRA_SOURCE_LIMIT
    terra = False

    def read_config(path: Path) -> object:
        nonlocal source_bytes, terra
        if path != origin and not terra:
            return read_document(path)
        limit = _PREVIEW_BYTE_LIMIT if path == origin else source_bytes
        if signature(path).size > limit:
            raise PreparationLimitError("Source exceeds its byte bound.")
        with path.open("rb") as stream:
            raw = stream.read(limit + 1)
        if len(raw) > limit:
            raise PreparationLimitError("Source exceeds its byte bound.")
        try:
            document = parse_document(
                raw.decode("utf-8"), path, max_yaml_expansion=limit
            )
        except RecursionError:
            raise LifecycleError(
                "validation", "Prepared preview input is too deeply nested."
            ) from None
        if path != origin:
            source_bytes -= len(raw)
            return document
        if not isinstance(document, dict):
            return document
        fields = cast(dict[object, object], document)
        execution = fields.get("execution")
        mode = (
            cast(dict[object, object], execution).get("mode")
            if isinstance(execution, dict)
            else None
        )
        if mode == "batch_native" and fields.get("provider") == "gemini":
            # The shared preparer reads and verifies the entire Batch. Stop
            # here, before even following the root configuration's references.
            raise LifecycleError(
                "unsupported_capability",
                "Gemini Developer Batch prepared inspection is disabled because "
                "full Batch verification has no preview read bound. "
                "Use the rendered templates preview for the prompt.",
            )
        if mode == "batch_native" and fields.get("provider") == "openai":
            if (
                fields.get("schema_version"),
                fields.get("endpoint"),
                fields.get("model"),
                fields.get("task_kind"),
            ) != (3, "responses", "gpt-6.1-terra", "rubric"):
                raise LifecycleError("unsupported_capability", _UNSUPPORTED_ROUTE)
            terra = True
            source_bytes -= len(raw)
            if source_bytes < 0:
                raise PreparationLimitError("Source exceeds its byte bound.")
        return fields

    spec = _load_run_spec(origin, document_reader=read_config)
    if terra and (
        not isinstance(spec, RunSpecV3)
        or spec.prompt.structured_output != "native"
        or spec.prompt.native_mechanism != OPENAI_CACHE_MECHANISM
        or spec.prompt.advanced
        or spec.execution.cache_policy != "off"
        or spec.execution.tier is not None
    ):
        raise LifecycleError("unsupported_capability", _UNSUPPORTED_ROUTE)
    if terra and spec.prompt.limits.max_output_bytes > _TERRA_RENDER_LIMIT:
        raise PreparationLimitError(
            "Terra preview requires prompt.limits.max_output_bytes at most 16 MiB."
        )
    return spec, source_bytes


def _inspect_prepared(
    prepared: PreparedRun,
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
    selection = chain((first,), selection)
    if isinstance(prepared, DecisionsPreparedRun):
        protocol = prepared.context().protocol
        entries = _decisions_entries(prepared, selection)
    elif isinstance(prepared.manifest, ExecutableRunManifestV13):
        protocol = prepared.manifest.batch_context.protocol
        entries = _batch_entries(prepared, prepared.manifest, selection)
    else:
        raise IntegrityError("unexpected preparation for preview")
    spec = prepared.spec
    report = PreparedRequestPreviewV1(
        availability="exact",
        preparation_run_id=_PREVIEW_RUN_ID,
        provider=spec.provider,
        endpoint=spec.endpoint,
        model=spec.model,
        mode=spec.execution.mode,
        task_kind=spec.task_kind,
        wire_format=protocol,
    )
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
) -> PreparedRequestPreviewV1:
    """Prepare in a disposable store and expose selected screened artifacts."""
    try:
        return _preview(config, item_id, trait_id, pair_uid)
    except _Withheld:
        return PreparedRequestPreviewV1(availability="withheld")
    except PreparationLimitError as error:
        raise LifecycleError("validation", str(error)) from None
    except IntegrityError:
        raise LifecycleError(
            "validation", "Local preparation or artifact verification failed."
        ) from None


def _preview(
    config: Path, item_id: str | None, trait_id: str | None, pair_uid: str | None
) -> PreparedRequestPreviewV1:
    spec, source_bytes = _preview_spec(config.resolve())
    if not (
        isinstance(spec, RunSpecV3)
        and (spec.provider, spec.endpoint, spec.model, spec.execution.mode)
        == ("openai", "responses", "gpt-6.1-terra", "batch_native")
        or isinstance(spec, RunSpecV4)
        and (spec.provider, spec.endpoint) in _DECISIONS_ROUTES
    ):
        raise LifecycleError("unsupported_capability", _UNSUPPORTED_ROUTE)
    if (
        spec.task_kind == "rubric"
        and (item_id is None or pair_uid is not None)
        or spec.task_kind == "pairwise"
        and (pair_uid is None or item_id is not None)
    ):
        raise ValueError("select item_id for rubric or an exact pair_uid for pairwise")
    with tempfile.TemporaryDirectory(
        prefix="judgmentllm-prepared-preview-"
    ) as temporary:
        prepared = (
            _prepare_terra_preview(spec, temporary, source_bytes)
            if isinstance(spec, RunSpecV3)
            else prepare_preview_run(spec, store=temporary)
        )
        with prepared:
            return _inspect_prepared(prepared, item_id, trait_id, pair_uid)
