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

from judgmentllm.config import (
    RunSpecification,
    RunSpecV3,
    RunSpecV4,
    load_run_spec,
    parse_json,
)
from judgmentllm.decisions.records import QuestionCommitmentV1
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.models import StrictModel, VersionedModel
from judgmentllm.persistence.models import SHA256, ArtifactIdentity, IntegrityError
from judgmentllm.persistence.sources import PairStructure
from judgmentllm.planning import AssessmentTask, CapabilityProfile
from judgmentllm.preparation import prepare_run
from judgmentllm.preparation.batch import iter_verified_batch_shards
from judgmentllm.preparation.decisions import DecisionsPreparedRun
from judgmentllm.preparation.manifest import ExecutableRunManifestV15
from judgmentllm.preparation.session import PreparedRun, RequestDependency
from judgmentllm.presentation import ESSAY_ALIASES
from judgmentllm.providers.protocol import ProviderError

_PREVIEW_RUN_ID = "preview"
_PREVIEW_BYTE_LIMIT = 16 * 1024 * 1024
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


class BatchPreviewMember(StrictModel):
    shard_id: str
    member_key: SHA256
    row_sha256: SHA256
    row_bytes: int
    pair: PairStructure | None


class DecisionsPreviewPartition(StrictModel):
    commitment_version: int
    commitment_sha256: SHA256
    source_presentation_id: str | None
    presentation_id: str | None
    shared_input: ByteCommitment
    questions: tuple[QuestionCommitmentV1, ...]
    choice_aliases: tuple[str, str] | None


OutputFormat = Literal["text_instructions", "response_json_schema", "native_questions"]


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
    output_format: OutputFormat
    batch_member: BatchPreviewMember | None = None
    decisions: DecisionsPreviewPartition | None = None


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
    detail: BatchPreviewMember | DecisionsPreviewPartition,
    output_format: OutputFormat,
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
        output_format=output_format,
        batch_member=detail if isinstance(detail, BatchPreviewMember) else None,
        decisions=detail if isinstance(detail, DecisionsPreviewPartition) else None,
    )
    return _SelectedArtifacts(entry, prompt, payload)


def _read_entry(
    prepared: PreparedRun, artifacts: _SelectedArtifacts
) -> PreparedRequestEntry:
    prompt_text = prepared.store.read(artifacts.prompt).decode("utf-8")
    payload_text = prepared.store.read(artifacts.payload).decode("utf-8")
    body = cast(dict[str, object], parse_json(payload_text))
    if private_preview_content(prompt_text) or private_preview_content(body):
        raise _Withheld
    entry = artifacts.entry
    if entry.batch_member is not None:
        generation = body.get("generationConfig")
        has_schema = isinstance(generation, dict) and "responseJsonSchema" in generation
        if has_schema != (entry.output_format == "response_json_schema"):
            raise IntegrityError("prepared Gemini Batch schema differs from selection")
    return entry.model_copy(update={"payload_text": payload_text})


def _batch_entries(
    prepared: PreparedRun,
    manifest: ExecutableRunManifestV15,
    selected: Iterator[RequestDependency],
) -> Iterator[_SelectedArtifacts]:
    assert isinstance(prepared.spec, RunSpecV3)
    output_format = (
        "response_json_schema"
        if prepared.spec.prompt.structured_output == "native"
        else "text_instructions"
    )
    dependency = next(selected)
    for shard, members in iter_verified_batch_shards(prepared.repository, manifest):
        for member in members:
            if (
                dependency is None
                or dependency.request.request_uid != member.request_uid
            ):
                continue
            pair = dependency.request.pair
            yield _entry(
                dependency,
                attempt_id=member.attempt_id,
                membership_sha256=member.membership_sha256,
                prompt=member.prompt,
                payload=member.payload,
                output_format=output_format,
                detail=BatchPreviewMember(
                    shard_id=shard.shard_id,
                    member_key=member.member_key,
                    row_sha256=member.row_sha256,
                    row_bytes=member.row_bytes,
                    pair=PairStructure.model_validate(
                        pair.model_dump(exclude={"metadata"})
                    )
                    if pair is not None
                    else None,
                ),
            )
            dependency = next(selected, None)
    if dependency is not None:
        raise IntegrityError("selected requests differ from the prepared index")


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
            output_format="native_questions",
            detail=DecisionsPreviewPartition(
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
    spec: RunSpecification,
    *,
    store: str,
    capabilities: CapabilityProfile | None = None,
) -> PreparedRun:
    try:
        return prepare_run(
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
        )
        if used > _PREVIEW_BYTE_LIMIT:
            raise LifecycleError(
                "validation",
                "Prepared preview exceeds the 16 MiB read and output budget. "
                "For a rubric item, narrow the selection with --trait. If one "
                "request exceeds the budget, use a smaller request group or input.",
            )
        selected.append(artifacts)
    return selected


def preview_prepared_request(
    config: Path,
    *,
    item_id: str | None = None,
    trait_id: str | None = None,
    pair_uid: str | None = None,
) -> PreparedRequestPreviewV1:
    """Prepare in a disposable store and expose selected screened artifacts."""
    spec = load_run_spec(config)
    decisions = (
        isinstance(spec, RunSpecV4)
        and (spec.provider, spec.endpoint) in _DECISIONS_ROUTES
    )
    if not (decisions or is_gemini_developer_batch(spec)):
        raise LifecycleError(
            "unsupported_capability",
            "Prepared request preview is available for Gemini Developer Batch and production V4 Decisions.",
        )
    if (
        spec.task_kind == "rubric"
        and (item_id is None or pair_uid is not None)
        or spec.task_kind == "pairwise"
        and (
            pair_uid is None
            or item_id is not None
            or trait_id is not None
            and not isinstance(spec, RunSpecV4)
        )
    ):
        raise ValueError("select item_id for rubric or an exact pair_uid for pairwise")
    try:
        with tempfile.TemporaryDirectory(
            prefix="judgmentllm-prepared-preview-"
        ) as temporary:
            with prepare_preview_run(spec, store=temporary) as prepared:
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
                    wire_format = prepared.context().protocol
                    entries = _decisions_entries(prepared, selection)
                else:
                    manifest = prepared.manifest
                    assert isinstance(manifest, ExecutableRunManifestV15)
                    wire_format = manifest.batch_context.protocol
                    entries = _batch_entries(prepared, manifest, selection)
                report = PreparedRequestPreviewV1(
                    availability="exact",
                    preparation_run_id=_PREVIEW_RUN_ID,
                    provider=spec.provider,
                    endpoint=spec.endpoint,
                    model=spec.model,
                    mode=spec.execution.mode,
                    task_kind=spec.task_kind,
                    wire_format=wire_format,
                )
                artifacts = _bounded_artifacts(report, entries)
                if private_preview_content(report.model_dump()) or any(
                    private_preview_content(a.entry.model_dump()) for a in artifacts
                ):
                    raise _Withheld
                return report.model_copy(
                    update={
                        "requests": tuple(_read_entry(prepared, a) for a in artifacts)
                    }
                )
    except _Withheld:
        return PreparedRequestPreviewV1(availability="withheld")
    except IntegrityError:
        raise LifecycleError(
            "validation", "Local preparation or artifact verification failed."
        ) from None
