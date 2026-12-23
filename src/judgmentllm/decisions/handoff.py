"""Publish and reopen pinned local Decisions result cuts."""

from __future__ import annotations

import ctypes
import errno
import os
import re
import sqlite3
import stat
import sys
import tempfile
from collections.abc import Callable, Generator, Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager
from functools import partial
from io import BytesIO
from itertools import zip_longest
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, TypeAdapter

from judgmentllm.config import parse_json
from judgmentllm.decisions.provenance import (
    CompanionFileV1,
    DecisionsOccurrenceV1,
    DecisionsProvenanceManifestV2,
    DecisionsProvenanceManifestV3,
    DecisionsProvenanceManifestV4,
    DecisionsProvenanceManifestV5,
    PhysicalProvenanceV2,
    PhysicalProvenanceV3,
    PhysicalProvenanceV4,
    QuestionProvenanceV1,
    comparative_publication_cut,
    export_decisions_provenance,
    project_comparative_provenance,
)
from judgmentllm.decisions.provenance import (
    _parse_manifest as _parse_provenance,  # pyright: ignore[reportPrivateUsage]
)
from judgmentllm.decisions.transport import DecisionsCommitmentV1
from judgmentllm.execution.exports import export_run
from judgmentllm.io import write_results_jsonl
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.models import ID, StrictModel
from judgmentllm.persistence.artifacts import ArtifactStore, open_regular_file
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import (
    SHA256,
    ArtifactIdentity,
    IntegrityError,
    RunRecord,
)
from judgmentllm.persistence.ownership import _lock  # pyright: ignore[reportPrivateUsage]
from judgmentllm.persistence.receipts import (
    CompleteResponseEvidenceV2,
    DecisionsRejectionEvidence,
)
from judgmentllm.persistence.repository import ReadOnlyRepository, Repository
from judgmentllm.persistence.sources import PairStructure
from judgmentllm.planning import stable_id
from judgmentllm.preparation import _load_manifest  # pyright: ignore[reportPrivateUsage]
from judgmentllm.preparation.freezing import FileSignature, PreparationError
from judgmentllm.preparation.manifest import (
    ExecutableRunManifestV8,
    ExecutableRunManifestV9,
    ExecutableRunManifestV10,
    ExecutableRunManifestV11,
    parse_executable_manifest,
)
from judgmentllm.preparation.store_identity import (
    PreparationIdentity,
    PreparationIdentityUnavailable,
    new_preparation_identity,
    require_preparation_identity,
)
from judgmentllm.results import PairwiseResult, RubricResult
from judgmentllm.transport import PhysicalRequestIdentityV1, physical_identity

_METADATA_LIMIT = 1_048_576
_RECEIPT_LIMIT = 16_384
_ROWS_LIMIT = 16 * 1024 * 1024
_RECOVERY_REFERENCE = "handoff.json"
_DIGEST = TypeAdapter(SHA256)
_RUN_ID = TypeAdapter(ID)
_ReadCutObject = Callable[[Path, ArtifactIdentity, int], bytes]


class DecisionsHandoffV1(StrictModel):
    handoff_version: Literal[1] = 1
    run_id: ID
    store_identity: PreparationIdentity
    source_manifest_sha256: SHA256
    bundle_id: SHA256
    provenance_manifest: ArtifactIdentity
    result_high_water_mark: int = Field(gt=0)
    result_rows: int = Field(gt=0)
    results: ArtifactIdentity


class DecisionsHandoffV2(DecisionsHandoffV1):
    handoff_version: Literal[2] = 2  # pyright: ignore[reportIncompatibleVariableOverride]
    result_high_water_mark: int = Field(ge=0)
    result_rows: int = Field(ge=0)
    usage_high_water_mark: int = Field(ge=0)
    event_high_water_mark: int = Field(ge=0)


class DecisionsHandoffV3(DecisionsHandoffV2):
    handoff_version: Literal[3] = 3  # pyright: ignore[reportIncompatibleVariableOverride]
    result_high_water_mark: int = Field(gt=0)
    result_rows: int = Field(gt=0)


class DecisionsHandoffV4(DecisionsHandoffV3):
    """A settled Jev rubric cut with physical V3 and question V1 provenance."""

    handoff_version: Literal[4] = 4  # pyright: ignore[reportIncompatibleVariableOverride]


class DecisionsCutCoverageV1(StrictModel):
    """Coverage of the sealed denominator at one immutable result snapshot."""

    planned_assessments: int = Field(ge=0)
    planned_requests: int = Field(ge=0)
    admitted_assessments: int = Field(ge=0)
    unresolved_attempts: int = Field(ge=0)
    execution_settled: bool


class DecisionsHandoffV5(DecisionsHandoffV2):
    handoff_version: Literal[5] = 5  # pyright: ignore[reportIncompatibleVariableOverride]
    coverage: DecisionsCutCoverageV1


_RECEIPT = TypeAdapter(
    Annotated[
        DecisionsHandoffV1
        | DecisionsHandoffV2
        | DecisionsHandoffV3
        | DecisionsHandoffV4
        | DecisionsHandoffV5,
        Field(discriminator="handoff_version"),
    ]
)


class DecisionsHandoffReportV1(StrictModel):
    handoff_version: Literal[1] = 1
    run_id: ID
    handoff_sha256: SHA256
    artifacts: dict[Literal["handoff"], str]


class DecisionsHandoffReportV2(DecisionsHandoffReportV1):
    handoff_version: Literal[2] = 2  # pyright: ignore[reportIncompatibleVariableOverride]


class DecisionsHandoffReportV3(DecisionsHandoffReportV1):
    handoff_version: Literal[3] = 3  # pyright: ignore[reportIncompatibleVariableOverride]


class DecisionsHandoffReportV4(DecisionsHandoffReportV1):
    handoff_version: Literal[4] = 4  # pyright: ignore[reportIncompatibleVariableOverride]


class DecisionsHandoffReportV5(DecisionsHandoffReportV1):
    handoff_version: Literal[5] = 5  # pyright: ignore[reportIncompatibleVariableOverride]
    coverage: DecisionsCutCoverageV1
    result_high_water_mark: int = Field(ge=0)


DecisionsHandoffReport = (
    DecisionsHandoffReportV1
    | DecisionsHandoffReportV2
    | DecisionsHandoffReportV3
    | DecisionsHandoffReportV4
    | DecisionsHandoffReportV5
)


def _location(store: Path, run_id: str) -> tuple[Path, Path]:
    if sys.platform != "linux":
        raise LifecycleError(
            "unsupported_capability", "Decisions handoff requires Linux"
        )
    _RUN_ID.validate_python(run_id)
    if len(run_id.encode("utf-8")) > 256:
        raise ValueError("Decisions handoff run ID exceeds 256 bytes")
    root = store.resolve(strict=True)
    return root, root / "runs" / bytes_digest(run_id.encode("utf-8"))


def _object_path(digest: str) -> str:
    return f"objects/{digest[:2]}/{digest}"


@contextmanager
def _open_directory(directory: Path) -> Generator[int]:
    with ExitStack() as opened:
        flags = os.O_DIRECTORY | os.O_PATH | os.O_NOFOLLOW
        descriptor = os.open("/", flags)
        opened.callback(os.close, descriptor)
        for component in directory.parts[1:]:
            descriptor = os.open(component, flags, dir_fd=descriptor)
            opened.callback(os.close, descriptor)
        yield descriptor


def _verified_bytes(
    directory: Path,
    relative_path: str,
    digest: str,
    limit: int,
    *,
    length: int | None = None,
) -> bytes:
    """Open only regular files below the run root and hash exactly the bytes read."""
    path = directory / relative_path
    try:
        with _open_directory(path.parent) as parent, ExitStack() as opened:
            # O_PATH allows type/size checks without opening a device or waiting
            # on a pipe. Reopen that same inode, even if its name is replaced.
            descriptor = os.open(path.name, os.O_PATH | os.O_NOFOLLOW, dir_fd=parent)
            opened.callback(os.close, descriptor)
            before = FileSignature.from_stat(os.fstat(descriptor))
            if before.size > limit or (length is not None and before.size != length):
                raise IntegrityError(
                    "Decisions handoff file exceeds its byte commitment"
                )
            with Path(f"/proc/self/fd/{descriptor}").open("rb") as stream:
                raw = stream.read(before.size + 1)
                after = FileSignature.from_stat(os.fstat(stream.fileno()))
            named = FileSignature.from_stat(
                os.stat(path.name, dir_fd=parent, follow_symlinks=False)
            )
    except (OSError, PreparationError):
        raise IntegrityError(
            "Decisions handoff file is not a retained regular file"
        ) from None
    if (
        before != after
        or before != named
        or len(raw) != before.size
        or bytes_digest(raw) != digest
    ):
        raise IntegrityError("Decisions handoff file differs from its byte commitment")
    return raw


def _read_object(directory: Path, file: ArtifactIdentity, limit: int) -> bytes:
    path = _object_path(file.sha256)
    if file.relative_path != path:
        raise IntegrityError("Decisions handoff requires a canonical retained object")
    return _verified_bytes(directory, path, file.sha256, limit, length=file.byte_length)


def _provenance_bytes(directory: Path, receipt: DecisionsHandoffV1) -> bytes:
    file = receipt.provenance_manifest
    raw = _read_object(directory, file, _METADATA_LIMIT)
    _verified_bytes(
        directory,
        f"decisions-provenance/{receipt.bundle_id}.json",
        file.sha256,
        _METADATA_LIMIT,
        length=file.byte_length,
    )
    return raw


def _verify_provenance(
    directory: Path, receipt: DecisionsHandoffV1
) -> tuple[CompanionFileV1, CompanionFileV1]:
    raw = _provenance_bytes(directory, receipt)
    bundle = DecisionsProvenanceManifestV2.model_validate_json(raw)
    if (
        canonical_bytes(bundle) != raw
        or (
            bundle.run_id,
            bundle.bundle_id,
            bundle.source_manifest_sha256,
            bundle.result_high_water_mark,
        )
        != (
            receipt.run_id,
            receipt.bundle_id,
            receipt.source_manifest_sha256,
            receipt.result_high_water_mark,
        )
        or tuple(file.name for file in bundle.files)
        != ("questions.jsonl", "questions.csv", "physical.jsonl", "physical.csv")
        or bundle.totals.invocation_unknown
        or receipt.result_rows != bundle.files[0].rows
    ):
        raise IntegrityError("Decisions handoff provenance differs from its cut")
    return bundle.files[0], bundle.files[2]


def _verify_comparative_cut(
    directory: Path,
    receipt: DecisionsHandoffV2,
    seal: bytes,
    *,
    require_grouped: bool = False,
) -> None:
    _verified_bytes(
        directory,
        _object_path(receipt.source_manifest_sha256),
        receipt.source_manifest_sha256,
        _METADATA_LIMIT,
        length=len(seal),
    )
    manifest = parse_executable_manifest(seal)
    if (
        not isinstance(manifest, ExecutableRunManifestV8)
        or manifest.task_kind != "pairwise"
        or manifest.pair_presentations is None
        or manifest.run_id != receipt.run_id
        or (require_grouped and manifest.execution.request_grouping.mode != "auto")
    ):
        raise IntegrityError("Decisions comparative handoff requires a sealed schedule")

    raw = _provenance_bytes(directory, receipt)
    bundle = DecisionsProvenanceManifestV5.model_validate_json(raw)
    cut = [
        receipt.run_id,
        receipt.source_manifest_sha256,
        receipt.result_high_water_mark,
        receipt.usage_high_water_mark,
        receipt.event_high_water_mark,
    ]
    if (
        canonical_bytes(bundle) != raw
        or [
            bundle.run_id,
            bundle.source_manifest_sha256,
            bundle.result_high_water_mark,
            bundle.usage_high_water_mark,
            bundle.event_high_water_mark,
        ]
        != cut
        or bundle.bundle_id != receipt.bundle_id
        or semantic_digest("decisions-provenance-v5", cut) != receipt.bundle_id
        or tuple(file.name for file in bundle.files)
        != (
            "questions.jsonl",
            "questions.csv",
            "physical.jsonl",
            "physical.csv",
            "occurrences.jsonl",
        )
        or bundle.files[-1].rows != manifest.logical_task_count
        or receipt.provenance_manifest.media_type != "application/json"
        or receipt.results.media_type != "application/x-ndjson"
        or (receipt.result_high_water_mark == 0) != (receipt.result_rows == 0)
    ):
        raise IntegrityError(
            "Decisions comparative handoff provenance differs from its cut"
        )

    # The V5 exporter verifies the sealed schedule and projects the physical
    # evidence and usage once. Verify all five committed companion objects.
    questions = bundle.files[0]
    for file in bundle.files[1::2] if manifest.bound_jev_choice else bundle.files[1:]:
        _read_object(directory, file.artifact, _ROWS_LIMIT)
    jev_links: dict[str, tuple[PairStructure, bool]] | None = None
    if manifest.bound_jev_choice:
        assert isinstance(manifest, ExecutableRunManifestV10)
        if manifest.preparation_identity is None or canonical_bytes(manifest) != seal:
            raise IntegrityError("Jev comparative handoff requires the bound seal")
        jev_links = _settled_jev_choice_links(directory, receipt, bundle, manifest)

    # Canonical exports are published separately. Require a one-to-one link
    # at this cut, including unsuccessful outcomes and explicit retry attempts.
    outcomes: dict[tuple[str, str, str], tuple[str, str]] = {}
    for line in BytesIO(_read_object(directory, questions.artifact, _ROWS_LIMIT)):
        row = QuestionProvenanceV1.model_validate_json(line)
        if row.normalized_result_sha256 is None and row.status is None:
            continue
        key = (row.identity.request_uid, row.identity.attempt_id, row.question.task_id)
        if (
            row.identity.run_id != receipt.run_id
            or row.status is None
            or row.normalized_result_sha256 is None
            or key in outcomes
        ):
            raise IntegrityError("Decisions comparative handoff question link differs")
        outcomes[key] = (row.status, row.normalized_result_sha256)
    if len(outcomes) != receipt.result_rows:
        raise IntegrityError("Decisions comparative handoff result count differs")
    for line in BytesIO(_read_object(directory, receipt.results, _ROWS_LIMIT)):
        result = PairwiseResult.model_validate_json(line)
        key = (result.request_uid, result.attempt_id, result.task_id)
        if (
            result.run_id != receipt.run_id
            or result.manifest_sha256 != receipt.source_manifest_sha256
            or outcomes.pop(key, None)
            != (result.status, semantic_digest("normalized-result", result))
        ):
            raise IntegrityError("Decisions comparative handoff result link differs")
        if jev_links is not None:
            assert isinstance(manifest, ExecutableRunManifestV10)
            pair, rejected = jev_links.pop(result.task_id)
            _verify_jev_choice_result(result, manifest, pair, rejected=rejected)
    if outcomes or jev_links:
        raise IntegrityError("Decisions comparative handoff is missing linked results")


def _settled_jev_choice_links(
    directory: Path,
    receipt: DecisionsHandoffV2,
    bundle: DecisionsProvenanceManifestV5,
    manifest: ExecutableRunManifestV10,
) -> dict[str, tuple[PairStructure, bool]]:
    questions, _, physical, _, occurrences = bundle.files
    count = manifest.logical_task_count
    physical_count = manifest.initial_transport_count
    if (
        bundle.physical_row_version != 3
        or bundle.totals.invocation_unknown
        or count == 0
        or (questions.rows, receipt.result_rows) != (count, count)
        or physical.rows != physical_count
        or manifest.execution.request_grouping.mode == "single"
        and physical_count != count
    ):
        raise IntegrityError("Jev comparative handoff requires a settled original cut")
    links: dict[str, tuple[PairStructure, bool]] = {}
    attempts: set[str] = set()
    physical_rows = BytesIO(_read_object(directory, physical.artifact, _ROWS_LIMIT))
    row: PhysicalProvenanceV3 | None = None
    rejected = False
    for q, o in zip_longest(
        BytesIO(_read_object(directory, questions.artifact, _ROWS_LIMIT)),
        BytesIO(_read_object(directory, occurrences.artifact, _ROWS_LIMIT)),
    ):
        if q is None or o is None:
            raise IntegrityError("Jev comparative handoff companion rows differ")
        question = QuestionProvenanceV1.model_validate_json(q)
        occurrence = DecisionsOccurrenceV1.model_validate_json(o)
        if row is None or row.identity != occurrence.identity:
            if (line := next(physical_rows, None)) is None:
                raise IntegrityError("Jev comparative handoff lacks a physical row")
            row = PhysicalProvenanceV3.model_validate_json(line)
            identity = row.identity
            if (
                identity != occurrence.identity
                or identity.run_id != receipt.run_id
                or identity.request_uid in attempts
                or identity.attempt_id
                != stable_id("attempt", receipt.run_id, identity.request_uid, 1)
                or identity
                != physical_identity(
                    receipt.run_id, identity.request_uid, identity.attempt_id
                )
            ):
                raise IntegrityError(
                    "Jev comparative handoff physical identity differs"
                )
            attempts.add(identity.request_uid)
            rejected = _verify_settled_invocation(row)
        identity, usage = row.identity, row.selected_usage
        answer = question.answer
        if (
            question.identity != identity
            or question.parent_commitment_sha256 is not None
            or occurrence.task_id in links
            or (
                question.question.task_id,
                question.question.key,
                question.question.pair,
                question.source_presentation_id,
                question.presentation_id,
                question.observation_id,
            )
            != (
                occurrence.task_id,
                occurrence.question_key,
                occurrence.pair,
                occurrence.source_presentation_id,
                occurrence.presentation_id,
                row.observation_id,
            )
            or question.question.trait_id != occurrence.pair.trait_id
            or question.requested_model != manifest.generation.model
            or question.reported_model not in (None, manifest.generation.model)
            or usage is None
            or (
                usage.run_id,
                usage.request_uid,
                usage.attempt_id,
                usage.submission_id,
                usage.observation_id,
                usage.provider,
                usage.endpoint,
                usage.reported_model,
            )
            != (
                identity.run_id,
                identity.request_uid,
                identity.attempt_id,
                identity.submission_id,
                row.observation_id,
                manifest.generation.provider,
                manifest.generation.endpoint,
                question.reported_model,
            )
            or (answer is None) != rejected
            or answer is not None
            and (
                answer.key != occurrence.question_key
                or answer.answer_type == "score"
                or question.status == "complete"
                and answer.answer_type != "choice"
                or answer.choice_evidence is not None
                and (
                    question.status != "invalid"
                    or answer.answer_type != "choice"
                    or answer.choice_evidence.winner_id
                    not in occurrence.pair.presented_order
                )
            )
        ):
            raise IntegrityError(
                "Jev comparative handoff evidence differs from its occurrence"
            )
        links[occurrence.task_id] = (occurrence.pair, rejected)
    if (
        len(links) != count
        or len(attempts) != physical_count
        or next(physical_rows, None) is not None
    ):
        raise IntegrityError("Jev comparative handoff occurrence count differs")
    return links


def _verify_jev_choice_result(
    result: PairwiseResult,
    manifest: ExecutableRunManifestV10,
    pair: PairStructure,
    *,
    rejected: bool,
) -> None:
    values = (result.winner_id, result.p_left, result.p_right, result.confidence)
    if (
        (result.provider, result.endpoint, result.model, result.mode)
        != (
            manifest.generation.provider,
            manifest.generation.endpoint,
            manifest.generation.model,
            manifest.execution.mode,
        )
        or any(
            getattr(result, name) != value for name, value in pair.model_dump().items()
        )
        or result.tie
        or result.allow_ties
        or result.explanation is not None
        or any(
            count is not None
            for count in (
                result.input_tokens,
                result.output_tokens,
                result.cache_read_tokens,
                result.cache_write_tokens,
            )
        )
        or result.status == "complete"
        and any(value is None for value in values)
        or result.status != "complete"
        and any(value is not None for value in values)
        or rejected != (result.error_kind == "transport_not_submitted")
        or rejected
        and (result.status != "errored" or result.raw_response_path is not None)
    ):
        raise IntegrityError(
            "Jev comparative result differs from the settled Choice scope"
        )


def _verify_initial_membership(
    directory: Path,
    commitments: Iterator[DecisionsCommitmentV1],
    questions_file: ArtifactIdentity,
    physical_file: ArtifactIdentity,
    *,
    physical_type: type[PhysicalProvenanceV2] = PhysicalProvenanceV2,
) -> None:
    physical_rows = BytesIO(_read_object(directory, physical_file, _ROWS_LIMIT))
    question_rows = BytesIO(_read_object(directory, questions_file, _ROWS_LIMIT))
    for commitment in commitments:
        if (line := next(physical_rows, None)) is None:
            raise IntegrityError("Decisions handoff lacks an original physical row")
        physical = physical_type.model_validate_json(line)
        if (
            physical.identity != commitment.identity
            or physical.payload_sha256 != commitment.payload_sha256
            or physical.payload_byte_length != commitment.payload_byte_length
            or physical.prompt_sha256 != commitment.prompt_sha256
            or physical.prompt_byte_length != commitment.prompt_byte_length
            or physical.shared_input_sha256 != commitment.shared_input_sha256
            or physical.shared_input_byte_length != commitment.shared_input_byte_length
            or physical.limits != commitment.limits
            or physical.commitment_sha256 != commitment.commitment_sha256
            or physical.transport_receipt_sha256
            != bytes_digest(canonical_bytes(commitment))
        ):
            raise IntegrityError("Decisions handoff physical row differs from the seal")
        for member in commitment.questions:
            if (line := next(question_rows, None)) is None:
                raise IntegrityError("Decisions handoff lacks an original question row")
            question = QuestionProvenanceV1.model_validate_json(line)
            if (
                question.identity != commitment.identity
                or question.question != member
                or question.source_presentation_id != commitment.source_presentation_id
                or question.presentation_id != commitment.presentation_id
                or question.source_record_id != commitment.source_record_id
                or question.shared_input_sha256 != commitment.shared_input_sha256
                or question.parent_commitment_sha256
                != commitment.parent_commitment_sha256
            ):
                raise IntegrityError(
                    "Decisions handoff question row differs from the seal"
                )
    # Exhaustion verifies the index digest and counts in the sealed manifest.
    if next(physical_rows, None) is not None or next(question_rows, None) is not None:
        raise IntegrityError(
            "Decisions handoff contains rows outside the original seal"
        )


def _verify_settled_invocation(
    row: PhysicalProvenanceV3 | PhysicalProvenanceV4,
) -> bool:
    """Verify a settled physical row and identify definitive transport rejection."""
    if row.invocation_evidence != "known":
        raise IntegrityError("Decisions handoff requires known invocation evidence")
    rejection = row.rejection
    if rejection is None:
        if row.state != "resolved" or row.observation_id is None:
            raise IntegrityError("Decisions handoff requires a resolved response")
        if isinstance(row, PhysicalProvenanceV3):
            evidence, validation = row.complete_response_evidence, row.validation
            if (
                evidence is None
                or validation is None
                or row.acknowledgment_receipt_sha256 is None
                or row.evidence_receipt_sha256 is None
                or row.local_observation_key is None
                or row.usage_selection != "revision"
                or row.selected_usage is None
                or row.selected_usage.observation_kind != "response"
                or (evidence.response_sha256, evidence.response_byte_length)
                != (validation.original_sha256, validation.original_byte_length)
            ):
                raise IntegrityError(
                    "Jev Decisions response evidence differs from the cut"
                )
            _verify_invocation_identity(row, evidence)
        return False

    identity = row.identity
    usage = row.selected_usage
    if (
        row.state != "confirmed_not_submitted"
        or row.evidence_receipt_sha256 is None
        or row.usage_selection != "revision"
        or usage is None
        or usage.observation_kind != "invocation"
        or usage.definitive_failure_id != stable_id("failure", identity.submission_id)
        or row.retained_kind != "omitted"
        or any(
            value is not None
            for value in (
                row.observation_id,
                row.local_observation_key,
                row.provider_remote_id,
                row.acknowledgment_receipt_sha256,
                row.complete_response_evidence,
                row.raw_response,
                row.original_response,
                row.retained_response,
                row.validation,
            )
        )
    ):
        raise IntegrityError("Decisions rejection differs from the original invocation")
    _verify_invocation_identity(row, rejection)
    return True


def _verify_invocation_identity(
    row: PhysicalProvenanceV2,
    evidence: CompleteResponseEvidenceV2 | DecisionsRejectionEvidence,
) -> None:
    identity = row.identity
    if (
        evidence.run_id,
        evidence.request_uid,
        evidence.attempt_id,
        evidence.submission_id,
        evidence.correlation_id,
        evidence.payload_sha256,
    ) != (
        identity.run_id,
        identity.request_uid,
        identity.attempt_id,
        identity.submission_id,
        identity.correlation_id,
        row.payload_sha256,
    ):
        raise IntegrityError("Decisions evidence differs from the original invocation")


def _verify_links(
    directory: Path,
    receipt: DecisionsHandoffV1,
    manifest: ExecutableRunManifestV9,
    questions: CompanionFileV1,
    physical_file: CompanionFileV1,
    *,
    physical_type: type[PhysicalProvenanceV2] = PhysicalProvenanceV2,
) -> None:
    settled = physical_type is not PhysicalProvenanceV2
    provider, endpoint = manifest.generation.provider, manifest.generation.endpoint
    outcomes: dict[str, tuple[str, str, str, str, str]] = {}
    score_scopes: dict[str, tuple[str, str, bool]] = {}
    for line in BytesIO(_read_object(directory, receipt.results, _ROWS_LIMIT)):
        result = (
            RubricResult.model_validate(parse_json(line.decode("utf-8")))
            if settled
            else RubricResult.model_validate_json(line)
        )
        if (
            result.run_id != receipt.run_id
            or result.manifest_sha256 != receipt.source_manifest_sha256
            or (result.provider, result.endpoint, result.mode)
            != (provider, endpoint, manifest.execution.mode)
            or result.task_id in outcomes
        ):
            raise IntegrityError("Decisions handoff result identity differs")
        outcomes[result.task_id] = (
            result.request_uid,
            result.attempt_id,
            result.trait_id,
            result.status,
            semantic_digest("normalized-result", result),
        )
        if settled:
            _verify_settled_score(result, manifest.generation.model)
            score_scopes[result.task_id] = (
                result.item_id,
                semantic_digest("decisions-handoff-scale", result.resolved_levels),
                result.error_kind == "transport_not_submitted",
            )
    if len(outcomes) != receipt.result_rows:
        raise IntegrityError("Decisions handoff result count differs")
    physical: dict[str, tuple[PhysicalRequestIdentityV1, str | None]] = {}
    rejected_requests: set[str] = set()
    for line in _read_object(
        directory, physical_file.artifact, _ROWS_LIMIT
    ).splitlines():
        row = physical_type.model_validate_json(line)
        identity = row.identity
        usage = row.selected_usage
        if (
            identity.run_id != receipt.run_id
            or identity.request_uid in physical
            or row.invocation_evidence == "unknown"
            or settled
            and identity
            != physical_identity(
                identity.run_id, identity.request_uid, identity.attempt_id
            )
            or usage is not None
            and (
                usage.run_id,
                usage.request_uid,
                usage.attempt_id,
                usage.submission_id,
                usage.observation_id,
                usage.provider,
                usage.endpoint,
            )
            != (
                identity.run_id,
                identity.request_uid,
                identity.attempt_id,
                identity.submission_id,
                row.observation_id,
                provider,
                endpoint,
            )
        ):
            raise IntegrityError("Decisions handoff physical evidence differs")
        if isinstance(
            row, (PhysicalProvenanceV3, PhysicalProvenanceV4)
        ) and _verify_settled_invocation(row):
            rejected_requests.add(identity.request_uid)
        physical[identity.request_uid] = (identity, row.observation_id)
    if len(physical) != physical_file.rows:
        raise IntegrityError("Decisions handoff physical count differs")
    linked: set[str] = set()
    for line in _read_object(directory, questions.artifact, _ROWS_LIMIT).splitlines():
        question = QuestionProvenanceV1.model_validate_json(line)
        identity = question.identity
        if (
            physical.get(identity.request_uid) != (identity, question.observation_id)
            or question.question.kind != "score"
            or outcomes.pop(question.question.task_id, None)
            != (
                identity.request_uid,
                identity.attempt_id,
                question.question.trait_id,
                question.status,
                question.normalized_result_sha256,
            )
        ):
            raise IntegrityError("Decisions handoff question link differs")
        rejected = identity.request_uid in rejected_requests
        answer = question.answer
        if settled and (
            question.requested_model != manifest.generation.model
            or question.reported_model not in (None, manifest.generation.model)
            or score_scopes.pop(question.question.task_id)
            != (
                question.source_record_id,
                semantic_digest(
                    "decisions-handoff-scale", list(question.question.scale_mapping)
                ),
                rejected,
            )
            or rejected
            and (answer is not None or question.whole_response_valid is not None)
            or not rejected
            and (
                answer is None
                or answer.key != question.question.key
                or answer.answer_type == "choice"
                or question.status == "complete"
                and answer.answer_type != "score"
            )
        ):
            raise IntegrityError(
                "Decisions handoff question differs from the sealed rubric scope"
            )
        linked.add(identity.request_uid)
    if outcomes or linked != physical.keys():
        raise IntegrityError("Decisions handoff links are incomplete")


def _verify_settled_score(result: RubricResult, model: str) -> None:
    if (
        result.model != model
        or result.category_label is not None
        or result.explanation is not None
        or not {"task_kind", "schema_version"} <= result.model_fields_set
        or any(
            count is not None
            for count in (
                result.input_tokens,
                result.output_tokens,
                result.cache_read_tokens,
                result.cache_write_tokens,
            )
        )
        or result.status == "complete"
        and (
            result.primary_score_kind != "expected"
            or result.provider_expected_index is None
            or result.probabilities is None
            or result.confidence is None
        )
        or result.error_kind == "transport_not_submitted"
        and (
            result.status != "errored"
            or result.provider_expected_index is not None
            or result.probabilities is not None
            or result.confidence is not None
            or result.raw_response_path is not None
        )
    ):
        raise IntegrityError(
            "Decisions handoff result differs from the sealed rubric scope"
        )


def _verify_settled_rubric_cut(
    directory: Path,
    receipt: DecisionsHandoffV3,
    manifest: ExecutableRunManifestV10 | ExecutableRunManifestV11,
) -> None:
    raw = _provenance_bytes(directory, receipt)
    provenance_type, physical_type = _settled_rubric_provenance(manifest)
    bundle = provenance_type.model_validate_json(raw)
    cut = [
        receipt.run_id,
        receipt.source_manifest_sha256,
        receipt.result_high_water_mark,
        receipt.usage_high_water_mark,
        receipt.event_high_water_mark,
    ]
    if (
        canonical_bytes(bundle) != raw
        or [
            bundle.run_id,
            bundle.source_manifest_sha256,
            bundle.result_high_water_mark,
            bundle.usage_high_water_mark,
            bundle.event_high_water_mark,
        ]
        != cut
        or bundle.bundle_id != receipt.bundle_id
        or semantic_digest(
            f"decisions-provenance-v{bundle.provenance_manifest_version}", cut
        )
        != receipt.bundle_id
        or tuple(file.name for file in bundle.files)
        != ("questions.jsonl", "questions.csv", "physical.jsonl", "physical.csv")
        or bundle.totals.invocation_unknown
        or bundle.files[0].rows != manifest.logical_task_count
        or receipt.result_rows != bundle.files[0].rows
        or bundle.files[2].rows != manifest.initial_transport_count
        or receipt.provenance_manifest.media_type != "application/json"
        or receipt.results.media_type != "application/x-ndjson"
    ):
        raise IntegrityError(
            "Decisions handoff provenance differs from its settled cut"
        )
    questions, questions_csv, physical, physical_csv = bundle.files
    _read_object(directory, questions_csv.artifact, _ROWS_LIMIT)
    _read_object(directory, physical_csv.artifact, _ROWS_LIMIT)
    _verify_links(
        directory, receipt, manifest, questions, physical, physical_type=physical_type
    )


def _settled_rubric_provenance(
    manifest: ExecutableRunManifestV10 | ExecutableRunManifestV11,
) -> tuple[type[DecisionsProvenanceManifestV2], type[PhysicalProvenanceV2]]:
    if isinstance(manifest, ExecutableRunManifestV10):
        return DecisionsProvenanceManifestV3, PhysicalProvenanceV3
    return DecisionsProvenanceManifestV4, PhysicalProvenanceV4


def _report(
    directory: Path, receipt: DecisionsHandoffV1, digest: str
) -> DecisionsHandoffReport:
    if isinstance(receipt, DecisionsHandoffV5):
        return DecisionsHandoffReportV5(
            run_id=receipt.run_id,
            handoff_sha256=digest,
            artifacts={"handoff": str(directory / _object_path(digest))},
            coverage=receipt.coverage,
            result_high_water_mark=receipt.result_high_water_mark,
        )
    report_type = (
        DecisionsHandoffReportV4
        if isinstance(receipt, DecisionsHandoffV4)
        else DecisionsHandoffReportV3
        if isinstance(receipt, DecisionsHandoffV3)
        else DecisionsHandoffReportV2
        if isinstance(receipt, DecisionsHandoffV2)
        else DecisionsHandoffReportV1
    )
    return report_type(
        run_id=receipt.run_id,
        handoff_sha256=digest,
        artifacts={"handoff": str(directory / _object_path(digest))},
    )


def _require_settled_jev_choice(repository: Repository, run: RunRecord) -> None:
    if (
        run.state not in {"completed", "partial", "failed"}
        or repository.summary(run.run_id).unresolved_submissions
    ):
        raise LifecycleError(
            "validation", "handoff requires a settled Jev comparative run"
        )


def publish_decisions_handoff(
    run_id: str,
    *,
    store: Path,
    destination: Path | None = None,
    source_quiescent: bool = False,
    snapshot: bool = False,
) -> DecisionsHandoffReport:
    """Explicitly publish canonical results and their matching Decisions cut."""
    if (destination is not None) != source_quiescent:
        raise LifecycleError(
            "validation",
            "separate publication requires both --destination and --source-quiescent",
        )
    if snapshot and destination is not None:
        raise LifecycleError(
            "validation", "a Decisions snapshot uses its original store"
        )
    root, directory = _location(store, run_id)
    try:
        store_identity = new_preparation_identity(root, run_id)
    except PreparationIdentityUnavailable:
        raise LifecycleError(
            "unsupported_capability",
            "Decisions handoff requires store creation identity",
        ) from None
    if snapshot:
        return _publish_snapshot(root, directory, run_id, store_identity)
    if destination is not None:
        with _outside_destination(store, root, destination) as (path, parent):
            return _publish_separate_cut(
                root, directory, run_id, store_identity, path, parent
            )
    with ReadOnlyRepository(root) as repository:
        run = repository.get_run(run_id)
        comparative = (
            run.task_kind == "pairwise" and repository.decisions_version(run_id) == 4
        )
        route = (run.task_kind, run.provider, run.endpoint)
        if not comparative and route not in {
            ("rubric", "openai", "decisions"),
            ("rubric", "gemini", "decisions"),
            ("rubric", "typesafe", "systemone"),
        }:
            raise LifecycleError(
                "unsupported_capability",
                "handoff requires a supported Decisions rubric run",
            )
        if run.manifest_sha256 is None or (
            not comparative
            and (
                run.state not in {"completed", "partial", "failed"}
                or repository.summary(run_id).unresolved_submissions
            )
        ):
            raise LifecycleError(
                "validation",
                "handoff requires a sealed Decisions run"
                if comparative
                else "handoff requires a settled Decisions run",
            )
        seal = _verified_bytes(
            directory, "manifest.json", run.manifest_sha256, _METADATA_LIMIT
        )
        manifest = _load_manifest(
            repository,
            run_id,
            unsealed=False,
            registered_manifest=True,
            max_manifest_bytes=_METADATA_LIMIT,
        )
        if isinstance(manifest, ExecutableRunManifestV10) and manifest.bound_jev_choice:
            _require_settled_jev_choice(repository, run)
    if comparative:
        if (
            not isinstance(manifest, ExecutableRunManifestV8)
            or manifest.pair_presentations is None
        ):
            raise LifecycleError(
                "unsupported_capability",
                "comparative handoff requires a sealed V4 Decisions pair presentation schedule",
            )
        manifest.verify_bound_start_identity(root, run.created_at)
        receipt = _publish_comparative_cut(
            run_id,
            root,
            directory,
            store_identity,
            seal,
            settled_jev_choice=manifest.bound_jev_choice,
        )
        return _publish_receipt(root, directory, receipt)
    native = isinstance(manifest, (ExecutableRunManifestV10, ExecutableRunManifestV11))
    if native:
        assert isinstance(
            manifest, (ExecutableRunManifestV10, ExecutableRunManifestV11)
        )
        if not manifest.requires_bound_rubric_seal:
            raise LifecycleError(
                "unsupported_capability",
                "Decisions handoff requires bound rubric preparation",
            )
        manifest.verify_bound_start_identity(root, run.created_at)
        provenance_type, physical_type = _settled_rubric_provenance(manifest)
    elif type(manifest) is not ExecutableRunManifestV9:
        raise LifecycleError(
            "unsupported_capability",
            "handoff requires an OpenAI Decisions rubric run",
        )
    else:
        if manifest.execution.request_grouping.mode == "single":
            if not manifest.public_bound_rubric_start:
                raise LifecycleError(
                    "unsupported_capability",
                    "single-question handoff requires bound Decisions preparation",
                )
            manifest.verify_bound_start_identity(root, run.created_at)
        provenance_type, physical_type = (
            DecisionsProvenanceManifestV2,
            PhysicalProvenanceV2,
        )
    provenance = export_decisions_provenance(
        run_id,
        store=root,
        verify_cached_snapshot=native,
        max_companion_bytes=_ROWS_LIMIT if native else None,
        decisions_manifest_max_bytes=_METADATA_LIMIT,
        verify_initial_membership=partial(
            _verify_initial_membership,
            directory,
            physical_type=physical_type,
        ),
    ).manifest
    if (
        type(provenance) is not provenance_type
        or provenance.source_manifest_sha256 != run.manifest_sha256
    ):
        raise IntegrityError("Decisions provenance differs from the selected run")
    questions, _, physical, _ = provenance.files
    if (
        provenance.result_high_water_mark == 0
        or provenance.totals.invocation_unknown
        or questions.rows != manifest.logical_task_count
        or physical.rows != manifest.initial_transport_count
    ):
        raise LifecycleError(
            "validation", "handoff requires a settled original Decisions cut"
        )
    exported = export_run(
        run_id,
        store=root,
        high_water_mark=provenance.result_high_water_mark,
        max_artifact_bytes=_ROWS_LIMIT if native else None,
        decisions_manifest_max_bytes=_METADATA_LIMIT,
    )
    if exported.row_count != questions.rows:
        raise LifecycleError(
            "validation", "handoff requires all original Decisions results"
        )
    fields = {
        "run_id": run_id,
        "store_identity": store_identity,
        "source_manifest_sha256": provenance.source_manifest_sha256,
        "bundle_id": provenance.bundle_id,
        "provenance_manifest": _provenance_identity(provenance),
        "result_high_water_mark": provenance.result_high_water_mark,
        "result_rows": exported.row_count,
        "results": exported.artifact,
    }
    if isinstance(manifest, (ExecutableRunManifestV10, ExecutableRunManifestV11)):
        receipt_type = (
            DecisionsHandoffV4
            if isinstance(manifest, ExecutableRunManifestV10)
            else DecisionsHandoffV3
        )
        settled_receipt = receipt_type.model_validate(
            fields
            | {
                "usage_high_water_mark": provenance.usage_high_water_mark,
                "event_high_water_mark": provenance.event_high_water_mark,
            }
        )
        _verify_settled_rubric_cut(directory, settled_receipt, manifest)
        return _publish_receipt(root, directory, settled_receipt)
    receipt = DecisionsHandoffV1.model_validate(fields)
    questions, physical = _verify_provenance(directory, receipt)
    _verify_links(directory, receipt, manifest, questions, physical)
    return _publish_receipt(root, directory, receipt)


def _publish_receipt(
    root: Path,
    directory: Path,
    receipt: DecisionsHandoffV1,
    *,
    recovery_reference: bool = False,
) -> DecisionsHandoffReport:
    require_preparation_identity(root, receipt.run_id, receipt.store_identity)
    receipt_bytes = canonical_bytes(receipt)
    if len(receipt_bytes) > _RECEIPT_LIMIT:
        raise IntegrityError("Decisions handoff metadata exceeds its limit")
    artifacts = ArtifactStore(directory, create=False, bounded_reads=True)
    identity = artifacts.put(receipt_bytes, "application/json")
    if recovery_reference:
        artifacts.publish_reference(identity, _RECOVERY_REFERENCE)
    require_preparation_identity(root, receipt.run_id, receipt.store_identity)
    return _report(directory, receipt, identity.sha256)


def _provenance_identity(provenance: DecisionsProvenanceManifestV2) -> ArtifactIdentity:
    raw = canonical_bytes(provenance)
    digest = bytes_digest(raw)
    return ArtifactIdentity(
        sha256=digest,
        byte_length=len(raw),
        media_type="application/json",
        relative_path=_object_path(digest),
    )


def _publish_snapshot(
    root: Path, directory: Path, run_id: str, store_identity: PreparationIdentity
) -> DecisionsHandoffReport:
    with ReadOnlyRepository(root) as repository:
        run = repository.get_run(run_id)
        manifest = _load_manifest(
            repository,
            run_id,
            unsealed=False,
            registered_manifest=True,
            max_manifest_bytes=_METADATA_LIMIT,
        )
    if not isinstance(manifest, ExecutableRunManifestV8) or run.manifest_sha256 is None:
        raise LifecycleError("validation", "a Decisions snapshot requires a sealed run")
    manifest.verify_bound_start_identity(root, run.created_at)

    def capture(repository: Repository) -> None:
        coverage.append(snapshot_coverage(repository, manifest))

    coverage: list[DecisionsCutCoverageV1] = []
    bundle = export_decisions_provenance(
        run_id,
        store=root,
        include_occurrences=manifest.pair_presentations is not None,
        verify_cached_snapshot=True,
        max_companion_bytes=_ROWS_LIMIT,
        decisions_manifest_max_bytes=_METADATA_LIMIT,
        inspect_snapshot=capture,
    ).manifest
    exported = export_run(
        run_id,
        store=root,
        high_water_mark=bundle.result_high_water_mark,
        max_artifact_bytes=_ROWS_LIMIT,
        decisions_manifest_max_bytes=_METADATA_LIMIT,
    )
    raw = canonical_bytes(bundle)
    digest = bytes_digest(raw)
    receipt = DecisionsHandoffV5(
        run_id=run_id,
        store_identity=store_identity,
        source_manifest_sha256=run.manifest_sha256,
        bundle_id=bundle.bundle_id,
        provenance_manifest=ArtifactIdentity(
            sha256=digest,
            byte_length=len(raw),
            media_type="application/json",
            relative_path=_object_path(digest),
        ),
        result_high_water_mark=bundle.result_high_water_mark,
        usage_high_water_mark=bundle.usage_high_water_mark,
        event_high_water_mark=bundle.event_high_water_mark,
        result_rows=exported.row_count,
        results=exported.artifact,
        coverage=coverage[0],
    )
    _verify_snapshot(directory, receipt, manifest)
    return _publish_receipt(root, directory, receipt)


def snapshot_coverage(
    repository: Repository, manifest: ExecutableRunManifestV8
) -> DecisionsCutCoverageV1:
    """Observe result coverage and pending work within the selected snapshot."""
    run_id = manifest.run_id
    summary = repository.summary(run_id)
    admitted = repository.connection.execute(
        "SELECT COUNT(DISTINCT task_id) FROM results WHERE run_id=? AND status='complete'",
        (run_id,),
    ).fetchone()[0]
    pending = repository.connection.execute(
        "SELECT COUNT(*) FROM attempts WHERE run_id=? AND state IN "
        "('prepared','claimed','submitting','acknowledged','response_saved','uncertain')",
        (run_id,),
    ).fetchone()[0]
    return DecisionsCutCoverageV1(
        planned_assessments=manifest.logical_task_count,
        planned_requests=manifest.initial_transport_count,
        admitted_assessments=admitted,
        unresolved_attempts=summary.unresolved_submissions,
        execution_settled=pending == 0
        and summary.unresolved_submissions == 0
        and summary.state in {"completed", "partial", "failed", "cancelled"},
    )


def _verify_snapshot(
    directory: Path,
    receipt: DecisionsHandoffV5,
    manifest: ExecutableRunManifestV8,
    *,
    read_object: _ReadCutObject | None = None,
    read_rows: Callable[
        [Path, ArtifactIdentity], AbstractContextManager[Iterator[bytes]]
    ]
    | None = None,
    verify_companion: Callable[[Path, ArtifactIdentity], None] | None = None,
) -> None:
    if read_object is None:
        raw = _provenance_bytes(directory, receipt)
        read_object = _read_object
    else:
        raw = read_object(directory, receipt.provenance_manifest, _METADATA_LIMIT)
    bundle = _parse_provenance(raw)
    cut = [
        receipt.run_id,
        receipt.source_manifest_sha256,
        receipt.result_high_water_mark,
        receipt.usage_high_water_mark,
        receipt.event_high_water_mark,
    ]
    names = ("questions.jsonl", "questions.csv", "physical.jsonl", "physical.csv")
    if manifest.pair_presentations is not None:
        names += ("occurrences.jsonl",)
    if (
        canonical_bytes(bundle) != raw
        or bundle.bundle_id != receipt.bundle_id
        or semantic_digest(
            f"decisions-provenance-v{bundle.provenance_manifest_version}", cut
        )
        != bundle.bundle_id
        or [
            bundle.run_id,
            bundle.source_manifest_sha256,
            bundle.result_high_water_mark,
            bundle.usage_high_water_mark,
            bundle.event_high_water_mark,
        ]
        != cut
        or manifest.run_id != receipt.run_id
        or tuple(file.name for file in bundle.files) != names
        or receipt.coverage.planned_assessments != manifest.logical_task_count
        or receipt.coverage.planned_requests != manifest.initial_transport_count
        or isinstance(bundle, DecisionsProvenanceManifestV5)
        and bundle.files[-1].rows != manifest.logical_task_count
        or receipt.coverage.execution_settled
        and receipt.coverage.unresolved_attempts
    ):
        raise IntegrityError("Decisions snapshot provenance differs from its cut")

    # Projections have already joined the sealed transport, per-attempt usage
    # and named question evidence. Recheck every immutable companion and link
    # canonical results to the exact projected question and result digest.
    for file in bundle.files[1:]:
        if verify_companion is None:
            read_object(directory, file.artifact, _ROWS_LIMIT)
        else:
            verify_companion(directory, file.artifact)
    outcomes: dict[tuple[str, str, str], tuple[str, str]] = {}
    questions = bundle.files[0]
    question_rows = (
        BytesIO(read_object(directory, questions.artifact, _ROWS_LIMIT))
        if read_rows is None
        else read_rows(directory, questions.artifact)
    )
    with question_rows as lines:
        for line in lines:
            question = QuestionProvenanceV1.model_validate_json(line)
            if question.identity.run_id != receipt.run_id:
                raise IntegrityError(
                    "Decisions snapshot question belongs to another run"
                )
            if question.status is None and question.normalized_result_sha256 is None:
                continue
            key = (
                question.identity.request_uid,
                question.identity.attempt_id,
                question.question.task_id,
            )
            if (
                key in outcomes
                or question.status is None
                or question.normalized_result_sha256 is None
            ):
                raise IntegrityError("Decisions snapshot question outcome differs")
            outcomes[key] = (question.status, question.normalized_result_sha256)
    if len(outcomes) != receipt.result_rows:
        raise IntegrityError("Decisions snapshot result count differs")
    admitted: set[str] = set()
    result_type = RubricResult if manifest.task_kind == "rubric" else PairwiseResult
    result_rows = (
        BytesIO(read_object(directory, receipt.results, _ROWS_LIMIT))
        if read_rows is None
        else read_rows(directory, receipt.results)
    )
    with result_rows as lines:
        for line in lines:
            result = result_type.model_validate_json(line)
            key = (result.request_uid, result.attempt_id, result.task_id)
            if (
                result.run_id != receipt.run_id
                or result.manifest_sha256 != receipt.source_manifest_sha256
                or outcomes.pop(key, None)
                != (result.status, semantic_digest("normalized-result", result))
            ):
                raise IntegrityError("Decisions snapshot result link differs")
            if result.status == "complete":
                admitted.add(result.task_id)
    if outcomes or len(admitted) != receipt.coverage.admitted_assessments:
        raise IntegrityError("Decisions snapshot scientific coverage differs")


def _publish_comparative_cut(
    run_id: str,
    root: Path,
    directory: Path,
    store_identity: str,
    seal: bytes,
    *,
    settled_jev_choice: bool,
) -> DecisionsHandoffV2:
    provenance = export_decisions_provenance(
        run_id,
        store=root,
        include_occurrences=True,
        verify_cached_snapshot=True,
        max_companion_bytes=_ROWS_LIMIT,
        decisions_manifest_max_bytes=_METADATA_LIMIT,
        verify_initial_membership=partial(
            _verify_initial_membership, directory, physical_type=PhysicalProvenanceV3
        )
        if settled_jev_choice
        else None,
    ).manifest
    if not isinstance(provenance, DecisionsProvenanceManifestV5) or (
        provenance.source_manifest_sha256 != bytes_digest(seal)
    ):
        raise IntegrityError("Decisions provenance differs from the selected run")
    exported = export_run(
        run_id,
        store=root,
        high_water_mark=provenance.result_high_water_mark,
        max_artifact_bytes=_ROWS_LIMIT,
        decisions_manifest_max_bytes=_METADATA_LIMIT,
    )
    receipt = DecisionsHandoffV2(
        run_id=run_id,
        store_identity=store_identity,
        source_manifest_sha256=provenance.source_manifest_sha256,
        bundle_id=provenance.bundle_id,
        provenance_manifest=_provenance_identity(provenance),
        result_high_water_mark=provenance.result_high_water_mark,
        usage_high_water_mark=provenance.usage_high_water_mark,
        event_high_water_mark=provenance.event_high_water_mark,
        result_rows=exported.row_count,
        results=exported.artifact,
    )
    _verify_comparative_cut(directory, receipt, seal)
    return receipt


def _mount_overlap(source: Path, selected: Path, selected_fd: int) -> bool:
    """Check filesystem coordinates as well as path names for bind mounts."""

    def mount_id(descriptor: int) -> str:
        for line in Path(f"/proc/self/fdinfo/{descriptor}").read_text().splitlines():
            if line.startswith("mnt_id:"):
                return line.split()[1]
        raise IntegrityError("Decisions directory mount identity is unavailable")

    def mount_path(escaped: str) -> Path:
        return Path(re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), escaped))

    mounts: dict[str, tuple[str, Path, Path]] = {}
    with Path("/proc/self/mountinfo").open(
        encoding="utf-8", errors="surrogateescape"
    ) as stream:
        for line in stream:
            number, _, device, base, point, _ = line.split(maxsplit=5)
            mounts[number] = device, mount_path(base), mount_path(point)
    try:
        device, base, point = mounts[mount_id(selected_fd)]
        backing_selected = base / selected.relative_to(point)
        with _open_directory(source) as source_fd:
            source_device, source_base, source_point = mounts[mount_id(source_fd)]
        backing_source = source_base / source.relative_to(source_point)
    except (KeyError, ValueError):
        raise IntegrityError("Decisions directory mount identity changed") from None
    return (
        device == source_device and backing_selected.is_relative_to(backing_source)
    ) or any(
        device == mounted_device
        and mountpoint.is_relative_to(source)
        and backing_selected.is_relative_to(mounted_base)
        for mounted_device, mounted_base, mountpoint in mounts.values()
    )


@contextmanager
def _outside_destination(
    store: Path, root: Path, destination: Path
) -> Generator[tuple[Path, int]]:
    path = destination.absolute()
    if not path.parent.is_dir():
        raise LifecycleError(
            "validation", "Decisions destination parent must already exist"
        )
    overlap = LifecycleError(
        "validation", "Decisions destination must be a separate unambiguous directory"
    )
    if (
        store.absolute() != root
        or ".." in path.parts
        or path.parent.resolve(strict=True) != path.parent
        or path.is_symlink()
        or path.is_relative_to(root)
        or root.is_relative_to(path)
    ):
        raise overlap
    with _open_directory(path.parent) as parent:
        if _mount_overlap(root, path.parent, parent):
            raise overlap
        yield path, parent


def _rename_directory(parent: int, source: str, destination: str) -> None:
    # A normal rename can replace an existing empty directory. Publish the
    # complete private tree with Linux's atomic no-replace operation instead.
    try:
        rename = ctypes.CDLL(None, use_errno=True).renameat2
    except AttributeError:
        raise LifecycleError(
            "unsupported_capability",
            "Decisions destination requires atomic no-replace rename",
        ) from None
    rename.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    rename_noreplace = 1
    if rename(
        parent, os.fsencode(source), parent, os.fsencode(destination), rename_noreplace
    ):
        code = ctypes.get_errno()
        if code == errno.EEXIST:
            raise LifecycleError("validation", "Decisions destination already exists")
        if code in (errno.ENOSYS, errno.EINVAL, errno.EOPNOTSUPP):
            raise LifecycleError(
                "unsupported_capability",
                "Decisions destination requires atomic no-replace rename",
            )
        raise OSError(code, os.strerror(code))


def _require_trusted_parent(path: Path, descriptor: int) -> None:
    """Keep untrusted principals from moving the publication path."""
    owner = os.geteuid()
    info = os.fstat(descriptor)
    if info.st_uid != owner or info.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        raise LifecycleError(
            "validation",
            "Decisions destination parent must be owned and controlled by the caller",
        )
    for ancestor in path.parents:
        info = ancestor.stat(follow_symlinks=False)
        if (
            not stat.S_ISDIR(info.st_mode)
            or info.st_uid not in (0, owner)
            or (
                info.st_mode & (stat.S_IWGRP | stat.S_IWOTH)
                and not info.st_mode & stat.S_ISVTX
            )
        ):
            raise LifecycleError(
                "validation",
                "Decisions destination ancestors must be controlled by trusted owners",
            )


def _source_names(directory: Path) -> tuple[tuple[int, int, int, int] | None, ...]:
    """Watch the selected run's receipt names and content-addressed namespaces."""
    names = (
        ".",
        "transports",
        "decisions-invocations",
        "acknowledgments",
        "evidence",
        "decisions-outcomes",
        "usage-revisions",
        "bulk",
        "objects",
        *(f"objects/{bucket:02x}" for bucket in range(256)),
    )
    signatures: list[tuple[int, int, int, int] | None] = []
    for name in names:
        try:
            info = (directory / name).stat(follow_symlinks=False)
        except FileNotFoundError:
            signatures.append(None)
        else:
            if not stat.S_ISDIR(info.st_mode):
                raise IntegrityError("Decisions source artifact directory is invalid")
            signatures.append(
                (info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns)
            )
    return tuple(signatures)


@contextmanager
def _hold_publication_source(directory: Path) -> Generator[Callable[[], None]]:
    """Use the existing run lock without writing owner metadata or creating a lock."""
    with _open_directory(directory) as run_fd, ExitStack() as stack:
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        lock_fd = os.open("executor.lock", flags, dir_fd=run_fd)
        stack.callback(os.close, lock_fd)
        lock_info = os.fstat(lock_fd)
        if not stat.S_ISREG(lock_info.st_mode) or lock_info.st_size == 0:
            raise IntegrityError("Decisions source executor lock is invalid")
        lock = stack.enter_context(os.fdopen(lock_fd, "rb", buffering=0, closefd=False))
        try:
            _lock(lock)
        except OSError as error:
            if error.errno in {errno.EAGAIN, errno.EACCES, errno.EDEADLK}:
                raise LifecycleError(
                    "execution",
                    "Decisions source run is busy. Wait for its executor or publication to finish, then retry.",
                    retryable=True,
                ) from None
            raise
        run_info = os.fstat(run_fd)
        source_names = _source_names(directory)

        def verify_source() -> None:
            if (
                not os.path.samestat(run_info, directory.stat(follow_symlinks=False))
                or not os.path.samestat(
                    lock_info,
                    os.stat("executor.lock", dir_fd=run_fd, follow_symlinks=False),
                )
                or _source_names(directory) != source_names
            ):
                raise LifecycleError(
                    "execution",
                    "Decisions source artifact names changed during publication.",
                )

        yield verify_source


def _check_source_sqlite_files(root: Path) -> None:
    for name in ("registry.sqlite3", "registry.sqlite3-wal", "registry.sqlite3-shm"):
        try:
            info = (root / name).stat(follow_symlinks=False)
        except FileNotFoundError:
            if name == "registry.sqlite3":
                raise
        else:
            if not stat.S_ISREG(info.st_mode):
                raise IntegrityError(
                    "Decisions source SQLite file is not a regular file"
                )
    if os.path.lexists(root / "registry.sqlite3-journal"):
        raise LifecycleError(
            "validation",
            "Decisions source has a rollback journal. Close it through ordinary SQLite recovery, then retry.",
        )


def _publish_separate_cut(
    root: Path,
    directory: Path,
    run_id: str,
    store_identity: str,
    destination: Path,
    parent: int,
) -> DecisionsHandoffReport:
    if os.path.lexists(destination):
        raise LifecycleError("validation", "Decisions destination already exists")

    renamed = False
    report: DecisionsHandoffReport | None = None
    try:
        with ExitStack() as staged:
            sync_parent = os.open(".", os.O_RDONLY | os.O_DIRECTORY, dir_fd=parent)
            staged.callback(os.close, sync_parent)
            _require_trusted_parent(destination.parent, sync_parent)
            parent_identity = os.fstat(sync_parent)
            if not os.path.samestat(parent_identity, destination.parent.stat()):
                raise IntegrityError(
                    "Decisions destination parent changed before publication"
                )
            # Check the real sync handle before staging or touching the final name.
            os.fsync(sync_parent)

            verify_source = staged.enter_context(_hold_publication_source(directory))
            _check_source_sqlite_files(root)
            with ReadOnlyRepository(root) as repository:
                repository.connection.execute("BEGIN")
                run = repository.get_run(run_id)
                if (
                    run.task_kind != "pairwise"
                    or repository.decisions_version(run_id) != 4
                ):
                    raise LifecycleError(
                        "unsupported_capability",
                        "separate handoff requires a grouped V4 comparative Decisions run",
                    )
                if run.manifest_sha256 is None:
                    raise LifecycleError(
                        "validation", "handoff requires a sealed Decisions run"
                    )
                seal = _verified_bytes(
                    directory, "manifest.json", run.manifest_sha256, _METADATA_LIMIT
                )
                _verified_bytes(
                    directory,
                    _object_path(run.manifest_sha256),
                    run.manifest_sha256,
                    _METADATA_LIMIT,
                    length=len(seal),
                )
                manifest = _load_manifest(
                    repository,
                    run_id,
                    unsealed=False,
                    registered_manifest=True,
                    max_manifest_bytes=_METADATA_LIMIT,
                )
                if (
                    not isinstance(manifest, ExecutableRunManifestV8)
                    or manifest.pair_presentations is None
                    or manifest.execution.request_grouping.mode != "auto"
                ):
                    raise LifecycleError(
                        "unsupported_capability",
                        "separate handoff requires a grouped V4 comparative Decisions run",
                    )
                if manifest.bound_jev_choice:
                    _require_settled_jev_choice(repository, run)
                    manifest.verify_bound_start_identity(root, run.created_at)
                cut = comparative_publication_cut(repository, run_id)
                temporary = staged.enter_context(
                    tempfile.TemporaryDirectory(
                        prefix=".decisions-cut-", dir=f"/proc/self/fd/{parent}"
                    )
                )
                staging = Path(temporary).resolve(strict=True)
                if staging.parent != destination.parent:
                    raise IntegrityError(
                        "Decisions destination parent changed during publication"
                    )
                output = ArtifactStore(staging, create=False, bounded_reads=True)
                with tempfile.TemporaryDirectory(
                    prefix=".results-", dir=staging
                ) as scratch:
                    provenance = project_comparative_provenance(
                        repository,
                        manifest,
                        output,
                        cut,
                        max_companion_bytes=_ROWS_LIMIT,
                    )
                    results_path = Path(scratch) / "results.jsonl"
                    count = write_results_jsonl(
                        results_path,
                        repository.iter_results(
                            run_id, high_water_mark=provenance.result_high_water_mark
                        ),
                    )
                    with open_regular_file(
                        results_path, max_bytes=_ROWS_LIMIT
                    ) as stream:
                        results = output.put_stream(
                            iter(lambda: stream.read(65_536), b""),
                            "application/x-ndjson",
                        )

            output.put(seal, "application/json")
            identity = output.put(canonical_bytes(provenance), "application/json")
            output.publish_reference(
                identity, f"decisions-provenance/{provenance.bundle_id}.json"
            )
            receipt = DecisionsHandoffV2(
                run_id=run_id,
                store_identity=store_identity,
                source_manifest_sha256=run.manifest_sha256,
                bundle_id=provenance.bundle_id,
                provenance_manifest=identity,
                result_high_water_mark=provenance.result_high_water_mark,
                usage_high_water_mark=provenance.usage_high_water_mark,
                event_high_water_mark=provenance.event_high_water_mark,
                result_rows=count,
                results=results,
            )
            _verify_comparative_cut(staging, receipt, seal, require_grouped=True)
            report = _publish_receipt(root, staging, receipt, recovery_reference=True)
            _verified_bytes(
                directory, "manifest.json", run.manifest_sha256, _METADATA_LIMIT
            )
            sync_cut = os.open(
                staging.name,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                dir_fd=parent,
            )
            staged.callback(os.close, sync_cut)
            os.fsync(sync_cut)
            if not os.path.samestat(parent_identity, destination.parent.stat()):
                raise IntegrityError(
                    "Decisions destination parent changed during publication"
                )
            verify_source()
            require_preparation_identity(root, run_id, store_identity)
            _rename_directory(parent, staging.name, destination.name)
            renamed = True
            os.fsync(sync_parent)
            if not os.path.samestat(
                os.fstat(sync_cut), destination.stat(follow_symlinks=False)
            ):
                raise IntegrityError(
                    "published Decisions destination changed during publication"
                )
    except sqlite3.OperationalError as error:
        if getattr(error, "sqlite_errorcode", 0) & 0xFF in (
            sqlite3.SQLITE_BUSY,
            sqlite3.SQLITE_LOCKED,
        ):
            raise LifecycleError(
                "execution",
                "Decisions source registry is busy. Retry publication locally.",
                retryable=True,
            ) from None
        raise
    except (OSError, IntegrityError):
        if renamed:
            assert report is not None
            raise LifecycleError(
                "execution",
                "Decisions cut was renamed but durable publication could not be confirmed. "
                f"Verify the destination with results open-decisions --handoff-sha256 {report.handoff_sha256}.",
            ) from None
        raise
    return _report(destination, receipt, report.handoff_sha256)


def open_decisions_handoff(
    run_id: str, *, store: Path, handoff_sha256: str, destination: Path | None = None
) -> DecisionsHandoffReport:
    """Reopen only a caller-pinned publication, using no SQLite connection."""
    digest = _DIGEST.validate_python(handoff_sha256)
    root, source = _location(store, run_id)
    directory = source
    if destination is not None:
        with (
            _outside_destination(store, root, destination) as (directory, _),
            _open_directory(directory) as cut,
        ):
            if _mount_overlap(root, directory, cut):
                raise IntegrityError(
                    "Decisions destination overlaps the execution store"
                )
    raw = _verified_bytes(directory, _object_path(digest), digest, _RECEIPT_LIMIT)
    receipt = _RECEIPT.validate_json(raw)
    if canonical_bytes(receipt) != raw or receipt.run_id != run_id:
        raise IntegrityError("Decisions handoff receipt differs from the selected run")
    if destination is not None and type(receipt) is not DecisionsHandoffV2:
        raise IntegrityError("separate handoff requires a comparative V2 receipt")
    if destination is not None:
        _verified_bytes(
            directory, _RECOVERY_REFERENCE, digest, _RECEIPT_LIMIT, length=len(raw)
        )
    require_preparation_identity(root, run_id, receipt.store_identity)
    seal = _verified_bytes(
        source, "manifest.json", receipt.source_manifest_sha256, _METADATA_LIMIT
    )
    if destination is not None:
        _verified_bytes(
            source,
            _object_path(receipt.source_manifest_sha256),
            receipt.source_manifest_sha256,
            _METADATA_LIMIT,
            length=len(seal),
        )
    if isinstance(receipt, DecisionsHandoffV5):
        manifest = parse_executable_manifest(seal)
        if not isinstance(manifest, ExecutableRunManifestV8):
            raise IntegrityError("Decisions snapshot requires a Decisions run seal")
        if manifest.preparation_identity is not None:
            require_preparation_identity(root, run_id, manifest.preparation_identity)
        _verify_snapshot(directory, receipt, manifest)
    elif isinstance(receipt, DecisionsHandoffV3):
        manifest = parse_executable_manifest(seal)
        expected = (
            ExecutableRunManifestV10
            if isinstance(receipt, DecisionsHandoffV4)
            else ExecutableRunManifestV11
        )
        if (
            not isinstance(
                manifest, (ExecutableRunManifestV10, ExecutableRunManifestV11)
            )
            or type(manifest) is not expected
            or not manifest.requires_bound_rubric_seal
            or manifest.run_id != run_id
            or manifest.preparation_identity is None
            or canonical_bytes(manifest) != seal
        ):
            raise IntegrityError(
                "Decisions handoff requires the provider's bound rubric seal"
            )
        require_preparation_identity(root, run_id, manifest.preparation_identity)
        _verified_bytes(
            directory,
            _object_path(receipt.source_manifest_sha256),
            receipt.source_manifest_sha256,
            _METADATA_LIMIT,
            length=len(seal),
        )
        _verify_settled_rubric_cut(directory, receipt, manifest)
    elif isinstance(receipt, DecisionsHandoffV2):
        manifest = parse_executable_manifest(seal)
        if isinstance(manifest, ExecutableRunManifestV10) and manifest.bound_jev_choice:
            assert manifest.preparation_identity is not None
            require_preparation_identity(root, run_id, manifest.preparation_identity)
        _verify_comparative_cut(
            directory, receipt, seal, require_grouped=destination is not None
        )
    else:
        manifest = parse_executable_manifest(seal)
        if (
            type(manifest) is not ExecutableRunManifestV9
            or manifest.task_kind != "rubric"
            or manifest.run_id != run_id
        ):
            raise IntegrityError("Decisions handoff V1 requires an OpenAI rubric seal")
        questions, physical = _verify_provenance(directory, receipt)
        for file in (receipt.results, questions.artifact, physical.artifact):
            _read_object(directory, file, _ROWS_LIMIT)
    require_preparation_identity(root, run_id, receipt.store_identity)
    return _report(directory, receipt, digest)


DecisionsDeliveryKind = Literal["results", "physical", "questions", "occurrences"]


class DecisionsDeliveryV1(StrictModel):
    delivery_version: Literal[1] = 1
    run_id: ID
    handoff_sha256: SHA256
    kind: DecisionsDeliveryKind
    artifact_sha256: SHA256
    byte_length: int
    coverage: DecisionsCutCoverageV1 | None
    jsonl: str


def read_decisions_delivery(
    run_id: str,
    *,
    store: Path,
    handoff_sha256: str,
    kind: DecisionsDeliveryKind = "results",
    max_bytes: int = _ROWS_LIMIT,
) -> DecisionsDeliveryV1:
    """Verify the pinned cut and return bytes from a digest-checked read handle."""
    if type(max_bytes) is not int or not 1 <= max_bytes <= _ROWS_LIMIT:
        raise LifecycleError("usage", "invalid Decisions delivery byte limit")
    opened = open_decisions_handoff(run_id, store=store, handoff_sha256=handoff_sha256)
    _, directory = _location(store, run_id)
    receipt = _RECEIPT.validate_json(
        _verified_bytes(
            directory,
            _object_path(opened.handoff_sha256),
            opened.handoff_sha256,
            _RECEIPT_LIMIT,
        )
    )
    return deliver_decisions_companion(
        directory, receipt, opened.handoff_sha256, kind=kind, max_bytes=max_bytes
    )


def deliver_decisions_companion(
    directory: Path,
    receipt: DecisionsHandoffV1,
    handoff_sha256: SHA256,
    *,
    kind: DecisionsDeliveryKind,
    max_bytes: int,
    read_object: _ReadCutObject | None = None,
) -> DecisionsDeliveryV1:
    """Deliver one digest-verified companion from a previously verified receipt."""
    if type(max_bytes) is not int or not 1 <= max_bytes <= _ROWS_LIMIT:
        raise LifecycleError("usage", "invalid Decisions delivery byte limit")
    artifact = receipt.results
    if kind != "results":
        bundle = _parse_provenance(
            _provenance_bytes(directory, receipt)
            if read_object is None
            else read_object(directory, receipt.provenance_manifest, _METADATA_LIMIT)
        )
        file = next((f for f in bundle.files if f.name == f"{kind}.jsonl"), None)
        if file is None:
            raise LifecycleError(
                "unsupported_capability", "the saved cut has no selected companion"
            )
        artifact = file.artifact
    if artifact.byte_length > max_bytes:
        raise LifecycleError(
            "validation", "verified Decisions delivery exceeds the byte limit"
        )
    return DecisionsDeliveryV1(
        run_id=receipt.run_id,
        handoff_sha256=handoff_sha256,
        kind=kind,
        artifact_sha256=artifact.sha256,
        byte_length=artifact.byte_length,
        coverage=receipt.coverage if isinstance(receipt, DecisionsHandoffV5) else None,
        jsonl=(read_object or _read_object)(directory, artifact, max_bytes).decode(
            "utf-8"
        ),
    )
