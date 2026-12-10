"""Publish and reopen a pinned, local OpenAI Decisions rubric result cut."""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator
from contextlib import ExitStack
from functools import partial
from io import BytesIO
from pathlib import Path
from typing import Literal

from pydantic import Field, TypeAdapter

from judgmentllm.decisions.provenance import (
    CompanionFileV1,
    DecisionsProvenanceManifestV2,
    PhysicalProvenanceV2,
    QuestionProvenanceV1,
    export_decisions_provenance,
)
from judgmentllm.decisions.transport import DecisionsCommitmentV1
from judgmentllm.execution.exports import export_run
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.models import ID, StrictModel
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import SHA256, ArtifactIdentity, IntegrityError
from judgmentllm.persistence.repository import ReadOnlyRepository
from judgmentllm.preparation import _load_manifest  # pyright: ignore[reportPrivateUsage]
from judgmentllm.preparation.freezing import FileSignature, PreparationError
from judgmentllm.preparation.manifest import ExecutableRunManifestV9
from judgmentllm.preparation.store_identity import (
    PreparationIdentity,
    PreparationIdentityUnavailable,
    new_preparation_identity,
    require_preparation_identity,
)
from judgmentllm.results import RubricResult
from judgmentllm.transport import PhysicalRequestIdentityV1

_METADATA_LIMIT = 1_048_576
_RECEIPT_LIMIT = 16_384
_ROWS_LIMIT = 16 * 1024 * 1024
_DIGEST = TypeAdapter(SHA256)
_RUN_ID = TypeAdapter(ID)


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


class DecisionsHandoffReportV1(StrictModel):
    handoff_version: Literal[1] = 1
    run_id: ID
    handoff_sha256: SHA256
    artifacts: dict[Literal["handoff"], str]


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
    with ExitStack() as opened:
        try:
            parent = os.open("/", os.O_DIRECTORY | os.O_PATH)
            opened.callback(os.close, parent)
            for component in path.parts[1:-1]:
                parent = os.open(
                    component, os.O_DIRECTORY | os.O_PATH | os.O_NOFOLLOW, dir_fd=parent
                )
                opened.callback(os.close, parent)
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


def _verify_provenance(
    directory: Path, receipt: DecisionsHandoffV1
) -> tuple[CompanionFileV1, CompanionFileV1]:
    file = receipt.provenance_manifest
    raw = _read_object(directory, file, _METADATA_LIMIT)
    _verified_bytes(
        directory,
        f"decisions-provenance/{receipt.bundle_id}.json",
        file.sha256,
        _METADATA_LIMIT,
        length=file.byte_length,
    )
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


def _verify_initial_membership(
    directory: Path,
    commitments: Iterator[DecisionsCommitmentV1],
    questions_file: ArtifactIdentity,
    physical_file: ArtifactIdentity,
) -> None:
    physical_rows = BytesIO(_read_object(directory, physical_file, _ROWS_LIMIT))
    question_rows = BytesIO(_read_object(directory, questions_file, _ROWS_LIMIT))
    for commitment in commitments:
        if (line := next(physical_rows, None)) is None:
            raise IntegrityError("Decisions handoff lacks an original physical row")
        physical = PhysicalProvenanceV2.model_validate_json(line)
        if (
            physical.identity != commitment.identity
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


def _verify_links(
    directory: Path,
    receipt: DecisionsHandoffV1,
    manifest: ExecutableRunManifestV9,
    questions: CompanionFileV1,
    physical_file: CompanionFileV1,
) -> None:
    outcomes: dict[str, tuple[str, str, str, str, str]] = {}
    for line in _read_object(directory, receipt.results, _ROWS_LIMIT).splitlines():
        result = RubricResult.model_validate_json(line)
        if (
            result.run_id != receipt.run_id
            or result.manifest_sha256 != receipt.source_manifest_sha256
            or (result.provider, result.endpoint, result.mode)
            != ("openai", "decisions", manifest.execution.mode)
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
    if len(outcomes) != receipt.result_rows:
        raise IntegrityError("Decisions handoff result count differs")
    physical: dict[str, tuple[PhysicalRequestIdentityV1, str | None]] = {}
    for line in _read_object(
        directory, physical_file.artifact, _ROWS_LIMIT
    ).splitlines():
        row = PhysicalProvenanceV2.model_validate_json(line)
        identity = row.identity
        usage = row.selected_usage
        if (
            identity.run_id != receipt.run_id
            or identity.request_uid in physical
            or row.invocation_evidence == "unknown"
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
                "openai",
                "decisions",
            )
        ):
            raise IntegrityError("Decisions handoff physical usage identity differs")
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
        linked.add(identity.request_uid)
    if outcomes or linked != physical.keys():
        raise IntegrityError("Decisions handoff links are incomplete")


def _report(directory: Path, run_id: str, digest: str) -> DecisionsHandoffReportV1:
    return DecisionsHandoffReportV1(
        run_id=run_id,
        handoff_sha256=digest,
        artifacts={"handoff": str(directory / _object_path(digest))},
    )


def publish_decisions_handoff(run_id: str, *, store: Path) -> DecisionsHandoffReportV1:
    """Explicitly publish a canonical result file and a matching Decisions v2 cut."""
    root, directory = _location(store, run_id)
    try:
        store_identity = new_preparation_identity(root, run_id)
    except PreparationIdentityUnavailable:
        raise LifecycleError(
            "unsupported_capability",
            "Decisions handoff requires store creation identity",
        ) from None
    with ReadOnlyRepository(root) as repository:
        run = repository.get_run(run_id)
        if (run.task_kind, run.provider, run.endpoint) != (
            "rubric",
            "openai",
            "decisions",
        ):
            raise LifecycleError(
                "unsupported_capability",
                "handoff requires an OpenAI Decisions rubric run",
            )
        if (
            run.manifest_sha256 is None
            or run.state not in {"completed", "partial", "failed"}
            or repository.summary(run_id).unresolved_submissions
        ):
            raise LifecycleError(
                "validation", "handoff requires a settled Decisions run"
            )
        _verified_bytes(
            directory, "manifest.json", run.manifest_sha256, _METADATA_LIMIT
        )
        manifest = _load_manifest(repository, run_id, unsealed=False)
    if type(manifest) is not ExecutableRunManifestV9:
        raise LifecycleError(
            "unsupported_capability",
            "handoff requires an OpenAI Decisions rubric run",
        )
    if manifest.execution.request_grouping.mode == "single":
        if not manifest.public_bound_rubric_start:
            raise LifecycleError(
                "unsupported_capability",
                "single-question handoff requires bound Decisions preparation",
            )
        manifest.verify_bound_start_identity(root, run.created_at)
    provenance = export_decisions_provenance(
        run_id,
        store=root,
        verify_initial_membership=partial(_verify_initial_membership, directory),
    ).manifest
    if (
        type(provenance) is not DecisionsProvenanceManifestV2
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
        run_id, store=root, high_water_mark=provenance.result_high_water_mark
    )
    if exported.row_count != questions.rows:
        raise LifecycleError(
            "validation", "handoff requires all original Decisions results"
        )
    raw = canonical_bytes(provenance)
    digest = bytes_digest(raw)
    provenance_identity = ArtifactIdentity(
        sha256=digest,
        byte_length=len(raw),
        media_type="application/json",
        relative_path=_object_path(digest),
    )
    receipt = DecisionsHandoffV1(
        run_id=run_id,
        store_identity=store_identity,
        source_manifest_sha256=provenance.source_manifest_sha256,
        bundle_id=provenance.bundle_id,
        provenance_manifest=provenance_identity,
        result_high_water_mark=provenance.result_high_water_mark,
        result_rows=exported.row_count,
        results=exported.artifact,
    )
    questions, physical = _verify_provenance(directory, receipt)
    _verify_links(directory, receipt, manifest, questions, physical)
    require_preparation_identity(root, run_id, store_identity)
    receipt_bytes = canonical_bytes(receipt)
    if len(receipt_bytes) > _RECEIPT_LIMIT:
        raise IntegrityError("Decisions handoff metadata exceeds its limit")
    identity = ArtifactStore(directory, create=False).put(
        receipt_bytes, "application/json"
    )
    require_preparation_identity(root, run_id, store_identity)
    return _report(directory, run_id, identity.sha256)


def open_decisions_handoff(
    run_id: str, *, store: Path, handoff_sha256: str
) -> DecisionsHandoffReportV1:
    """Reopen only a caller-pinned publication, using no SQLite connection."""
    digest = _DIGEST.validate_python(handoff_sha256)
    root, directory = _location(store, run_id)
    raw = _verified_bytes(directory, _object_path(digest), digest, _RECEIPT_LIMIT)
    receipt = DecisionsHandoffV1.model_validate_json(raw)
    if canonical_bytes(receipt) != raw or receipt.run_id != run_id:
        raise IntegrityError("Decisions handoff receipt differs from the selected run")
    require_preparation_identity(root, run_id, receipt.store_identity)
    _verified_bytes(
        directory, "manifest.json", receipt.source_manifest_sha256, _METADATA_LIMIT
    )
    questions, physical = _verify_provenance(directory, receipt)
    for file in (receipt.results, questions.artifact, physical.artifact):
        _read_object(directory, file, _ROWS_LIMIT)
    require_preparation_identity(root, run_id, receipt.store_identity)
    return _report(directory, run_id, digest)
