"""Publish a sealed comparative membership stream, optionally at a saved audit."""

from collections.abc import Generator, Iterator
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from typing import Literal

from pydantic import Field

from judgmentllm.batch_models import BatchMemberV1
from judgmentllm.execution.batch_exports import (
    AnthropicBatchMemberProvenanceV1,
    BatchAuditCutV1,
    BatchAuditFileV1,
    BatchMemberProvenanceV1,
    export_batch_audit,
)
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.models import ID
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import (
    SHA256,
    ArtifactIdentity,
    ExecutionModel,
    IntegrityError,
)
from judgmentllm.persistence.repository import ReadOnlyRepository
from judgmentllm.preparation import _load_manifest  # pyright: ignore[reportPrivateUsage]
from judgmentllm.preparation.batch_crosswalk import iter_batch_crosswalk
from judgmentllm.preparation.manifest import (
    ExecutableRunManifestV14,
    ExecutableRunManifestV15,
    NativeBatchManifest,
)
from judgmentllm.presentation import PresentationVersion


class BatchCrosswalkAuditV1(ExecutionModel):
    bundle_id: SHA256
    manifest_sha256: SHA256
    cut: BatchAuditCutV1


class BatchCrosswalkFileV1(ExecutionModel):
    """Row-count-independent descriptor for a versioned occurrence artifact."""

    crosswalk_file_version: Literal[1] = 1
    row_schema: Literal["batch-occurrence-link-v1"] = "batch-occurrence-link-v1"
    run_id: ID
    source_manifest_sha256: SHA256
    presentation_version: PresentationVersion
    row_count: int = Field(ge=0)
    file: ArtifactIdentity
    audit: BatchCrosswalkAuditV1 | None
    artifacts: dict[Literal["crosswalk"], str]


def _audit_members(
    store: ArtifactStore,
    file: BatchAuditFileV1,
    model: type[BatchMemberProvenanceV1],
) -> Generator[BatchMemberV1, None, None]:
    path = store.verify(file.artifact)
    if path is None:
        raise IntegrityError("Batch audit member file was not retained")
    digest = sha256()
    length = count = 0
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            length += len(line)
            count += 1
            yield model.model_validate_json(line).preparation
    if (digest.hexdigest(), length, count) != (
        file.artifact.sha256,
        file.artifact.byte_length,
        file.rows,
    ):
        raise IntegrityError("Batch audit member file differs from its commitment")


def publish_batch_crosswalk(
    run_id: str, root: Path, *, bundle_id: str | None
) -> BatchCrosswalkFileV1:
    with ExitStack() as staging:
        with ReadOnlyRepository(root, preserve_files=True) as repository:
            repository.connection.execute("BEGIN")
            store = ArtifactStore(repository.run_directory(run_id), create=False)
            if store.root == root or not store.root.is_relative_to(root):
                raise IntegrityError(
                    "Batch crosswalk run directory is outside its registry root"
                )
            manifest = _load_manifest(
                repository, run_id, unsealed=False, allow_v12_posix_read=True
            )
            if (
                not isinstance(manifest, NativeBatchManifest | ExecutableRunManifestV15)
                or manifest.task_kind != "pairwise"
            ):
                raise LifecycleError(
                    "validation", "crosswalk requires a sealed pairwise Batch run"
                )
            seal = repository.get_manifest(run_id).artifact.sha256
            audit = None
            members = None
            through = None
            if bundle_id is not None:
                bundle = export_batch_audit(run_id, root, bundle_id=bundle_id).manifest
                digest = bytes_digest(canonical_bytes(bundle))
                if (
                    bundle.cut.source_manifest_sha256 != seal
                    or semantic_digest("native-batch-audit-v1", [run_id, bundle.cut])
                    != bundle_id
                ):
                    raise IntegrityError(
                        "Batch crosswalk audit cut differs from the seal"
                    )
                store.verify(repository.get_artifact(run_id, digest))
                files = {file.name: file for file in bundle.files}
                shard_count = files["jobs.jsonl"].rows
                member_file = files["members.jsonl"]
                if (
                    shard_count < manifest.batch_shard_count
                    or member_file.rows
                    != manifest.batch_member_count
                    + shard_count
                    - manifest.batch_shard_count
                ):
                    raise IntegrityError(
                        "Batch crosswalk audit membership count differs"
                    )
                through = shard_count - 1
                members = _audit_members(
                    store,
                    member_file,
                    AnthropicBatchMemberProvenanceV1
                    if isinstance(manifest, ExecutableRunManifestV14)
                    else BatchMemberProvenanceV1,
                )
                staging.callback(members.close)
                audit = BatchCrosswalkAuditV1(
                    bundle_id=bundle_id, manifest_sha256=digest, cut=bundle.cut
                )
            count = 0

            def chunks() -> Iterator[bytes]:
                nonlocal count
                for row in iter_batch_crosswalk(
                    repository, manifest, through=through, audit_members=members
                ):
                    count += 1
                    yield canonical_bytes(row) + b"\n"

            staged = staging.enter_context(
                store.staged_stream(chunks(), "application/x-ndjson")
            )
        identity = staged.identity
        assert identity.relative_path is not None
        report = BatchCrosswalkFileV1(
            run_id=run_id,
            source_manifest_sha256=seal,
            presentation_version=manifest.template.presentation_version,
            row_count=count,
            file=identity,
            audit=audit,
            artifacts={"crosswalk": str(store.root / identity.relative_path)},
        )
        # Finish all evidence and snapshot checks before linking the object.
        staged.publish()
        return report
