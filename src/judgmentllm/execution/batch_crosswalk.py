"""Publish or verify a sealed comparative membership stream."""

from collections.abc import Generator, Iterator
from contextlib import ExitStack, closing
from hashlib import sha256
from pathlib import Path
from typing import Literal

from pydantic import Field

from judgmentllm._lifecycle_store import status_repository
from judgmentllm.batch_models import BatchMemberV1
from judgmentllm.execution.batch_exports import (
    AnthropicBatchMemberProvenanceV1,
    BatchAuditCutV1,
    BatchAuditFileV1,
    BatchAuditManifestV1,
    BatchAuditManifestV2,
    BatchAuditManifestV3,
    BatchAuditManifestV4,
    BatchAuditManifestV5,
    BatchAuditReportV1,
    BatchAuditReportV2,
    BatchAuditReportV3,
    BatchAuditReportV4,
    BatchAuditReportV5,
    BatchMemberProvenanceV1,
    audit_lines,
    export_batch_audit,
)
from judgmentllm.installed_identity import InstalledIdentityV1
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.models import ID
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.authority import directory_uses_authority
from judgmentllm.persistence.authority_repository import AuthorityRepository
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
    ExecutableRunManifestV13,
    ExecutableRunManifestV14,
    ExecutableRunManifestV15,
    ExecutableRunManifestV20,
    NativeBatchManifest,
)
from judgmentllm.presentation import PresentationVersion

_AuditReport = (
    BatchAuditReportV1
    | BatchAuditReportV2
    | BatchAuditReportV3
    | BatchAuditReportV4
    | BatchAuditReportV5
)
_CROSSWALK_MEDIA_TYPE = "application/x-ndjson"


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


class BatchResultCutV1(ExecutionModel):
    """A named comparative audit and verified membership for one installed reader."""

    result_cut_version: Literal[1] = 1
    run_id: ID
    reader: InstalledIdentityV1
    audit_manifest: (
        BatchAuditManifestV1
        | BatchAuditManifestV2
        | BatchAuditManifestV3
        | BatchAuditManifestV4
        | BatchAuditManifestV5
    )
    crosswalk: BatchCrosswalkFileV1
    artifacts: dict[Literal["store", "audit_manifest", "crosswalk"], str]


def _audit_members(
    store: ArtifactStore,
    file: BatchAuditFileV1,
    model: type[BatchMemberProvenanceV1],
) -> Generator[BatchMemberV1, None, None]:
    path = store.verify(file.artifact)
    if path is None:
        raise IntegrityError("Batch audit member file was not retained")
    count = 0
    with closing(audit_lines(path, file)) as stream:
        for line in stream:
            count += 1
            yield model.model_validate_json(line).preparation
    if count != file.rows:
        raise IntegrityError("Batch audit member file differs from its commitment")


def publish_batch_crosswalk(
    run_id: str,
    root: Path,
    *,
    bundle_id: str | None,
    destination: Path | None = None,
    scratch_directory: Path | None = None,
) -> BatchCrosswalkFileV1:
    crosswalk, _ = _batch_crosswalk(
        run_id,
        root,
        bundle_id=bundle_id,
        directory=destination,
        scratch_directory=scratch_directory,
    )
    return crosswalk


def read_batch_result_cut(
    run_id: str,
    root: Path,
    *,
    bundle_id: str,
    reader: InstalledIdentityV1,
    scratch_directory: Path,
    audit_manifest_sha256: str | None,
    crosswalk_store: Path | None,
) -> BatchResultCutV1:
    crosswalk, audit = _batch_crosswalk(
        run_id,
        root,
        bundle_id=bundle_id,
        directory=crosswalk_store,
        scratch_directory=scratch_directory,
        read_only=True,
        audit_manifest_sha256=audit_manifest_sha256,
    )
    assert audit is not None
    return BatchResultCutV1(
        run_id=run_id,
        reader=reader,
        audit_manifest=audit.manifest,
        crosswalk=crosswalk,
        artifacts={
            "store": str(root),
            "audit_manifest": audit.manifest_path,
            "crosswalk": crosswalk.artifacts["crosswalk"],
        },
    )


def _batch_crosswalk(
    run_id: str,
    root: Path,
    *,
    bundle_id: str | None,
    directory: Path | None,
    scratch_directory: Path | None,
    read_only: bool = False,
    audit_manifest_sha256: str | None = None,
) -> tuple[BatchCrosswalkFileV1, _AuditReport | None]:
    if directory is not None:
        directory = directory.resolve()
        if directory.is_relative_to(root) or root.is_relative_to(directory):
            raise LifecycleError(
                "validation",
                "crosswalk directory must be separate from the execution store",
            )
        if not directory.is_dir():
            raise LifecycleError("validation", "crosswalk directory must already exist")
    managed = directory_uses_authority(root)
    with ExitStack() as staging:
        reader = (
            status_repository(root)
            if managed
            else ReadOnlyRepository(
                root, preserve_files=True, scratch_directory=scratch_directory
            )
        )
        with reader as repository:
            if not managed:
                repository.connection.execute("BEGIN")
            store = ArtifactStore(
                repository.run_directory(run_id),
                create=managed
                and directory is None
                and not read_only
                and bundle_id is None,
                bounded_reads=managed or scratch_directory is not None,
            )
            if store.root == root or not store.root.is_relative_to(root):
                raise IntegrityError(
                    "Batch crosswalk run directory is outside its registry root"
                )
            manifest = _load_manifest(
                repository,
                run_id,
                unsealed=False,
                allow_v12_posix_read=True,
                registered_manifest=scratch_directory is not None,
            )
            if (
                not isinstance(manifest, NativeBatchManifest | ExecutableRunManifestV15)
                or manifest.task_kind != "pairwise"
            ):
                raise LifecycleError(
                    "validation", "crosswalk requires a sealed pairwise Batch run"
                )
            seal = repository.get_run(run_id).manifest_sha256
            assert seal is not None
            audit = None
            saved = None
            members = None
            through = None
            if bundle_id is not None:
                if isinstance(repository, AuthorityRepository):
                    from judgmentllm.execution.managed_batch_exports import (
                        inspect_managed_batch_audit,
                    )

                    saved = inspect_managed_batch_audit(
                        repository, store, manifest, bundle_id
                    )
                else:
                    saved = export_batch_audit(
                        run_id,
                        root,
                        bundle_id=bundle_id,
                        scratch_directory=scratch_directory,
                    )
                bundle = saved.manifest
                digest = bytes_digest(canonical_bytes(bundle))
                if (
                    audit_manifest_sha256 is not None
                    and audit_manifest_sha256 != digest
                ):
                    raise LifecycleError(
                        "execution",
                        "saved Batch audit differs from the pinned manifest",
                    )
                if (
                    bundle.cut.source_manifest_sha256 != seal
                    or semantic_digest("native-batch-audit-v1", [run_id, bundle.cut])
                    != bundle_id
                ):
                    raise IntegrityError(
                        "Batch crosswalk audit cut differs from the seal"
                    )
                files = {file.name: file for file in bundle.files}
                shard_count = files["jobs.jsonl"].rows
                member_file = files["members.jsonl"]
                minimum_members = (
                    manifest.batch_member_count
                    + shard_count
                    - manifest.batch_shard_count
                )
                if (
                    isinstance(manifest, ExecutableRunManifestV14)
                    and shard_count > manifest.batch_shard_count
                ):
                    from judgmentllm.execution.anthropic_batch_retry import read_plans

                    plans = read_plans(
                        repository,
                        run_id,
                        through_event=bundle.cut.event_high_water_mark,
                    )
                    if plans:
                        if shard_count != manifest.batch_shard_count + sum(
                            len(plan.shards) for plan in plans
                        ):
                            raise IntegrityError(
                                "Anthropic Batch crosswalk has unexpected retry jobs"
                            )
                        minimum_members = manifest.batch_member_count + sum(
                            len(plan.request_uids) for plan in plans
                        )
                if (
                    isinstance(manifest, ExecutableRunManifestV20)
                    and manifest.native_batch_retry_version == 1
                    and shard_count > manifest.batch_shard_count
                ):
                    from judgmentllm.execution._gemini_study_retry import retry_shards

                    minimum_members = manifest.batch_member_count + sum(
                        shard.member_count
                        for shard in retry_shards(repository, manifest)
                        if shard.ordinal < shard_count
                    )
                if (
                    shard_count < manifest.batch_shard_count
                    or member_file.rows < minimum_members
                    or (
                        not isinstance(manifest, ExecutableRunManifestV13)
                        and member_file.rows != minimum_members
                    )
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

            output = (
                store
                if directory is None
                else ArtifactStore(directory, create=False, bounded_reads=True)
            )
            staged = None
            if read_only:
                # Crosswalk objects are unregistered. Derive the exact expected
                # identity from the verified cut before trusting any existing file.
                digest = sha256()
                length = 0
                for chunk in chunks():
                    digest.update(chunk)
                    length += len(chunk)
                checksum = digest.hexdigest()
                relative_path = f"objects/{checksum[:2]}/{checksum}"
                identity = ArtifactIdentity(
                    sha256=checksum,
                    byte_length=length,
                    media_type=_CROSSWALK_MEDIA_TYPE,
                    relative_path=relative_path,
                )
                path = output.root / relative_path
                if not path.exists() and not path.is_symlink():
                    raise LifecycleError(
                        "not_found",
                        "verified cut requires an existing crosswalk artifact",
                    )
                output.verify(identity)
            else:
                staged = staging.enter_context(
                    output.staged_stream(chunks(), _CROSSWALK_MEDIA_TYPE)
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
            artifacts={"crosswalk": str(output.root / identity.relative_path)},
        )
        # Finish all evidence and snapshot checks before linking the object.
        if staged is not None:
            staged.publish()
        return report, saved
