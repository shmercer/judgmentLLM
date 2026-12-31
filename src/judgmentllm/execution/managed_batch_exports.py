"""Checked named Batch audit publication using the original managed catalog."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from judgmentllm.execution.batch_exports import (
    _V1_COMPANIONS,
    BatchAuditCutV1,
    BatchAuditManifestV1,
    BatchAuditManifestV2,
    BatchAuditManifestV3,
    BatchAuditManifestV5,
    BatchAuditReportV1,
    _render_audit,
    report,
)
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.authority import ManagedCatalog
from judgmentllm.persistence.authority_repository import (
    AuthorityRepository,
    authority_repository,
)
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import IntegrityError
from judgmentllm.persistence.native_batch import (
    BATCH_METADATA_MAX_BYTES,
    put,
    read_reference,
    register,
)
from judgmentllm.persistence.repository import Repository
from judgmentllm.preparation import _load_manifest
from judgmentllm.preparation.manifest import (
    ExecutableRunManifest,
    ExecutableRunManifestV12,
    ExecutableRunManifestV13,
    ExecutableRunManifestV14,
    ExecutableRunManifestV20,
    NativeBatchManifest,
)

# pyright: reportPrivateUsage=false


class _MissingAuditProjection(FileNotFoundError):
    """The registered audit has no local projection manifest."""


def _audit_model(manifest: ExecutableRunManifest) -> type[BatchAuditManifestV1]:
    if isinstance(manifest, ExecutableRunManifestV20):
        return BatchAuditManifestV5
    if isinstance(manifest, ExecutableRunManifestV14):
        return BatchAuditManifestV3
    if isinstance(manifest, ExecutableRunManifestV13):
        return BatchAuditManifestV2
    if isinstance(manifest, ExecutableRunManifestV12):
        return BatchAuditManifestV1
    raise LifecycleError(
        "unsupported_capability",
        "Managed Batch audit requires a qualified execution scope",
    )


def inspect_managed_batch_audit(
    reader: AuthorityRepository,
    projection: ArtifactStore,
    manifest: ExecutableRunManifest,
    bundle_id: str,
) -> BatchAuditReportV1:
    """Verify a named audit within the caller's pinned managed read transaction."""
    run_id = manifest.run_id
    seal = reader.get_manifest(run_id).artifact.sha256
    named = read_managed_batch_audit(
        reader, projection, run_id, bundle_id, seal, _audit_model(manifest)
    )
    return report(reader, projection, named)


def _original_cut_settled(
    reader: Repository, manifest: NativeBatchManifest, cut: BatchAuditCutV1
) -> bool:
    if (
        isinstance(manifest, ExecutableRunManifestV20)
        and manifest.native_batch_retry_version == 1
    ):
        from judgmentllm.execution._gemini_study_release import (
            managed_original_settlements,
        )

        return (
            len(managed_original_settlements(reader, manifest, cut))
            == manifest.batch_shard_count
        )
    return cut.member_receipt_count == manifest.batch_member_count


def find_managed_original_audit(
    reader: AuthorityRepository,
    manifest: ExecutableRunManifest,
    *,
    newest: bool = False,
) -> BatchAuditManifestV1 | None:
    """Find a retained original-only cut without inspecting mutable projections."""
    if not isinstance(manifest, NativeBatchManifest):
        return None
    original_cuts = (
        audit
        for audit in _managed_audits(reader, manifest)
        if any(
            file.name == "jobs.jsonl" and file.rows == manifest.batch_shard_count
            for file in audit.files
        )
        and _original_cut_settled(reader, manifest, audit.cut)
    )
    if not newest:
        return next(original_cuts, None)
    return max(
        original_cuts,
        key=lambda audit: (
            audit.cut.fact_high_water_mark,
            audit.cut.result_high_water_mark,
            audit.cut.event_high_water_mark,
        ),
        default=None,
    )


def _managed_audits(
    reader: AuthorityRepository, manifest: NativeBatchManifest
) -> Iterator[BatchAuditManifestV1]:
    run_id = manifest.run_id
    seal = reader.get_manifest(run_id).artifact.sha256
    model = _audit_model(manifest)
    for (reference,) in reader.connection.execute(
        "SELECT r.relative_name FROM authority_references r "
        "JOIN authority_objects o ON o.sha256=r.sha256 "
        "JOIN authority_content_stages s ON s.stage_id=o.stage_id "
        "WHERE r.run_id=? AND r.relative_name LIKE 'batch/audits/%.json' ORDER BY s.rowid",
        (run_id,),
    ):
        audit = read_reference(reader, run_id, reference, model, registered=True)
        if audit is None or audit.cut.source_manifest_sha256 != seal:
            raise IntegrityError("Saved Batch audit differs from the original seal.")
        yield audit


def read_scoped_managed_batch_audit(
    run_id: str, root: Path, *, original: bool
) -> BatchAuditReportV1:
    """Read a verified named audit through its saved scope."""
    catalog = ManagedCatalog(root, wait_for_scope=True)
    with catalog.snapshot_session() as session:
        reader = AuthorityRepository(session)
        manifest = _load_manifest(reader, run_id, unsealed=False)
        if not isinstance(manifest, NativeBatchManifest):
            raise LifecycleError(
                "unsupported_capability", "Use a saved managed Batch run."
            )
        original_cut = find_managed_original_audit(reader, manifest)
        audit = original_cut
        if original_cut is not None and not original:
            audit = max(
                (
                    candidate
                    for candidate in _managed_audits(reader, manifest)
                    if candidate.cut.member_receipt_count
                    >= original_cut.cut.member_receipt_count
                ),
                key=lambda candidate: (
                    candidate.cut.fact_high_water_mark,
                    candidate.cut.result_high_water_mark,
                    candidate.cut.event_high_water_mark,
                ),
            )
        if audit is None:
            raise LifecycleError(
                "validation", "Collect the original Batch before reopening a saved cut."
            )
        projection = ArtifactStore(
            reader.run_directory(run_id), create=False, bounded_reads=True
        )
        return inspect_managed_batch_audit(
            reader, projection, manifest, audit.bundle_id
        )


def _current_cut(reader: Repository, run_id: str, seal: str) -> BatchAuditCutV1:
    def high(table: str, column: str) -> int:
        return int(
            reader.connection.execute(
                f"SELECT coalesce(max({column}),0) FROM {table} WHERE run_id=?",
                (run_id,),
            ).fetchone()[0]
        )

    def count(table: str) -> int:
        return int(
            reader.connection.execute(
                f"SELECT count(*) FROM {table} WHERE run_id=?", (run_id,)
            ).fetchone()[0]
        )

    return BatchAuditCutV1(
        source_manifest_sha256=seal,
        event_high_water_mark=high("events", "event_seq"),
        result_high_water_mark=high("results", "result_seq"),
        fact_high_water_mark=high("batch_facts", "fact_seq"),
        operation_count=count("batch_operations"),
        member_receipt_count=count("batch_member_receipts"),
    )


def has_unpublished_batch_projection(
    reader: Repository, run_id: str, manifest: ExecutableRunManifest
) -> bool:
    """Look for a recent audit of the current scientific and provider evidence."""
    cut = _current_cut(reader, run_id, reader.get_manifest(run_id).artifact.sha256)
    if (
        cut.member_receipt_count == 0
        and cut.result_high_water_mark == 0
        and not (
            isinstance(manifest, ExecutableRunManifestV20)
            and manifest.native_batch_retry_version == 1
            and _original_cut_settled(reader, manifest, cut)
        )
    ):
        return False
    # Registering an audit advances the event sequence itself. Compare the
    # evidence frontier without counting publication as new result work.
    model = _audit_model(manifest)
    for (reference,) in reader.connection.execute(
        "SELECT r.relative_name FROM authority_references r "
        "JOIN authority_objects o ON o.sha256=r.sha256 "
        "JOIN authority_content_stages s ON s.stage_id=o.stage_id "
        "WHERE r.run_id=? AND r.relative_name LIKE 'batch/audits/%' "
        "ORDER BY s.rowid DESC LIMIT 8",
        (run_id,),
    ):
        published = read_reference(reader, run_id, reference, model, registered=True)
        if published is not None and published.cut == cut.model_copy(
            update={"event_high_water_mark": published.cut.event_high_water_mark}
        ):
            return False
    return True


def _reusable_current_audit(
    reader: AuthorityRepository,
    run_id: str,
    cut: BatchAuditCutV1,
    model: type[BatchAuditManifestV1],
) -> BatchAuditManifestV1 | None:
    row = reader.connection.execute(
        "SELECT r.relative_name, r.sha256 FROM authority_references r "
        "JOIN authority_objects o ON o.sha256=r.sha256 "
        "JOIN authority_content_stages s ON s.stage_id=o.stage_id "
        "WHERE r.run_id=? AND r.relative_name LIKE 'batch/audits/%.json' "
        "ORDER BY s.rowid DESC LIMIT 1",
        (run_id,),
    ).fetchone()
    if row is None:
        return None
    reference, digest = row
    saved = read_reference(reader, run_id, reference, model, registered=True)
    if saved is None or digest != bytes_digest(canonical_bytes(saved)):
        raise IntegrityError("The published Batch audit receipt failed verification.")
    if saved.cut != cut.model_copy(
        update={"event_high_water_mark": saved.cut.event_high_water_mark}
    ):
        return None
    # The audit's own immutable registration can advance the event frontier.
    # Any other event may change the projection even with unchanged result counts.
    intervening = reader.connection.execute(
        "SELECT kind, entity_kind, entity_id FROM events "
        "WHERE run_id=? AND event_seq>? ORDER BY event_seq LIMIT 2",
        (run_id, saved.cut.event_high_water_mark),
    ).fetchall()
    if intervening and [tuple(row) for row in intervening] != [
        ("artifact_registered", "artifact", digest)
    ]:
        return None
    return saved


def export_managed_batch_audit(
    run_id: str, root: Path, *, bundle_id: str | None
) -> BatchAuditReportV1:
    """Check the immutable catalog receipt before accepting any projection files."""
    catalog = ManagedCatalog(root, wait_for_scope=True)
    with catalog.snapshot_session() as session:
        reader = AuthorityRepository(session)
        generation = reader.original_generation
        manifest = _load_manifest(reader, run_id, unsealed=False)
        if not isinstance(manifest, NativeBatchManifest):
            raise LifecycleError(
                "unsupported_capability",
                "Managed Batch audit requires its sealed native run",
            )
        model = _audit_model(manifest)
        seal = reader.get_manifest(run_id).artifact.sha256
        projection = ArtifactStore(
            reader.run_directory(run_id), create=bundle_id is None, bounded_reads=True
        )
        if bundle_id is not None:
            named = read_managed_batch_audit(
                reader, projection, run_id, bundle_id, seal, model
            )
            return report(reader, projection, named)

        cut = _current_cut(reader, run_id, seal)
        reusable = _reusable_current_audit(reader, run_id, cut, model)
        if reusable is not None:
            try:
                named = read_managed_batch_audit(
                    reader, projection, run_id, reusable.bundle_id, seal, model
                )
            except _MissingAuditProjection:
                # An unnamed current export can publish from the checked catalog.
                pass
            else:
                return report(reader, projection, named)
        bundle = _render_audit(reader, projection, manifest, run_id, cut, model)
    raw = canonical_bytes(bundle)
    reference = f"batch/audits/{bundle.bundle_id}.json"
    identity = projection.put(raw, "application/json")
    projection.publish_reference(identity, reference)
    with authority_repository(catalog) as writer, writer.transaction():
        if (
            writer.original_generation != generation
            or writer.get_run(run_id).manifest_sha256 != seal
        ):
            raise IntegrityError(
                "Managed Batch audit differs from its original catalog or run seal"
            )
        stored = read_reference(writer, run_id, reference, model, registered=True)
        if stored is None:
            artifact = put(writer, run_id, bundle, reference=reference)
            register(writer, run_id, artifact)
        elif stored != bundle:
            raise IntegrityError("Managed Batch audit differs from its published cut")
        return report(writer, projection, bundle)


def read_managed_batch_audit(
    reader: AuthorityRepository,
    projection: ArtifactStore,
    run_id: str,
    bundle_id: str,
    seal: str,
    model: type[BatchAuditManifestV1],
) -> BatchAuditManifestV1:
    """Admit only companions of the exact original published cut."""
    reference = f"batch/audits/{bundle_id}.json"
    bundle = read_reference(reader, run_id, reference, model, registered=True)
    if (
        bundle is None
        or (bundle.run_id, bundle.bundle_id, bundle.cut.source_manifest_sha256)
        != (run_id, bundle_id, seal)
        or semantic_digest("native-batch-audit-v1", [run_id, bundle.cut]) != bundle_id
        or len(bundle.files) != len(_V1_COMPANIONS)
        or {file.name for file in bundle.files} != _V1_COMPANIONS
    ):
        raise IntegrityError("Managed Batch audit lacks its original published cut")
    try:
        published = projection.read_reference(
            reference, max_bytes=BATCH_METADATA_MAX_BYTES
        )
    except FileNotFoundError as error:
        raise _MissingAuditProjection from error
    raw = canonical_bytes(bundle)
    if published != raw:
        raise IntegrityError(
            "Managed Batch audit manifest differs from the catalog receipt"
        )
    for file in bundle.files:
        if projection.verify(file.artifact) is None:
            raise IntegrityError("Managed Batch audit lacks its checked companion")
    return bundle
