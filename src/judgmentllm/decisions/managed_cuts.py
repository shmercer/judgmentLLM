"""Durably select Decisions science before publishing a research projection."""

from __future__ import annotations

import csv
import hashlib
import os
import tempfile
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from io import BufferedReader
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, TypeAdapter

from judgmentllm.decisions._base import DecisionsModel
from judgmentllm.decisions.handoff import (
    DecisionsCutCoverageV1,
    DecisionsDeliveryKind,
    DecisionsDeliveryV1,
    DecisionsHandoffReportV5,
    DecisionsHandoffV5,
    _report,  # pyright: ignore[reportPrivateUsage]
    _verify_snapshot,  # pyright: ignore[reportPrivateUsage]
    deliver_decisions_companion,
    snapshot_coverage,
)
from judgmentllm.decisions.provenance import (
    DecisionsProvenanceManifestV1,
    QuestionProvenanceV1,
    _parse_manifest,  # pyright: ignore[reportPrivateUsage]
    _physical_columns,  # pyright: ignore[reportPrivateUsage]
    _provenance_types,  # pyright: ignore[reportPrivateUsage]
    project_managed_decisions_provenance,
)
from judgmentllm.io import write_results_jsonl
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.persistence import project_namespace
from judgmentllm.persistence._authority_io import (
    identity,
    named_identity,
    require_separate_output,
    verify_trusted_directory,
)
from judgmentllm.persistence.artifacts import (
    ArtifactStore,
    _fsync_directory,  # pyright: ignore[reportPrivateUsage]
    open_regular_file,
)
from judgmentllm.persistence.authority import ManagedCatalog
from judgmentllm.persistence.authority_content import ManagedContent, copy_verified
from judgmentllm.persistence.authority_cuts import (
    LogicalCutV1,
    pin_result_cut,
    read_result_cut,
    snapshot_result_cut,
)
from judgmentllm.persistence.authority_repository import (
    AuthorityRepository,
    authority_repository,
)
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import (
    SHA256,
    ArtifactIdentity,
    IntegrityError,
    PersistenceError,
)
from judgmentllm.preparation import _load_manifest  # pyright: ignore[reportPrivateUsage]
from judgmentllm.preparation.freezing import FileSignature, signature
from judgmentllm.preparation.manifest import (
    ExecutableRunManifestV8,
    parse_executable_manifest,
)
from judgmentllm.preparation.store_identity import PreparationIdentity
from judgmentllm.storage import StorageWriteError, storage_write

_METADATA_LIMIT = 1_048_576
_ROW_LIMIT = 16 * 1024**2
_RECEIPT_LIMIT = 16_384
_BLOCK = 65_536
_CUT_ID = TypeAdapter(SHA256)
_PUBLICATION_PHASE = "publishing a managed Decisions cut"
_WINDOWS = os.name == "nt"


class FrozenDecisionsCut(DecisionsModel):
    projection_version: Literal[1] = 1
    selection: LogicalCutV1
    provenance: ArtifactIdentity
    results: ArtifactIdentity
    result_rows: Annotated[int, Field(ge=0)]
    store_identity: PreparationIdentity
    coverage: DecisionsCutCoverageV1


class DecisionsOperationCutV1(DecisionsModel):
    binding_version: Literal[1] = 1
    operation_id: str
    selector_sha256: SHA256
    cut_id: SHA256


def _operation_cut_reference(operation_id: str) -> str:
    return f"decisions-cuts/operations/{bytes_digest(operation_id.encode())}.json"


def decisions_operation_cut(
    repository: AuthorityRepository,
    run_id: str,
    operation_id: str,
    selector_sha256: str,
) -> FrozenDecisionsCut | None:
    store = repository.receipt_store(run_id)
    try:
        raw = store.read_reference(
            _operation_cut_reference(operation_id), max_bytes=4096
        )
    except FileNotFoundError:
        return None
    binding = DecisionsOperationCutV1.model_validate_json(raw)
    if canonical_bytes(binding) != raw or (
        binding.operation_id,
        binding.selector_sha256,
    ) != (operation_id, selector_sha256):
        raise IntegrityError(
            "Decisions outcome cut differs from its registered operation."
        )
    cut = read_result_cut(repository, run_id, binding.cut_id)
    if cut.role != "decisions":
        raise IntegrityError("Decisions outcome requires a native result cut.")
    return _read_cut_seal(repository, cut)


def bind_decisions_operation_cut(
    repository: AuthorityRepository,
    run_id: str,
    operation_id: str,
    selector_sha256: str,
    frozen: FrozenDecisionsCut,
) -> None:
    stored = _read_cut_seal(
        repository, read_result_cut(repository, run_id, frozen.selection.cut_id)
    )
    if stored != frozen:
        raise IntegrityError("Decisions outcome projection differs from its saved cut.")
    binding = DecisionsOperationCutV1(
        operation_id=operation_id,
        selector_sha256=selector_sha256,
        cut_id=frozen.selection.cut_id,
    )
    store = repository.receipt_store(run_id)
    store.publish_reference(
        store.put(canonical_bytes(binding), "application/json"),
        _operation_cut_reference(operation_id),
    )


def decisions_outcome_references(
    repository: AuthorityRepository,
    run_id: str,
    operation_id: str,
    selector_sha256: str,
) -> dict[str, object]:
    frozen = decisions_operation_cut(repository, run_id, operation_id, selector_sha256)
    if frozen is None:
        return {"result_reference": None, "usage_reference": None}
    raw = repository.receipt_store(run_id).read(
        frozen.provenance, max_bytes=_METADATA_LIMIT
    )
    bundle = _verify_cut_provenance(frozen.selection, raw)
    usage = next(
        (file.artifact for file in bundle.files if file.name == "physical.jsonl"),
        None,
    )
    if usage is None:
        raise IntegrityError("Decisions outcome has no physical usage companion.")
    common = {
        "cut_id": frozen.selection.cut_id,
        "scope": "cumulative_through_operation",
    }
    return {
        "result_reference": {
            **common,
            "kind": "results",
            "sha256": frozen.results.sha256,
        },
        "usage_reference": {**common, "kind": "physical", "sha256": usage.sha256},
    }


def _prefix(cut_id: SHA256) -> str:
    return f"decisions-cuts/{cut_id}"


def _stream(
    path: Path, *, maximum: int | None, length: int | None = None
) -> Iterator[bytes]:
    with open_regular_file(path, byte_length=length, max_bytes=maximum) as stream:
        while block := stream.read(_BLOCK):
            yield block


def _manifest(repository: AuthorityRepository, run_id: str) -> ExecutableRunManifestV8:
    manifest = _load_manifest(
        repository, run_id, unsealed=False, max_manifest_bytes=_METADATA_LIMIT
    )
    if not isinstance(manifest, ExecutableRunManifestV8):
        raise IntegrityError("Decisions projection requires a sealed Decisions run.")
    return manifest


def freeze_decisions_cut(
    catalog: ManagedCatalog,
    run_id: str,
    *,
    max_companion_bytes: int | None = None,
    fault: Callable[[str, str], None] | None = None,
) -> FrozenDecisionsCut:
    """Select one scientific cut and commit its canonical provenance rows.

    Companions are serialized outside the writer fence from a pinned read view.
    Only canonical rows need retention in the catalog. CSV is regenerated from
    those rows, and normalized results already live in an append-only relation.
    The final checked reference is the publication recovery boundary.
    """
    with tempfile.TemporaryDirectory(
        prefix=".cut-", dir=catalog.root.parent
    ) as scratch:
        staging = ArtifactStore(scratch, create=False)
        with snapshot_result_cut(catalog, run_id, role="decisions") as (
            cut,
            repository,
        ):
            try:
                return _read_cut_seal(repository, cut)
            except FileNotFoundError:
                pass
            manifest = _manifest(repository, run_id)
            coverage = snapshot_coverage(repository, manifest)
            store_identity = manifest.preparation_identity
            if store_identity is None:
                origin = semantic_digest(
                    "managed-export-origin-v1",
                    [run_id, repository.original_generation.hex()],
                )
                store_identity = f"v1.{origin[:32]}.{origin}"
            bundle = project_managed_decisions_provenance(
                repository,
                manifest,
                staging,
                cut,
                max_companion_bytes=max_companion_bytes,
            )
            results_path = staging.root / "results.jsonl"
            count = write_results_jsonl(
                results_path,
                repository.iter_results(run_id, high_water_mark=cut.result_high_water),
            )
            results = staging.put_stream(
                _stream(results_path, maximum=max_companion_bytes),
                "application/x-ndjson",
            )
        content = ManagedContent(catalog)
        canonical_files = [
            file for file in bundle.files if file.name.endswith(".jsonl")
        ]
        for file in canonical_files:
            identity = file.artifact
            assert identity.relative_path is not None
            content.put_stream(
                _stream(
                    staging.root / identity.relative_path,
                    maximum=max_companion_bytes,
                    length=identity.byte_length,
                ),
                identity.media_type,
                max_bytes=identity.byte_length,
                expected_sha256=identity.sha256,
                expected_length=identity.byte_length,
            )
        if fault is not None:
            fault("before_cut_seal", cut.cut_id)
        with authority_repository(catalog) as repository, repository.transaction():
            if read_result_cut(repository, run_id, cut.cut_id) != cut:
                raise IntegrityError(
                    "Decisions cut changed before its projection was sealed."
                )
            receipts = repository.receipt_store(run_id)
            prefix = _prefix(cut.cut_id)
            for file in canonical_files:
                receipts.publish_reference(file.artifact, f"{prefix}/{file.name}")
            raw_bundle = canonical_bytes(bundle)
            if len(raw_bundle) > _METADATA_LIMIT:
                raise IntegrityError("Decisions provenance metadata exceeds its limit.")
            bundle_artifact = receipts.put(raw_bundle, "application/json")
            receipts.publish_reference(bundle_artifact, f"{prefix}/provenance.json")
            frozen = FrozenDecisionsCut(
                selection=cut,
                provenance=bundle_artifact,
                results=results,
                result_rows=count,
                store_identity=store_identity,
                coverage=coverage,
            )
            identity = receipts.put(canonical_bytes(frozen), "application/json")
            receipts.publish_reference(identity, f"{prefix}/selection.json")
    if fault is not None:
        fault("after_cut_seal", cut.cut_id)
    return frozen


_ORIGINAL_REFERENCE = "decisions-cuts/original.json"


def decisions_original_cut(
    repository: AuthorityRepository, run_id: str
) -> LogicalCutV1 | None:
    try:
        raw = repository.receipt_store(run_id).read_reference(
            _ORIGINAL_REFERENCE, max_bytes=8192
        )
    except FileNotFoundError:
        return None
    cut = LogicalCutV1.model_validate_json(raw)
    if (
        cut.role != "decisions"
        or canonical_bytes(cut) != raw
        or read_result_cut(repository, run_id, cut.cut_id) != cut
    ):
        raise IntegrityError("Saved original Decisions cut is inconsistent.")
    return cut


def bind_decisions_original_cut(
    repository: AuthorityRepository, run_id: str, cut_id: str | None
) -> None:
    if decisions_original_cut(repository, run_id) is not None:
        return
    if cut_id is None:
        raise IntegrityError("Prepare a checked original Decisions cut.")
    original = read_result_cut(repository, run_id, cut_id)
    current = pin_result_cut(repository, run_id, role="decisions")
    changed = repository.connection.execute(
        "SELECT 1 FROM events WHERE run_id=? AND event_seq>? "
        "AND kind NOT IN ('artifact_registered','owner_acquired','owner_recovered','owner_released') LIMIT 1",
        (run_id, original.event_high_water),
    ).fetchone()
    if (
        original.role != "decisions"
        or original.result_high_water != current.result_high_water
        or original.usage_high_water != current.usage_high_water
        or changed is not None
    ):
        raise LifecycleError(
            "validation",
            "The original Decisions cut changed. Retry the same selection.",
        )
    _read_cut_seal(repository, original)
    store = repository.receipt_store(run_id)
    store.publish_reference(
        store.put(canonical_bytes(original), "application/json"), _ORIGINAL_REFERENCE
    )


def _regenerate_csv(
    source: Path,
    destination: Path,
    *,
    name: str,
    manifest: ExecutableRunManifestV8,
    max_bytes: int | None,
) -> None:
    _, physical_type, _ = _provenance_types(
        manifest, manifest.pair_presentations is not None
    )
    if name == "questions.csv":
        row_type = QuestionProvenanceV1
        columns = tuple(QuestionProvenanceV1.model_fields)
    else:
        row_type = physical_type
        columns = _physical_columns(manifest, physical_type)
    with (
        open_regular_file(source, max_bytes=max_bytes) as stream,
        destination.open("w", encoding="utf-8", newline="") as output,
    ):
        writer = csv.writer(output)
        writer.writerow(columns)
        for line in stream:
            record = row_type.model_validate_json(line).model_dump(mode="json")
            writer.writerow(
                canonical_bytes(record.get(column)).decode("utf-8")
                for column in columns
            )


def materialize_decisions_cut(
    catalog: ManagedCatalog,
    run_id: str,
    cut_id: SHA256,
    output: ArtifactStore,
    *,
    max_companion_bytes: int | None = None,
) -> tuple[FrozenDecisionsCut, DecisionsProvenanceManifestV1]:
    """Rebuild the selected bytes from the original catalog in a fresh process."""
    require_separate_output(catalog.root, output.root)
    frozen, bundle, bundle_bytes, source, source_bytes = _collect_cut(
        catalog, run_id, cut_id, None
    )
    manifest = _parse_source_seal(source_bytes)
    companions = {file.name: file.artifact for file in bundle.files}
    companions["results.jsonl"] = frozen.results
    if max_companion_bytes is not None and any(
        item.byte_length > max_companion_bytes for item in companions.values()
    ):
        raise IntegrityError("Decisions artifact exceeds its cut byte limit.")
    output.put_expected_stream((source_bytes,), source, phase=_PUBLICATION_PHASE)
    with storage_write(_PUBLICATION_PHASE, output.root):
        missing = {
            name: identity
            for name, identity in companions.items()
            if not output.reuse_expected(identity)
        }
    if missing:
        with (
            storage_write("staging a managed Decisions cut", catalog.root.parent),
            tempfile.TemporaryDirectory(
                prefix=".cut-", dir=catalog.root.parent
            ) as scratch,
        ):
            paths = Path(scratch)
            _collect_cut(catalog, run_id, cut_id, paths)
            for name, identity in missing.items():
                path = paths / name
                if name.endswith(".csv"):
                    _regenerate_csv(
                        path.with_suffix(".jsonl"),
                        path,
                        name=name,
                        manifest=manifest,
                        max_bytes=max_companion_bytes,
                    )
                output.put_expected_stream(
                    _stream(
                        path, maximum=max_companion_bytes, length=identity.byte_length
                    ),
                    identity,
                    phase=_PUBLICATION_PHASE,
                )
    output.put_expected_stream(
        (bundle_bytes,), frozen.provenance, phase=_PUBLICATION_PHASE
    )
    return frozen, bundle


def _read_cut_seal(
    repository: AuthorityRepository, cut: LogicalCutV1
) -> FrozenDecisionsCut:
    raw = repository.receipt_store(cut.run_id).read_reference(
        f"{_prefix(cut.cut_id)}/selection.json", max_bytes=_METADATA_LIMIT
    )
    frozen = FrozenDecisionsCut.model_validate_json(raw)
    if frozen.selection != cut or canonical_bytes(frozen) != raw:
        raise IntegrityError("Decisions projection seal differs from its selected cut.")
    return frozen


def _verify_cut_provenance(
    cut: LogicalCutV1, bundle_bytes: bytes
) -> DecisionsProvenanceManifestV1:
    bundle = _parse_manifest(bundle_bytes)
    if (
        canonical_bytes(bundle) != bundle_bytes
        or bundle.run_id != cut.run_id
        or bundle.source_manifest_sha256 != cut.manifest_sha256
        or (
            bundle.result_high_water_mark,
            bundle.usage_high_water_mark,
            bundle.event_high_water_mark,
        )
        != (cut.result_high_water, cut.usage_high_water, cut.event_high_water)
        or bundle.bundle_id
        != semantic_digest(
            f"decisions-provenance-v{bundle.provenance_manifest_version}",
            [
                cut.run_id,
                cut.manifest_sha256,
                cut.result_high_water,
                cut.usage_high_water,
                cut.event_high_water,
            ],
        )
    ):
        raise IntegrityError("Decisions provenance differs from its selected cut.")
    return bundle


def _collect_cut(
    catalog: ManagedCatalog,
    run_id: str,
    cut_id: SHA256,
    paths: Path | None,
) -> tuple[
    FrozenDecisionsCut, DecisionsProvenanceManifestV1, bytes, ArtifactIdentity, bytes
]:
    # Keep the pinned SQLite view off the export filesystem, which may be slow
    # or temporarily unavailable. Only the read of selected data pins the WAL.
    with catalog.snapshot_session() as session:
        repository = AuthorityRepository(session)
        cut = read_result_cut(repository, run_id, cut_id)
        store = repository.receipt_store(run_id)
        try:
            frozen = _read_cut_seal(repository, cut)
        except FileNotFoundError as exc:
            raise LifecycleError(
                "not_found", f"Decisions cut {cut_id} has no committed projection seal."
            ) from exc
        bundle_bytes = store.read(frozen.provenance, max_bytes=_METADATA_LIMIT)
        bundle = _verify_cut_provenance(cut, bundle_bytes)
        source = repository.get_manifest(run_id).artifact
        source_bytes = store.read(source, max_bytes=_METADATA_LIMIT)
        if paths is None:
            return frozen, bundle, bundle_bytes, source, source_bytes
        for file in bundle.files:
            if file.name.endswith(".jsonl"):
                path = paths / file.name
                with path.open("wb") as stream:
                    copy_verified(
                        repository.connection,
                        file.artifact,
                        stream,
                        max_bytes=file.artifact.byte_length,
                    )
        results_path = paths / "results.jsonl"
        result_count = write_results_jsonl(
            results_path,
            repository.iter_results(run_id, high_water_mark=cut.result_high_water),
        )
        if result_count != frozen.result_rows:
            raise IntegrityError("Decisions cut result membership changed.")
    return frozen, bundle, bundle_bytes, source, source_bytes


def _portable_bytes(directory: Path, artifact: ArtifactIdentity, limit: int) -> bytes:
    return ArtifactStore(directory, create=False, bounded_reads=True).read(
        artifact, max_bytes=limit
    )


def _portable_signature(
    path: Path, stream: BufferedReader | None = None
) -> FileSignature:
    if not _WINDOWS:
        info = path.lstat() if stream is None else os.fstat(stream.fileno())
        return FileSignature.from_stat(info)

    # Windows path stat and fstat may give ctime different meanings. Compare
    # native handle change times while checking the original no-reparse name.
    verify_trusted_directory(path.parent)
    expected = named_identity(path)
    current = signature(path, stream)
    if (
        (current.device, current.inode) != expected
        or (stream is not None and identity(os.fstat(stream.fileno())) != expected)
        or named_identity(path) != expected
    ):
        raise IntegrityError("Decisions snapshot object changed while opening.")
    return current


@contextmanager
def _checked_portable_stream(
    directory: Path, artifact: ArtifactIdentity
) -> Generator[tuple[BufferedReader, Callable[[bytes], None]]]:
    name = f"objects/{artifact.sha256[:2]}/{artifact.sha256}"
    if artifact.relative_path != name:
        raise IntegrityError("Decisions snapshot requires a canonical retained object.")
    store = ArtifactStore(directory, create=False, bounded_reads=True)
    path = store.reference_path(name)
    digest = hashlib.sha256()
    original = _portable_signature(path)
    with open_regular_file(path, byte_length=artifact.byte_length) as stream:
        if not original.inode or _portable_signature(path, stream) != original:
            raise IntegrityError("Decisions snapshot object changed while opening.")
        yield stream, digest.update
        if (
            stream.tell() != artifact.byte_length
            or stream.read(1)
            or _portable_signature(store.reference_path(name), stream) != original
            or (not _WINDOWS and _portable_signature(path) != original)
            or digest.hexdigest() != artifact.sha256
        ):
            raise IntegrityError("Decisions snapshot differs from its byte commitment.")


@contextmanager
def _portable_rows(
    directory: Path, artifact: ArtifactIdentity
) -> Generator[Iterator[bytes]]:
    """Check the exact consumed managed JSONL without buffering the companion."""
    with _checked_portable_stream(directory, artifact) as (stream, update_digest):
        remaining = artifact.byte_length

        def rows() -> Iterator[bytes]:
            nonlocal remaining
            while remaining:
                line = stream.readline(min(_ROW_LIMIT, remaining) + 1)
                if not line.endswith(b"\n") or len(line) > min(_ROW_LIMIT, remaining):
                    raise IntegrityError(
                        "Decisions snapshot contains an invalid JSONL record."
                    )
                remaining -= len(line)
                update_digest(line)
                yield line

        yield rows()


def _verify_portable_companion(directory: Path, artifact: ArtifactIdentity) -> None:
    with _checked_portable_stream(directory, artifact) as (stream, update_digest):
        remaining = artifact.byte_length
        while chunk := stream.read(min(1024 * 1024, remaining)):
            update_digest(chunk)
            remaining -= len(chunk)


def _verify_managed_snapshot(
    directory: Path,
    receipt: DecisionsHandoffV5,
    manifest: ExecutableRunManifestV8,
) -> None:
    _verify_snapshot(
        directory,
        receipt,
        manifest,
        read_object=_portable_bytes,
        read_rows=_portable_rows,
        verify_companion=_verify_portable_companion,
    )


def _read_portable_seal(
    store: ArtifactStore, expected: SHA256
) -> ExecutableRunManifestV8:
    with open_regular_file(
        store.reference_path(f"objects/{expected[:2]}/{expected}"),
        max_bytes=_METADATA_LIMIT,
    ) as stream:
        raw = stream.read(_METADATA_LIMIT + 1)
    if bytes_digest(raw) != expected:
        raise IntegrityError("Decisions export source seal differs from its cut.")
    return _parse_source_seal(raw)


def _parse_source_seal(raw: bytes) -> ExecutableRunManifestV8:
    manifest = parse_executable_manifest(raw)
    if (
        not isinstance(manifest, ExecutableRunManifestV8)
        or canonical_bytes(manifest) != raw
    ):
        raise IntegrityError("Decisions export requires a canonical Decisions seal.")
    return manifest


class DecisionsPublicationV1(DecisionsModel):
    publication_version: Literal[1] = 1
    destination: str
    cut: LogicalCutV1


def _publication_cut(
    catalog: ManagedCatalog,
    run_id: str,
    destination: Path,
    *,
    candidate: SHA256 | None = None,
) -> LogicalCutV1 | None:
    location = str(destination)
    key = semantic_digest(
        "managed-decisions-publication-v1", os.path.normcase(location)
    )
    reference = f"decisions-publications/{key}.json"
    with authority_repository(catalog, read_only=candidate is None) as repository:
        receipts = repository.receipt_store(run_id)

        def read() -> LogicalCutV1 | None:
            try:
                raw = receipts.read_reference(reference, max_bytes=_RECEIPT_LIMIT)
            except FileNotFoundError:
                return None
            bound = DecisionsPublicationV1.model_validate_json(raw)
            if (
                canonical_bytes(bound) != raw
                or os.path.normcase(bound.destination) != os.path.normcase(location)
                or bound.cut.role != "decisions"
                or _read_cut_seal(repository, bound.cut).selection != bound.cut
            ):
                raise IntegrityError(
                    "The saved Decisions publication differs from its cut."
                )
            return bound.cut

        if candidate is None:
            return read()
        with repository.transaction():
            previous = read()
            if previous is not None:
                return previous
            selected = read_result_cut(repository, run_id, candidate)
            if selected.role != "decisions":
                raise IntegrityError("The saved cut is not a Decisions cut.")
            try:
                _read_cut_seal(repository, selected)
            except FileNotFoundError:
                raise LifecycleError(
                    "not_found",
                    f"Decisions cut {candidate} has no committed projection seal.",
                ) from None
            binding = DecisionsPublicationV1(destination=location, cut=selected)
            artifact = receipts.put(canonical_bytes(binding), "application/json")
            receipts.publish_reference(artifact, reference)
            return selected


def _check_export_directory(path: Path) -> None:
    try:
        verify_trusted_directory(path)
    except IntegrityError as error:
        raise LifecycleError(
            "validation",
            "Decisions export directory is not trusted. Keep the original run and "
            "receipt. Use a private destination for a new export or contact support "
            "to recover the saved cut.",
        ) from error


def _publication_store(destination: Path, existing: Path) -> ArtifactStore:
    if os.name == "nt":
        return ArtifactStore(destination, bounded_reads=True)

    # Recovery verifies the destination itself. Create every missing component
    # privately even with a group-writable umask. Never chmod an existing name.
    parent = existing
    for name in destination.relative_to(existing).parts:
        with project_namespace.directory(parent) as descriptor:
            if project_namespace.make_directory(descriptor, name):
                _fsync_directory(parent)
        parent = parent / name
        _check_export_directory(parent)
    return ArtifactStore(destination, create=False, bounded_reads=True)


def publish_managed_decisions_handoff(
    catalog: ManagedCatalog,
    run_id: str,
    destination: Path,
    *,
    cut_id: SHA256 | None = None,
    original: bool = False,
    recover: bool = False,
) -> DecisionsHandoffReportV5:
    """Publish or recover the immutable selection for this original and destination."""
    require_separate_output(catalog.root, destination)
    destination = Path(os.path.abspath(destination))
    # On POSIX abspath can retain // while resolve uses /. Use the same
    # anchor for the verified ancestor and the bound export without following
    # any links before the trust check. Leave Windows UNC paths untouched.
    if os.name == "posix" and destination.anchor == "//":
        destination = Path("/", *destination.parts[1:])
    existing = destination
    while not existing.exists() and not existing.is_symlink():
        existing = existing.parent
    _check_export_directory(existing)
    destination = destination.resolve()
    bound = _publication_cut(catalog, run_id, destination)
    if bound is not None:
        if cut_id is not None and cut_id != bound.cut_id:
            raise IntegrityError("This destination is bound to another Decisions cut.")
        if original:
            with authority_repository(catalog, read_only=True) as repository:
                original_cut = decisions_original_cut(repository, run_id)
            if original_cut is not None and original_cut != bound:
                raise IntegrityError(
                    "This destination is bound to another Decisions cut."
                )
        cut_id = bound.cut_id
    elif recover:
        raise LifecycleError(
            "not_found",
            "No Decisions cut is bound to this destination. Publish a cut explicitly.",
        )
    if recover and os.path.lexists(destination / "handoff.json"):
        assert bound is not None
        retained = ArtifactStore(destination, create=False, bounded_reads=True)
        digest = bytes_digest(
            retained.read_reference("handoff.json", max_bytes=_RECEIPT_LIMIT)
        )
        root, receipt = _verify_portable_handoff(run_id, destination, digest)
        with authority_repository(catalog, read_only=True) as repository:
            frozen = _read_cut_seal(repository, bound)
        if (
            receipt.store_identity != frozen.store_identity
            or receipt.source_manifest_sha256 != bound.manifest_sha256
            or receipt.provenance_manifest != frozen.provenance
            or receipt.results != frozen.results
            or receipt.coverage != frozen.coverage
            or receipt.result_rows != frozen.result_rows
            or receipt.result_high_water_mark != bound.result_high_water
            or receipt.usage_high_water_mark != bound.usage_high_water
            or receipt.event_high_water_mark != bound.event_high_water
        ):
            raise IntegrityError(
                "The retained Decisions receipt differs from the bound cut."
            )
        report = _report(root, receipt, digest)
        assert isinstance(report, DecisionsHandoffReportV5)
        return report

    explicit = cut_id
    if cut_id is None:
        if original:
            with authority_repository(catalog, read_only=True) as repository:
                frozen_original = decisions_original_cut(repository, run_id)
        else:
            frozen_original = None
        if frozen_original is None:
            cut_id = freeze_decisions_cut(catalog, run_id).selection.cut_id
            if original:
                # A concurrent first registration may have pinned the original
                # between the first lookup and freezing the current projection.
                with authority_repository(catalog, read_only=True) as repository:
                    frozen_original = decisions_original_cut(repository, run_id)
        if frozen_original is not None:
            cut_id = frozen_original.cut_id
    assert cut_id is not None
    cut_id = _CUT_ID.validate_python(cut_id)
    if bound is None:
        chosen = _publication_cut(catalog, run_id, destination, candidate=cut_id)
        assert chosen is not None
        if explicit is not None and chosen.cut_id != explicit:
            raise IntegrityError("This destination is bound to another Decisions cut.")
        cut_id = chosen.cut_id
    try:
        with storage_write(_PUBLICATION_PHASE, destination):
            output = _publication_store(destination, existing)
        frozen, bundle = materialize_decisions_cut(catalog, run_id, cut_id, output)
        selection = frozen.selection
        receipt = DecisionsHandoffV5(
            run_id=run_id,
            store_identity=frozen.store_identity,
            source_manifest_sha256=selection.manifest_sha256,
            bundle_id=bundle.bundle_id,
            provenance_manifest=frozen.provenance,
            result_high_water_mark=selection.result_high_water,
            usage_high_water_mark=selection.usage_high_water,
            event_high_water_mark=selection.event_high_water,
            result_rows=frozen.result_rows,
            results=frozen.results,
            coverage=frozen.coverage,
        )
        manifest = _read_portable_seal(output, receipt.source_manifest_sha256)
        _verify_managed_snapshot(output.root, receipt, manifest)
        raw = canonical_bytes(receipt)
        if len(raw) > _RECEIPT_LIMIT:
            raise IntegrityError("Decisions handoff metadata exceeds its limit.")
        digest = bytes_digest(raw)
        identity = ArtifactIdentity(
            sha256=digest,
            byte_length=len(raw),
            media_type="application/json",
            relative_path=f"objects/{digest[:2]}/{digest}",
        )
        output.put_expected_stream((raw,), identity, phase=_PUBLICATION_PHASE)
        with storage_write(_PUBLICATION_PHASE, destination):
            output.publish_reference(identity, "handoff.json")
    except (OSError, PersistenceError) as exc:
        failure = exc if isinstance(exc, StorageWriteError) else None
        if failure is not None:
            failure.cut_id = cut_id
        raise LifecycleError(
            "execution",
            f"Decisions export publication did not complete. Recover cut {cut_id} "
            "with --recover at the original destination."
            + (f" {failure}" if failure is not None else ""),
            storage_failure=failure,
        ) from exc
    report = _report(output.root, receipt, identity.sha256)
    assert isinstance(report, DecisionsHandoffReportV5)
    return report


def open_portable_decisions_handoff(
    run_id: str, destination: Path, handoff_sha256: SHA256
) -> DecisionsHandoffReportV5:
    """Verify an export without credentials, its active store, or SQLite."""
    root, receipt = _verify_portable_handoff(run_id, destination, handoff_sha256)
    report = _report(root, receipt, handoff_sha256)
    assert isinstance(report, DecisionsHandoffReportV5)
    return report


def read_portable_decisions_delivery(
    run_id: str,
    destination: Path,
    handoff_sha256: SHA256,
    *,
    kind: DecisionsDeliveryKind,
    max_bytes: int,
) -> DecisionsDeliveryV1:
    root, receipt = _verify_portable_handoff(run_id, destination, handoff_sha256)
    return deliver_decisions_companion(
        root,
        receipt,
        handoff_sha256,
        kind=kind,
        max_bytes=max_bytes,
        read_object=_portable_bytes,
    )


def _verify_portable_handoff(
    run_id: str, destination: Path, handoff_sha256: SHA256
) -> tuple[Path, DecisionsHandoffV5]:
    output = ArtifactStore(destination, create=False, bounded_reads=True)
    raw = output.read_reference("handoff.json", max_bytes=_RECEIPT_LIMIT)
    if bytes_digest(raw) != handoff_sha256:
        raise IntegrityError("Decisions export differs from the pinned receipt.")
    receipt = DecisionsHandoffV5.model_validate_json(raw)
    if receipt.run_id != run_id or canonical_bytes(receipt) != raw:
        raise IntegrityError("Decisions export differs from the selected run.")
    if (
        output.read(
            ArtifactIdentity(
                sha256=handoff_sha256,
                byte_length=len(raw),
                media_type="application/json",
                relative_path=f"objects/{handoff_sha256[:2]}/{handoff_sha256}",
            ),
            max_bytes=_RECEIPT_LIMIT,
        )
        != raw
    ):
        raise IntegrityError("Decisions export receipt differs from its object.")
    manifest = _read_portable_seal(output, receipt.source_manifest_sha256)
    _verify_managed_snapshot(output.root, receipt, manifest)
    return output.root, receipt
