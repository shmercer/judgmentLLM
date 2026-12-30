"""Apply the private-project binding to existing CLI run services."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Generator
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from errno import EXDEV
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, NamedTuple, TypeVar

from judgmentllm._lifecycle_store import status_repository
from judgmentllm.config import (
    RunSpecV3,
    RunSpecV4,
    _load_run_spec,  # pyright: ignore[reportPrivateUsage]
    parse_document,
    read_document,
)
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.models import StrictModel
from judgmentllm.persistence._authority_io import sync_file, verified_descriptor
from judgmentllm.persistence.authority import directory_uses_authority
from judgmentllm.persistence.authority_repository import AuthorityRepository
from judgmentllm.persistence.authority_runtime import (
    AuthorityRuntimeError,
    managed_runtime_candidate,
    require_authority_runtime,
)
from judgmentllm.persistence.hashing import bytes_digest
from judgmentllm.persistence.models import NotFoundError, PersistenceError
from judgmentllm.persistence.namespace import native_io_path, sync_directory_path
from judgmentllm.preparation.freezing import (
    FileGenerationWitnesses,
    PreparationError,
    chunks,
    hash_stream,
)
from judgmentllm.project_storage import (
    PreparationSelection,
    ProjectLocation,
    ProjectStorageError,
    attach,
    batch_preparation_conflict,
    batch_validation_scratch,
    claim_ordinary_store,
    confirm_catalog,
    conflicting,
    find_original,
    inventory,
    legacy_location,
    lookup,
    preparation_lock,
    preparation_selection,
    private_binding,
    private_path,
    reap_batch_validation_scratch,
    require_standalone_initialization,
    requires_batch_admission,
    reserve,
    retire_original,
    select_catalog,
    supported,
    unavailable,
    verify_private_original_path,
)

_Result = TypeVar("_Result", bound=StrictModel)
_DEFAULT_SLOT = "$default"
_MAX_ADMITTED_RUN_ID_BYTES = 1024
_ordinary_selection: ContextVar[tuple[Path, Path, str] | None] = ContextVar(
    "_ordinary_selection", default=None
)
_admitted_batch_store: ContextVar[Path | None] = ContextVar(
    "_admitted_batch_store", default=None
)


class ClientBatchReservation(ProjectLocation):
    admitted_run_id: str


class _StagingInputs:
    def __init__(self) -> None:
        self.files = FileGenerationWitnesses()
        self.paths: list[tuple[Path, Path]] = []

    def record_path(self, path: Path, resolved: Path) -> None:
        self.paths.append((path, resolved))

    def require_unchanged(self) -> None:
        try:
            if any(path.resolve() != resolved for path, resolved in self.paths):
                raise PreparationError("an authored path changed during preparation")
            self.files.require_unchanged()
        except (OSError, RuntimeError) as exc:
            raise LifecycleError(
                "validation", "An authored input changed during preparation."
            ) from exc


class _StagedSources(NamedTuple):
    commitment: str
    files: dict[str, tuple[str, int]]

    def verify_files(self, directory: Path) -> None:
        try:
            if directory.resolve(strict=True) != directory:
                raise unavailable()
            witness = FileGenerationWitnesses()
            for name, expected in self.files.items():
                with witness.open(directory / name, expected[1]) as stream:
                    if hash_stream(stream) != expected:
                        raise unavailable()
            witness.require_unchanged()
        except (OSError, PersistenceError) as exc:
            raise unavailable() from exc


def _copy_input(
    source: Path, target: Path, witness: _StagingInputs | None = None
) -> tuple[str, int]:
    digest = hashlib.sha256()
    length = 0
    expected = source.stat().st_size if witness is not None else None
    with (
        (
            source.open("rb")
            if witness is None or expected is None
            else witness.files.open(source, expected)
        ) as stream,
        target.open("xb") as output,
    ):
        before = os.fstat(stream.fileno())
        for data in chunks(stream):
            length += len(data)
            if expected is not None and length > expected:
                raise PreparationError("an authored input grew during staging")
            digest.update(data)
            output.write(data)
        if witness is None:
            after = os.fstat(stream.fileno())
            if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
                after.st_size,
                after.st_mtime_ns,
                after.st_ctime_ns,
            ) or not os.path.samestat(after, source.stat()):
                raise LifecycleError(
                    "validation", "An authored input changed during staging."
                )
        output.flush()
        sync_file(output.fileno())
    return digest.hexdigest(), length


def _stage(
    config: Path,
    destination: Path,
    controls: object,
    expected_config_sha256: str | None,
    witness: _StagingInputs | None = None,
    *,
    expected_config_origin: Path | None = None,
    bind_documents: bool = False,
) -> _StagedSources:
    config_path = config.resolve()
    if expected_config_origin is not None and config_path != expected_config_origin:
        raise LifecycleError(
            "validation", "The configuration location changed during preparation."
        )

    def read_bytes(path: Path) -> bytes:
        if witness is None:
            return path.read_bytes()
        expected = path.stat().st_size
        with witness.files.open(path, expected) as stream:
            content = stream.read(expected + 1)
            if len(content) != expected:
                raise PreparationError("an authored document changed during staging")
            return content

    if witness is not None:
        witness.record_path(config.absolute(), config_path)
    content = read_bytes(config_path)
    if expected_config_sha256 is not None and (
        bytes_digest(content) != expected_config_sha256
    ):
        raise LifecycleError(
            "validation",
            "The supplied configuration does not match its preparation binding.",
        )

    document_digests: list[str] = []

    def document(path: Path) -> object:
        if path == config_path:
            return parse_document(content.decode("utf-8"), config_path)
        if witness is not None:
            raw = read_bytes(path)
            if bind_documents:
                document_digests.append(bytes_digest(raw))
            return parse_document(raw.decode("utf-8"), path)
        return read_document(path)

    spec = _load_run_spec(
        config_path,
        document_reader=document,
        observe_path=witness.record_path if witness is not None else None,
    )
    if not isinstance(spec, (RunSpecV3, RunSpecV4)):
        raise LifecycleError(
            "validation", "Private preparation requires a V3 or V4 run specification."
        )
    stored = spec.model_dump(mode="json", exclude_unset=True, exclude_none=True)
    files: dict[str, str] = {}
    frozen: dict[str, tuple[str, int]] = {}
    for key in ("input", "pairs", "pair_presentations"):
        source = getattr(spec, key, None)
        if source is not None:
            name = key + source.path.suffix
            frozen[name] = _copy_input(source.path, destination / name, witness)
            files[key] = frozen[name][0]
            stored[key]["path"] = name
    if spec.prompt.file is not None:
        name = "template.txt"
        frozen[name] = _copy_input(spec.prompt.file, destination / name, witness)
        files["template"] = frozen[name][0]
        stored["prompt"]["file"] = name
    stored.pop("output_path", None)
    encoded = json.dumps(
        stored, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    with (destination / "config.json").open("x", encoding="utf-8") as stream:
        stream.write(encoded + "\n")
        stream.flush()
        sync_file(stream.fileno())
    config_bytes = (encoded + os.linesep).encode("utf-8")
    frozen["config.json"] = bytes_digest(config_bytes), len(config_bytes)
    binding = [stored, files, controls]
    if bind_documents:
        binding.append(document_digests)
    payload = json.dumps(binding, ensure_ascii=False, sort_keys=True)
    signature = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    with (destination / "commitment").open("x", encoding="ascii") as stream:
        stream.write(signature)
        stream.flush()
        sync_file(stream.fileno())
    sync_directory_path(destination)
    return _StagedSources(signature, frozen)


def _verified_identity(catalog: Path, run_id: str) -> tuple[str | None, str]:
    with status_repository(catalog) as repo:
        if not isinstance(repo, AuthorityRepository):
            raise unavailable()
        try:
            row = repo.get_run(run_id)
        except NotFoundError:
            return None, bytes_digest(repo.original_generation)
        return row.manifest_sha256, bytes_digest(repo.original_generation)


def _confirm_client_receipt(location: ProjectLocation, catalog: Path) -> None:
    workspace = Path(location.workspace)
    if location.owner == "rubric":
        expected = (workspace / "run-handle.json",)
    elif location.owner == "pairwise":
        candidates = (
            (workspace / "pairwise-batch.json",),
            (
                Path(str(workspace) + ".live.json"),
                Path(str(workspace) + ".live.json.seal.json"),
            ),
            (Path(str(workspace) + ".decisions.json"),),
        )
        expected = next(
            (paths for paths in candidates if all(p.is_file() for p in paths)), ()
        )
        if not expected:
            raise ProjectStorageError(
                "project_receipt_pending",
                "Finish saving the original R preparation before publishing its project reference.",
                retryable=True,
            )
    else:
        return
    try:
        for receipt in expected:
            with verified_descriptor(receipt) as descriptor:
                sync_file(descriptor)
            sync_directory_path(receipt.parent)
    except OSError as exc:
        raise ProjectStorageError(
            "project_receipt_pending",
            "The private R preparation receipt is not durable. Reopen the same saved run.",
            retryable=True,
        ) from exc
    if not catalog.is_relative_to(workspace):
        raise conflicting()


def publish_sealed(
    project: Path, slot: str, catalog: Path, run_id: str
) -> ProjectLocation:
    located = lookup(project, slot)
    if located is None or not catalog.is_relative_to(Path(located.workspace)):
        raise conflicting()
    seal, generation = _verified_identity(catalog, run_id)
    if seal is None:
        raise ProjectStorageError(
            "project_preparation_incomplete",
            "The original preparation has no verified seal. Check the saved run before trying again.",
        )
    _confirm_client_receipt(located, catalog)
    return confirm_catalog(project, slot, catalog, run_id, seal, generation)


def resolve(project: Path, run_id: str) -> Path:
    canonical = project.resolve()
    if private_path(canonical) and project.absolute() != canonical:
        raise conflicting()
    if legacy_location(canonical):
        return project
    found = select_catalog(project, run_id)
    if found is None:
        default = (
            lookup(project, _DEFAULT_SLOT)
            if not private_path(project.absolute())
            else None
        )
        if default is None or default.run_id != run_id:
            if (canonical / ".judgmentllm-project-v1").exists():
                raise unavailable()
            return project
        found = select_catalog(project, _DEFAULT_SLOT)
        if found is None:
            raise unavailable()
    binding, catalog = found
    if binding.catalog_run != run_id:
        raise conflicting()
    actual = _verified_identity(catalog, run_id)
    if actual != (binding.seal, binding.catalog_generation):
        raise unavailable()
    return catalog


@contextmanager
def store_operation(project: Path, run_id: str | None = None) -> Generator[Path]:
    if run_id is not None:
        with pinned_operation(project, run_id, sends=False) as catalog:
            yield catalog
        return
    if private_path(project.absolute()) or legacy_location(project):
        yield project
        return
    rows = [row for row in inventory(project) if row.project == str(project.resolve())]
    if not rows:
        if (project / ".judgmentllm-project-v1").exists():
            raise unavailable()
        yield project
        return
    if len(rows) != 1 or rows[0].run_id is None:
        raise ProjectStorageError(
            "project_run_selection_required",
            "This project contains multiple or unsealed runs. Use the local saved-run list to select an original.",
        )
    with pinned_operation(project, rows[0].run_id, sends=False) as catalog:
        yield catalog


def saved_directory_run(directory: Path, store: Path | None) -> tuple[Path, str] | None:
    resolved = directory.resolve()
    if private_path(resolved) and directory != resolved:
        raise conflicting()
    directory = resolved
    if directory.parent.name != "runs":
        return None
    catalog = directory.parent.parent
    original = private_binding(catalog)
    if original is None or original[1].catalog_run is None:
        return None
    identifier = original[1].catalog_run
    if store is not None and resolve(store, identifier).resolve() != catalog:
        raise LifecycleError("validation", "run directory and store disagree")
    with status_repository(catalog) as repository:
        if repository.run_directory(identifier) != directory:
            raise conflicting()
    return catalog, identifier


def uses_project_storage(project: Path, *, ordinary_eligible: bool = False) -> bool:
    root = project.resolve()
    if private_path(root) and project.absolute() != root:
        raise conflicting()
    if not supported() or private_path(root):
        return False
    if legacy_location(root):
        return False
    return not ordinary_eligible or managed_runtime_candidate()


def _require_project_runtime() -> None:
    try:
        require_authority_runtime()
    except AuthorityRuntimeError as error:
        raise LifecycleError("unsupported_capability", str(error)) from None


def _sealed_preparation_catalog(
    original: str, run_id: str | None, seal: str | None
) -> Path | None:
    if seal is None:
        return None
    try:
        _, binding, catalog = find_original(original)
        if run_id is not None and (
            binding.catalog_run == run_id
            and binding.seal == seal
            and _verified_identity(catalog, run_id)
            == (seal, binding.catalog_generation)
        ):
            return catalog
    except (OSError, PersistenceError):
        pass
    raise unavailable()


@contextmanager
def _locked_preparation(
    location: ProjectLocation,
) -> Generator[tuple[ProjectLocation, Path | None]]:
    with preparation_lock(location):
        current = lookup(Path(location.project), location.slot)
        if current is None or current.original != location.original:
            raise unavailable()
        yield (
            current,
            _sealed_preparation_catalog(current.original, current.run_id, current.seal),
        )


def reserve_preparation(
    project: Path,
    slot: str,
    *,
    reference: Path | None,
    owner: Literal["cli", "rubric", "pairwise"],
    existing_only: bool = False,
    expected_original: str | None = None,
) -> ProjectLocation:
    selection = None
    if expected_original is not None:
        selection = preparation_selection(project, slot)
        if selection.original != expected_original:
            raise conflicting()
    with _locked_preparation(
        reserve(
            project,
            slot,
            reference=reference,
            owner=owner,
            existing_only=existing_only,
            selection=selection,
            allow_batch_original=existing_only or expected_original is not None,
        )
    ) as (location, sealed):
        if existing_only and sealed is None:
            raise ProjectStorageError(
                "project_preparation_incomplete",
                "This original has no verified preparation seal. Use its saved preparation to recover it.",
            )
        if expected_original is not None and location.owner != "cli":
            admission = Path(location.workspace).parent / "batch-admission"
            if requires_batch_admission(location.original) or os.path.lexists(
                admission
            ):
                return _client_batch_location(location, admission)
        return location


@contextmanager
def private_preparation_store(
    store: Path, run_id: str | None, *, allow_batch_original: bool = False
) -> Generator[Path]:
    """Guard an already reserved private address used by the R clients."""
    resolved = store.resolve()
    if resolved != store.absolute() and (
        private_path(resolved) or private_path(store.absolute())
    ):
        raise conflicting()
    registered = private_binding(store)
    if registered is None:
        yield store
        return
    slot, original = registered
    with preparation_lock(slot):
        current = private_binding(store)
        if current is None or current[1].identifier != original.identifier:
            raise unavailable()
        binding = current[1]
        if not allow_batch_original and requires_batch_admission(binding.identifier):
            raise batch_preparation_conflict()
        catalog = _sealed_preparation_catalog(
            binding.identifier, binding.catalog_run, binding.seal
        )
        if catalog is not None and (
            catalog != store.absolute()
            or (run_id is not None and run_id != binding.catalog_run)
        ):
            raise conflicting()
        yield store


@contextmanager
def ordinary_preparation_store(
    store: Path, run_id: str | None, *, batch: bool = False
) -> Generator[Path]:
    """Pin ordinary admission to the exact public store before local preparation."""
    with private_preparation_store(
        store, run_id, allow_batch_original=batch
    ) as selected:
        root = selected.resolve()
        if private_path(root):
            yield selected
            return
        require_standalone_initialization(root)
        token = _ordinary_selection.set((selected, root, run_id or _DEFAULT_SLOT))
        try:
            yield selected
        finally:
            _ordinary_selection.reset(token)


def admit_ordinary_registry(root: Path) -> None:
    """Claim the selected store when the historical writer first opens it."""
    selection = _ordinary_selection.get()
    if selection is None:
        if private_path(root) or (root / "registry.sqlite3").is_file():
            return
        require_standalone_initialization(root)
        root.parent.mkdir(parents=True, exist_ok=True)
        requested, expected, slot = root, root, _DEFAULT_SLOT
    else:
        requested, expected, slot = selection
    if root != expected or requested.resolve() != expected:
        raise conflicting()
    if claim_ordinary_store(requested, slot) != root:
        raise conflicting()


@contextmanager
def preparation_identity_store(
    project: Path, slot: str
) -> Generator[tuple[Path, bool]]:
    """Select the original catalog before issuing a pre-prepare identity."""
    if not private_path(project.resolve()) and not legacy_location(project.resolve()):
        existing = lookup(project, slot)
        if existing is not None:
            with _locked_preparation(existing) as (location, sealed):
                if requires_batch_admission(location.original):
                    raise batch_preparation_conflict()
                if sealed is None:
                    _require_project_runtime()
                yield sealed or Path(location.workspace) / "catalog", sealed is None
            return
    if not uses_project_storage(project, ordinary_eligible=True):
        with ordinary_preparation_store(project, slot) as store:
            yield store, False
        return
    _require_project_runtime()
    with _locked_preparation(reserve(project, slot, allow_batch_original=False)) as (
        location,
        sealed,
    ):
        yield sealed or Path(location.workspace) / "catalog", sealed is None


@contextmanager
def initialization_store(store: Path) -> Generator[Path]:
    with private_preparation_store(store, None, allow_batch_original=True) as catalog:
        if not private_path(catalog.absolute()):
            require_standalone_initialization(catalog)
        yield catalog


def require_public_launch(store: Path, run_id: str | None) -> None:
    """A new execution must use the public address, or explicit saved-run start."""
    if private_path(store.resolve()) or private_path(store.absolute()):
        with private_preparation_store(store, run_id):
            raise ProjectStorageError(
                "project_run_selection_required",
                "Run from the project reference, or start or resume the saved original.",
            )


@contextmanager
def _stage_original(
    project: Path,
    slot: str,
    config: Path,
    controls: object,
    expected_config_sha256: str | None,
    *,
    selection: PreparationSelection | None,
    stage_fresh: Callable[[Path], None] | None,
    expected_sources: _StagedSources | None,
    expected_config_origin: Path | None,
    batch: bool,
) -> Generator[tuple[ProjectLocation, Path, Path, bool, _StagedSources]]:
    with _locked_preparation(
        reserve(
            project,
            slot,
            selection=selection,
            stage_fresh=stage_fresh,
            allow_batch_original=batch,
        )
    ) as (location, sealed):
        workspace = Path(location.workspace)
        inputs = workspace / "sources"
        if (
            sealed is not None
            or expected_sources is not None
            or requires_batch_admission(location.original)
        ) and not inputs.is_dir():
            raise unavailable()
        workspace.mkdir(mode=0o700, exist_ok=True)
        if expected_sources is None:
            with TemporaryDirectory(prefix=".inputs-", dir=workspace) as scratch:
                stage = Path(scratch)
                expected_sources = _stage(
                    config,
                    stage,
                    controls,
                    expected_config_sha256,
                    expected_config_origin=expected_config_origin,
                )
                if not inputs.exists():
                    stage.rename(inputs)
                    sync_directory_path(workspace)
        try:
            commitment = (inputs / "commitment").read_text(encoding="ascii")
        except (OSError, UnicodeError) as exc:
            raise unavailable() from exc
        if commitment != expected_sources.commitment:
            raise ProjectStorageError(
                "project_preparation_conflict",
                "The saved run slot has different inputs or settings. Choose a new original run.",
            )
        yield (
            location,
            inputs / "config.json",
            sealed or workspace / "catalog",
            sealed is not None,
            expected_sources,
        )


def _stage_validated_inputs(
    pending: Path,
    stage: Path,
    expected_sources: _StagedSources,
    *,
    client_run_id: str | None = None,
) -> None:
    inputs = pending / (
        "batch-admission" if client_run_id is not None else "workspace/sources"
    )
    if client_run_id is None:
        inputs.parent.mkdir(mode=0o700)
    try:
        stage.rename(inputs)
    except OSError as exc:
        if exc.errno != EXDEV:
            raise
        inputs.mkdir(mode=0o700)
        for name in (*expected_sources.files, "commitment"):
            _copy_input(stage / name, inputs / name)
        expected_sources.verify_files(inputs)
        if (inputs / "commitment").read_text(
            encoding="ascii"
        ) != expected_sources.commitment:
            raise unavailable() from exc
        sync_directory_path(inputs)
    else:
        sync_directory_path(stage.parent)
    if client_run_id is None:
        sync_directory_path(inputs.parent)
    else:
        with (inputs / "run-id").open("x", encoding="utf-8") as receipt:
            receipt.write(client_run_id)
            receipt.flush()
            sync_file(receipt.fileno())
        sync_directory_path(inputs)
    sync_directory_path(pending)
    sync_directory_path(pending.parent)


@contextmanager
def _validated_batch_sources(
    config: Path,
    controls: object,
    expected_config_sha256: str,
    origin: Path,
    validate: Callable[[Path, Path, str], None],
    identifier: str,
    expected_pairs: str | None = None,
    *,
    bind_documents: bool = False,
) -> Generator[tuple[_StagedSources, Callable[[Path, str | None], None]]]:
    with batch_validation_scratch() as scratch:
        stage = scratch / "sources"
        stage.mkdir(mode=0o700)
        authored = _StagingInputs()
        frozen = _StagingInputs()
        try:
            sources = _stage(
                config,
                stage,
                controls,
                expected_config_sha256,
                authored,
                expected_config_origin=origin,
                bind_documents=bind_documents,
            )
            for path in stage.iterdir():
                frozen.files.record(path)
        except PreparationError as exc:
            raise LifecycleError(
                "validation", "An authored input changed during preparation."
            ) from exc
        if expected_pairs is not None and not any(
            name.startswith("pairs.") and digest == expected_pairs
            for name, (digest, _) in sources.files.items()
        ):
            raise LifecycleError(
                "validation",
                "The authored pairs differ from the selected schedule. This preparation created no run.",
            )
        # Use extended NTFS paths for temporary-tree creation and cleanup.
        # Validation still sees the ordinary, canonical authority path.
        with TemporaryDirectory(dir=native_io_path(scratch)) as validation:
            try:
                validate(
                    stage / "config.json", scratch / Path(validation).name, identifier
                )
            except LifecycleError as exc:
                raise LifecycleError(
                    exc.category,
                    f"{exc.message} This preparation created no run.",
                    retryable=exc.retryable,
                    reason=exc.reason,
                    storage_failure=exc.storage_failure,
                ) from None
        authored.require_unchanged()

        def save(pending: Path, client_run_id: str | None) -> None:
            authored.require_unchanged()
            frozen.require_unchanged()
            if client_run_id is not None:
                _stage_validated_inputs(
                    pending, stage, sources, client_run_id=client_run_id
                )
            else:
                _stage_validated_inputs(pending, stage, sources)
            authored.require_unchanged()

        yield sources, save


def reserve_validated_batch(
    project: Path,
    owner: Literal["rubric", "pairwise"],
    token: str,
    run_id: str,
    config: Path,
    controls: object,
    expected_config_sha256: str,
    origin: Path,
    validate: Callable[[Path, Path, str], None],
    expected_pairs: str | None = None,
) -> ProjectLocation:
    _require_project_runtime()
    if not 1 <= len(run_id.encode("utf-8")) <= _MAX_ADMITTED_RUN_ID_BYTES:
        raise LifecycleError(
            "validation", "The Batch run identifier is too long or empty."
        )
    reap_batch_validation_scratch()
    selection = preparation_selection(project, owner)
    if selection.original is not None or selection.token() != token:
        raise ProjectStorageError(
            "project_preparation_conflict",
            "The project changed during preparation. Inspect the saved original before continuing.",
        )
    with _validated_batch_sources(
        config,
        controls,
        expected_config_sha256,
        origin,
        validate,
        run_id,
        expected_pairs,
        bind_documents=True,
    ) as (_, save):
        location = reserve(
            project,
            owner,
            owner=owner,
            selection=selection,
            stage_fresh=lambda pending: save(pending, run_id),
        )
        return _client_batch_location(
            location, Path(location.workspace).parent / "batch-admission"
        )


def _client_batch_location(
    location: ProjectLocation, admission: Path
) -> ClientBatchReservation:
    return ClientBatchReservation(
        **location.model_dump(), admitted_run_id=_admitted_run_id(admission)
    )


def _admitted_run_id(admission: Path) -> str:
    try:
        verify_private_original_path(admission)
        path = admission / "run-id"
        with verified_descriptor(path) as fd:
            value = os.read(fd, _MAX_ADMITTED_RUN_ID_BYTES + 1)
        if not value or len(value) > _MAX_ADMITTED_RUN_ID_BYTES:
            raise unavailable()
        return value.decode("utf-8")
    except (OSError, UnicodeError, PersistenceError) as exc:
        raise unavailable() from exc


@contextmanager
def verified_client_batch(
    store: Path,
    run_id: str | None,
    config: Path,
    controls: object,
    expected_config_sha256: str,
    origin: Path,
) -> Generator[Callable[[], None] | None]:
    registered = private_binding(store)
    admission = registered[0] / "batch-admission" if registered is not None else None
    if admission is None or not os.path.lexists(admission):
        if registered is not None and requires_batch_admission(
            registered[1].identifier
        ):
            raise unavailable()
        yield None
        return
    if _admitted_run_id(admission) != run_id:
        raise ProjectStorageError(
            "project_preparation_conflict",
            "Use the original run identifier recorded in this Batch reservation.",
        )
    reap_batch_validation_scratch()
    with batch_validation_scratch() as root:
        witness = _StagingInputs()
        try:
            sources = _stage(
                config,
                root,
                controls,
                expected_config_sha256,
                witness,
                expected_config_origin=origin,
                bind_documents=True,
            )
            if (admission / "commitment").read_text(
                encoding="ascii"
            ) != sources.commitment:
                raise ProjectStorageError(
                    "project_preparation_conflict",
                    "Inputs or settings differ from the saved reservation. Inspect the original.",
                )
            sources.verify_files(admission)
        except (OSError, PreparationError) as exc:
            raise unavailable() from exc
        witness.require_unchanged()
        with _use_admitted_batch_store(store):
            yield witness.require_unchanged


@contextmanager
def _use_admitted_batch_store(store: Path) -> Generator[None]:
    token = _admitted_batch_store.set(store.absolute())
    try:
        yield
    finally:
        _admitted_batch_store.reset(token)


def require_verified_batch_store(store: Path) -> None:
    registered = private_binding(store.resolve())
    if (
        registered is not None
        and requires_batch_admission(registered[1].identifier)
        and _admitted_batch_store.get() != store.absolute()
    ):
        raise batch_preparation_conflict()


def reject_other_preparation_for_batch(store: Path) -> None:
    registered = private_binding(store)
    if registered is not None and requires_batch_admission(registered[1].identifier):
        raise batch_preparation_conflict()


def prepare(
    project: Path,
    run_id: str | None,
    config: Path,
    controls: object,
    *,
    build: Callable[[Path, Path, str], _Result],
    reopen: Callable[[Path, str], _Result],
    expected_config_sha256: str | None = None,
    expected_config_origin: Path | None = None,
    validate_fresh: Callable[[Path, Path, str], None] | None = None,
) -> _Result:
    _require_project_runtime()
    slot = run_id if run_id is not None else _DEFAULT_SLOT
    with ExitStack() as scope:
        selection = None
        expected_sources = None
        stage_fresh: Callable[[Path], None] | None = None
        if validate_fresh is not None:
            reap_batch_validation_scratch()
            selection = preparation_selection(project, slot)
            if selection.original is None:
                assert expected_config_sha256 is not None
                assert expected_config_origin is not None
                expected_sources, save = scope.enter_context(
                    _validated_batch_sources(
                        config,
                        controls,
                        expected_config_sha256,
                        expected_config_origin,
                        validate_fresh,
                        run_id if run_id is not None else "0" * 32,
                    )
                )

                def save_cli(pending: Path) -> None:
                    save(pending, None)

                stage_fresh = save_cli
        location, staged, catalog, sealed, prepared_sources = scope.enter_context(
            _stage_original(
                project,
                slot,
                config,
                controls,
                expected_config_sha256,
                selection=selection,
                stage_fresh=stage_fresh,
                expected_sources=expected_sources,
                expected_config_origin=expected_config_origin,
                batch=validate_fresh is not None,
            )
        )
        identifier = run_id if run_id is not None else location.original
        if sealed:
            seal = location.seal
        elif directory_uses_authority(catalog):
            seal, _ = _verified_identity(catalog, identifier)
        else:
            seal = None
        if seal is None:
            if validate_fresh is not None:
                prepared_sources.verify_files(staged.parent)
                with _use_admitted_batch_store(catalog):
                    result = build(staged, catalog, identifier)
            else:
                result = build(staged, catalog, identifier)
        else:
            result = reopen(catalog, identifier)
        publish_sealed(project, slot, catalog, identifier)
        return result


def attach_original(
    original: str, project: Path, slot: str, reference: Path | None = None
) -> ProjectLocation:
    _, binding, catalog = find_original(original)
    if binding.catalog_run is None or binding.seal is None:
        raise unavailable()
    if _verified_identity(catalog, binding.catalog_run) != (
        binding.seal,
        binding.catalog_generation,
    ):
        raise unavailable()
    if binding.owner != "cli":
        if slot not in {binding.slot, binding.catalog_run}:
            raise conflicting()
        slot = binding.slot
        if reference is None and binding.reference is not None:
            for suffix in (".live.json", ".decisions.json"):
                if binding.reference.endswith(suffix):
                    reference = Path(str(project) + suffix)
                    break
    return attach(
        original, project, slot, expected_seal=binding.seal, reference=reference
    )


@contextmanager
def pinned_operation(project: Path, run_id: str, *, sends: bool) -> Generator[Path]:
    target = resolve(project, run_id)
    registered = private_binding(target)
    if registered is None:
        yield target
        return
    slot_path, _ = registered
    with preparation_lock(slot_path, shared=True):
        pinned = private_binding(target)
        if pinned is None:
            raise unavailable()
        _, original = pinned
        if sends and not original.published:
            raise unavailable()
        if original.seal is not None:
            _, _, catalog = find_original(original.identifier)
            if target.resolve() != catalog or original.catalog_run != run_id:
                raise conflicting()
            if _verified_identity(catalog, run_id) != (
                original.seal,
                original.catalog_generation,
            ):
                raise unavailable()
        yield target


def delete_original(identifier: str, expected_seal: str) -> ProjectLocation:
    from judgmentllm.lifecycle import get_run

    location, binding, catalog = find_original(identifier, retired=True)
    if binding.catalog_run is None or binding.seal != expected_seal:
        raise unavailable()
    with preparation_lock(location):
        if binding.retired:
            retire_original(identifier, expected_seal=expected_seal)
            return location
        if _verified_identity(catalog, binding.catalog_run) != (
            binding.seal,
            binding.catalog_generation,
        ):
            raise unavailable()
        status = get_run(binding.catalog_run, store=catalog)
        if (
            status.executor_active
            or status.recovery_required
            or status.unresolved_submissions
        ):
            raise ProjectStorageError(
                "project_recovery_pending",
                "Resolve this original's active or uncertain operations before deleting its evidence.",
            )
        retire_original(identifier, expected_seal=expected_seal)
    return location.model_copy(update={"state": "retired"})
