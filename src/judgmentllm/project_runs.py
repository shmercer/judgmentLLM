"""Apply the private-project binding to existing CLI run services."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, TypeVar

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
from judgmentllm.persistence.namespace import sync_directory_path
from judgmentllm.project_storage import (
    ProjectLocation,
    ProjectStorageError,
    attach,
    claim_ordinary_store,
    confirm_catalog,
    conflicting,
    find_original,
    inventory,
    legacy_location,
    lookup,
    preparation_lock,
    private_binding,
    private_path,
    require_standalone_initialization,
    reserve,
    retire_original,
    select_catalog,
    supported,
    unavailable,
)

_Result = TypeVar("_Result", bound=StrictModel)
_DEFAULT_SLOT = "$default"
_ordinary_selection: ContextVar[tuple[Path, Path, str] | None] = ContextVar(
    "_ordinary_selection", default=None
)


def _copy_input(source: Path, target: Path) -> str:
    digest = hashlib.sha256()
    with source.open("rb") as stream, target.open("xb") as output:
        before = os.fstat(stream.fileno())
        while data := stream.read(1024 * 1024):
            digest.update(data)
            output.write(data)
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
    return digest.hexdigest()


def _stage(
    config: Path,
    destination: Path,
    controls: object,
    expected_config_sha256: str | None,
) -> str:
    config_path = config.resolve()
    content = config_path.read_bytes()
    if expected_config_sha256 is not None and (
        bytes_digest(content) != expected_config_sha256
    ):
        raise LifecycleError(
            "validation",
            "The supplied configuration does not match its preparation binding.",
        )

    def document(path: Path) -> object:
        if path == config_path:
            return parse_document(content.decode("utf-8"), config_path)
        return read_document(path)

    spec = _load_run_spec(config_path, document_reader=document)
    if not isinstance(spec, (RunSpecV3, RunSpecV4)):
        raise LifecycleError(
            "validation", "Private preparation requires a V3 or V4 run specification."
        )
    stored = spec.model_dump(mode="json", exclude_unset=True, exclude_none=True)
    files: dict[str, str] = {}
    for key in ("input", "pairs", "pair_presentations"):
        source = getattr(spec, key, None)
        if source is not None:
            name = key + source.path.suffix
            files[key] = _copy_input(source.path, destination / name)
            stored[key]["path"] = name
    if spec.prompt.file is not None:
        name = "template.txt"
        files["template"] = _copy_input(spec.prompt.file, destination / name)
        stored["prompt"]["file"] = name
    stored.pop("output_path", None)
    encoded = json.dumps(
        stored, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    with (destination / "config.json").open("x", encoding="utf-8") as stream:
        stream.write(encoded + "\n")
        stream.flush()
        sync_file(stream.fileno())
    payload = json.dumps([stored, files, controls], ensure_ascii=False, sort_keys=True)
    signature = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    with (destination / "commitment").open("x", encoding="ascii") as stream:
        stream.write(signature)
        stream.flush()
        sync_file(stream.fileno())
    sync_directory_path(destination)
    return signature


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
) -> ProjectLocation:
    with _locked_preparation(
        reserve(
            project, slot, reference=reference, owner=owner, existing_only=existing_only
        )
    ) as (location, sealed):
        if existing_only and sealed is None:
            raise ProjectStorageError(
                "project_preparation_incomplete",
                "This original has no verified preparation seal. Use its saved preparation to recover it.",
            )
        return location


@contextmanager
def private_preparation_store(store: Path, run_id: str | None) -> Generator[Path]:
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
def ordinary_preparation_store(store: Path, run_id: str | None) -> Generator[Path]:
    """Pin ordinary admission to the exact public store before local preparation."""
    with private_preparation_store(store, run_id) as selected:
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
                if sealed is None:
                    _require_project_runtime()
                yield sealed or Path(location.workspace) / "catalog", sealed is None
            return
    if not uses_project_storage(project, ordinary_eligible=True):
        with ordinary_preparation_store(project, slot) as store:
            yield store, False
        return
    _require_project_runtime()
    with _locked_preparation(reserve(project, slot)) as (location, sealed):
        yield sealed or Path(location.workspace) / "catalog", sealed is None


@contextmanager
def initialization_store(store: Path) -> Generator[Path]:
    with private_preparation_store(store, None) as catalog:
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
) -> Generator[tuple[ProjectLocation, Path, Path, bool]]:
    with _locked_preparation(reserve(project, slot)) as (location, sealed):
        workspace = Path(location.workspace)
        inputs = workspace / "sources"
        if sealed is not None and not inputs.is_dir():
            raise unavailable()
        workspace.mkdir(mode=0o700, exist_ok=True)
        with TemporaryDirectory(prefix=".inputs-", dir=workspace) as scratch:
            stage = Path(scratch)
            fingerprint = _stage(config, stage, controls, expected_config_sha256)
            if not inputs.exists():
                stage.rename(inputs)
                sync_directory_path(workspace)
            elif (inputs / "commitment").read_text(encoding="ascii") != fingerprint:
                raise ProjectStorageError(
                    "project_preparation_conflict",
                    "The saved run slot has different inputs or settings. Choose a new original run.",
                )
        yield (
            location,
            inputs / "config.json",
            sealed or workspace / "catalog",
            sealed is not None,
        )


def prepare(
    project: Path,
    run_id: str | None,
    config: Path,
    controls: object,
    *,
    build: Callable[[Path, Path, str], _Result],
    reopen: Callable[[Path, str], _Result],
    expected_config_sha256: str | None = None,
) -> _Result:
    _require_project_runtime()
    slot = run_id if run_id is not None else _DEFAULT_SLOT
    with _stage_original(project, slot, config, controls, expected_config_sha256) as (
        location,
        staged,
        catalog,
        sealed,
    ):
        identifier = run_id if run_id is not None else location.original
        if sealed:
            seal = location.seal
        elif directory_uses_authority(catalog):
            seal, _ = _verified_identity(catalog, identifier)
        else:
            seal = None
        if seal is None:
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
