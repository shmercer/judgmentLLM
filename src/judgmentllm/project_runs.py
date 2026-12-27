"""Apply the private-project binding to existing CLI run services."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypeVar

from judgmentllm._lifecycle_store import status_repository
from judgmentllm.config import RunSpecV3, RunSpecV4, load_run_spec
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.models import StrictModel
from judgmentllm.persistence._authority_io import sync_file
from judgmentllm.persistence.authority import directory_uses_authority
from judgmentllm.persistence.authority_repository import AuthorityRepository
from judgmentllm.persistence.hashing import bytes_digest
from judgmentllm.persistence.models import NotFoundError
from judgmentllm.persistence.namespace import sync_directory_path
from judgmentllm.project_storage import (
    ProjectLocation,
    ProjectStorageError,
    attach,
    confirm_catalog,
    conflicting,
    find_original,
    inventory,
    lookup,
    preparation_lock,
    private_binding,
    private_path,
    reserve,
    retire_original,
    select_catalog,
    supported,
    unavailable,
)

_Result = TypeVar("_Result", bound=StrictModel)
_DEFAULT_SLOT = "$default"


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


def _stage(config: Path, destination: Path, controls: object) -> str:
    spec = load_run_spec(config)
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
    return confirm_catalog(project, slot, catalog, run_id, seal, generation)


def resolve(project: Path, run_id: str) -> Path:
    canonical = project.resolve()
    if private_path(canonical) and project.absolute() != canonical:
        raise conflicting()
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
def store_operation(project: Path) -> Generator[Path]:
    if private_path(project.absolute()) or directory_uses_authority(project):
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


def uses_project_storage(project: Path) -> bool:
    root = project.resolve()
    if private_path(root) and project.absolute() != root:
        raise conflicting()
    if not supported() or private_path(root):
        return False
    if os.path.lexists(root / ".judgmentllm-project-v1"):
        return True
    return (
        not directory_uses_authority(root) and not (root / "registry.sqlite3").is_file()
    )


@contextmanager
def _stage_original(
    project: Path,
    slot: str,
    config: Path,
    controls: object,
) -> Generator[tuple[ProjectLocation, Path, Path]]:
    location = reserve(project, slot)
    with preparation_lock(location):
        workspace = Path(location.workspace)
        workspace.mkdir(mode=0o700, exist_ok=True)
        inputs = workspace / "sources"
        with TemporaryDirectory(prefix=".inputs-", dir=workspace) as scratch:
            stage = Path(scratch)
            fingerprint = _stage(config, stage, controls)
            if not inputs.exists():
                stage.rename(inputs)
                sync_directory_path(workspace)
            elif (inputs / "commitment").read_text(encoding="ascii") != fingerprint:
                raise ProjectStorageError(
                    "project_preparation_conflict",
                    "The saved run slot has different inputs or settings. Choose a new original run.",
                )
        yield location, inputs / "config.json", workspace / "catalog"


def prepare(
    project: Path,
    run_id: str | None,
    config: Path,
    controls: object,
    *,
    build: Callable[[Path, Path, str], _Result],
    reopen: Callable[[Path, str], _Result],
) -> _Result:
    slot = run_id if run_id is not None else _DEFAULT_SLOT
    with _stage_original(project, slot, config, controls) as (
        location,
        staged,
        catalog,
    ):
        identifier = run_id if run_id is not None else location.original
        if directory_uses_authority(catalog):
            seal, _ = _verified_identity(catalog, identifier)
        else:
            seal = None
        if seal is None:
            result = build(staged, catalog, identifier)
        else:
            result = reopen(catalog, identifier)
        publish_sealed(project, slot, catalog, identifier)
        return result


def attach_original(original: str, project: Path, slot: str) -> ProjectLocation:
    _, binding, catalog = find_original(original)
    if binding.catalog_run is None or binding.seal is None:
        raise unavailable()
    if _verified_identity(catalog, binding.catalog_run) != (
        binding.seal,
        binding.catalog_generation,
    ):
        raise unavailable()
    return attach(original, project, slot, expected_seal=binding.seal)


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

    location, binding, catalog = find_original(identifier)
    if binding.catalog_run is None or binding.seal != expected_seal:
        raise unavailable()
    with preparation_lock(location):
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
