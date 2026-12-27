"""Private run bindings and recoverable publication of opaque project references."""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
import sys
import uuid
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Literal, TypeVar

from pydantic import ValidationError

from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.models import StrictModel
from judgmentllm.persistence._authority_io import (
    catalog_lock,
    qualify_volume,
    sync_file,
    verified_descriptor,
    verify_trusted_directory,
)
from judgmentllm.persistence.models import PersistenceError
from judgmentllm.persistence.namespace import sync_directory_path

PROJECT_PROTOCOL = "private-project-storage-v1"
PROJECT_MARKER = ".judgmentllm-project-v1"
_PROJECT_MARKER_PREFIX = ".judgmentllm-project-"
_LEGACY_MARKER = "authority-v1.json"
_LEGACY_DATABASE = "registry.sqlite3"
_RECORD_LIMIT = 32_768
_T = TypeVar("_T", bound=StrictModel)


class ProjectStorageError(LifecycleError):
    """Content-free storage errors intended for normal CLI and R conditions."""

    def __init__(self, code: str, message: str, *, retryable: bool = False) -> None:
        super().__init__("execution", message, retryable=retryable)
        self.project_code = code


class Profile(StrictModel):
    version: Literal[1] = 1
    generation: str
    root: str
    root_identity: tuple[int, int]
    slots_identity: tuple[int, int]


class Provision(StrictModel):
    version: Literal[1] = 1
    generation: str


class Alias(StrictModel):
    version: Literal[1] = 1
    project: str


class Binding(StrictModel):
    version: Literal[1] = 1
    profile: str
    slot: str
    project: str
    owner: Literal["cli", "rubric", "pairwise"] = "cli"
    reference: str | None = None
    identifier: str
    catalog_run: str | None = None
    catalog_location: str | None = None
    original_slot: str | None = None
    catalog_generation: str | None = None
    seal: str | None = None
    directory: tuple[int, int] | None = None
    published: bool = False
    retired: bool = False


class Locator(StrictModel):
    version: Literal[1] = 1
    reference: str


class ProjectLocation(StrictModel):
    project_storage_version: Literal[1] = 1
    project: str
    slot: str
    original: str
    workspace: str
    reference: str | None = None
    state: Literal["reserved", "sealed", "published", "missing_reference", "retired"]
    run_id: str | None = None
    seal: str | None = None


def supported() -> bool:
    # Enable the new publisher on Linux. Other platforms retain their existing
    # direct-store layout until native project publication is qualified.
    return (
        sys.platform == "linux" and {os.open, os.link, os.mkdir} <= os.supports_dir_fd
    )


def unavailable() -> ProjectStorageError:
    return ProjectStorageError(
        "project_authority_unavailable",
        "The saved private run storage is unavailable. Reopen the original when its storage is available.",
        retryable=True,
    )


def conflicting() -> ProjectStorageError:
    return ProjectStorageError(
        "project_binding_conflict",
        "This run location conflicts with a saved original. Open that original to verify or repair its reference.",
    )


def _identity(info: os.stat_result) -> tuple[int, int]:
    return info.st_dev, info.st_ino


def _bytes(record: StrictModel) -> bytes:
    return record.model_dump_json().encode("utf-8") + b"\n"


def _read(directory: int, name: str, record: type[_T]) -> _T:
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    with os.fdopen(fd, "rb") as source:
        info = os.fstat(source.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > _RECORD_LIMIT:
            raise ValueError("Invalid storage record")
        return record.model_validate_json(source.read(_RECORD_LIMIT + 1))


@contextmanager
def _directory(path: Path) -> Generator[int]:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        yield fd
    finally:
        os.close(fd)


def _write(directory: int, name: str, data: bytes, *, replace: bool = False) -> None:
    temporary = ".stage-" + uuid.uuid4().hex
    fd = os.open(
        temporary,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
        0o600,
        dir_fd=directory,
    )
    try:
        with os.fdopen(fd, "wb") as output:
            output.write(data)
            output.flush()
            sync_file(output.fileno())
        if replace:
            os.replace(temporary, name, src_dir_fd=directory, dst_dir_fd=directory)
        else:
            os.link(
                temporary,
                name,
                src_dir_fd=directory,
                dst_dir_fd=directory,
                follow_symlinks=False,
            )
        os.fsync(directory)
    finally:
        try:
            os.unlink(temporary, dir_fd=directory)
        except FileNotFoundError:
            pass


def _anchor() -> Path:
    # A fixed home-relative location is shared by R and CLI, independent of
    # working directory, installation, XDG overrides, and public run defaults.
    hint = os.environ.get("JUDGMENTLLM_PROJECT_HOME")
    home = Path(hint) if hint else Path.home()
    if not home.is_absolute():
        raise unavailable()
    return home.resolve() / ".judgmentllm-projects"


def _disk_root(anchor: Path) -> Path:
    return anchor / "storage"


def _create_lock(anchor: Path) -> Path:
    lock = anchor / "profile.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_RDWR, 0o600)
    except FileExistsError:
        return lock
    with os.fdopen(fd, "wb") as output:
        output.write(b"\0")
        output.flush()
        sync_file(output.fileno())
    sync_directory_path(anchor)
    return lock


@contextmanager
def _profile(*, create: bool) -> Generator[tuple[Path, Profile] | None]:
    if not supported():
        if create:
            raise ProjectStorageError(
                "project_publication_unsupported",
                "This backend does not support checked project reference publication on this platform.",
            )
        yield None
        return
    anchor = _anchor()
    if not os.path.lexists(anchor):
        if not create:
            yield None
            return
        verify_trusted_directory(anchor.parent)
        anchor.mkdir(mode=0o700, exist_ok=True)
        sync_directory_path(anchor.parent)
    try:
        if anchor.resolve(strict=True) != anchor:
            raise unavailable()
        verify_trusted_directory(anchor)
        if anchor.stat().st_uid != os.geteuid() or anchor.stat().st_mode & 0o077:
            raise unavailable()
        lock = _create_lock(anchor) if create else anchor / "profile.lock"
        with (
            verified_descriptor(lock) as lock_fd,
            catalog_lock(lock_fd, wait_seconds=5),
        ):
            with _directory(anchor) as directory:
                try:
                    profile = _read(directory, "profile.json", Profile)
                except FileNotFoundError:
                    if not create:
                        raise unavailable() from None
                    profile = _provision(anchor, directory)
                if create:
                    try:
                        os.unlink("provision.json", dir_fd=directory)
                    except FileNotFoundError:
                        pass
                    else:
                        os.fsync(directory)
            root = Path(profile.root)
            if root != _disk_root(anchor) or root.resolve(strict=True) != root:
                raise unavailable()
            qualify_volume(root)
            if root.stat().st_uid != os.geteuid() or root.stat().st_mode & 0o077:
                raise unavailable()
            slots = root / "slots"
            verify_trusted_directory(slots)
            if (
                _identity(root.stat()) != profile.root_identity
                or _identity(slots.stat()) != profile.slots_identity
            ):
                raise unavailable()
            yield slots, profile
    except (OSError, PersistenceError, ValidationError, ValueError) as exc:
        raise unavailable() from exc


def _provision(anchor: Path, directory: int) -> Profile:
    root = _disk_root(anchor)
    try:
        intent = _read(directory, "provision.json", Provision)
    except FileNotFoundError:
        if os.path.lexists(root):
            raise unavailable() from None
        intent = Provision(generation=uuid.uuid4().hex)
        _write(directory, "provision.json", _bytes(intent))
    qualify_volume(anchor)
    root.mkdir(mode=0o700, exist_ok=True)
    qualify_volume(root)
    slots = root / "slots"
    slots.mkdir(mode=0o700, exist_ok=True)
    verify_trusted_directory(slots)
    if any(slots.iterdir()) or {entry.name for entry in root.iterdir()} != {"slots"}:
        raise unavailable()
    sync_directory_path(slots)
    sync_directory_path(root)
    profile = Profile(
        generation=intent.generation,
        root=str(root),
        root_identity=_identity(root.stat()),
        slots_identity=_identity(slots.stat()),
    )
    _write(directory, "profile.json", _bytes(profile))
    return profile


def _slot_name(project: Path, slot: str) -> str:
    return hashlib.sha256(os.fsencode(project) + b"\0" + slot.encode()).hexdigest()


def _workspace(path: Path, binding: Binding | None = None) -> Path:
    if binding is not None and binding.original_slot is not None:
        original = binding.original_slot
        if len(original) != 64 or any(
            char not in "0123456789abcdef" for char in original
        ):
            raise unavailable()
        path = path.parent / original
    return path / "workspace"


def private_path(path: Path) -> bool:
    return path.is_relative_to(_disk_root(_anchor()) / "slots")


def _read_binding(path: Path, profile: Profile) -> Binding:
    with _directory(path) as directory:
        value = _read(directory, "binding.json", Binding)
    if value.profile != profile.generation or (
        path.name != _slot_name(Path(value.project), value.slot)
    ):
        raise unavailable()
    return value


def _save_binding(path: Path, value: Binding, *, replace: bool = True) -> None:
    with _directory(path) as directory:
        _write(directory, "binding.json", _bytes(value), replace=replace)


def _insert_binding(path: Path, value: Binding) -> None:
    pending = path.parent.parent / (".reservation-" + uuid.uuid4().hex)
    pending.mkdir(mode=0o700)
    _save_binding(pending, value, replace=False)
    pending.rename(path)
    sync_directory_path(path.parent)
    sync_directory_path(path.parent.parent)


def _legacy_store(project: Path) -> bool:
    return (project / _LEGACY_DATABASE).is_file() or (
        (project / "authority.sqlite3").is_file()
        or (project / "authority" / "authority.sqlite3").is_file()
    )


def _marker_present(project: Path) -> bool:
    # An original legacy managed catalog also carries its historical guard.
    # Its existing reader still verifies the catalog and its generation.
    if (project / _LEGACY_DATABASE).is_dir() and not _legacy_store(project):
        return True
    try:
        return any(
            entry.name.startswith(_PROJECT_MARKER_PREFIX) for entry in project.iterdir()
        )
    except (FileNotFoundError, NotADirectoryError):
        return False


def _check_marker_version(directory: int) -> None:
    if any(
        name.startswith(_PROJECT_MARKER_PREFIX) and name != PROJECT_MARKER
        for name in os.listdir(directory)
    ):
        raise conflicting()


def _binding_for(
    active: tuple[Path, Profile], project: Path, slot: str
) -> tuple[Path, Binding] | None:
    slots, profile = active
    path = slots / _slot_name(project, slot)
    if not os.path.lexists(path):
        return None
    try:
        return path, _read_binding(path, profile)
    except FileNotFoundError:
        raise unavailable() from None


def _registered_project(active: tuple[Path, Profile], project: Path) -> bool:
    slots, profile = active
    for path in slots.iterdir():
        if path.name.startswith("alias-"):
            continue
        try:
            if _read_binding(path, profile).project == str(project):
                return True
        except FileNotFoundError:
            raise unavailable() from None
    return False


def _names(
    active: tuple[Path, Profile],
    requested: Path,
    slot: str,
    *,
    register: bool = False,
) -> Path:
    literal = requested.absolute()
    resolved = literal.resolve()
    if private_path(resolved) and literal != resolved:
        raise conflicting()
    slots, _ = active
    alias_name = "alias-" + _slot_name(literal, slot)
    with _directory(slots) as directory:
        try:
            alias = _read(directory, alias_name, Alias)
        except FileNotFoundError:
            if register and literal != resolved:
                _write(directory, alias_name, _bytes(Alias(project=str(resolved))))
        else:
            if alias.project != str(resolved):
                raise conflicting()
    return resolved


def _reference_path(reference: Path) -> Path:
    return reference.parent.resolve() / reference.name


def reserve(
    project: Path,
    slot: str,
    *,
    reference: Path | None = None,
    owner: Literal["cli", "rubric", "pairwise"] = "cli",
) -> ProjectLocation:
    if (
        private_path(project.resolve())
        or reference is not None
        and private_path(_reference_path(reference))
    ):
        raise conflicting()
    with _profile(create=True) as active:
        assert active is not None
        project = _names(active, project, slot, register=True)
        found = _binding_for(active, project, slot)
        if found is not None:
            path, binding = found
            requested = None if reference is None else str(_reference_path(reference))
            if (
                binding.retired
                or binding.reference != requested
                or binding.owner != owner
            ):
                raise conflicting()
        else:
            if _legacy_store(project) or (
                _marker_present(project) and not _registered_project(active, project)
            ):
                raise conflicting()
            slots, profile = active
            path = slots / _slot_name(project, slot)
            binding = Binding(
                project=str(project),
                slot=slot,
                owner=owner,
                reference=None
                if reference is None
                else str(_reference_path(reference)),
                profile=profile.generation,
                identifier=uuid.uuid4().hex,
            )
            _insert_binding(path, binding)
        return _location(path, binding)


def _location(path: Path, binding: Binding) -> ProjectLocation:
    state: Literal["reserved", "sealed", "published", "missing_reference", "retired"]
    if binding.retired:
        state = "retired"
    elif binding.seal is None:
        state = "reserved"
    elif not binding.published:
        state = "sealed"
    else:
        project = Path(binding.project)
        marker = project / PROJECT_MARKER / _slot_name(project, binding.slot)
        state = "published" if os.path.lexists(marker) else "missing_reference"
        if binding.reference is not None and not os.path.lexists(binding.reference):
            state = "missing_reference"

    return ProjectLocation(
        project=binding.project,
        slot=binding.slot,
        original=binding.identifier,
        workspace=str(_workspace(path, binding)),
        reference=binding.reference,
        state=state,
        run_id=binding.catalog_run,
        seal=binding.seal,
    )


def lookup(project: Path, slot: str) -> ProjectLocation | None:
    with _profile(create=False) as active:
        project = (
            _names(active, project, slot) if active is not None else project.resolve()
        )
        found = _binding_for(active, project, slot) if active is not None else None
        if found is None:
            if _marker_present(project) and (
                active is None or not _registered_project(active, project)
            ):
                raise unavailable()
            return None
        path, binding = found
        if binding.published:
            try:
                _verify_project_reference(project, binding)
            except ProjectStorageError as error:
                if error.project_code != "project_reference_missing":
                    raise
        return _location(path, binding)


def _mkdir_at(directory: int, name: str) -> None:
    try:
        os.mkdir(name, mode=0o700, dir_fd=directory)
    except FileExistsError:
        pass
    info = os.stat(name, dir_fd=directory, follow_symlinks=False)
    if not stat.S_ISDIR(info.st_mode):
        raise conflicting()


@contextmanager
def _project_directory(project: Path) -> Generator[int]:
    with _directory(project.parent) as parent:
        _verify_destination(project.parent, parent)
        _mkdir_at(parent, project.name)
        os.fsync(parent)
        fd = os.open(
            project.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent
        )
        try:
            _verify_destination(project, fd)
            yield fd
            _verify_destination(project, fd)
        finally:
            os.close(fd)


def _verify_destination(project: Path, directory: int) -> None:
    if project.resolve(strict=True) != project or _identity(
        project.lstat()
    ) != _identity(os.fstat(directory)):
        raise conflicting()


def _guard(directory: int) -> None:
    _mkdir_at(directory, _LEGACY_DATABASE)
    # A managed bootstrap rejects an occupied directory. Older R scoring
    # helpers may select the conventional nested managed store.
    _mkdir_at(directory, "authority")
    child = os.open(
        "authority", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory
    )
    try:
        _mkdir_at(child, _LEGACY_DATABASE)
        os.fsync(child)
    finally:
        os.close(child)
    os.fsync(directory)


def _ensure_locator(directory: int, name: str, binding: Binding) -> None:
    expected = Locator(reference=binding.identifier)
    try:
        visible = _read(directory, name, Locator)
    except FileNotFoundError:
        _write(directory, name, _bytes(expected))
    else:
        if visible != expected:
            raise conflicting()


def _published_reference(binding: Binding, project: Path) -> None:
    if binding.reference is not None:
        reference = Path(binding.reference)
        if reference == project:
            raise conflicting()
        with _directory(reference.parent) as parent:
            _verify_destination(reference.parent, parent)
            _ensure_locator(parent, reference.name, binding)
            _verify_destination(reference.parent, parent)


def _publish(path: Path, binding: Binding) -> Binding:
    project = Path(binding.project)
    try:
        with _project_directory(project) as directory:
            _check_marker_version(directory)
            identity = _identity(os.fstat(directory))
            if binding.directory is not None and identity != binding.directory:
                raise conflicting()
            if binding.directory is None:
                binding = binding.model_copy(update={"directory": identity})
                _save_binding(path, binding)
            _guard(directory)
            _mkdir_at(directory, PROJECT_MARKER)
            marks = os.open(
                PROJECT_MARKER,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                dir_fd=directory,
            )
            try:
                # Slot names are derived from the public run slot, not interpreted as paths.
                marker_name = _slot_name(project, binding.slot)
                _ensure_locator(marks, marker_name, binding)
            finally:
                os.close(marks)
            os.fsync(directory)
            _published_reference(binding, project)
    except (OSError, ValidationError, ValueError) as exc:
        raise ProjectStorageError(
            "project_publication_failed",
            "Could not safely write the run reference. Reopen the saved original to finish publication.",
            retryable=True,
        ) from exc
    saved = binding.model_copy(update={"published": True})
    _save_binding(path, saved)
    return saved


def _open_catalog(binding: Binding, workspace: Path) -> Path:
    location = binding.catalog_location
    if location is None:
        raise unavailable()
    result = workspace / location
    if result.resolve(strict=True) != result or not result.is_relative_to(workspace):
        raise unavailable()
    return result


def confirm_catalog(
    project: Path, slot: str, catalog: Path, run_id: str, seal: str, generation: str
) -> ProjectLocation:
    """Record an already verified sealed original, then publish its reference."""
    with _profile(create=False) as active:
        project = (
            _names(active, project, slot) if active is not None else project.resolve()
        )
        found = _binding_for(active, project, slot) if active is not None else None
        if found is None:
            raise unavailable()
        path, binding = found
        workspace = _workspace(path, binding)
        if not catalog.is_relative_to(workspace) or binding.retired:
            raise conflicting()
        update = {
            "catalog_run": run_id,
            "catalog_location": str(catalog.relative_to(workspace)),
            "catalog_generation": generation,
            "seal": seal,
        }
        if binding.seal is None:
            binding = binding.model_copy(update=update)
            _save_binding(path, binding)
        elif any(getattr(binding, key) != value for key, value in update.items()):
            raise conflicting()
        return _location(path, _publish(path, binding))


def _verify_project_reference(project: Path, binding: Binding) -> None:
    try:
        with _directory(project) as directory:
            _check_marker_version(directory)
            if _identity(os.fstat(directory)) != binding.directory:
                raise conflicting()
            guard = os.stat(_LEGACY_DATABASE, dir_fd=directory, follow_symlinks=False)
            if not stat.S_ISDIR(guard.st_mode):
                raise conflicting()
            authority = os.open(
                "authority",
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                dir_fd=directory,
            )
            try:
                nested = os.stat(
                    _LEGACY_DATABASE, dir_fd=authority, follow_symlinks=False
                )
                if not stat.S_ISDIR(nested.st_mode):
                    raise conflicting()
            finally:
                os.close(authority)
            fd = os.open(
                PROJECT_MARKER,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                dir_fd=directory,
            )
            try:
                marker = _read(fd, _slot_name(project, binding.slot), Locator)
            finally:
                os.close(fd)
            if marker.reference != binding.identifier:
                raise conflicting()
            _verify_destination(project, directory)
    except FileNotFoundError as exc:
        raise ProjectStorageError(
            "project_reference_missing",
            "The project reference is missing. Open the saved original or repeat the same preparation to restore it.",
            retryable=True,
        ) from exc
    except (OSError, ValueError) as exc:
        raise conflicting() from exc


def select_catalog(project: Path, slot: str) -> tuple[Binding, Path] | None:
    if private_path(project.absolute()):
        return None
    with _profile(create=False) as active:
        project = (
            _names(active, project, slot) if active is not None else project.resolve()
        )
        if private_path(project):
            raise conflicting()
        found = _binding_for(active, project, slot) if active is not None else None
        if found is None and active is not None:
            slots, profile = active
            for candidate in slots.iterdir():
                if candidate.name.startswith("alias-"):
                    continue
                row = _read_binding(candidate, profile)
                if row.project == str(project) and row.catalog_run == slot:
                    if found is not None:
                        raise conflicting()
                    found = candidate, row
        if found is None:
            if _marker_present(project) and (
                active is None or not _registered_project(active, project)
            ):
                raise unavailable()
            return None
        path, binding = found
        if binding.seal is None or not binding.published or binding.retired:
            raise unavailable()
        _verify_project_reference(project, binding)
        return binding, _open_catalog(binding, _workspace(path, binding))


@contextmanager
def preparation_lock(
    location: ProjectLocation | Path, *, shared: bool = False
) -> Generator[Path]:
    path = location if isinstance(location, Path) else Path(location.workspace).parent
    lock = path / "preparation.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_RDWR, 0o600)
    except FileExistsError:
        pass
    else:
        with os.fdopen(fd, "wb") as output:
            output.write(b"\0")
            output.flush()
            sync_file(output.fileno())
        sync_directory_path(path)
    with verified_descriptor(lock) as fd:
        if not shared:
            with catalog_lock(fd, wait_seconds=30):
                yield path
            return
        import fcntl
        from time import monotonic, sleep

        deadline = monotonic() + 30
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                if monotonic() >= deadline:
                    raise ProjectStorageError(
                        "project_busy",
                        "The saved run storage is busy. Try the same original shortly.",
                        retryable=True,
                    ) from None
                sleep(0.01)
            else:
                break
        try:
            yield path
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)


def inventory(project: Path | None = None) -> tuple[ProjectLocation, ...]:
    project = project.resolve() if project is not None else None
    with _profile(create=False) as active:
        if active is None:
            return ()
        slots, profile = active
        runs: list[ProjectLocation] = []
        for path in sorted(slots.iterdir()):
            if path.name.startswith("alias-"):
                continue
            if not path.is_dir() or path.is_symlink():
                raise unavailable()
            try:
                binding = _read_binding(path, profile)
            except (FileNotFoundError, ValueError) as exc:
                raise unavailable() from exc
            if project is None or Path(binding.project).is_relative_to(project):
                runs.append(_location(path, binding))
        return tuple(runs)


def lookup_reference(reference: Path) -> ProjectLocation | None:
    requested = _reference_path(reference)
    with _profile(create=False) as active:
        if active is None:
            return None
        slots, profile = active
        for path in slots.iterdir():
            if path.name.startswith("alias-"):
                continue
            binding = _read_binding(path, profile)
            if binding.reference != str(requested):
                continue
            if binding.published:
                _verify_project_reference(Path(binding.project), binding)
                with _directory(requested.parent) as directory:
                    marker = _read(directory, requested.name, Locator)
                    if marker.reference != binding.identifier:
                        raise conflicting()
            return _location(path, binding)
    return None


def find_original(identifier: str) -> tuple[ProjectLocation, Binding, Path]:
    """Find the primary protected record by its explicit local original ID."""
    with _profile(create=False) as active:
        if active is None:
            raise unavailable()
        slots, profile = active
        for candidate in slots.iterdir():
            if candidate.name.startswith("alias-"):
                continue
            saved = _read_binding(candidate, profile)
            if saved.identifier == identifier and saved.original_slot is None:
                if saved.seal is None or saved.retired:
                    raise unavailable()
                return (
                    _location(candidate, saved),
                    saved,
                    _open_catalog(saved, _workspace(candidate)),
                )
    raise unavailable()


def attach(
    original: str, project: Path, slot: str, *, expected_seal: str
) -> ProjectLocation:
    """Publish a new local view of one existing original."""
    with _profile(create=False) as active:
        if active is None:
            raise unavailable()
        slots, profile = active
        project = _names(active, project, slot, register=True)
        if private_path(project):
            raise conflicting()
        original_path: Path | None = None
        original_binding: Binding | None = None
        for candidate in slots.iterdir():
            if candidate.name.startswith("alias-"):
                continue
            saved = _read_binding(candidate, profile)
            if saved.identifier == original and saved.original_slot is None:
                original_path, original_binding = candidate, saved
                break
        if (
            original_path is None
            or original_binding is None
            or original_binding.retired
        ):
            raise unavailable()
        if not expected_seal or original_binding.seal != expected_seal:
            raise conflicting()
        found = _binding_for(active, project, slot)
        if found is None:
            if _legacy_store(project):
                raise conflicting()
            moved_identity = None
            if _marker_present(project) and not _registered_project(active, project):
                # A verified local selection can reattach the identical moved
                # directory. A copied marker cannot establish directory identity.
                info = project.lstat()
                if _identity(info) != original_binding.directory:
                    raise conflicting()
                moved_identity = _identity(info)
            path = slots / _slot_name(project, slot)
            binding = original_binding.model_copy(
                update={
                    "project": str(project),
                    "slot": slot,
                    "original_slot": original_path.name,
                    "reference": None,
                    "directory": moved_identity,
                    "published": False,
                }
            )
            _insert_binding(path, binding)
        else:
            path, binding = found
            if (
                binding.identifier != original
                or binding.seal != expected_seal
                or binding.retired
            ):
                raise conflicting()
        return _location(path, _publish(path, binding))


def private_binding(path: Path) -> tuple[Path, Binding] | None:
    selected = path.absolute()
    prefix = _disk_root(_anchor()) / "slots"
    if not selected.is_relative_to(prefix):
        return None
    relative = selected.relative_to(prefix)
    if len(relative.parts) < 2 or relative.parts[1] != "workspace":
        raise conflicting()
    with _profile(create=False) as active:
        if active is None:
            raise unavailable()
        slots, profile = active
        slot_path = slots / relative.parts[0]
        binding = _read_binding(slot_path, profile)
        if binding.original_slot is not None or binding.retired:
            raise unavailable()
        return slot_path, binding


def retire_original(identifier: str, *, expected_seal: str) -> None:
    """Commit the protected tombstone before removing private captured files."""
    with _profile(create=False) as active:
        if active is None:
            raise unavailable()
        slots, profile = active
        originals: list[tuple[Path, Binding]] = []
        for candidate in slots.iterdir():
            if candidate.name.startswith("alias-"):
                continue
            saved = _read_binding(candidate, profile)
            if saved.identifier == identifier:
                originals.append((candidate, saved))
        owner = next(
            (item for item in originals if item[1].original_slot is None), None
        )
        if owner is None or owner[1].seal != expected_seal:
            raise unavailable()
        for candidate, saved in originals:
            if saved.seal != expected_seal:
                raise unavailable()
            _save_binding(candidate, saved.model_copy(update={"retired": True}))
        slot, _ = owner
        for entry in slot.iterdir():
            if entry.name in {"binding.json", "preparation.lock"}:
                continue
            if entry.is_symlink() or not entry.is_dir():
                entry.unlink()
            else:
                shutil.rmtree(entry)
        sync_directory_path(slot)
