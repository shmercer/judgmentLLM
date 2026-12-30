"""Private run bindings and recoverable publication of opaque project references."""

from __future__ import annotations

import base64
import errno
import hashlib
import json
import os
import shutil
import stat
import sys
import uuid
from collections import Counter
from collections.abc import Callable, Generator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Literal, NamedTuple, TypeVar, cast

from pydantic import Field, ValidationError

from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.models import StrictModel
from judgmentllm.persistence import _windows_project_namespace as windows
from judgmentllm.persistence import project_namespace as namespace
from judgmentllm.persistence._authority_io import (
    AuthorityVolumeError,
    catalog_lock,
    qualify_volume,
    verified_descriptor,
)
from judgmentllm.persistence.models import OwnershipError, PersistenceError
from judgmentllm.persistence.namespace import (
    ORDINARY_PROJECT_CLAIM,
    STANDALONE_MANAGED_CLAIM,
    native_io_path,
    rename_directory_exclusive,
    sync_directory_path,
)
from judgmentllm.persistence.project_namespace import (
    BATCH_ADMISSION_PROTOCOL as BATCH_ADMISSION_PROTOCOL,
)
from judgmentllm.persistence.project_namespace import (
    ORDINARY_PROJECT_CLAIM_PROTOCOL as ORDINARY_PROJECT_CLAIM_PROTOCOL,
)
from judgmentllm.persistence.project_namespace import (
    PROJECT_PROTOCOL as PROJECT_PROTOCOL,
)

PROJECT_MARKER = ".judgmentllm-project-v1"
_PROJECT_MARKER_PREFIX = ".judgmentllm-project-"
_LEGACY_MARKER = "authority-v1.json"
_LEGACY_DATABASE = "registry.sqlite3"
_RECORD_LIMIT = 32_768
_BATCH_SCRATCH_PREFIX = ".batch-validation-v1-"
_UUID_VERSION_INDEX = 12
_BATCH_ORIGINAL_UUID_VERSION = "8"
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
    roster_identity: tuple[int, int] | None = None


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
    creating_directory: bool = False
    retired: bool = False


class Reservation(StrictModel):
    version: Literal[1] = 1
    initial: Binding
    materialized: bool = False
    renewed_from: str | None = None


def requires_batch_admission(identifier: str) -> bool:
    # Original IDs are opaque 32-digit UUIDs. Historical originals used v4.
    # A v8 ID keeps the admission requirement in the durable V1 binding even
    # if the staged files or a receipt are gone, without changing its schema.
    return (
        len(identifier) == 32
        and identifier[_UUID_VERSION_INDEX] == _BATCH_ORIGINAL_UUID_VERSION
    )


def _new_original(*, admitted_batch: bool) -> str:
    identifier = uuid.uuid4().hex
    if not admitted_batch:
        return identifier
    return (
        identifier[:_UUID_VERSION_INDEX]
        + _BATCH_ORIGINAL_UUID_VERSION
        + identifier[_UUID_VERSION_INDEX + 1 :]
    )


class _Observation(NamedTuple):
    key: tuple[int, int]
    birth: tuple[int, int] | None


class PreparationSelection(NamedTuple):
    """The selected directory and original before a read-only preparation."""

    project: Path
    slot: str
    profile: str | None
    observation: _Observation | None
    parent: _Observation | None
    original: str | None

    def token(self) -> str:
        return hashlib.sha256(
            json.dumps([str(self.project), *self[1:]], ensure_ascii=True).encode(
                "ascii"
            )
        ).hexdigest()


class _Allocation(StrictModel):
    version: Literal[1]
    profile: str
    original: str
    view: str
    directory: tuple[int, int]
    seconds: int = Field(gt=0, le=2**63 - 1)
    nanos: int = Field(ge=0, lt=1_000_000_000)


class _AllocationRecord(StrictModel):
    allocation: _Allocation
    digest: str


class _BatchFolderPublication(StrictModel):
    source: str
    parent: _Observation
    child: _Observation


class _BatchDestination(StrictModel):
    parent: _Observation
    project: _Observation | None


class Locator(StrictModel):
    version: Literal[1] = 1
    reference: str


class ProjectLocation(StrictModel):
    project_storage_version: Literal[1] = 1
    project: str
    slot: str
    owner: Literal["cli", "rubric", "pairwise"]
    original: str
    workspace: str
    reference: str | None = None
    state: Literal[
        "reserved",
        "sealed",
        "published",
        "missing_reference",
        "conflicting",
        "unavailable",
        "retired",
    ]
    run_id: str | None = None
    seal: str | None = None
    recovery_path: str | None = None
    authority_bytes: int | None = None


def supported() -> bool:
    return namespace.supported()


def unavailable() -> ProjectStorageError:
    return ProjectStorageError(
        "project_authority_unavailable",
        "The saved private run storage is unavailable. Reopen the original when its storage is available.",
        retryable=True,
    )


def batch_preparation_conflict() -> ProjectStorageError:
    return ProjectStorageError(
        "project_preparation_conflict",
        "This original requires its saved Batch preparation. Inspect it or resume through its original project.",
    )


def conflicting() -> ProjectStorageError:
    return ProjectStorageError(
        "project_binding_conflict",
        "This run location conflicts with a saved original. Open that original to verify or repair its reference.",
    )


def _bytes(record: StrictModel) -> bytes:
    return record.model_dump_json().encode("utf-8") + b"\n"


def _read(directory: int, name: str, record: type[_T]) -> _T:
    with (
        namespace.read(directory, name) as fd,
        os.fdopen(fd, "rb", closefd=False) as source,
    ):
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > _RECORD_LIMIT:
            raise ValueError("Invalid storage record")
        return record.model_validate_json(source.read(_RECORD_LIMIT + 1))


def _write(directory: int, name: str, data: bytes, *, replace: bool = False) -> None:
    namespace.write(directory, name, data, replace=replace)


def _same_path(first: Path, second: Path) -> bool:
    return namespace.path_key(first) == namespace.path_key(second)


def _same_bound_directory(selected: Path, saved: str) -> bool:
    if str(selected) == saved:
        return True
    try:
        return namespace.named_identity(selected) == namespace.named_identity(
            Path(saved)
        )
    except FileNotFoundError:
        return False


def _anchor() -> Path:
    # One account-defined location survives launcher environment, package
    # discovery, and volume availability changes. A missing backing volume
    # must never select a different destination for active originals.
    return namespace.default_base() / ".judgmentllm-projects"


def _disk_root(anchor: Path) -> Path:
    return anchor / "storage"


def _create_lock(parent: Path, name: str) -> Path:
    lock = parent / name
    if not os.path.lexists(lock):
        with namespace.directory(parent, writable=True) as directory:
            try:
                _write(directory, name, b"\0")
            except FileExistsError:
                pass
    return lock


@contextmanager
def _lock_descriptor(lock: Path) -> Generator[int]:
    if sys.platform == "win32":
        with (
            namespace.directory(lock.parent) as parent,
            windows.lock_file(parent, lock.name) as descriptor,
        ):
            yield descriptor
    else:
        with verified_descriptor(lock) as descriptor:
            yield descriptor


def _batch_validation_base() -> Path:
    # The private catalog needs a qualified volume. A provisioned profile may
    # reside on a different filesystem from the account home.
    with _profile(create=False) as active:
        if active is not None:
            slots, _ = active
            return slots.parent
    return namespace.default_base()


def _reap_batch_validation_scratch(base: Path) -> None:
    anchor = _anchor()
    for candidate in base.glob(_BATCH_SCRATCH_PREFIX + "*"):
        try:
            namespace.verify_private_path(
                candidate, anchor if base.is_relative_to(anchor) else candidate
            )
            if not (candidate / "active").is_file():
                continue
            with (
                _lock_descriptor(candidate / "lease") as fd,
                catalog_lock(fd),
                namespace.directory(candidate, writable=True) as directory,
            ):
                _write(directory, "discarded", b"", replace=True)
            shutil.rmtree(native_io_path(candidate))
        except (FileNotFoundError, OwnershipError):
            continue


def reap_batch_validation_scratch() -> None:
    """Recover compiler scratch whose originating process is no longer active."""
    base = _batch_validation_base()
    _reap_batch_validation_scratch(base)
    home = namespace.default_base()
    if home != base:
        # A process could have staged there before the profile was provisioned.
        _reap_batch_validation_scratch(home)


@contextmanager
def batch_validation_scratch() -> Generator[Path]:
    base = _batch_validation_base()
    try:
        qualify_volume(base)
    except AuthorityVolumeError as exc:
        raise ProjectStorageError("project_publication_unsupported", str(exc)) from exc
    root = base / (_BATCH_SCRATCH_PREFIX + uuid.uuid4().hex)
    anchor = _anchor()
    boundary = anchor if base.is_relative_to(anchor) else None
    namespace.create_private_boundary(root, enclosing_boundary=boundary)
    try:
        lock = _create_lock(root, "lease")
        with _lock_descriptor(lock) as fd, catalog_lock(fd):
            with namespace.directory(root, writable=True) as private:
                _write(private, "active", b"")
            scratch = root / "private"
            namespace.create_private_boundary(
                scratch, enclosing_boundary=boundary or root
            )
            yield scratch
    finally:
        try:
            shutil.rmtree(native_io_path(root))
        except FileNotFoundError:
            pass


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
    try:
        try:
            anchor.lstat()
        except FileNotFoundError:
            # A missing or inaccessible account home does not establish that
            # the account has never had a private profile.
            with namespace.directory(anchor.parent):
                pass
            if not create:
                yield None
                return
            qualify_volume(anchor.parent)
            namespace.create_private_boundary(anchor)
        if anchor.resolve(strict=True) != anchor:
            raise unavailable()
        namespace.verify_private_path(anchor, anchor)
        lock = (
            _create_lock(anchor, "profile.lock") if create else anchor / "profile.lock"
        )
        with (
            _lock_descriptor(lock) as lock_fd,
            catalog_lock(lock_fd, wait_seconds=5),
        ):
            with namespace.directory(anchor, writable=create) as directory:
                try:
                    profile = _read(directory, "profile.json", Profile)
                except FileNotFoundError:
                    if not create:
                        raise unavailable() from None
                    profile = _provision(anchor, directory)
                if create:
                    try:
                        namespace.unlink(directory, "provision.json")
                    except FileNotFoundError:
                        pass
                    else:
                        namespace.barrier(directory)
            root = Path(profile.root)
            if root != _disk_root(anchor) or root.resolve(strict=True) != root:
                raise unavailable()
            qualify_volume(root)
            slots = root / "slots"
            namespace.verify_private_path(root, anchor)
            namespace.verify_private_path(slots, anchor)
            if (
                namespace.named_identity(root) != profile.root_identity
                or namespace.named_identity(slots) != profile.slots_identity
            ):
                raise unavailable()
            roster = root / "reservations"
            if profile.roster_identity is None and create:
                profile = _upgrade_roster(anchor, slots, profile)
            if profile.roster_identity is not None:
                namespace.verify_private_path(roster, anchor)
                if namespace.named_identity(roster) != profile.roster_identity:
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
    roster = root / "reservations"
    roster.mkdir(mode=0o700, exist_ok=True)
    namespace.verify_private_path(slots, anchor)
    namespace.verify_private_path(roster, anchor)
    if (
        any(slots.iterdir())
        or any(roster.iterdir())
        or {entry.name for entry in root.iterdir()} != {"slots", "reservations"}
    ):
        raise unavailable()
    sync_directory_path(slots)
    sync_directory_path(roster)
    sync_directory_path(root)
    profile = Profile(
        generation=intent.generation,
        root=str(root),
        root_identity=namespace.named_identity(root),
        slots_identity=namespace.named_identity(slots),
        roster_identity=namespace.named_identity(roster),
    )
    _write(directory, "profile.json", _bytes(profile))
    return profile


def _upgrade_roster(anchor: Path, slots: Path, profile: Profile) -> Profile:
    roster = slots.parent / "reservations"
    roster.mkdir(mode=0o700, exist_ok=True)
    namespace.verify_private_path(roster, anchor)
    for path in slots.iterdir():
        if path.name.startswith("alias-"):
            continue
        value = _read_binding(path, profile)
        existing = _read_reservation(path)
        if existing is not None:
            if existing.initial.identifier != value.identifier:
                raise unavailable()
        else:
            _save_reservation(path, Reservation(initial=value, materialized=True))
    sync_directory_path(slots.parent)
    updated = profile.model_copy(
        update={"roster_identity": namespace.named_identity(roster)}
    )
    with namespace.directory(anchor, writable=True) as directory:
        _write(directory, "profile.json", _bytes(updated), replace=True)
    return updated


def _read_reservation(path: Path) -> Reservation | None:
    with namespace.directory(path.parent.parent / "reservations") as directory:
        try:
            return _read(directory, path.name, Reservation)
        except FileNotFoundError:
            return None


def _save_reservation(
    path: Path, reservation: Reservation, *, replace: bool = False
) -> None:
    with namespace.directory(
        path.parent.parent / "reservations", writable=True
    ) as directory:
        _write(directory, path.name, _bytes(reservation), replace=replace)


def _discard_unmaterialized_reservation(path: Path, reservation: Reservation) -> None:
    if (
        reservation.materialized
        or os.path.lexists(path)
        or _read_reservation(path) != reservation
    ):
        raise unavailable()
    with namespace.directory(
        path.parent.parent / "reservations", writable=True
    ) as directory:
        namespace.unlink(directory, path.name)
        namespace.barrier(directory)


def _slot_paths(slots: Path, profile: Profile) -> list[Path]:
    visible = {p for p in slots.iterdir() if not p.name.startswith("alias-")}
    if profile.roster_identity is None:
        return sorted(visible)
    roster = slots.parent / "reservations"
    expected = {
        slots / p.name for p in roster.iterdir() if not p.name.startswith(".stage-")
    }
    if visible - expected:
        raise unavailable()
    return sorted(expected)


def _slot_name(project: Path, slot: str) -> str:
    return hashlib.sha256(
        os.fsencode(namespace.path_key(project)) + b"\0" + slot.encode()
    ).hexdigest()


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


def verify_private_original_path(path: Path) -> None:
    """Check an original using its account's private authority boundary."""
    anchor = _anchor()
    if not path.is_relative_to(_disk_root(anchor) / "slots"):
        raise unavailable()
    namespace.verify_private_path(path, anchor)


def _read_binding(path: Path, profile: Profile) -> Binding:
    with namespace.directory(path) as directory:
        value = _read(directory, "binding.json", Binding)
    if value.profile != profile.generation or (
        path.name != _slot_name(Path(value.project), value.slot)
    ):
        raise unavailable()
    return value


def _save_binding(path: Path, value: Binding, *, replace: bool = True) -> None:
    with namespace.directory(path, writable=True) as directory:
        _write(directory, "binding.json", _bytes(value), replace=replace)


def _batch_pending(path: Path, value: Binding) -> Path:
    return path.parent.parent / f".batch-stage-{path.name}-{value.identifier}"


def _pending_preparation(path: Path, value: Binding) -> Path:
    batch = _batch_pending(path, value)
    if os.path.lexists(batch):
        return batch
    identity = hashlib.sha256(
        os.fsencode(path.name + ":" + value.identifier)
    ).hexdigest()[:32]
    return path.parent.parent / (".reservation-" + identity)


def _insert_binding(path: Path, value: Binding) -> None:
    record = _read_reservation(path)
    if record is None:
        record = Reservation(initial=value)
        _save_reservation(path, record)
    if record.materialized or record.initial != value:
        raise unavailable()
    pending = _pending_preparation(path, value)
    if value.original_slot is None and requires_batch_admission(value.identifier):
        if pending != _batch_pending(path, value) or not os.path.lexists(pending):
            raise unavailable()
    if os.path.lexists(pending):
        namespace.verify_private_path(pending, _anchor())
        if not any(
            (pending / relative / "commitment").is_file()
            for relative in ("workspace/sources", "batch-admission")
        ):
            raise unavailable()
        with namespace.directory(pending) as directory:
            try:
                staged = _read(directory, "binding.json", Binding)
            except FileNotFoundError:
                staged = None
        if staged is None:
            _save_binding(pending, value, replace=False)
        elif staged != value:
            raise unavailable()
    else:
        pending = path.parent.parent / (".reservation-" + uuid.uuid4().hex)
        pending.mkdir(mode=0o700)
        _save_binding(pending, value, replace=False)
    pending.rename(path)
    sync_directory_path(path.parent)
    sync_directory_path(path.parent.parent)
    _save_reservation(
        path, record.model_copy(update={"materialized": True}), replace=True
    )


def _legacy_store(project: Path) -> bool:
    return (project / _LEGACY_DATABASE).is_file() or (
        (project / "authority.sqlite3").is_file()
        or (project / "authority" / "authority.sqlite3").is_file()
    )


def _ordinary_claim_mode(project: Path) -> int | None:
    try:
        return (project / ORDINARY_PROJECT_CLAIM).lstat().st_mode
    except FileNotFoundError:
        return None


def legacy_location(project: Path) -> bool:
    if _marker_present(project):
        return False
    claim_mode = _ordinary_claim_mode(project)
    return (
        (claim_mode is not None and stat.S_ISREG(claim_mode))
        or _legacy_store(project)
        or any(
            (directory / "authority.lock").is_file()
            or (directory / "authority-v1.json").is_file()
            for directory in (project, project / "authority")
        )
    )


def _marker_present(project: Path) -> bool:
    # An original legacy managed catalog also carries its historical guard.
    # Its existing reader still verifies the catalog and its generation.
    claim_mode = _ordinary_claim_mode(project)
    if claim_mode is not None and not stat.S_ISREG(claim_mode):
        return True
    if (project / _LEGACY_DATABASE).is_dir() and not _legacy_store(project):
        if claim_mode is None:
            return True
        with namespace.directory(project) as directory:
            if _direct_destination_claim(directory) != STANDALONE_MANAGED_CLAIM:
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
        for name in namespace.names(directory)
    ):
        raise conflicting()


def _binding_for(
    active: tuple[Path, Profile],
    project: Path,
    slot: str,
    *,
    repair: bool = False,
    allow_pending: bool = False,
) -> tuple[Path, Binding] | None:
    slots, profile = active
    path = slots / _slot_name(project, slot)
    record = _read_reservation(path) if profile.roster_identity is not None else None
    if not os.path.lexists(path):
        if record is None:
            return None
        if (
            not (repair or allow_pending)
            or record.materialized
            or record.initial.profile != profile.generation
            or record.initial.slot != slot
            or not _same_path(Path(record.initial.project), project)
        ):
            raise unavailable()
        return path, (
            _complete_reservation(active, path, record) if repair else record.initial
        )
    if profile.roster_identity is not None and record is None:
        raise unavailable()
    try:
        value = _read_binding(path, profile)
    except FileNotFoundError:
        raise unavailable() from None
    if record is not None:
        _check_reservation(value, record)
        if repair and (not record.materialized or value.directory is None):
            _verify_resume(value, record)
        if repair and not record.materialized:
            _save_reservation(
                path, record.model_copy(update={"materialized": True}), replace=True
            )
    return path, value


def _registered_project(active: tuple[Path, Profile], project: Path) -> bool:
    slots, profile = active
    for path in _slot_paths(slots, profile):
        record = _read_reservation(path) if profile.roster_identity else None
        if record is not None and _same_path(Path(record.initial.project), project):
            return True
        if path.exists() and _same_path(
            Path(_read_binding(path, profile).project), project
        ):
            return True
    return False


def _observe(directory: int) -> _Observation:
    key = namespace.directory_identity(directory)
    return _Observation(key, namespace.ext4_birth(directory, key))


def _observation(project: Path) -> _Observation | None:
    try:
        with namespace.directory(project) as directory:
            return _observe(directory)
    except FileNotFoundError:
        return None


def _allocation_name(binding: Binding) -> str:
    # Keep companions outside slots and reservations. Historical readers scan
    # both collections and parse every record as strict V1.
    view = _slot_name(Path(binding.project), binding.slot)
    return (
        "allocation-"
        + hashlib.sha256(os.fsencode(view + ":" + binding.identifier)).hexdigest()
    )


def _record_allocation(binding: Binding, seen: _Observation | None) -> None:
    # Only a new view or its first directory creation can supply this evidence.
    # Never derive an older record's birth time from today's public folder.
    saved = _read_allocation(binding)
    if saved is not None:
        if seen is None or seen.birth is None:
            raise unavailable()
        if saved.directory != seen.key or (saved.seconds, saved.nanos) != seen.birth:
            raise conflicting()
        with namespace.directory(_disk_root(_anchor()), writable=True) as directory:
            namespace.barrier(directory)
        return
    if seen is None or seen.birth is None:
        return
    allocation = _Allocation(
        version=1,
        profile=binding.profile,
        original=binding.identifier,
        view=_slot_name(Path(binding.project), binding.slot),
        directory=seen.key,
        seconds=seen.birth[0],
        nanos=seen.birth[1],
    )
    record = _AllocationRecord(
        allocation=allocation, digest=hashlib.sha256(_bytes(allocation)).hexdigest()
    )
    name = _allocation_name(binding)
    with namespace.directory(_disk_root(_anchor()), writable=True) as directory:
        _write(directory, name, _bytes(record))


def _read_allocation(binding: Binding) -> _Allocation | None:
    if sys.platform != "linux":
        return None
    with namespace.directory(_disk_root(_anchor())) as directory:
        try:
            record = _read(directory, _allocation_name(binding), _AllocationRecord)
        except FileNotFoundError:
            return None
    saved = record.allocation
    if (
        hashlib.sha256(_bytes(saved)).hexdigest() != record.digest
        or saved.profile != binding.profile
        or saved.original != binding.identifier
        or saved.view != _slot_name(Path(binding.project), binding.slot)
        or (binding.directory is not None and saved.directory != binding.directory)
    ):
        raise unavailable()
    return saved


def _different_allocation(binding: Binding, seen: _Observation) -> bool:
    saved = _read_allocation(binding)
    if saved is None:
        return False
    if saved.directory != seen.key or seen.birth is None:
        raise unavailable()
    return (saved.seconds, saved.nanos) != seen.birth


def _check_reservation(binding: Binding, record: Reservation) -> None:
    initial = record.initial
    if (
        initial.identifier != binding.identifier
        or initial.profile != binding.profile
        or initial.project != binding.project
        or initial.slot != binding.slot
        or (
            initial.directory is not None
            and binding.directory is not None
            and initial.directory != binding.directory
        )
    ):
        raise unavailable()


def _logged_view(binding: Binding, record: Reservation) -> Binding:
    # A crash can leave the companion ahead of the V1 reservation, or the
    # reservation ahead of the slot. Neither gap authorizes a new directory.
    _check_reservation(binding, record)
    if binding.directory is not None:
        return binding
    key = record.initial.directory
    if key is None:
        saved = _read_allocation(binding)
        if saved is None:
            return binding
        key = saved.directory
    return binding.model_copy(update={"directory": key, "creating_directory": False})


def _verify_resume(binding: Binding, record: Reservation) -> None:
    logged = _logged_view(binding, record)
    if logged.directory is not None:
        _verify_project_allocation(logged)


def _verify_project_allocation(binding: Binding) -> None:
    seen = _observation(Path(binding.project))
    if seen is None:
        raise unavailable()
    _verify_allocation(binding, seen)


def _verify_allocation(binding: Binding, seen: _Observation) -> None:
    if binding.directory != seen.key or _different_allocation(binding, seen):
        raise conflicting()


def _reject_moved_slot(
    active: tuple[Path, Profile],
    project: Path,
    slot: str | None,
    seen: _Observation | None,
) -> None:
    if seen is None:
        return
    for path, saved, materialized in _reservations(active):
        if (slot is not None and saved.slot != slot) or _same_path(
            Path(saved.project), project
        ):
            continue
        if saved.directory is None and active[1].roster_identity is not None:
            pending = _read_reservation(path)
            if pending is None:
                raise unavailable()
            saved = _logged_view(saved, pending)
        if saved.directory != seen.key:
            continue
        if _different_allocation(saved, seen):
            # A stray companion cannot clear a collision. Require the matching
            # reservation and never overlook a lost materialized slot.
            record = _read_reservation(path)
            if (
                record is None
                or (record.materialized and not materialized)
                or record.initial.identifier != saved.identifier
                or record.initial.profile != active[1].generation
                or record.initial.directory != saved.directory
                or record.initial.project != saved.project
                or record.initial.slot != saved.slot
            ):
                raise unavailable()
            continue
        raise ProjectStorageError(
            "project_moved",
            "This folder may belong to a saved run. Check the saved run list before preparing here.",
        )


def require_standalone_initialization(project: Path) -> None:
    """Refuse a standalone catalog at a surviving registered project address."""
    if not supported():
        return
    project = project.resolve()
    with _profile(create=False) as active:
        if active is not None:
            _require_unbound(active, project)
        if _marker_present(project):
            raise unavailable()


def _require_unbound(active: tuple[Path, Profile], project: Path) -> None:
    if _registered_project(active, project):
        raise ProjectStorageError(
            "project_run_selection_required",
            "Use the project reference and saved run ID to keep the original run.",
        )
    _reject_moved_slot(active, project, None, _observation(project))


def claim_ordinary_store(project: Path, slot: str, *, fresh: bool = False) -> Path:
    """Claim a destination for ordinary SQLite."""
    return _claim_direct_store(project, slot, b"", fresh=fresh)


def claim_standalone_managed_store(project: Path) -> Path:
    """Claim an empty destination for explicit standalone managed initialization."""
    return _claim_direct_store(
        project, "standalone-managed", STANDALONE_MANAGED_CLAIM, fresh=False
    )


def _claim_direct_store(project: Path, slot: str, mode: bytes, *, fresh: bool) -> Path:
    standalone = mode == STANDALONE_MANAGED_CLAIM
    if not supported():
        if fresh or standalone:
            raise ProjectStorageError(
                "project_publication_unsupported",
                "This backend cannot safely claim the new run destination on this platform.",
            )
        return project
    with _profile(create=False) as active:
        project = (
            _names(active, project, slot) if active is not None else project.resolve()
        )
        if active is not None:
            _require_unbound(active, project)
        if _marker_present(project) or private_path(project):
            raise unavailable()
        if fresh and os.path.lexists(project):
            raise conflicting()
        try:
            with _project_directory(project, create=True) as directory:
                if active is not None:
                    _reject_moved_slot(active, project, None, _observe(directory))
                _check_marker_version(directory)
                entries = set(namespace.names(directory))
                existing = _direct_destination_claim(directory)
                if standalone and entries:
                    if existing == mode:
                        raise ProjectStorageError(
                            "project_preparation_incomplete",
                            "Managed initialization already claimed this folder. Inspect the original store.",
                        )
                    raise conflicting()
                if ORDINARY_PROJECT_CLAIM in entries and existing != mode:
                    raise conflicting()
                if not standalone and (
                    entries
                    & {
                        "authority.lock",
                        "authority-v1.json",
                        "authority.sqlite3",
                        "authority.sqlite3-wal",
                        "authority.sqlite3-shm",
                    }
                    or (project / "authority" / "authority.sqlite3").is_file()
                ):
                    raise conflicting()
                if not standalone and _LEGACY_DATABASE in entries and existing is None:
                    return project
                try:
                    _write(directory, ORDINARY_PROJECT_CLAIM, mode)
                except FileExistsError:
                    if (
                        fresh
                        or standalone
                        or _direct_destination_claim(directory) != mode
                    ):
                        raise conflicting() from None
        except OSError as exc:
            raise _publication_error(exc) from exc
    # The first managed profile can have been provisioned concurrently before
    # the ordinary catalog claimed its public name.
    require_standalone_initialization(project)
    return project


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
    with namespace.directory(slots, writable=register) as directory:
        try:
            alias = _read(directory, alias_name, Alias)
        except FileNotFoundError:
            if register and literal != resolved:
                _write(directory, alias_name, _bytes(Alias(project=str(resolved))))
        else:
            if not _same_path(Path(alias.project), resolved):
                raise conflicting()
    return resolved


def _reference_path(reference: Path) -> Path:
    return reference.parent.resolve() / reference.name


def _reservations(
    active: tuple[Path, Profile],
) -> Generator[tuple[Path, Binding, bool]]:
    slots, profile = active
    for path in _slot_paths(slots, profile):
        if path.exists():
            yield path, _read_binding(path, profile), True
        else:
            record = _read_reservation(path)
            if record is None:
                raise unavailable()
            yield path, record.initial, False


def _reference_claims(
    active: tuple[Path, Profile], reference: Path
) -> list[tuple[Path, Binding, bool]]:
    return [
        entry
        for entry in _reservations(active)
        if entry[1].reference is not None
        and _same_path(Path(entry[1].reference), reference)
    ]


def _check_reference_claim(
    active: tuple[Path, Profile], reference: Path | None, slot_path: Path
) -> None:
    if reference is not None and any(
        path != slot_path for path, _, _ in _reference_claims(active, reference)
    ):
        raise conflicting()


def preparation_selection(project: Path, slot: str) -> PreparationSelection:
    """Distinguish a fresh slot from an existing original without repairing it."""
    if private_path(project.resolve()):
        raise conflicting()
    with _profile(create=False) as active:
        project = _names(active, project, slot) if active else project.resolve()
        found = (
            _binding_for(active, project, slot, allow_pending=True) if active else None
        )
        seen = _observation(project)
        if found is None:
            marker = _marker_present(project)
            if active is None and marker:
                raise unavailable()
            if active is not None:
                _reject_moved_slot(active, project, slot, seen)
            if legacy_location(project) or (
                marker and (active is None or not _registered_project(active, project))
            ):
                raise conflicting()
        return PreparationSelection(
            project,
            slot,
            active[1].generation if active is not None else None,
            seen,
            _observation(project.parent) if found is None else None,
            found[1].identifier if found is not None else None,
        )


def _changed_preparation_destination() -> ProjectStorageError:
    return ProjectStorageError(
        "project_preparation_conflict",
        "The selected project or run slot changed during preparation. Check the saved run list before trying again.",
    )


def _same_preparation_destination(
    project: Path, selection: PreparationSelection
) -> bool:
    return (
        _same_path(project, selection.project)
        and _observation(project) == selection.observation
        and _observation(project.parent) == selection.parent
    )


def reserve(
    project: Path,
    slot: str,
    *,
    reference: Path | None = None,
    owner: Literal["cli", "rubric", "pairwise"] = "cli",
    existing_only: bool = False,
    selection: PreparationSelection | None = None,
    stage_fresh: Callable[[Path], None] | None = None,
    allow_batch_original: bool = True,
) -> ProjectLocation:
    if stage_fresh is not None and (
        selection is None or selection.original is not None or existing_only
    ):
        raise ValueError("Fresh source staging requires a verified fresh selection.")
    if (
        private_path(project.resolve())
        or reference is not None
        and private_path(_reference_path(reference))
    ):
        raise conflicting()
    requested = project.resolve()
    if not os.path.lexists(_anchor()) and _marker_present(requested):
        raise unavailable()
    with _profile(create=not existing_only) as active:
        if active is None:
            raise _no_saved_original()
        sidecar = _reference_path(reference) if reference is not None else None
        _check_reference_claim(
            active, sidecar, active[0] / _slot_name(project.resolve(), slot)
        )
        supplied = project
        project = _names(active, supplied, slot)
        if not allow_batch_original:
            saved = _binding_for(active, project, slot, allow_pending=True)
            if saved is not None and requires_batch_admission(saved[1].identifier):
                raise batch_preparation_conflict()
        if selection is not None:
            observed = _binding_for(active, project, slot, allow_pending=True)
            if (
                slot != selection.slot
                or not _same_path(project, selection.project)
                or (
                    selection.profile is not None
                    and selection.profile != active[1].generation
                )
                or (
                    selection.original
                    != (observed[1].identifier if observed is not None else None)
                )
                or (
                    observed is None
                    and not _same_preparation_destination(project, selection)
                )
            ):
                raise _changed_preparation_destination()
        found = _binding_for(active, project, slot, repair=not existing_only)
        if found is not None:
            path, binding = found
            if (
                binding.retired
                or not _same_bound_directory(project, binding.project)
                or not (
                    binding.reference is None
                    and sidecar is None
                    or binding.reference is not None
                    and sidecar is not None
                    and _same_path(Path(binding.reference), sidecar)
                )
                or binding.owner != owner
            ):
                raise conflicting()
            if not existing_only and binding.seal is not None:
                seen = _observation(project)
                if seen is not None and binding.directory is not None:
                    _verify_allocation(binding, seen)
            if existing_only:
                if not binding.published or binding.seal is None:
                    raise unavailable()
                _verify_project_reference(project, binding)
                return _location(path, binding)
        else:
            seen = _observation(project)
            _reject_moved_slot(active, project, slot, seen)
            if existing_only:
                if _registered_project(active, project) or _marker_present(project):
                    raise conflicting()
                raise _no_saved_original()
            if legacy_location(project) or (
                _marker_present(project) and not _registered_project(active, project)
            ):
                raise conflicting()
            if (project / PROJECT_MARKER / _slot_name(project, slot)).exists():
                raise unavailable()
            if sidecar is not None and os.path.lexists(sidecar):
                raise conflicting()
            slots, profile = active
            path = slots / _slot_name(project, slot)
            identity = seen.key if seen else None
            binding = Binding(
                project=str(project),
                slot=slot,
                owner=owner,
                reference=None if sidecar is None else str(sidecar),
                profile=profile.generation,
                identifier=_new_original(admitted_batch=stage_fresh is not None),
                directory=identity,
                creating_directory=identity is None,
            )
            if stage_fresh is not None:
                # Preserve the validated sources before making the original
                # visible in the roster. Recovery materializes this same bundle.
                assert selection is not None
                # Under the profile lock, an absent roster entry proves these
                # names have not been committed. Leave legacy staging alone.
                for orphan in path.parent.parent.glob(f".batch-stage-{path.name}-*"):
                    suffix = orphan.name.rsplit("-", 1)[-1]
                    if len(suffix) != 32 or any(
                        c not in "0123456789abcdef" for c in suffix
                    ):
                        continue
                    namespace.verify_private_path(orphan, _anchor())
                    shutil.rmtree(orphan)
                    sync_directory_path(orphan.parent)
                pending = _batch_pending(path, binding)
                pending.mkdir(mode=0o700)
                try:
                    stage_fresh(pending)
                    if not _same_preparation_destination(
                        _names(active, supplied, slot), selection
                    ):
                        raise _changed_preparation_destination()
                    if selection.parent is None:
                        raise _changed_preparation_destination()
                    with namespace.directory(pending, writable=True) as directory:
                        _write(
                            directory,
                            "batch-destination.json",
                            _bytes(
                                _BatchDestination(parent=selection.parent, project=seen)
                            ),
                        )
                except BaseException:
                    # This directory belongs to the current preparation and is
                    # unreachable from the roster until the reservation lands.
                    namespace.verify_private_path(pending, _anchor())
                    shutil.rmtree(pending)
                    sync_directory_path(pending.parent)
                    raise
            else:
                _record_allocation(binding, seen)
            reservation = Reservation(initial=binding)
            _save_reservation(path, reservation)
            binding = _complete_reservation(active, path, reservation)
        if found is not None and not binding.published and binding.seal is None:
            binding = _protect_destination(active, path, binding)
        if not _same_path(_names(active, supplied, slot, register=True), project):
            raise conflicting()
        return _location(path, binding)


def _no_saved_original() -> ProjectStorageError:
    return ProjectStorageError(
        "project_no_saved_original", "There is no saved original for this project."
    )


def _location(path: Path, binding: Binding) -> ProjectLocation:
    state: Literal[
        "reserved",
        "sealed",
        "published",
        "missing_reference",
        "conflicting",
        "unavailable",
        "retired",
    ]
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
        owner=binding.owner,
        original=binding.identifier,
        workspace=str(_workspace(path, binding)),
        reference=binding.reference,
        state=state,
        run_id=binding.catalog_run,
        seal=binding.seal,
    )


def lookup(
    project: Path, slot: str, *, verified: bool = False
) -> ProjectLocation | None:
    with _profile(create=False) as active:
        project = (
            _names(active, project, slot) if active is not None else project.resolve()
        )
        found = _binding_for(active, project, slot) if active is not None else None
        if found is None:
            if _marker_present(project) and (
                verified or active is None or not _registered_project(active, project)
            ):
                raise unavailable()
            return None
        path, binding = found
        if verified:
            assert active is not None
            _check_reference_claim(
                active, Path(binding.reference) if binding.reference else None, path
            )
            if not binding.published or binding.retired:
                raise unavailable()
            _verify_project_reference(project, binding)

        return _location(path, binding)


@contextmanager
def _project_directory(
    project: Path, *, create: bool = False, require_new: bool = False
) -> Generator[int]:
    with namespace.directory(project.parent) as parent:
        _verify_destination(project.parent, parent)
        with ExitStack() as stack:
            try:
                child = stack.enter_context(
                    namespace.child_directory(parent, project.name, writable=True)
                )
            except FileNotFoundError:
                pass
            else:
                if require_new:
                    raise _changed_preparation_destination()
                if create:
                    with namespace.directory(
                        project.parent, writable=True
                    ) as durable_parent:
                        if namespace.directory_identity(
                            parent
                        ) != namespace.directory_identity(durable_parent):
                            raise conflicting()
                        namespace.barrier(durable_parent)
                _verify_destination(project, child)
                yield child
                _verify_destination(project, child)
                return
        if not create:
            raise FileNotFoundError("The selected project folder is missing.")
        with namespace.directory(project.parent, writable=True) as writable_parent:
            if namespace.directory_identity(parent) != namespace.directory_identity(
                writable_parent
            ):
                raise conflicting()
            created = namespace.make_directory(writable_parent, project.name)
            if require_new and not created:
                raise _changed_preparation_destination()
            namespace.barrier(writable_parent)
            with namespace.child_directory(
                writable_parent, project.name, writable=True
            ) as child:
                _verify_destination(project, child)
                yield child
                _verify_destination(project, child)


def _verify_destination(project: Path, directory: int) -> None:
    if not _same_path(project.resolve(strict=True), project) or (
        namespace.named_identity(project) != namespace.directory_identity(directory)
    ):
        raise conflicting()


def _legacy_in_progress(directory: int) -> bool:
    # A direct client claims the authority.lock file before it can create the
    # database. Our directory at that exact name blocks a concurrent claim.
    entries = set(namespace.names(directory))
    if entries & {
        "authority.sqlite3",
        "authority.sqlite3-wal",
        "authority.sqlite3-shm",
        "authority-v1.json",
    }:
        return True
    for name in (_LEGACY_DATABASE, "authority.lock"):
        if name not in entries:
            continue
        try:
            with namespace.child_directory(directory, name):
                pass
        except OSError:
            return True
    return False


def _legacy_guard(directory: int) -> None:
    if _legacy_in_progress(directory):
        raise conflicting()
    for name in (ORDINARY_PROJECT_CLAIM, _LEGACY_DATABASE, "authority.lock"):
        namespace.make_directory(directory, name)
        with namespace.child_directory(directory, name):
            pass
    if _legacy_in_progress(directory):
        raise conflicting()


def _direct_destination_claim(directory: int) -> bytes | None:
    try:
        with namespace.read(directory, ORDINARY_PROJECT_CLAIM) as descriptor:
            if stat.S_ISREG(os.fstat(descriptor).st_mode):
                return os.read(descriptor, len(STANDALONE_MANAGED_CLAIM) + 1)
    except OSError:
        pass
    return None


def _complete_reservation(
    active: tuple[Path, Profile], path: Path, reservation: Reservation
) -> Binding:
    binding = _logged_view(reservation.initial, reservation)
    project = Path(binding.project)
    create = binding.creating_directory and binding.directory is None
    try:
        pending = _batch_pending(path, binding)
        checked_batch = None
        if os.path.lexists(pending):
            namespace.verify_private_path(pending, _anchor())
            with namespace.directory(pending) as directory:
                checked_batch = _read(
                    directory, "batch-destination.json", _BatchDestination
                )
        elif binding.original_slot is None and requires_batch_admission(
            binding.identifier
        ):
            raise unavailable()
        published = (
            _publish_batch_folder(project, pending, checked_batch.parent)
            if create and checked_batch is not None
            else None
        )
        destination = (
            _checked_published_folder(project, published)
            if published is not None
            else _project_directory(
                project,
                create=create,
                require_new=create
                and os.path.lexists(_pending_preparation(path, binding)),
            )
        )
        with destination as directory:
            seen = _observe(directory)
            if checked_batch is not None:
                expected = checked_batch.project or published
                if expected is None:
                    with namespace.directory(pending) as private:
                        expected = _read(
                            private, "project-folder.json", _BatchFolderPublication
                        ).child
                if (
                    seen != expected
                    or _observation(project.parent) != checked_batch.parent
                ):
                    raise _changed_preparation_destination()
                if reservation.initial.directory is not None:
                    _record_allocation(binding, seen)
            if binding.directory is not None:
                _verify_allocation(binding, seen)
            else:
                try:
                    _reject_moved_slot(active, project, binding.slot, seen)
                except ProjectStorageError as error:
                    if error.project_code == "project_moved" and checked_batch is None:
                        # No directory identity or public guard has been committed
                        # for this intent. The observed child belongs to another.
                        _discard_unmaterialized_reservation(path, reservation)
                    raise
                binding = binding.model_copy(
                    update={"directory": seen.key, "creating_directory": False}
                )
            if reservation.initial.directory is None:
                _record_allocation(binding, seen)
                reservation = reservation.model_copy(update={"initial": binding})
                _save_reservation(path, reservation, replace=True)
            _check_marker_version(directory)
            try:
                _guard(directory)
            except (OSError, ProjectStorageError):
                entries = set(namespace.names(directory))
                if (
                    checked_batch is None
                    and not any(
                        name.startswith(_PROJECT_MARKER_PREFIX) for name in entries
                    )
                    and _direct_destination_claim(directory)
                    in {
                        b"",
                        STANDALONE_MANAGED_CLAIM,
                    }
                ):
                    _discard_unmaterialized_reservation(path, reservation)
                    raise conflicting() from None
                raise
    except OSError as exc:
        raise _publication_error(exc) from exc
    _insert_binding(path, binding)
    return binding


@contextmanager
def _checked_published_folder(project: Path, expected: _Observation) -> Generator[int]:
    with _project_directory(project) as directory:
        if _observe(directory) != expected:
            raise _changed_preparation_destination()
        yield directory


def _publish_batch_folder(
    project: Path, pending: Path, expected_parent: _Observation
) -> _Observation:
    """Publish only the directory whose identity was saved before visibility."""
    namespace.verify_private_path(pending, _anchor())
    with (
        namespace.directory(pending, writable=True) as private,
        namespace.directory(project.parent, writable=True) as parent,
    ):
        _verify_destination(project.parent, parent)
        if _observe(parent) != expected_parent:
            raise _changed_preparation_destination()
        try:
            receipt = _read(private, "project-folder.json", _BatchFolderPublication)
        except FileNotFoundError:
            if _observation(project) is not None:
                raise _changed_preparation_destination() from None
            source = ".judgmentllm-stage-" + uuid.uuid4().hex
            if not namespace.make_directory(parent, source):
                raise _changed_preparation_destination() from None
            with namespace.child_directory(parent, source, writable=True) as child:
                receipt = _BatchFolderPublication(
                    source=source, parent=_observe(parent), child=_observe(child)
                )
            namespace.barrier(parent)
            _write(private, "project-folder.json", _bytes(receipt))
        if _observe(parent) != receipt.parent:
            raise _changed_preparation_destination()
        seen = _observation(project)
        if seen is None:
            with namespace.child_directory(parent, receipt.source) as child:
                if _observe(child) != receipt.child:
                    raise _changed_preparation_destination()
                try:
                    if sys.platform == "win32":
                        windows.rename_directory_exclusive(
                            parent, receipt.source, project.name
                        )
                    else:
                        rename_directory_exclusive(parent, receipt.source, project.name)
                except FileExistsError as exc:
                    raise _changed_preparation_destination() from exc
        elif seen != receipt.child:
            raise _changed_preparation_destination()
        namespace.barrier(parent)
        return receipt.child


def _bind_directory(
    active: tuple[Path, Profile], path: Path, binding: Binding, directory: int
) -> Binding:
    seen = _observe(directory)
    if binding.directory is not None:
        _verify_allocation(binding, seen)
        return binding
    record = _read_reservation(path)
    if record is None:
        raise unavailable()
    binding = _logged_view(binding, record)
    if binding.directory is not None:
        _verify_allocation(binding, seen)
    else:
        _reject_moved_slot(active, Path(binding.project), binding.slot, seen)
        binding = binding.model_copy(
            update={"directory": seen.key, "creating_directory": False}
        )
    if record.initial.directory is None:
        _record_allocation(binding, seen)
        _save_reservation(
            path, record.model_copy(update={"initial": binding}), replace=True
        )
    _save_binding(path, binding)
    return binding


def _protect_destination(
    active: tuple[Path, Profile], path: Path, binding: Binding
) -> Binding:
    project = Path(binding.project)
    create = False
    if binding.creating_directory:
        record = _read_reservation(path)
        if record is None:
            raise unavailable()
        create = _logged_view(binding, record).directory is None
    try:
        with _project_directory(project, create=create) as directory:
            binding = _bind_directory(active, path, binding, directory)
            _check_marker_version(directory)
            _guard(directory)
    except OSError as exc:
        raise _publication_error(exc) from exc
    return binding


def _guard(directory: int) -> None:
    _legacy_guard(directory)
    namespace.make_directory(directory, "authority")
    with namespace.child_directory(directory, "authority", writable=True) as child:
        _legacy_guard(child)
        namespace.barrier(child)
    namespace.barrier(directory)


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
        with namespace.directory(reference.parent, writable=True) as parent:
            _verify_destination(reference.parent, parent)
            _ensure_locator(parent, reference.name, binding)
            _verify_destination(reference.parent, parent)


def _publish(active: tuple[Path, Profile], path: Path, binding: Binding) -> Binding:
    project = Path(binding.project)
    try:
        with _project_directory(project) as directory:
            _check_marker_version(directory)
            binding = _bind_directory(active, path, binding, directory)
            _guard(directory)
            namespace.make_directory(directory, PROJECT_MARKER)
            with namespace.child_directory(
                directory, PROJECT_MARKER, writable=True
            ) as marks:
                # Slot names are derived from the public run slot, not interpreted as paths.
                marker_name = _slot_name(project, binding.slot)
                _ensure_locator(marks, marker_name, binding)
            namespace.barrier(directory)
            _published_reference(binding, project)
    except (OSError, ValidationError, ValueError) as exc:
        raise _publication_error(exc) from exc
    saved = binding.model_copy(update={"published": True})
    _save_binding(path, saved)
    return saved


def _publication_error(error: BaseException) -> ProjectStorageError:
    number = getattr(error, "errno", None)
    winerror = getattr(error, "winerror", None)
    if number in {errno.ENOSPC, errno.EDQUOT} or winerror in {39, 112}:
        return ProjectStorageError(
            "project_volume_full",
            "The project volume has no space for its reference. The private original has been retained.",
            retryable=True,
        )
    if number in {errno.EROFS, errno.EACCES, errno.EPERM}:
        return ProjectStorageError(
            "project_not_writable",
            "The project folder could not be written. Use the saved original while its location is unavailable.",
            retryable=True,
        )
    if number in {errno.ENOTSUP, errno.EXDEV}:
        return ProjectStorageError(
            "project_volume_unsupported",
            "The project volume could not safely publish a reference. The private original has been retained.",
        )
    return ProjectStorageError(
        "project_publication_failed",
        "Could not safely write the run reference. Reopen the saved original to finish publication.",
        retryable=True,
    )


def _open_catalog(binding: Binding, workspace: Path) -> Path:
    location = binding.catalog_location
    if location is None:
        raise unavailable()
    result = workspace / location
    if result.resolve(strict=True) != result or not result.is_relative_to(workspace):
        raise unavailable()
    if sys.platform != "linux":
        namespace.verify_private_path(result, _anchor())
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
        assert active is not None
        _check_reference_claim(
            active, Path(binding.reference) if binding.reference else None, path
        )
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
            if active[1].roster_identity is not None:
                record = _read_reservation(path)
                if record is None:
                    raise unavailable()
                if not record.materialized or binding.directory is None:
                    _verify_resume(binding, record)
            binding = binding.model_copy(update=update)
            _save_binding(path, binding)
        elif any(getattr(binding, key) != value for key, value in update.items()):
            raise conflicting()
        return _location(path, _publish(active, path, binding))


def _verify_project_reference(project: Path, binding: Binding) -> None:
    try:
        with namespace.directory(project) as directory:
            _check_marker_version(directory)
            _verify_allocation(binding, _observe(directory))
            with (
                namespace.child_directory(directory, _LEGACY_DATABASE),
                namespace.child_directory(directory, "authority.lock"),
            ):
                pass
            with (
                namespace.child_directory(directory, "authority") as authority,
                namespace.child_directory(authority, _LEGACY_DATABASE),
                namespace.child_directory(authority, "authority.lock"),
            ):
                pass
            with namespace.child_directory(directory, PROJECT_MARKER) as handle:
                marker = _read(handle, _slot_name(project, binding.slot), Locator)
            if marker.reference != binding.identifier:
                raise conflicting()
            _verify_destination(project, directory)
        if binding.reference is not None:
            reference = Path(binding.reference)
            with namespace.directory(reference.parent) as parent:
                marker = _read(parent, reference.name, Locator)
                if marker.reference != binding.identifier:
                    raise conflicting()
                _verify_destination(reference.parent, parent)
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
            for candidate in _slot_paths(slots, profile):
                if not candidate.exists():
                    continue
                row = _read_binding(candidate, profile)
                if _same_path(Path(row.project), project) and row.catalog_run == slot:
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
        assert active is not None
        _check_reference_claim(
            active, Path(binding.reference) if binding.reference else None, path
        )
        _verify_project_reference(project, binding)
        return binding, _open_catalog(binding, _workspace(path, binding))


@contextmanager
def preparation_lock(
    location: ProjectLocation | Path, *, shared: bool = False
) -> Generator[Path]:
    path = location if isinstance(location, Path) else Path(location.workspace).parent
    lock = _create_lock(path, "preparation.lock")
    with _lock_descriptor(lock) as fd:
        if sys.platform == "win32":
            try:
                with windows.lock(fd, shared=shared, wait_seconds=30):
                    yield path
            except TimeoutError as exc:
                raise ProjectStorageError(
                    "project_busy",
                    "The saved run storage is busy. Try the same original shortly.",
                    retryable=True,
                ) from exc
            return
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


def _private_size(path: Path) -> int:
    total = 0
    for root, directories, files in os.walk(path, followlinks=False):
        folder = Path(root)
        directories[:] = [
            name
            for name in directories
            if not (child := folder / name).is_symlink()
            and not getattr(child.lstat(), "st_file_attributes", 0) & 0x400
        ]
        for name in files:
            info = (folder / name).lstat()
            if (
                stat.S_ISREG(info.st_mode)
                and not getattr(info, "st_file_attributes", 0) & 0x400
            ):
                total += info.st_size
    return total


def inventory(project: Path | None = None) -> tuple[ProjectLocation, ...]:
    project = project.resolve() if project is not None else None
    with _profile(create=False) as active:
        if active is None:
            if project is not None and _marker_present(project):
                raise unavailable()
            return ()
        records = list(_reservations(active))
        references = Counter(
            namespace.path_key(Path(binding.reference))
            for _, binding, _ in records
            if binding.reference is not None
        )
        runs: list[ProjectLocation] = []
        for path, binding, materialized in records:
            selected = Path(binding.project)
            if project is not None and not (
                _same_path(selected, project) or selected.is_relative_to(project)
            ):
                continue
            row = _location(path, binding)
            if not materialized:
                record = _read_reservation(path)
                row = row.model_copy(
                    update={
                        "state": "unavailable"
                        if record and record.materialized
                        else "reserved"
                    }
                )
            elif not binding.retired:
                if binding.published:
                    try:
                        _verify_project_reference(selected, binding)
                    except ProjectStorageError as error:
                        state = (
                            "missing_reference"
                            if error.project_code == "project_reference_missing"
                            else "conflicting"
                        )
                        row = row.model_copy(update={"state": state})
                workspace = Path(row.workspace)
                if binding.seal is not None:
                    try:
                        _open_catalog(binding, workspace)
                    except (OSError, ProjectStorageError):
                        row = row.model_copy(update={"state": "unavailable"})
                    else:
                        row = row.model_copy(update={"recovery_path": row.workspace})
                if binding.original_slot is None:
                    try:
                        row = row.model_copy(
                            update={"authority_bytes": _private_size(path)}
                        )
                    except OSError:
                        pass
            if (
                row.state != "unavailable"
                and binding.reference is not None
                and references[namespace.path_key(Path(binding.reference))] > 1
            ):
                row = row.model_copy(update={"state": "conflicting"})
            runs.append(row)
        if project is not None and _marker_present(project) and not runs:
            raise unavailable()
        return tuple(runs)


def cursor_after(project: Path | None, row: ProjectLocation) -> str:
    scope = namespace.path_key(project.resolve()) if project is not None else None
    after = (namespace.path_key(Path(row.project)), row.slot, row.original)
    raw = json.dumps({"scope": scope, "after": after}).encode()
    return "projects:" + base64.urlsafe_b64encode(raw).decode()


def page(
    rows: tuple[ProjectLocation, ...],
    project: Path | None,
    limit: int,
    cursor: str | None,
) -> tuple[tuple[ProjectLocation, ...], str | None]:
    def key(row: ProjectLocation) -> tuple[str, str, str]:
        return namespace.path_key(Path(row.project)), row.slot, row.original

    scope = namespace.path_key(project.resolve()) if project is not None else None
    ordered = sorted(rows, key=key)
    if cursor is not None:
        try:
            raw = base64.urlsafe_b64decode(cursor.removeprefix("projects:")).decode()
            data = json.loads(raw)
            candidate = cast(object, data["after"])
            if data["scope"] != scope or not isinstance(candidate, list):
                raise ValueError
            previous = cast(list[object], candidate)
            if len(previous) != 3 or not all(
                isinstance(value, str) for value in previous
            ):
                raise ValueError
            after = cast(list[str], previous)
            ordered = [row for row in ordered if list(key(row)) > after]
        except (KeyError, TypeError, ValueError) as error:
            raise LifecycleError(
                "validation", "The project cursor does not match this listing."
            ) from error
    selected = tuple(ordered[:limit])
    next_cursor = None
    if len(ordered) > limit:
        next_cursor = cursor_after(project, selected[-1])
    return selected, next_cursor


def lookup_reference(
    reference: Path, *, preparing: bool = False
) -> ProjectLocation | None:
    requested = _reference_path(reference)
    with _profile(create=False) as active:
        if active is None:
            return None
        claims = _reference_claims(active, requested)
        if len(claims) > 1:
            raise conflicting()
        if claims:
            path, binding, materialized = claims[0]
            if binding.retired or not materialized:
                raise unavailable()
            if not preparing:
                if not binding.published:
                    raise unavailable()
                _verify_project_reference(Path(binding.project), binding)
            return _location(path, binding)
    return None


def find_original(
    identifier: str, *, retired: bool = False
) -> tuple[ProjectLocation, Binding, Path]:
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
                if saved.seal is None or (saved.retired and not retired):
                    raise unavailable()
                workspace = _workspace(candidate)
                return (
                    _location(candidate, saved),
                    saved,
                    workspace if saved.retired else _open_catalog(saved, workspace),
                )
    raise unavailable()


def attach(
    original: str,
    project: Path,
    slot: str,
    *,
    expected_seal: str,
    reference: Path | None = None,
) -> ProjectLocation:
    """Publish a new local view of one existing original."""
    with _profile(create=False) as active:
        if active is None:
            raise unavailable()
        slots, profile = active
        sidecar = _reference_path(reference) if reference is not None else None
        _check_reference_claim(
            active, sidecar, slots / _slot_name(project.resolve(), slot)
        )
        supplied = project
        project = _names(active, supplied, slot)
        if private_path(project) or (sidecar is not None and private_path(sidecar)):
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
            if legacy_location(project) or (
                sidecar is not None and os.path.lexists(sidecar)
            ):
                raise conflicting()
            seen = _observation(project)
            if _marker_present(project) and not _registered_project(active, project):
                # A verified local selection can reattach the identical moved
                # directory. A copied marker cannot establish directory identity.
                if seen is None:
                    raise conflicting()
                _verify_allocation(original_binding, seen)
            path = slots / _slot_name(project, slot)
            binding = original_binding.model_copy(
                update={
                    "project": str(project),
                    "slot": slot,
                    "original_slot": original_path.name,
                    "reference": str(sidecar) if sidecar is not None else None,
                    "directory": seen.key if seen else None,
                    "creating_directory": seen is None,
                    "published": False,
                }
            )
            _record_allocation(binding, seen)
            _insert_binding(path, binding)
        else:
            path, binding = found
            if (
                binding.identifier != original
                or not _same_bound_directory(project, binding.project)
                or binding.seal != expected_seal
                or binding.reference != (str(sidecar) if sidecar is not None else None)
                or binding.retired
            ):
                raise conflicting()
        if not binding.published:
            binding = _protect_destination(active, path, binding)
        else:
            _verify_project_allocation(binding)
        if not _same_path(_names(active, supplied, slot, register=True), project):
            raise conflicting()
        return _location(path, _publish(active, path, binding))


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


def renew_retired_slot(identifier: str, expected_seal: str) -> ProjectLocation:
    """Explicitly authorize a fresh identity after the prior slot was retired."""
    with _profile(create=True) as active:
        assert active is not None
        slots, profile = active
        archive = slots.parent / "retirements"
        archive.mkdir(mode=0o700, exist_ok=True)
        namespace.verify_private_path(archive, _anchor())
        if len(identifier) != 32 or any(
            c not in "0123456789abcdef" for c in identifier
        ):
            raise conflicting()
        with namespace.directory(archive, writable=True) as directory:
            try:
                previous = _read(directory, identifier, Binding)
            except FileNotFoundError:
                previous = None
                for path in _slot_paths(slots, profile):
                    if path.exists():
                        saved = _read_binding(path, profile)
                        if (
                            saved.identifier == identifier
                            and saved.original_slot is None
                        ):
                            previous = saved
                            break
                if (
                    previous is None
                    or not previous.retired
                    or previous.seal != expected_seal
                ):
                    raise unavailable() from None
                old_slot = slots / _slot_name(Path(previous.project), previous.slot)
                if any(
                    entry.name not in {"binding.json", "preparation.lock"}
                    for entry in old_slot.iterdir()
                ):
                    raise ProjectStorageError(
                        "project_retirement_pending",
                        "Finish deletion of the retired original before creating another run.",
                    ) from None
                _write(directory, identifier, _bytes(previous))
        if (
            previous.profile != profile.generation
            or previous.seal != expected_seal
            or not previous.retired
        ):
            raise unavailable()
        project = Path(previous.project)
        path = slots / _slot_name(project, previous.slot)
        marker = project / PROJECT_MARKER / path.name
        if os.path.lexists(marker) or (
            previous.reference is not None and os.path.lexists(previous.reference)
        ):
            raise ProjectStorageError(
                "project_reference_retired",
                "Remove the retired project reference and its named locator before authorizing a new run here.",
            )
        reservation = _read_reservation(path)
        saved = _read_binding(path, profile)
        if reservation is not None and reservation.renewed_from == identifier:
            upcoming = reservation.initial
            if saved.identifier == upcoming.identifier:
                if not reservation.materialized:
                    _verify_resume(saved, reservation)
                    _save_reservation(
                        path,
                        reservation.model_copy(update={"materialized": True}),
                        replace=True,
                    )
                return _location(path, saved)
            _verify_resume(upcoming, reservation)
        else:
            if saved != previous:
                raise conflicting()
            if legacy_location(project):
                raise conflicting()
            seen = _observation(project)
            if seen is not None:
                _verify_allocation(previous, seen)
            identity = seen.key if seen else None
            upcoming = Binding(
                profile=profile.generation,
                identifier=uuid.uuid4().hex,
                project=previous.project,
                slot=previous.slot,
                owner=previous.owner,
                reference=previous.reference,
                directory=identity,
                creating_directory=identity is None,
            )
            _record_allocation(upcoming, seen)
            reservation = Reservation(initial=upcoming, renewed_from=identifier)
            _save_reservation(path, reservation, replace=True)
        if saved != previous:
            raise conflicting()
        _save_binding(path, upcoming)
        _save_reservation(
            path, reservation.model_copy(update={"materialized": True}), replace=True
        )
        return _location(path, upcoming)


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
