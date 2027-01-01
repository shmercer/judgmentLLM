"""Qualified native storage checks and stable descriptors for managed authority."""

from __future__ import annotations

import errno
import os
import stat
import sys
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from time import monotonic, sleep

from judgmentllm.persistence.models import IntegrityError, OwnershipError
from judgmentllm.persistence.namespace import (
    apfs_object_generation,
    apfs_volume_uuid,
    require_local_apfs,
)

FileIdentity = tuple[int, int]


class AuthorityVolumeError(IntegrityError):
    """An active run store could not be qualified for this location."""


def _not_redirected(info: os.stat_result) -> bool:
    return not stat.S_ISLNK(info.st_mode) and not (
        getattr(info, "st_file_attributes", 0) & 0x400
    )


def identity(info: os.stat_result) -> FileIdentity:
    if not info.st_ino or not _not_redirected(info):
        raise IntegrityError("Managed store path has no trusted file identity.")
    return info.st_dev, info.st_ino


def named_identity(path: Path) -> FileIdentity:
    return identity(path.lstat())


def apfs_directory_volume(path: Path, expected: FileIdentity) -> str:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        require_local_apfs(fd)
        volume = apfs_volume_uuid(fd, persistent_objects=True)
        if identity(os.fstat(fd)) != expected or named_identity(path) != expected:
            raise IntegrityError("Managed APFS directory changed during inspection.")
        return volume
    finally:
        os.close(fd)


def checked_apfs_generation(path: Path, expected: FileIdentity) -> tuple[int, int]:
    # Catalog and WAL names can be inspected while SQLite is open. Do not open
    # a second descriptor whose close could release SQLite's POSIX locks.
    generation = apfs_object_generation(path, expected[1])
    if named_identity(path) != expected:
        raise IntegrityError("Managed APFS object changed during inspection.")
    return generation


def require_separate_output(store: Path, destination: Path) -> None:
    """Keep detached files outside the active directory and its aliases."""
    active = store.resolve(strict=True)
    original = active.stat()
    destination = destination.resolve()
    if (
        destination.is_relative_to(active)
        or active.is_relative_to(destination)
        or any(
            parent.exists() and os.path.samestat(parent.stat(), original)
            for parent in (destination, *destination.parents)
        )
    ):
        raise IntegrityError("Choose a destination outside the active run store.")


def verify_trusted_directory(path: Path) -> None:
    """Require a real local ancestry before opening authority-bearing names."""
    for part in (*reversed(path.parents), path):
        info = part.lstat()
        if not _not_redirected(info) or not stat.S_ISDIR(info.st_mode):
            raise IntegrityError("Select a local store without redirected directories.")
        if os.name == "posix" and (
            info.st_uid not in {0, os.geteuid()}
            or (
                info.st_mode & 0o022
                and not (info.st_uid == 0 and info.st_mode & stat.S_ISVTX)
            )
        ):
            raise IntegrityError(
                "Select a local store with trusted directory permissions."
            )


def linux_mount(fd: int) -> tuple[str, set[str]] | None:
    # mountinfo can distinguish ext4 from ext2/ext3 and identify bind mounts.
    # The fdinfo mount ID binds the classification to the opened directory.
    with Path(f"/proc/self/fdinfo/{fd}").open(encoding="ascii") as info:
        mount_id = next(
            (line.split()[1] for line in info if line.startswith("mnt_id:")), None
        )
    with Path("/proc/self/mountinfo").open(
        encoding="utf-8", errors="surrogateescape"
    ) as mounts:
        for line in mounts:
            left, _, right = line.partition(" - ")
            fields = left.split()
            if not fields or fields[0] != mount_id or len(fields) < 6:
                continue
            filesystem, _, options = right.rstrip("\n").partition(" ")
            super_options = options.rsplit(" ", 1)[-1]
            mount_options = set(fields[5].split(",")) | set(super_options.split(","))
            return filesystem, mount_options
    return None


def _require_ext4(fd: int) -> None:
    mount = linux_mount(fd)
    if (
        mount is not None
        and mount[0] == "ext4"
        and not mount[1] & {"ro", "nobarrier", "barrier=0"}
    ):
        return
    raise OSError(
        errno.ENOTSUP, "Managed run storage requires writable ext4 with barriers."
    )


def qualify_volume(path: Path) -> None:
    try:
        verify_trusted_directory(path)
        if sys.platform == "win32":
            from judgmentllm.persistence._windows_namespace import require_local_ntfs

            require_local_ntfs(path)
        else:
            fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                match sys.platform:
                    case "linux":
                        _require_ext4(fd)
                    case "darwin":
                        require_local_apfs(fd)
                    case _:
                        raise OSError(
                            errno.ENOTSUP, "Managed run storage is unsupported here."
                        )
            finally:
                os.close(fd)
    except (IntegrityError, OSError) as exc:
        filesystem = {
            "linux": "ext4 with barriers",
            "darwin": "APFS",
            "win32": "fixed NTFS",
        }.get(sys.platform, "a qualified filesystem")
        raise AuthorityVolumeError(
            "Choose a private writable directory owned by your account on local "
            f"{filesystem} for active run storage. Use the original run directory "
            "when recovering existing execution."
        ) from exc


def sync_file(fd: int) -> None:
    """Propagate the checked file barrier without SQLite's Darwin fallback."""
    os.fsync(fd)
    if sys.platform == "darwin":
        import fcntl

        fcntl.fcntl(fd, getattr(fcntl, "F_FULLFSYNC", 51))


@contextmanager
def verified_descriptor(
    path: Path, expected: FileIdentity | None = None, *, writable: bool = True
) -> Generator[int]:
    before = named_identity(path)
    if expected is not None and before != expected:
        raise IntegrityError("Managed store file identity changed.")
    mode = os.O_RDWR if writable else os.O_RDONLY
    fd = os.open(
        path,
        mode
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_BINARY", 0),
    )
    try:
        info = os.fstat(fd)
        if (
            not stat.S_ISREG(info.st_mode)
            or identity(info) != before
            or named_identity(path) != before
        ):
            raise IntegrityError("Managed store file identity changed while opening.")
        yield fd
    finally:
        os.close(fd)


CATALOG_LOCK_RETRY_SECONDS = 0.01


@contextmanager
def catalog_lock(fd: int, *, wait_seconds: float = 0) -> Generator[None]:
    """Acquire the stable store-wide lock for a local checked transition."""
    deadline = monotonic() + wait_seconds
    while True:
        try:
            if sys.platform == "win32":
                import msvcrt

                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in {errno.EAGAIN, errno.EACCES, errno.EDEADLK}:
                raise
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise OwnershipError(
                    "Managed store is busy. Retry the local operation."
                ) from exc
            sleep(min(CATALOG_LOCK_RETRY_SECONDS, remaining))
        else:
            break
    pid = os.getpid()
    try:
        yield
    finally:
        if pid != os.getpid():
            raise OwnershipError("Managed store lock belongs to another process.")
        if sys.platform == "win32":
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(fd, fcntl.LOCK_UN)
