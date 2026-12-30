"""Native directory-relative operations for protected project references."""

from __future__ import annotations

import ctypes
import os
import stat
import struct
import sys
import unicodedata
import uuid
from collections.abc import Generator, Iterable
from contextlib import contextmanager
from pathlib import Path

from judgmentllm.persistence import _windows_project_namespace as windows
from judgmentllm.persistence._authority_io import (
    linux_mount,
    sync_file,
    verify_trusted_directory,
)
from judgmentllm.persistence.namespace import apfs_volume_uuid, sync_directory

PROJECT_PROTOCOL = "private-project-storage-v1"
BATCH_ADMISSION_PROTOCOL = "managed-batch-admission-v1"
ORDINARY_PROJECT_CLAIM_PROTOCOL = "ordinary-project-claim-v1"


def supported() -> bool:
    return sys.platform == "win32" or (
        sys.platform in {"linux", "darwin"}
        and {os.open, os.link, os.mkdir} <= os.supports_dir_fd
    )


def path_key(path: Path) -> str:
    value = str(path)
    if sys.platform == "win32":
        return os.path.normcase(value)
    if sys.platform == "darwin":
        # A slot must also be stable before publication and when its volume
        # is absent. Conservatively share a slot for case/canonical aliases.
        return unicodedata.normalize("NFD", value).casefold()
    return value


@contextmanager
def directory(path: Path, *, writable: bool = False) -> Generator[int]:
    if sys.platform == "win32":
        with windows.directory(path, writable=writable) as handle:
            yield handle
        return
    # Resolve intentional user aliases before calling this function. Traverse
    # every component without following a link introduced after resolution.
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(path.anchor, flags)
    try:
        for name in path.parts[1:]:
            child = os.open(name, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


@contextmanager
def child_directory(
    parent: int, name: str, *, writable: bool = False
) -> Generator[int]:
    if sys.platform == "win32":
        with windows.child_directory(parent, name, writable=writable) as handle:
            yield handle
        return
    fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
    try:
        yield fd
    finally:
        os.close(fd)


def make_directory(parent: int, name: str) -> bool:
    if sys.platform == "win32":
        return windows.make_directory(parent, name)
    try:
        os.mkdir(name, mode=0o700, dir_fd=parent)
    except FileExistsError:
        return False
    return True


def directory_identity(descriptor: int) -> tuple[int, int]:
    if sys.platform == "win32":
        return windows.directory_identity(descriptor)
    info = os.fstat(descriptor)
    if sys.platform == "darwin":
        # APFS device numbers may change after a remount.
        return int(apfs_volume_uuid(descriptor), 16), info.st_ino
    return info.st_dev, info.st_ino


def named_identity(path: Path) -> tuple[int, int]:
    with directory(path) as handle:
        return directory_identity(handle)


def ext4_birth(descriptor: int, key: tuple[int, int]) -> tuple[int, int] | None:
    """Optional allocation evidence from the same open project directory."""
    if sys.platform != "linux":
        return None
    try:
        mount = linux_mount(descriptor)
        if mount is None or mount[0] != "ext4":
            return None
        statx = ctypes.CDLL(None, use_errno=True).statx
    except (AttributeError, OSError):
        return None
    # Linux UAPI struct statx has a fixed 256-byte, native-endian layout.
    # Request STATX_TYPE | STATX_INO | STATX_BTIME on the pinned descriptor.
    requested = 0x001 | 0x100 | 0x800
    buffer = (ctypes.c_uint64 * 32)()
    statx.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_uint,
        ctypes.c_void_p,
    ]
    statx.restype = ctypes.c_int
    if statx(descriptor, b"", 0x1000, requested, buffer) != 0:  # AT_EMPTY_PATH
        return None
    data = bytes(buffer)
    (mask,) = struct.unpack_from("=I", data)
    if mask & requested != requested:
        return None
    (mode,) = struct.unpack_from("=H", data, 28)
    (inode,) = struct.unpack_from("=Q", data, 32)
    major, minor = struct.unpack_from("=II", data, 136)
    if not stat.S_ISDIR(mode) or (major, minor, inode) != (
        os.major(key[0]),
        os.minor(key[0]),
        key[1],
    ):
        raise OSError("The project directory identity could not be verified.")
    seconds, nanos = struct.unpack_from("=qI", data, 80)
    if seconds <= 0 or nanos >= 1_000_000_000:
        return None
    return seconds, nanos


def barrier(descriptor: int) -> None:
    if sys.platform == "win32":
        windows.sync_directory(descriptor)
    else:
        sync_directory(descriptor)


def names(descriptor: int) -> Iterable[str]:
    if sys.platform == "win32":
        return windows.names(descriptor)
    return os.listdir(descriptor)


@contextmanager
def read(descriptor: int, name: str) -> Generator[int]:
    if sys.platform == "win32":
        with windows.read_file(descriptor, name) as fd:
            yield fd
        return
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=descriptor)
    try:
        yield fd
    finally:
        os.close(fd)


def write(directory: int, name: str, data: bytes, *, replace: bool = False) -> None:
    temporary = ".stage-" + uuid.uuid4().hex
    if sys.platform == "win32":
        windows.publish(directory, temporary, name, data, replace=replace)
        return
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
    finally:
        try:
            unlink(directory, temporary)
        except FileNotFoundError:
            pass
    barrier(directory)


def unlink(directory: int, name: str) -> None:
    if sys.platform == "win32":
        windows.unlink(directory, name)
    else:
        os.unlink(name, dir_fd=directory)


def verify_private_path(path: Path, boundary: Path) -> None:
    if sys.platform == "win32":
        windows.verify_private_path(path, boundary=boundary)
        return
    verify_trusted_directory(path)
    if sys.platform == "darwin":
        from judgmentllm.persistence._darwin_project_acl import check_acl

        for component in (*reversed(path.parents), path):
            with directory(component) as descriptor:
                check_acl(descriptor, private=component.is_relative_to(boundary))
    if path.is_relative_to(boundary) and (
        path.stat().st_uid != os.geteuid() or path.stat().st_mode & 0o077
    ):
        raise PermissionError(
            "Project authority directory is not private to the current account."
        )


def create_private_boundary(
    path: Path, *, enclosing_boundary: Path | None = None
) -> None:
    if enclosing_boundary is not None and not path.parent.is_relative_to(
        enclosing_boundary
    ):
        raise ValueError("The directory must be within its private authority boundary.")
    verify_private_path(path.parent, enclosing_boundary or path)
    if sys.platform == "win32":
        with (
            windows.private_descriptor() as security,
            directory(path.parent, writable=True) as parent,
        ):
            if windows.make_directory(parent, path.name, security=security):
                barrier(parent)
    else:
        with directory(path.parent) as parent:
            if make_directory(parent, path.name):
                barrier(parent)


def default_base() -> Path:
    if sys.platform == "win32":
        return windows.private_base()
    import pwd

    # A launcher environment can change HOME, but cannot select another
    # authority profile for the same local account.
    return Path(pwd.getpwuid(os.geteuid()).pw_dir)
