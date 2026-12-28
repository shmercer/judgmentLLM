"""Native building blocks for immutable publication on qualified volumes."""

from __future__ import annotations

import ctypes
import errno
import os
import platform
import struct
import sys
from collections.abc import Callable
from functools import cache
from pathlib import Path

ORDINARY_PROJECT_CLAIM = ".judgmentllm-ordinary-claim-v1"
STANDALONE_MANAGED_CLAIM = b"standalone-managed-v1\n"


def native_io_path(path: Path) -> Path:
    """Apply Windows' extended spelling only at the local filesystem boundary."""
    if os.name != "nt" or not path.is_absolute():
        return path
    name = str(path)
    if name.startswith(("\\\\?\\", "\\\\.\\")):
        return path
    if name.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + name[2:])
    return Path("\\\\?\\" + name)


class _DarwinStatFS(ctypes.Structure):
    # __DARWIN_STRUCT_STATFS64 from <sys/mount.h>. The two 64-bit Darwin
    # architectures use this layout and expose different libc symbol names.
    _fields_ = [
        ("block_size", ctypes.c_uint32),
        ("io_size", ctypes.c_int32),
        ("block_counts", ctypes.c_uint64 * 5),
        ("filesystem_id", ctypes.c_int32 * 2),
        ("owner", ctypes.c_uint32),
        ("type", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("subtype", ctypes.c_uint32),
        ("filesystem", ctypes.c_char * 16),
        ("mount_point", ctypes.c_char * 1024),
        ("mount_source", ctypes.c_char * 1024),
        ("extended_flags", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 7),
    ]


@cache
def _darwin_fstatfs() -> Callable[[int, object], int]:
    library = ctypes.CDLL(None, use_errno=True)
    symbol = "fstatfs" if platform.machine() == "arm64" else "fstatfs$INODE64"
    try:
        query = getattr(library, symbol)
    except AttributeError:
        raise OSError(errno.ENOTSUP, "APFS volume inspection is unavailable") from None
    query.argtypes = [ctypes.c_int, ctypes.POINTER(_DarwinStatFS)]
    query.restype = ctypes.c_int
    return query


def is_local_apfs(descriptor: int, *, writable: bool) -> bool:
    info = _DarwinStatFS()
    if _darwin_fstatfs()(descriptor, ctypes.byref(info)):
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
    # Darwin <sys/mount.h>: MNT_LOCAL, MNT_RDONLY.
    return (
        info.filesystem == b"apfs"
        and bool(info.flags & 0x1000)
        and not (writable and info.flags & 1)
    )


def require_local_apfs(descriptor: int) -> None:
    if not is_local_apfs(descriptor, writable=True):
        raise OSError(errno.ENOTSUP, "durable publication requires writable local APFS")


@cache
def _darwin_fgetattrlist() -> Callable[[int, object, object, int, int], int]:
    try:
        query = ctypes.CDLL(None, use_errno=True).fgetattrlist
    except AttributeError:
        raise OSError(
            errno.ENOTSUP, "APFS volume UUID inspection is unavailable"
        ) from None
    query.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_ulong,
    ]
    query.restype = ctypes.c_int
    return query


def apfs_volume_uuid(descriptor: int) -> str:
    """Read the stable UUID of the checked APFS volume backing the descriptor."""
    # Darwin <sys/attr.h>: attrlist has five bitmaps and the volume query
    # requires ATTR_VOL_INFO alongside ATTR_VOL_UUID.
    attributes = ctypes.create_string_buffer(
        struct.pack("=HHIIIII", 5, 0, 0, 0x80040000, 0, 0, 0)
    )
    response = ctypes.create_string_buffer(20)
    if _darwin_fgetattrlist()(descriptor, attributes, response, len(response), 0):
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
    length, volume = struct.unpack("=I16s", response.raw)
    if length != len(response) or volume == bytes(16):
        raise OSError(errno.ENOTSUP, "APFS volume UUID is unavailable")
    return volume.hex()


def sync_directory(descriptor: int) -> None:
    """Synchronize entries through an open directory on a qualified volume."""
    if sys.platform == "linux":
        os.fsync(descriptor)
    elif sys.platform == "darwin":
        import fcntl

        require_local_apfs(descriptor)
        # Darwin <sys/fcntl.h>. Unlike F_BARRIERFSYNC, this asks the device
        # to persist prior synchronized changes before reporting success.
        fcntl.fcntl(descriptor, getattr(fcntl, "F_FULLFSYNC", 51))
    else:
        raise OSError(errno.ENOTSUP, "directory synchronization is unavailable")


def sync_directory_path(directory: Path) -> None:
    """Flush an existing directory inside the caller's qualified namespace."""
    if sys.platform == "win32":
        from judgmentllm.persistence._windows_namespace import flush_directory

        flush_directory(directory)
        return
    if os.name != "posix":
        raise OSError(errno.ENOTSUP, "directory synchronization is unavailable")
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        sync_directory(descriptor)
    finally:
        os.close(descriptor)


@cache
def _rename_implementation() -> tuple[
    Callable[[int, bytes, int, bytes, int], int], int
]:
    library = ctypes.CDLL(None, use_errno=True)
    try:
        if sys.platform == "linux":
            rename, flags = library.renameat2, 1  # RENAME_NOREPLACE
        elif sys.platform == "darwin":
            rename, flags = library.renameatx_np, 0x00000004  # RENAME_EXCL
        else:
            raise AttributeError
    except AttributeError:
        raise OSError(
            errno.ENOTSUP, "atomic no-replace rename is unavailable"
        ) from None
    rename.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    rename.restype = ctypes.c_int
    return rename, flags


def rename_directory_exclusive(parent: int, source: str, destination: str) -> None:
    """Make an already-staged directory visible without replacing its destination.

    The caller holds the common parent, supplies child names, and synchronizes
    changed directories separately. A successful rename is only visibility.
    """
    if any(
        name in {"", ".", ".."} or "/" in name or "\0" in name
        for name in (source, destination)
    ):
        raise ValueError("exclusive rename requires child names")
    rename, flags = _rename_implementation()
    if rename(parent, os.fsencode(source), parent, os.fsencode(destination), flags):
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
