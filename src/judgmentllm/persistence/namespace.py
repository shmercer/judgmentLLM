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


def apfs_volume_uuid(descriptor: int, *, persistent_objects: bool = False) -> str:
    """Read the stable UUID of the checked APFS volume backing the descriptor."""
    # Darwin <sys/attr.h>: attrlist has five bitmaps and the volume query
    # requires ATTR_VOL_INFO alongside ATTR_VOL_UUID.
    volattr = 0x80040000  # ATTR_VOL_INFO | ATTR_VOL_UUID
    if persistent_objects:
        volattr |= 0x00020000  # ATTR_VOL_CAPABILITIES
    attributes = ctypes.create_string_buffer(
        struct.pack("=HHIIIII", 5, 0, 0, volattr, 0, 0, 0)
    )
    response = ctypes.create_string_buffer(52 if persistent_objects else 20)
    if _darwin_fgetattrlist()(descriptor, attributes, response, len(response), 0):
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
    length = struct.unpack_from("=I", response.raw)[0]
    volume = response.raw[-16:]
    if length != len(response) or volume == bytes(16):
        raise OSError(errno.ENOTSUP, "APFS volume UUID is unavailable")
    if persistent_objects:
        # vol_capabilities_attr_t holds two arrays of four uint32_t values.
        # The first entry of each is the format capability/validity bitmap.
        capabilities, valid = struct.unpack_from("=I12xI", response.raw, 4)
        persistent = 0x00000001  # VOL_CAP_FMT_PERSISTENTOBJECTIDS
        if not (capabilities & valid & persistent):
            raise OSError(errno.ENOTSUP, "APFS persistent object IDs are unavailable")
    return volume.hex()


@cache
def _darwin_getattrlist() -> Callable[[bytes, object, object, int, int], int]:
    try:
        query = ctypes.CDLL(None, use_errno=True).getattrlist
    except AttributeError:
        raise OSError(errno.ENOTSUP, "APFS object inspection is unavailable") from None
    query.argtypes = [
        ctypes.c_char_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_ulong,
    ]
    query.restype = ctypes.c_int
    return query


def apfs_object_generation(path: Path, inode: int) -> tuple[int, int]:
    """Read the persistent APFS link ID and nanosecond creation time."""
    # Packing uses Darwin's 4-byte alignment. FILEID ties the result to stat's
    # inode. LINKID is separate and persistent on qualified APFS volumes.
    returned = 0x80000000  # ATTR_CMN_RETURNED_ATTRS
    common = 0x02000200  # ATTR_CMN_FILEID | ATTR_CMN_CRTIME
    link = 0x00000010  # ATTR_CMNEXT_LINKID
    attributes = ctypes.create_string_buffer(
        struct.pack("=HHIIIII", 5, 0, returned | common, 0, 0, 0, link)
    )
    layout = struct.Struct("=II16xqqQQ")
    response = ctypes.create_string_buffer(layout.size)
    # FSOPT_NOFOLLOW | FSOPT_ATTR_CMN_EXTENDED
    if _darwin_getattrlist()(
        os.fsencode(path), attributes, response, len(response), 0x21
    ):
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
    length, present, seconds, nanos, file_id, link_id = layout.unpack(response.raw)
    fork_present = struct.unpack_from("=I", response.raw, 20)[0]
    if (
        length != len(response)
        or present & common != common
        or not (fork_present & link)
        or file_id != inode
        or not link_id
        or seconds <= 0
        or not 0 <= nanos < 10**9
    ):
        raise OSError(errno.ENOTSUP, "APFS object generation is unavailable")
    return link_id, seconds * 10**9 + nanos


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
