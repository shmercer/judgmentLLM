"""Windows directory flush primitive for a qualified, stable local namespace."""

from __future__ import annotations

import ctypes
import errno
import os
from functools import cache
from pathlib import Path

_INVALID_HANDLE = ctypes.c_void_p(-1).value
_NAME_LIMIT = 32768


class _FileAttributeTag(ctypes.Structure):
    _fields_ = [("attributes", ctypes.c_uint32), ("reparse_tag", ctypes.c_uint32)]


@cache
def _file_api() -> ctypes.CDLL:
    kernel = getattr(ctypes, "WinDLL")("kernel32", use_last_error=True)  # noqa: B009
    handle, word, string, pointer = (
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_wchar_p,
        ctypes.c_void_p,
    )
    kernel.CreateFileW.argtypes = [string, word, word, pointer, word, word, handle]
    kernel.CreateFileW.restype = handle
    kernel.CloseHandle.argtypes = [handle]
    kernel.CloseHandle.restype = ctypes.c_int
    kernel.GetFileInformationByHandleEx.argtypes = [handle, ctypes.c_int, pointer, word]
    kernel.GetFileInformationByHandleEx.restype = ctypes.c_int
    kernel.GetFinalPathNameByHandleW.argtypes = [handle, string, word, word]
    kernel.GetFinalPathNameByHandleW.restype = word
    kernel.GetDriveTypeW.argtypes = [string]
    kernel.GetDriveTypeW.restype = word
    kernel.GetVolumeInformationByHandleW.argtypes = [
        handle,
        string,
        word,
        pointer,
        pointer,
        pointer,
        string,
        word,
    ]
    kernel.GetVolumeInformationByHandleW.restype = ctypes.c_int
    kernel.GetDiskFreeSpaceExW.argtypes = [string, pointer, pointer, pointer]
    kernel.GetDiskFreeSpaceExW.restype = ctypes.c_int
    kernel.FlushFileBuffers.argtypes = [handle]
    kernel.FlushFileBuffers.restype = ctypes.c_int
    return kernel


def _win_error() -> OSError:
    return getattr(ctypes, "WinError")()  # noqa: B009


def caller_available_bytes(directory: Path) -> int:
    """Read the first Win32 output, which accounts for the caller's quota."""
    available = ctypes.c_uint64()
    if not _file_api().GetDiskFreeSpaceExW(
        str(directory), ctypes.byref(available), None, None
    ):
        raise _win_error()
    return available.value


def _require_local_ntfs(kernel: ctypes.CDLL, handle: int) -> None:
    flags = _FileAttributeTag()
    if not kernel.GetFileInformationByHandleEx(
        handle,
        9,
        ctypes.byref(flags),
        ctypes.sizeof(flags),  # FileAttributeTagInfo
    ):
        raise _win_error()
    if not flags.attributes & 0x10 or flags.attributes & 0x400:
        raise OSError(errno.ENOTSUP, "publication requires a real directory")
    name = ctypes.create_unicode_buffer(512)
    # VOLUME_NAME_GUID. Network redirectors do not have local volume GUIDs.
    length = kernel.GetFinalPathNameByHandleW(handle, name, len(name), 1)
    if len(name) <= length < _NAME_LIMIT:
        name = ctypes.create_unicode_buffer(length + 1)
        length = kernel.GetFinalPathNameByHandleW(handle, name, len(name), 1)
    filesystem = ctypes.create_unicode_buffer(16)
    if not kernel.GetVolumeInformationByHandleW(
        handle, None, 0, None, None, None, filesystem, len(filesystem)
    ):
        raise _win_error()
    volume, delimiter, _ = name.value.partition("}\\")
    if (
        not 0 < length < len(name)
        or not volume.startswith("\\\\?\\Volume{")
        or not delimiter
        or kernel.GetDriveTypeW(volume + delimiter) != 3  # DRIVE_FIXED
        or filesystem.value != "NTFS"
    ):
        raise OSError(errno.ENOTSUP, "durable publication requires fixed local NTFS")


def _inspect_directory(directory: Path, *, flush: bool) -> None:
    """Request an NTFS directory flush, with errors propagated to the caller.

    Callers are responsible for establishing trusted ancestry and the order of
    file and namespace barriers. Success here alone does not qualify a store.
    """
    if (
        not directory.is_absolute()
        or len(directory.drive) != 2
        or ".." in directory.parts
    ):
        raise OSError(
            errno.ENOTSUP, "publication requires an absolute local drive path"
        )
    kernel = _file_api()
    handle = kernel.CreateFileW(
        "\\\\?\\" + os.fspath(directory),
        0x40000000,  # GENERIC_WRITE for FlushFileBuffers
        7,  # FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE
        None,
        3,  # OPEN_EXISTING
        0x02000000 | 0x00200000,  # BACKUP_SEMANTICS | OPEN_REPARSE_POINT
        None,
    )
    if handle is None or handle == _INVALID_HANDLE:
        raise _win_error()
    try:
        _require_local_ntfs(kernel, handle)
        if flush and not kernel.FlushFileBuffers(handle):
            raise _win_error()
    finally:
        kernel.CloseHandle(handle)


def require_local_ntfs(directory: Path) -> None:
    """Check a writable directory handle without issuing a storage barrier."""
    _inspect_directory(directory, flush=False)


def flush_directory(directory: Path) -> None:
    """Request an NTFS directory flush, with errors propagated to the caller."""
    _inspect_directory(directory, flush=True)
