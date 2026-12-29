"""Checked NTFS namespace operations for project references and private metadata."""

from __future__ import annotations

import ctypes
import errno
import os
import struct
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from time import monotonic, sleep

from judgmentllm.persistence._windows_namespace import (
    _file_api,  # pyright: ignore[reportPrivateUsage]
    _require_local_ntfs,  # pyright: ignore[reportPrivateUsage]
    _win_error,  # pyright: ignore[reportPrivateUsage]
)  # pyright: ignore[reportPrivateUsage]

_U32 = ctypes.c_uint32
_POINTER = ctypes.c_void_p
_SYNCHRONIZE = 0x00100000
_READ_CONTROL = 0x00020000
_READ_ATTRIBUTES = 0x80
_GENERIC_READ = 0x80000000
_GENERIC_WRITE = 0x40000000
_DELETE = 0x00010000
_DIRECTORY_READ = _SYNCHRONIZE | _READ_ATTRIBUTES | 0x21  # list and traverse
_OPEN = 1
_CREATE = 2
_OPEN_IF = 3
_NO_MORE_FILES = 0x80000006
_SHARE = 0x07
_WELL_KNOWN_TRUSTED = {
    "S-1-5-18",  # SYSTEM
    "S-1-5-32-544",  # Administrators
    "S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464",  # TrustedInstaller
}


class _UnicodeString(ctypes.Structure):
    _fields_ = [
        ("length", ctypes.c_uint16),
        ("maximum_length", ctypes.c_uint16),
        ("buffer", _POINTER),
    ]


class _ObjectAttributes(ctypes.Structure):
    _fields_ = [
        ("length", _U32),
        ("root", _POINTER),
        ("name", ctypes.POINTER(_UnicodeString)),
        ("attributes", _U32),
        ("security", _POINTER),
        ("qos", _POINTER),
    ]


class _IoStatus(ctypes.Structure):
    _fields_ = [("status", ctypes.c_size_t), ("information", ctypes.c_size_t)]


class _FileId(ctypes.Structure):
    _fields_ = [
        ("volume", ctypes.c_uint64),
        ("id", ctypes.c_ubyte * 16),
    ]


class _RenameHeader(ctypes.Structure):
    _fields_ = [("replace", ctypes.c_ubyte), ("root", _POINTER), ("length", _U32)]


class _Overlapped(ctypes.Structure):
    _fields_ = [
        ("internal", ctypes.c_size_t),
        ("internal_high", ctypes.c_size_t),
        ("offset", _U32),
        ("offset_high", _U32),
        ("event", _POINTER),
    ]


@cache
def _native() -> ctypes.CDLL:
    native = getattr(ctypes, "WinDLL")("ntdll")  # noqa: B009
    native.NtCreateFile.argtypes = [
        _POINTER,
        _U32,
        _POINTER,
        _POINTER,
        _POINTER,
        _U32,
        _U32,
        _U32,
        _U32,
        _POINTER,
        _U32,
    ]
    native.NtCreateFile.restype = ctypes.c_int32
    native.NtSetInformationFile.argtypes = [_POINTER, _POINTER, _POINTER, _U32, _U32]
    native.NtSetInformationFile.restype = ctypes.c_int32
    native.NtQueryDirectoryFile.argtypes = [
        _POINTER,
        _POINTER,
        _POINTER,
        _POINTER,
        _POINTER,
        _POINTER,
        _U32,
        _U32,
        ctypes.c_ubyte,
        _POINTER,
        ctypes.c_ubyte,
    ]
    native.NtQueryDirectoryFile.restype = ctypes.c_int32
    native.RtlNtStatusToDosError.argtypes = [ctypes.c_int32]
    native.RtlNtStatusToDosError.restype = _U32
    return native


@cache
def _security_api() -> ctypes.CDLL:
    security = getattr(ctypes, "WinDLL")("advapi32", use_last_error=True)  # noqa: B009
    for name, arguments in {
        "OpenProcessToken": [_POINTER, _U32, _POINTER],
        "GetTokenInformation": [_POINTER, _U32, _POINTER, _U32, _POINTER],
        "ConvertSidToStringSidW": [_POINTER, _POINTER],
        "ConvertStringSecurityDescriptorToSecurityDescriptorW": [
            ctypes.c_wchar_p,
            _U32,
            _POINTER,
            _POINTER,
        ],
        "GetAce": [_POINTER, _U32, _POINTER],
    }.items():
        call = getattr(security, name)
        call.argtypes, call.restype = arguments, ctypes.c_int
    security.GetSecurityInfo.argtypes = [
        _POINTER,
        _U32,
        _U32,
        _POINTER,
        _POINTER,
        _POINTER,
        _POINTER,
        _POINTER,
    ]
    security.GetSecurityInfo.restype = _U32
    return security


@cache
def _kernel() -> ctypes.CDLL:
    kernel = _file_api()
    kernel.GetCurrentProcess.argtypes, kernel.GetCurrentProcess.restype = [], _POINTER
    kernel.LocalFree.argtypes, kernel.LocalFree.restype = [_POINTER], _POINTER
    kernel.LockFileEx.argtypes = [_POINTER, _U32, _U32, _U32, _U32, _POINTER]
    kernel.LockFileEx.restype = ctypes.c_int
    kernel.UnlockFileEx.argtypes = [_POINTER, _U32, _U32, _U32, _POINTER]
    kernel.UnlockFileEx.restype = ctypes.c_int
    return kernel


def _from_status(status: int) -> None:
    if status < 0:
        raise getattr(ctypes, "WinError")(_native().RtlNtStatusToDosError(status))  # noqa: B009


def _absolute_drive(path: Path) -> str:
    if not path.is_absolute() or len(path.drive) != 2 or path.drive[1] != ":":
        raise OSError(errno.ENOTSUP, "Project storage requires a local drive path.")
    return path.drive


def _component(name: str) -> None:
    if not name or name in {".", ".."} or any(x in name for x in "\\/\x00:"):
        raise ValueError("Project storage requires a single filename component.")
    if name.endswith((" ", ".")):
        raise ValueError("Windows project paths cannot end in a space or dot.")


def _open(
    name: str,
    *,
    root: int | None = None,
    directory: bool = False,
    access: int = 0,
    disposition: int = _OPEN,
    security: int | None = None,
) -> tuple[int, bool]:
    if root is not None:
        _component(name)
    data = name.encode("utf-16-le")
    if len(data) > 65532:
        raise OSError(errno.ENAMETOOLONG, "Project filename is too long.")
    buffer = ctypes.create_string_buffer(data + b"\x00\x00")
    text = _UnicodeString(len(data), len(data) + 2, ctypes.addressof(buffer))
    attributes = _ObjectAttributes(
        ctypes.sizeof(_ObjectAttributes),
        root,
        ctypes.pointer(text),
        0x40,
        security,
        None,
    )
    result, status = _POINTER(), _IoStatus()
    # A relative open accepts one component only. Open the leaf itself, check
    # its attributes, and never reopen a leaf by a longer mutable pathname.
    options = 0x00200000 | 0x20 | (1 if directory else 0x40)
    requested = access | (
        _DIRECTORY_READ if directory else _SYNCHRONIZE | _READ_ATTRIBUTES
    )
    _from_status(
        _native().NtCreateFile(
            ctypes.byref(result),
            requested,
            ctypes.byref(attributes),
            ctypes.byref(status),
            None,
            0,
            _SHARE,
            disposition,
            options,
            None,
            0,
        )
    )
    if result.value is None:
        raise OSError(errno.EIO, "Native project storage returned no handle.")
    try:
        attributes_flags = (_U32 * 2)()
        if not _kernel().GetFileInformationByHandleEx(
            result.value,
            9,
            ctypes.byref(attributes_flags),
            ctypes.sizeof(attributes_flags),
        ):
            raise _win_error()
        if attributes_flags[0] & 0x400 or bool(attributes_flags[0] & 0x10) != directory:
            raise OSError(
                errno.ELOOP,
                "Project storage encountered a redirected or unexpected entry.",
            )
    except BaseException:
        _kernel().CloseHandle(result.value)
        raise
    return result.value, status.information == 2  # FILE_CREATED


@contextmanager
def directory(
    path: Path, *, writable: bool = False, security: bool = False
) -> Generator[int]:
    drive = _absolute_drive(path)
    parts = path.parts[1:]
    access = (_GENERIC_WRITE if writable else 0) | (_READ_CONTROL if security else 0)
    handle, _ = _open(
        f"\\??\\{drive}\\", directory=True, access=access if not parts else 0
    )
    try:
        for index, part in enumerate(parts):
            child, _ = _open(
                part,
                root=handle,
                directory=True,
                access=access if index == len(parts) - 1 else 0,
            )
            _kernel().CloseHandle(handle)
            handle = child
        _require_local_ntfs(_kernel(), handle)
        yield handle
    finally:
        _kernel().CloseHandle(handle)


@contextmanager
def child_directory(
    parent: int, name: str, *, writable: bool = False
) -> Generator[int]:
    handle, _ = _open(
        name, root=parent, directory=True, access=_GENERIC_WRITE if writable else 0
    )
    try:
        yield handle
    finally:
        _kernel().CloseHandle(handle)


def make_directory(parent: int, name: str, *, security: int | None = None) -> bool:
    handle, created = _open(
        name, root=parent, directory=True, disposition=_OPEN_IF, security=security
    )
    _kernel().CloseHandle(handle)
    return created


def directory_identity(handle: int) -> tuple[int, int]:
    value = _FileId()
    if not _kernel().GetFileInformationByHandleEx(
        handle, 18, ctypes.byref(value), ctypes.sizeof(value)
    ):
        raise _win_error()
    identifier = int.from_bytes(bytes(value.id), "little")
    if not identifier:
        raise OSError(errno.ENOTSUP, "NTFS returned no stable project identity.")
    return value.volume, identifier


def sync_directory(handle: int) -> None:
    _require_local_ntfs(_kernel(), handle)
    if not _kernel().FlushFileBuffers(handle):
        raise _win_error()


def names(handle: int) -> Iterator[str]:
    status = _IoStatus()
    data = ctypes.create_string_buffer(65536)
    restart = 1
    while True:
        result = _native().NtQueryDirectoryFile(
            handle,
            None,
            None,
            None,
            ctypes.byref(status),
            data,
            len(data),
            12,
            0,
            None,
            restart,
        )
        if result & 0xFFFFFFFF == _NO_MORE_FILES:
            return
        _from_status(result)
        restart = 0
        offset = 0
        while offset < status.information:
            next_offset, _, length = struct.unpack_from("<III", data, offset)
            if offset + 12 + length > status.information:
                raise OSError(errno.EIO, "Invalid directory information.")
            name = ctypes.string_at(
                ctypes.addressof(data) + offset + 12, length
            ).decode("utf-16-le")
            if name not in {".", ".."}:
                yield name
            if not next_offset:
                break
            if next_offset < 12 + length:
                raise OSError(errno.EIO, "Invalid directory entry offset.")
            offset += next_offset


@contextmanager
def _file_descriptor(handle: int, flags: int) -> Generator[int]:
    import msvcrt

    try:
        descriptor = msvcrt.open_osfhandle(handle, flags | os.O_BINARY)  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType, reportUnknownVariableType]
    except BaseException:
        _kernel().CloseHandle(handle)
        raise
    try:
        yield descriptor  # pyright: ignore[reportUnknownVariableType]
    finally:
        os.close(descriptor)  # pyright: ignore[reportUnknownArgumentType]


@contextmanager
def read_file(parent: int, name: str) -> Generator[int]:
    handle, _ = _open(name, root=parent, access=_GENERIC_READ)
    with _file_descriptor(handle, os.O_RDONLY) as descriptor:
        yield descriptor


@contextmanager
def lock_file(parent: int, name: str) -> Generator[int]:
    handle, _ = _open(name, root=parent, access=_GENERIC_READ | _GENERIC_WRITE)
    with _file_descriptor(handle, os.O_RDWR) as descriptor:
        yield descriptor


def _rename_child(handle: int, parent: int, name: str, *, replace: bool) -> None:
    _component(name)
    target = name.encode("utf-16-le")
    information = ctypes.create_string_buffer(
        ctypes.sizeof(_RenameHeader) + len(target)
    )
    header = _RenameHeader.from_buffer(information)
    header.replace, header.root, header.length = replace, parent, len(target)
    offset = _RenameHeader.length.offset + ctypes.sizeof(_U32)
    information[offset : offset + len(target)] = target
    status = _IoStatus()
    _from_status(
        _native().NtSetInformationFile(
            handle,
            ctypes.byref(status),
            information,
            len(information),
            10,  # FileRenameInformation
        )
    )


def rename_directory_exclusive(parent: int, source: str, destination: str) -> None:
    handle, _ = _open(source, root=parent, directory=True, access=_DELETE)
    try:
        _rename_child(handle, parent, destination, replace=False)
    finally:
        _kernel().CloseHandle(handle)


def publish(
    parent: int, temporary: str, name: str, data: bytes, *, replace: bool
) -> None:
    _component(name)
    handle, _ = _open(
        temporary, root=parent, access=_GENERIC_WRITE | _DELETE, disposition=_CREATE
    )
    with _file_descriptor(handle, os.O_WRONLY) as descriptor:
        published = False
        try:
            with os.fdopen(descriptor, "wb", closefd=False) as output:
                output.write(data)
                output.flush()
                os.fsync(descriptor)
            _rename_child(handle, parent, name, replace=replace)
            published = True
            sync_directory(parent)
        finally:
            if not published:
                _delete_handle(handle)


def _delete_handle(handle: int) -> None:
    status, yes = _IoStatus(), ctypes.c_ubyte(1)
    _from_status(
        _native().NtSetInformationFile(
            handle,
            ctypes.byref(status),
            ctypes.byref(yes),
            1,
            13,  # FileDispositionInformation
        )
    )


def unlink(parent: int, name: str) -> None:
    handle, _ = _open(name, root=parent, access=_DELETE)
    try:
        _delete_handle(handle)
    finally:
        _kernel().CloseHandle(handle)


@cache
def account_sid() -> str:
    kernel, security = _kernel(), _security_api()
    token = _POINTER()
    if not security.OpenProcessToken(
        kernel.GetCurrentProcess(), 8, ctypes.byref(token)
    ):
        raise _win_error()
    try:
        required = _U32()
        security.GetTokenInformation(token, 1, None, 0, ctypes.byref(required))
        if not required.value:
            raise _win_error()
        data = ctypes.create_string_buffer(required.value)
        if not security.GetTokenInformation(
            token, 1, data, len(data), ctypes.byref(required)
        ):
            raise _win_error()
        return _sid(_POINTER.from_buffer(data).value)
    finally:
        kernel.CloseHandle(token)


def _sid(pointer: int | None) -> str:
    output = ctypes.c_wchar_p()
    if not pointer or not _security_api().ConvertSidToStringSidW(
        pointer, ctypes.byref(output)
    ):
        raise _win_error()
    try:
        if output.value is None:
            raise OSError(errno.EIO, "Missing Windows account SID.")
        return output.value
    finally:
        _kernel().LocalFree(output)


@contextmanager
def private_descriptor() -> Generator[int]:
    owner = account_sid()
    descriptor = _POINTER()
    grants = "".join(f"(A;OICI;FA;;;{sid})" for sid in (owner, "SY", "BA"))
    if not _security_api().ConvertStringSecurityDescriptorToSecurityDescriptorW(
        f"O:{owner}D:P{grants}", 1, ctypes.byref(descriptor), None
    ):
        raise _win_error()
    try:
        assert descriptor.value is not None
        yield descriptor.value
    finally:
        _kernel().LocalFree(descriptor)


def _trusted_acl(handle: int, *, private: bool) -> None:
    security = _security_api()
    owner, acl, descriptor = _POINTER(), _POINTER(), _POINTER()
    error = security.GetSecurityInfo(
        handle,
        1,
        5,
        ctypes.byref(owner),
        None,
        ctypes.byref(acl),
        None,
        ctypes.byref(descriptor),
    )  # owner and DACL on a file object
    if error:
        raise getattr(ctypes, "WinError")(error)  # noqa: B009
    try:
        user = account_sid()
        trusted = _WELL_KNOWN_TRUSTED | {user}
        if not acl.value or _sid(owner.value) not in ({user} if private else trusted):
            raise PermissionError(
                "Project authority directory has untrusted ownership or ACL."
            )
        if private:
            # CPython's mode-0700 directory grants Owner Rights rather than an
            # explicit SID. The actual owner above must be the current account.
            trusted.add("S-1-3-4")
        # Public ancestors can allow traversal and creation of siblings.
        # Do not allow another principal to replace a checked private child.
        forbidden = 0x500D0150  # generic grants, owner/DACL, delete, delete-child, write attributes
        count = ctypes.c_uint16.from_address(acl.value + 4).value
        for index in range(count):
            pointer = _POINTER()
            if not security.GetAce(acl, index, ctypes.byref(pointer)):
                raise _win_error()
            assert pointer.value is not None
            kind, flags, size = struct.unpack(
                "<BBH", ctypes.string_at(pointer.value, 4)
            )
            if (
                flags & 8 and not private
            ) or kind == 1:  # INHERIT_ONLY and ACCESS_DENIED
                continue
            if kind != 0 or size < 16:
                raise PermissionError(
                    "Project authority uses an unrecognized ACL grant."
                )
            mask = _U32.from_address(pointer.value + 4).value
            if (private or (mask & forbidden)) and _sid(
                pointer.value + 8
            ) not in trusted:
                raise PermissionError(
                    "Project authority directory allows access by another account."
                )
    finally:
        _kernel().LocalFree(descriptor)


def verify_private_path(path: Path, *, boundary: Path) -> None:
    for component in (*reversed(path.parents), path):
        with directory(component, security=True) as handle:
            _trusted_acl(handle, private=component.is_relative_to(boundary))


def private_base() -> Path:
    import uuid

    shell = getattr(ctypes, "WinDLL")("shell32")  # noqa: B009
    memory = getattr(ctypes, "WinDLL")("ole32")  # noqa: B009
    shell.SHGetKnownFolderPath.argtypes = [_POINTER, _U32, _POINTER, _POINTER]
    shell.SHGetKnownFolderPath.restype = ctypes.c_int32
    memory.CoTaskMemFree.argtypes, memory.CoTaskMemFree.restype = [_POINTER], None
    folder = ctypes.create_string_buffer(
        uuid.UUID("f1b32785-6fba-4fcf-9d55-7b8e7f157091").bytes_le
    )
    path = ctypes.c_wchar_p()
    if (
        shell.SHGetKnownFolderPath(folder, 0x4000, None, ctypes.byref(path))
        or path.value is None
    ):
        raise OSError(errno.ENOENT, "Windows local account storage is unavailable.")
    try:
        return Path(path.value)
    finally:
        memory.CoTaskMemFree(path)


@contextmanager
def lock(descriptor: int, *, shared: bool, wait_seconds: float) -> Generator[None]:
    import msvcrt

    handle: int = msvcrt.get_osfhandle(descriptor)  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType, reportUnknownVariableType]
    offset = _Overlapped()
    flags = 1 if shared else 3  # immediate, optionally exclusive
    deadline = monotonic() + wait_seconds
    while not _kernel().LockFileEx(handle, flags, 0, 1, 0, ctypes.byref(offset)):
        failure = _win_error()
        if getattr(failure, "winerror", None) != 33:
            raise failure
        if monotonic() >= deadline:
            raise TimeoutError("Private project storage is busy.") from failure
        sleep(0.01)
    try:
        yield
    finally:
        if not _kernel().UnlockFileEx(handle, 0, 1, 0, ctypes.byref(offset)):
            raise _win_error()
