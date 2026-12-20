"""Runtime allowlist for managed execution authority. Historical readers are separate."""

from __future__ import annotations

import ctypes
import hashlib
import platform
import sqlite3
import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Protocol, cast

from judgmentllm.persistence.models import PersistenceError


class AuthorityRuntimeError(PersistenceError):
    """This executable cannot open a managed authority store."""


_SQLITE_SOURCE = (
    "2026-12-07 14:18:39 "
    "c63252be05c68d554991a6c822b67595ea358916c16f2c27d1c611000e56a985"
)
_CONTROL_SETTINGS = (
    ("SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE", True),
    ("SQLITE_DBCONFIG_DEFENSIVE", True),
    ("SQLITE_DBCONFIG_TRUSTED_SCHEMA", False),
    ("SQLITE_DBCONFIG_ENABLE_LOAD_EXTENSION", False),
)


@dataclass(frozen=True)
class AuthorityRuntime:
    platform: str
    vfs: str
    archive_sha256: str
    executable_sha256: str
    sqlite_dll_sha256: str | None = None


# Astral python-build-standalone release 20261211, x86-64 install_only.
# New entries require the native managed-WAL requalification suite.
_PROFILES = {
    "linux": AuthorityRuntime(
        "linux",
        "unix",
        "cd959f38722c05b785b263c2514ef9fae32ee0f216de415986e673d6af73dda7",
        "9611777cf56ebf9c1bea796f5bbdce6aa00e9cfd19364171443449b55750b261",
    ),
    "darwin": AuthorityRuntime(
        "darwin",
        "unix",
        "d642d077d284f2cb95c9ddef23f186257f3383ea6a8d249c54cb4129f6f0a88e",
        "8dec31b9a1d18e1691ce5fad43b262a8df83103cd96ac81080782abf9fc40ca4",
    ),
    "win32": AuthorityRuntime(
        "win32",
        "win32",
        "f9dad5bbd14035202bf9598e2032ac15d3036b6ab3e1acaaa13d3f9986168b82",
        "038048509f740557c452715b3868d887b33299e162f917c6eb0837c4777d0f24",
        "197034c38c39ca51d26c29627806e9db5151d9d3ab41d1c67232a3f2c66c7302",
    ),
}
_INSTALL = (
    "Managed run storage requires the qualified JudgmentLLM installation "
    "with CPython 3.12.16 and SQLite 3.55.0 on a supported x86-64 system."
)


class _ConnectionControls(Protocol):
    def setconfig(self, option: int, enabled: bool, /) -> None: ...
    def getconfig(self, option: int, /) -> bool: ...


def configure_connection_controls(connection: sqlite3.Connection) -> None:
    controls = cast(_ConnectionControls, connection)
    for name, enabled in _CONTROL_SETTINGS:
        flag = getattr(sqlite3, name, None)
        if not isinstance(flag, int):
            raise AuthorityRuntimeError(_INSTALL)
        controls.setconfig(flag, enabled)
        if controls.getconfig(flag) is not enabled:
            raise AuthorityRuntimeError(
                "SQLite could not establish the required connection controls."
            )


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _loaded_sqlite_path() -> Path:
    kernel: ctypes.CDLL = getattr(ctypes, "WinDLL")("kernel32", use_last_error=True)  # noqa: B009
    kernel.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
    kernel.GetModuleHandleW.restype = ctypes.c_void_p
    kernel.GetModuleFileNameW.argtypes = [
        ctypes.c_void_p,
        ctypes.c_wchar_p,
        ctypes.c_uint32,
    ]
    kernel.GetModuleFileNameW.restype = ctypes.c_uint32
    module = kernel.GetModuleHandleW("sqlite3.dll")
    name = ctypes.create_unicode_buffer(32_768)
    length = kernel.GetModuleFileNameW(module, name, len(name)) if module else 0
    if not 0 < length < len(name):
        raise AuthorityRuntimeError(
            "The loaded SQLite library could not be identified."
        )
    return Path(name.value)


@cache
def require_authority_runtime() -> AuthorityRuntime:
    """Verify the loaded stock build once, before any active database is opened."""
    profile = _PROFILES.get(sys.platform)
    if (
        profile is None
        or platform.machine().lower() not in {"x86_64", "amd64"}
        or sys.implementation.name != "cpython"
        or sys.version_info[:3] != (3, 12, 16)
        or sqlite3.sqlite_version != "3.55.0"
        or not hasattr(sqlite3.Connection, "setconfig")
    ):
        raise AuthorityRuntimeError(_INSTALL)
    probe = sqlite3.connect(":memory:")
    try:
        source = probe.execute("SELECT sqlite_source_id()").fetchone()[0]
        options = {row[0] for row in probe.execute("PRAGMA compile_options")}
        if source != _SQLITE_SOURCE or "THREADSAFE=1" not in options:
            raise AuthorityRuntimeError(_INSTALL)
        configure_connection_controls(probe)
        if _sha256(Path(sys.executable)) != profile.executable_sha256:
            raise AuthorityRuntimeError(_INSTALL)
        if profile.sqlite_dll_sha256 is not None and (
            _sha256(_loaded_sqlite_path()) != profile.sqlite_dll_sha256
        ):
            raise AuthorityRuntimeError(_INSTALL)
    except (OSError, sqlite3.Error) as exc:
        raise AuthorityRuntimeError(_INSTALL) from exc
    finally:
        probe.close()
    return profile
