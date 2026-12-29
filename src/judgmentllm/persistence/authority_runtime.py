"""Vetted runtime contracts for active managed execution and the exact fallback."""

from __future__ import annotations

import _sqlite3
import ctypes
import hashlib
import platform
import sqlite3
import sys
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path
from typing import Protocol, cast

from judgmentllm.persistence.hashing import semantic_digest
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
    sqlite_extension_sha256: str
    sqlite_compile_options_sha256: str
    sqlite_dll_sha256: str | None = None
    python_dll_sha256: str | None = None
    venv_launcher_sha256: str | None = None

    @property
    def profile_id(self) -> str:
        return semantic_digest("managed-runtime-v1", asdict(self))


@dataclass(frozen=True)
class _RuntimePolicy:
    platform: str
    architecture: str
    filesystem: str
    minimum_python: tuple[int, int, int]
    maximum_python: tuple[int, int, int]
    minimum_sqlite: tuple[int, int, int]
    maximum_sqlite: tuple[int, int, int]


@dataclass(frozen=True)
class CompatibleAuthorityRuntime:
    """Loaded runtime evidence for a natively vetted compatibility policy."""

    policy: _RuntimePolicy
    python_version: str
    sqlite_version: str
    vfs: str = "unix"

    @property
    def platform(self) -> str:
        return self.policy.platform

    @property
    def profile_id(self) -> str:
        policy = self.policy
        settings = {
            "platform": policy.platform,
            "architecture": policy.architecture,
            "filesystem": policy.filesystem,
            "minimum_python": list(policy.minimum_python),
            "maximum_python": list(policy.maximum_python),
            "minimum_sqlite": list(policy.minimum_sqlite),
            "maximum_sqlite": list(policy.maximum_sqlite),
        }
        return semantic_digest("managed-runtime-compatibility-v1", settings)


# Vetted against the exact fallback on local native ext4. Later minor series
# and new native platforms require their own equivalence evidence.
_COMPATIBLE_PROFILES = {
    ("darwin", "arm64"): _RuntimePolicy(
        "darwin", "arm64", "apfs", (3, 12, 15), (3, 13, 0), (3, 53, 1), (3, 54, 0)
    ),
    ("linux", "x86_64"): _RuntimePolicy(
        "linux", "x86_64", "ext4", (3, 12, 15), (3, 13, 0), (3, 53, 1), (3, 54, 0)
    ),
}


# Astral python-build-standalone release 20261211, x86-64 install_only.
# New entries require the native managed-WAL requalification suite.
_PROFILES = {
    "linux": AuthorityRuntime(
        "linux",
        "unix",
        "cd959f38722c05b785b263c2514ef9fae32ee0f216de415986e673d6af73dda7",
        "9611777cf56ebf9c1bea796f5bbdce6aa00e9cfd19364171443449b55750b261",
        "5aa6fd638bd3bdd73590636882ba1438b06a68fedc1ba179fb6118702120d78e",
        "5cc591c3dcb8607fac14206c54443043fc0aef33ad87ec31f82c68215abd4d60",
    ),
    "darwin": AuthorityRuntime(
        "darwin",
        "unix",
        "d642d077d284f2cb95c9ddef23f186257f3383ea6a8d249c54cb4129f6f0a88e",
        "8dec31b9a1d18e1691ce5fad43b262a8df83103cd96ac81080782abf9fc40ca4",
        "76e62419c606e17b82e913957900f6679d064a4601162728532c7f70ae2287df",
        "5cc591c3dcb8607fac14206c54443043fc0aef33ad87ec31f82c68215abd4d60",
    ),
    "win32": AuthorityRuntime(
        "win32",
        "win32",
        "f9dad5bbd14035202bf9598e2032ac15d3036b6ab3e1acaaa13d3f9986168b82",
        "038048509f740557c452715b3868d887b33299e162f917c6eb0837c4777d0f24",
        "2841895bb602be4fef1182bdcfdf44343853cd3c5a050302830f04dd3357d6c3",
        "fe426984867331eed24100630e3a04588035c6250c9894035ba5fec82fdce56b",
        sqlite_dll_sha256="197034c38c39ca51d26c29627806e9db5151d9d3ab41d1c67232a3f2c66c7302",
        python_dll_sha256="085019b090afc6c42bc461f6f660cac02913f39608b4dc640e7dde9152f6ca32",
        venv_launcher_sha256="995e31b0ccbf9b87bd24e2cdda1cba163b97e5dd93bd0bbc1a7a19b786acf285",
    ),
}
_INSTALL = (
    "This runtime is outside JudgmentLLM's qualified managed storage support. "
    "See the supported local installation instructions or install the qualified "
    "CPython 3.12.16 and SQLite 3.55.0 fallback for your platform."
)
_EXACT_PYTHON = (3, 12, 16)
_EXACT_SQLITE = (3, 55, 0)


class _ConnectionControls(Protocol):
    def setconfig(self, option: int, enabled: bool, /) -> None: ...
    def getconfig(self, option: int, /) -> bool: ...


def configure_connection_controls(connection: sqlite3.Connection) -> None:
    controls = cast(_ConnectionControls, connection)
    for name, enabled in _CONTROL_SETTINGS:
        flag = getattr(sqlite3, name, None)
        if not isinstance(flag, int) or not (
            hasattr(connection, "setconfig") and hasattr(connection, "getconfig")
        ):
            raise AuthorityRuntimeError(_INSTALL)
        controls.setconfig(flag, enabled)
        if controls.getconfig(flag) is not enabled:
            raise AuthorityRuntimeError(
                "SQLite could not establish the required connection controls."
            )


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _native_x86_64() -> bool:
    if sys.platform != "win32":
        return platform.machine().lower() in {"x86_64", "amd64"}
    # The offline installer supplies a minimal environment. Use the actual
    # native and process architectures instead of PROCESSOR_ARCHITECTURE.
    kernel: ctypes.CDLL = getattr(ctypes, "WinDLL")("kernel32", use_last_error=True)  # noqa: B009
    try:
        query = kernel.IsWow64Process2
    except AttributeError:
        return False
    kernel.GetCurrentProcess.argtypes = []
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    query.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint16),
    ]
    query.restype = ctypes.c_int
    process = ctypes.c_uint16()
    native = ctypes.c_uint16()
    return bool(
        query(kernel.GetCurrentProcess(), ctypes.byref(process), ctypes.byref(native))
        and process.value == 0  # IMAGE_FILE_MACHINE_UNKNOWN means native execution.
        and native.value == 0x8664  # IMAGE_FILE_MACHINE_AMD64
    )


def _windows_module_path(name: str | None) -> Path:
    kernel: ctypes.CDLL = getattr(ctypes, "WinDLL")("kernel32", use_last_error=True)  # noqa: B009
    kernel.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
    kernel.GetModuleHandleW.restype = ctypes.c_void_p
    kernel.GetModuleFileNameW.argtypes = [
        ctypes.c_void_p,
        ctypes.c_wchar_p,
        ctypes.c_uint32,
    ]
    kernel.GetModuleFileNameW.restype = ctypes.c_uint32
    module = kernel.GetModuleHandleW(name)
    path = ctypes.create_unicode_buffer(32_768)
    length = kernel.GetModuleFileNameW(module, path, len(path)) if module else 0
    if not 0 < length < len(path):
        raise AuthorityRuntimeError(
            "The loaded Windows runtime module could not be identified."
        )
    return Path(path.value)


def _require_exact_runtime() -> AuthorityRuntime:
    profile = _PROFILES.get(sys.platform)
    if (
        profile is None
        or not _native_x86_64()
        or sys.implementation.name != "cpython"
        or sys.version_info[:3] != _EXACT_PYTHON
        or sqlite3.sqlite_version != "3.55.0"
        or not hasattr(sqlite3.Connection, "setconfig")
    ):
        raise AuthorityRuntimeError(_INSTALL)
    probe = sqlite3.connect(":memory:")
    try:
        source = probe.execute("SELECT sqlite_source_id()").fetchone()[0]
        options = sorted(row[0] for row in probe.execute("PRAGMA compile_options"))
        options_hash = hashlib.sha256("\n".join(options).encode("utf-8")).hexdigest()
        if (
            source != _SQLITE_SOURCE
            or options_hash != profile.sqlite_compile_options_sha256
        ):
            raise AuthorityRuntimeError(
                "The loaded SQLite build does not match the qualified profile."
            )
        configure_connection_controls(probe)
        executable = Path(sys.executable)
        loaded = _windows_module_path(None) if sys.platform == "win32" else executable
        if _sha256(loaded) != profile.executable_sha256:
            raise AuthorityRuntimeError(_INSTALL)
        if not executable.samefile(loaded) and (
            sys.prefix == sys.base_prefix
            or _sha256(executable) != profile.venv_launcher_sha256
        ):
            raise AuthorityRuntimeError(_INSTALL)
        extension = Path(_sqlite3.__file__)
        if (
            sys.platform == "win32"
            and not _windows_module_path(extension.name).samefile(extension)
        ) or _sha256(extension) != profile.sqlite_extension_sha256:
            raise AuthorityRuntimeError(
                "The loaded Python SQLite component does not match the qualified profile."
            )
        if profile.sqlite_dll_sha256 is not None and (
            _sha256(_windows_module_path("sqlite3.dll")) != profile.sqlite_dll_sha256
        ):
            raise AuthorityRuntimeError(_INSTALL)
        if profile.python_dll_sha256 is not None and (
            _sha256(_windows_module_path("python312.dll")) != profile.python_dll_sha256
        ):
            raise AuthorityRuntimeError(_INSTALL)
    except (OSError, sqlite3.Error) as exc:
        raise AuthorityRuntimeError(_INSTALL) from exc
    finally:
        probe.close()
    return profile


def _require_compatible_runtime() -> CompatibleAuthorityRuntime:
    policy = _COMPATIBLE_PROFILES.get((sys.platform, platform.machine().lower()))
    python = sys.version_info[:3]
    sqlite = sqlite3.sqlite_version_info
    if (
        policy is None
        or sys.implementation.name != "cpython"
        or sys.version_info.releaselevel != "final"
        or not policy.minimum_python <= python < policy.maximum_python
        or not policy.minimum_sqlite <= sqlite < policy.maximum_sqlite
        or sqlite3.sqlite_version != ".".join(map(str, sqlite))
        or sqlite3.threadsafety != 3
    ):
        raise AuthorityRuntimeError(_INSTALL)
    if sys.platform == "linux" and platform.libc_ver()[0] != "glibc":
        raise AuthorityRuntimeError(_INSTALL)
    try:
        probe = sqlite3.connect("file:managed-runtime?mode=memory&vfs=unix", uri=True)
        try:
            configure_connection_controls(probe)
            options = {row[0] for row in probe.execute("PRAGMA compile_options")}
            if options & {
                "OMIT_WAL",
                "OMIT_AUTHORIZATION",
                "OMIT_FOREIGN_KEY",
                "OMIT_TRIGGER",
            }:
                raise AuthorityRuntimeError(
                    "SQLite lacks required managed storage features."
                )
        finally:
            probe.close()
    except sqlite3.Error as exc:
        raise AuthorityRuntimeError(_INSTALL) from exc
    return CompatibleAuthorityRuntime(
        policy, platform.python_version(), sqlite3.sqlite_version
    )


def _exact_runtime_version() -> bool:
    return (
        sys.version_info[:3] == _EXACT_PYTHON
        and sqlite3.sqlite_version_info == _EXACT_SQLITE
    )


def managed_runtime_candidate() -> bool:
    """Select the managed path by published version range, before qualification."""
    if _exact_runtime_version():
        return True
    policy = _COMPATIBLE_PROFILES.get((sys.platform, platform.machine().lower()))
    return policy is not None and (
        policy.minimum_python <= sys.version_info[:3] < policy.maximum_python
        and policy.minimum_sqlite <= sqlite3.sqlite_version_info < policy.maximum_sqlite
    )


@cache
def require_authority_runtime() -> AuthorityRuntime | CompatibleAuthorityRuntime:
    """Verify the loaded runtime before contacting any active database."""
    if _exact_runtime_version():
        return _require_exact_runtime()
    return _require_compatible_runtime()
