"""Filesystem bindings for prepared execution and start."""

from __future__ import annotations

import ctypes
import os
import re
import stat
import sys
from collections.abc import Callable
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import Field

from judgmentllm.persistence.authority import ManagedCatalog, directory_uses_authority
from judgmentllm.persistence.hashing import semantic_digest
from judgmentllm.persistence.namespace import apfs_volume_uuid, require_local_apfs
from judgmentllm.persistence.repository import run_directory_path
from judgmentllm.preparation.freezing import PreparationError, regular_file_stat

_IDENTITY_PATTERN = r"v1\.[0-9a-f]{32}\.[0-9a-f]{64}"
PreparationIdentity = Annotated[str, Field(pattern=f"^{_IDENTITY_PATTERN}$")]


class PreparationIdentityUnavailable(PreparationError):
    """The runtime filesystem cannot establish the stronger store binding."""


class OriginalLiveStorePathTooLong(PreparationError):
    """The original store cannot publish its Windows receipt names."""


class OriginalLiveStoreIdentityUnavailable(PreparationError):
    """A new APFS original cannot use a transient mount identifier."""


def require_original_live_store_path(store: Path, run_id: str) -> None:
    if sys.platform != "win32":
        return
    # V3 publishes receipts with native hard links, which must work with the
    # qualified runtime's Windows path limit including the terminating NUL.
    receipt = (
        run_directory_path(store, run_id) / "usage-revisions" / ("0" * 64 + ".json")
    )
    if len(os.fspath(receipt).encode("utf-16-le")) // 2 >= 260:
        raise OriginalLiveStorePathTooLong(
            "Choose a shorter original V3 store path for durable Windows live receipts."
        )


def _store_objects(store: Path) -> tuple[os.stat_result, os.stat_result]:
    try:
        root = store.stat(follow_symlinks=False)
        registry = regular_file_stat(store / "registry.sqlite3")
    except OSError:
        raise PreparationError(
            "bound Decisions store identity is unavailable"
        ) from None
    if not stat.S_ISDIR(root.st_mode) or root.st_ino == 0:
        raise PreparationError("bound Decisions store identity is unavailable")
    return root, registry


def bound_start_identity_digest(store: Path, run_created_at: str) -> str:
    """Reproduce the existing V9 binding byte for byte."""
    if directory_uses_authority(store):
        return semantic_digest(
            "decisions-managed-bound-start-v1",
            [str(store), run_created_at, ManagedCatalog(store).generation_digest()],
        )
    root, registry = _store_objects(store)
    return semantic_digest(
        "decisions-bound-start-identity-v2",
        [
            str(store),
            run_created_at,
            [root.st_dev, root.st_ino],
            [registry.st_dev, registry.st_ino],
        ],
    )


def require_bound_start_identity(
    store: Path, run_created_at: str, expected: str | None
) -> None:
    if expected is not None and expected != bound_start_identity_digest(
        store, run_created_at
    ):
        raise PreparationError(
            "bound Decisions preparation requires its original store instance"
        )


class _Statx(ctypes.Structure):
    # Linux statx is a fixed 256-byte UAPI record. Include the fields needed
    # to match the birth timestamp to the same object seen by stat/fstat.
    _fields_ = [
        ("mask", ctypes.c_uint32),
        ("before_ino", ctypes.c_ubyte * 28),
        ("ino", ctypes.c_uint64),
        ("before_birth", ctypes.c_ubyte * 40),
        ("birth_seconds", ctypes.c_int64),
        ("birth_nanoseconds", ctypes.c_uint32),
        ("before_device", ctypes.c_ubyte * 44),
        ("dev_major", ctypes.c_uint32),
        ("dev_minor", ctypes.c_uint32),
        ("reserved", ctypes.c_ubyte * 112),
    ]


@lru_cache(maxsize=1)
def _statx() -> Callable[[bytes, _Statx], bool]:
    query = ctypes.CDLL(None).statx
    query.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_uint,
        ctypes.POINTER(_Statx),
    ]
    query.restype = ctypes.c_int

    def read_birth_time(path: bytes, identity: _Statx) -> bool:
        # AT_FDCWD, AT_SYMLINK_NOFOLLOW, STATX_INO | STATX_BTIME
        mask = 0x900
        return (
            query(-100, path, 0x100, mask, ctypes.byref(identity)) == 0
            and identity.mask & mask == mask
        )

    return read_birth_time


def _birth_time(path: Path, current: os.stat_result) -> int:
    birth = 0
    if sys.platform == "linux":
        identity = _Statx()
        if _statx()(os.fsencode(path), identity) and (
            os.makedev(identity.dev_major, identity.dev_minor),
            identity.ino,
        ) == (current.st_dev, current.st_ino):
            birth = identity.birth_seconds * 10**9 + identity.birth_nanoseconds
    elif os.name == "nt" and sys.version_info < (3, 12):
        # On Python 3.11 Windows stat/fstat expose creation time as ctime.
        birth = current.st_ctime_ns
    else:
        birth = getattr(current, "st_birthtime_ns", 0)
        if not birth and sys.platform == "darwin":
            # CPython on macOS also exposes the native birth time in seconds.
            birth = int(getattr(current, "st_birthtime", 0) * 10**9)
    if birth <= 0 or current.st_dev == 0:
        raise PreparationIdentityUnavailable
    return birth


def _registry_generation(
    store: Path, opened_registry: os.stat_result | None = None
) -> list[list[int]]:
    root, registry = _store_objects(store)
    if opened_registry is not None:
        # The snapshot source stays open, so its file ID cannot be recycled
        # while the birth time is checked against the same object.
        if not stat.S_ISREG(opened_registry.st_mode) or not os.path.samestat(
            registry, opened_registry
        ):
            raise PreparationError("opened registry differs from the original store")
        registry = opened_registry
    try:
        return [
            [root.st_dev, root.st_ino, _birth_time(store, root)],
            [
                registry.st_dev,
                registry.st_ino,
                _birth_time(store / "registry.sqlite3", registry),
            ],
        ]
    except (AttributeError, OSError, OverflowError):
        raise PreparationIdentityUnavailable from None


def new_original_live_store_identity_version() -> Literal[2] | None:
    """Select the durable APFS binding for newly sealed macOS originals."""
    return 2 if sys.platform == "darwin" else None


def _apfs_registry_generation(store: Path) -> tuple[str, list[list[int]]]:
    if sys.platform != "darwin":
        raise OriginalLiveStoreIdentityUnavailable(
            "original live APFS identity requires macOS"
        )
    registry_path = store / "registry.sqlite3"
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    try:
        with ExitStack() as descriptors:
            root_fd = os.open(store, flags | os.O_DIRECTORY)
            descriptors.callback(os.close, root_fd)
            registry_fd = os.open(registry_path.name, flags, dir_fd=root_fd)
            descriptors.callback(os.close, registry_fd)
            root, registry = os.fstat(root_fd), os.fstat(registry_fd)
            if (
                not stat.S_ISREG(registry.st_mode)
                or not root.st_ino
                or not registry.st_ino
                or root.st_dev != registry.st_dev
            ):
                raise PreparationIdentityUnavailable
            require_local_apfs(root_fd)
            volume = apfs_volume_uuid(root_fd)
            current_root, current_registry = _store_objects(store)
            if not os.path.samestat(root, current_root) or not os.path.samestat(
                registry, current_registry
            ):
                raise PreparationIdentityUnavailable
            return volume, [
                [root.st_ino, _birth_time(store, root)],
                [registry.st_ino, _birth_time(registry_path, registry)],
            ]
    except (AttributeError, OSError, OverflowError, PreparationError):
        raise OriginalLiveStoreIdentityUnavailable(
            "original live APFS store identity is unavailable"
        ) from None


def original_live_store_digest(
    store: Path, run_id: str, *, version: Literal[2] | None = None
) -> str:
    if directory_uses_authority(store):
        raise PreparationError("original generative live execution requires a V3 store")
    if version == 2:
        volume, generation = _apfs_registry_generation(store)
        return semantic_digest(
            "generative-original-live-store-v2",
            [str(store), run_id, volume, generation],
        )
    return semantic_digest(
        "generative-original-live-store-v1",
        [str(store), run_id, _registry_generation(store)],
    )


def _preparation_identity(
    store: Path, run_id: str, nonce: str, opened_registry: os.stat_result | None = None
) -> str:
    if directory_uses_authority(store):
        if opened_registry is not None:
            raise PreparationError("Managed preparation requires its catalog binding.")
        digest = semantic_digest(
            "decisions-managed-prepare-identity-v1",
            [str(store), run_id, nonce, ManagedCatalog(store).generation_digest()],
        )
        return f"v1.{nonce}.{digest}"
    generation = _registry_generation(store, opened_registry)
    digest = semantic_digest(
        "decisions-prepare-identity-v1", [str(store), run_id, nonce, generation]
    )
    return f"v1.{nonce}.{digest}"


def new_preparation_identity(store: Path, run_id: str) -> str:
    return _preparation_identity(store, run_id, uuid4().hex)


def require_preparation_identity(
    store: Path,
    run_id: str,
    expected: str,
    *,
    opened_registry: os.stat_result | None = None,
) -> None:
    if not re.fullmatch(_IDENTITY_PATTERN, expected):
        raise PreparationError("invalid grouped Decisions preparation identity")
    nonce = expected.split(".")[1]
    if _preparation_identity(store, run_id, nonce, opened_registry) != expected:
        raise PreparationError(
            "preparation identity requires its original run ID and store"
        )
