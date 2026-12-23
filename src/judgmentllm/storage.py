"""Advisory researcher storage estimates and observed local write failures."""

from __future__ import annotations

import errno
import shutil
import sqlite3
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from judgmentllm.models import StrictModel
from judgmentllm.persistence.models import PersistenceError

if TYPE_CHECKING:
    from collections.abc import Generator

    from judgmentllm.preparation.manifest import ExecutableRunManifest

_KIB = 1024
_MIB = _KIB**2


class StorageEstimateV1(StrictModel):
    """Approximate additional use on the named local volume, in bytes."""

    storage_estimate_version: Literal[1] = 1
    scope: Literal["run", "selection"]
    location: str
    physical_requests: int
    pending_requests: int
    logical_tasks: int
    prepared_input_bytes: int | None
    estimated_retained_growth_bytes: int
    estimated_peak_additional_bytes: int
    available_bytes: int | None
    forecast_shortage: bool | None


class StorageWriteError(PersistenceError):
    """A known local write failed or its immediate input does not fit."""

    def __init__(self, phase: str, location: Path, required_bytes: int | None = None):
        self.phase = phase
        self.location = str(location.absolute())
        self.available_bytes = available_storage(location)
        self.required_bytes = required_bytes
        self.cut_id: str | None = None
        available = (
            ""
            if self.available_bytes is None
            else f" {self.available_bytes:,} bytes available."
        )
        super().__init__(
            f"Local storage cannot complete {phase} at {self.location!r}.{available} "
            "Free space and continue with the original saved run if one exists."
        )


def available_storage(location: Path) -> int | None:
    """Read free bytes at the intended destination or its nearest existing parent."""
    path = location.absolute()
    while True:
        try:
            if sys.platform == "win32":
                from judgmentllm.persistence._windows_namespace import (
                    caller_available_bytes,
                )

                directory = path.parent if path.is_file() else path
                return caller_available_bytes(directory)
            return shutil.disk_usage(path).free
        except FileNotFoundError:
            if path.parent == path:
                return None
            path = path.parent
        except OSError:
            return None


def is_storage_full(error: BaseException) -> bool:
    """Recognize filesystem/quota exhaustion and SQLite's extended FULL code."""
    if isinstance(error, sqlite3.Error):
        return (getattr(error, "sqlite_errorcode", 0) & 0xFF) == sqlite3.SQLITE_FULL
    return isinstance(error, OSError) and (
        error.errno in {errno.ENOSPC, getattr(errno, "EDQUOT", -1)}
        or getattr(error, "winerror", None) in {39, 112, 1295}
    )


@contextmanager
def storage_write(
    phase: str, location: Path, *, required_bytes: int | None = None
) -> Generator[None]:
    """Check a known imminent allocation and report actual failures at their source."""
    if required_bytes is not None:
        free = available_storage(location)
        if free is not None and required_bytes > free:
            raise StorageWriteError(phase, location, required_bytes)
    try:
        yield
    except StorageWriteError as error:
        if error.phase == "committing the managed catalog":
            raise StorageWriteError(phase, location, required_bytes) from error
        raise
    except (OSError, sqlite3.Error) as error:
        if is_storage_full(error):
            raise StorageWriteError(phase, location, required_bytes) from error
        raise


def estimate_storage(
    location: Path,
    *,
    requests: int,
    tasks: int,
    capture: Literal["full", "minimal"],
    output_tokens: int | None,
    explanations: bool,
    pending_requests: int | None = None,
    prepared_input_bytes: int | None = None,
    largest_staged_input: int = 0,
    unprepared_input_bytes: int = 0,
    unpublished_projection: bool = False,
    scope: Literal["run", "selection"] = "run",
) -> StorageEstimateV1:
    """Apply short-text fixture rates, with separate WAL and staging allowances."""
    pending = requests if pending_requests is None else min(requests, pending_requests)
    remaining_tasks = (tasks * pending + requests - 1) // requests if requests else 0
    tokens = output_tokens if output_tokens is not None else 512
    response_bytes = 4 * (tokens if explanations else min(tokens, 128))
    # Receipt, usage, normalized result and projection rates from the installed
    # 1k–10k Batch campaigns. Raw evidence adds an allowance only for full capture.
    retained = (
        unprepared_input_bytes
        + pending * (32 * _KIB + (response_bytes if capture == "full" else 0))
        + remaining_tasks * (12 * _KIB + (response_bytes if explanations else 0))
    )
    projection = tasks * (12 * _KIB + (response_bytes if explanations else 0))
    if unpublished_projection:
        retained += projection
    # Allow for one prepared upload or for the collection/publication stage,
    # whichever is larger. The WAL allowance follows measured recycled WAL sizes.
    # Publication can include rows from earlier collection windows.
    wal = max(16 * _MIB, min(144 * _MIB, pending * 6 * _KIB)) if pending else 0
    scratch = (
        max(largest_staged_input, tasks * 12 * _KIB)
        if pending
        else projection
        if unpublished_projection
        else 0
    )
    peak = retained + wal + scratch
    free = available_storage(location)
    return StorageEstimateV1(
        scope=scope,
        location=str(location.absolute()),
        physical_requests=requests,
        pending_requests=pending,
        logical_tasks=tasks,
        prepared_input_bytes=prepared_input_bytes,
        estimated_retained_growth_bytes=retained,
        estimated_peak_additional_bytes=peak,
        available_bytes=free,
        forecast_shortage=None if free is None else peak > free,
    )


def estimate_manifest_storage(
    location: Path,
    manifest: ExecutableRunManifest,
    *,
    requests: int,
    tasks: int,
    pending_requests: int | None = None,
    prepared_input_bytes: int | None = None,
    largest_staged_input: int = 0,
    before_preparation: bool = False,
    unpublished_projection: bool = False,
) -> StorageEstimateV1:
    """Use exact saved counts and existing preparation commitments if available."""
    settings = manifest.generation.settings
    return estimate_storage(
        location,
        requests=requests,
        tasks=tasks,
        capture=manifest.capture,
        output_tokens=settings.max_output_tokens if settings is not None else None,
        explanations=manifest.execution.explanations,
        pending_requests=pending_requests,
        prepared_input_bytes=prepared_input_bytes,
        largest_staged_input=largest_staged_input,
        unpublished_projection=unpublished_projection,
        unprepared_input_bytes=(
            sum(source.byte_length for source in manifest.sources)
            if before_preparation and manifest.capture == "full"
            else 0
        ),
    )
