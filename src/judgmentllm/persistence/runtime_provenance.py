"""Evidence of the actual runtime and package used in managed run epochs."""

from __future__ import annotations

import platform
import sys
from collections.abc import Iterator
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import Field

from judgmentllm import __version__
from judgmentllm.evidence._base import EvidenceModel
from judgmentllm.persistence.authority_runtime import (
    AuthorityRuntime,
    require_authority_runtime,
)
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import SHA256, IntegrityError, OwnershipError

if TYPE_CHECKING:
    from judgmentllm.persistence.authority import ManagedCatalog
    from judgmentllm.persistence.authority_repository import AuthorityRepository

_MEDIA = "application/vnd.judgmentllm.managed-runtime-provenance+json"
_MAX_BYTES = 4096


class ManagedRuntimeProvenanceV1(EvidenceModel):
    catalog_generation_sha256: SHA256
    runtime_profile_id: SHA256
    runtime_archive_sha256: SHA256 | None
    runtime_platform: Literal["linux", "darwin", "win32"]
    runtime_architecture: str = Field(min_length=1, max_length=64)
    filesystem: Literal["ext4", "apfs", "ntfs"]
    python_implementation: str = Field(min_length=1, max_length=64)
    python_version: str = Field(min_length=1, max_length=64)
    sqlite_version: str = Field(min_length=1, max_length=64)
    sqlite_source_id: str = Field(min_length=1, max_length=256)
    sqlite_compile_options_sha256: SHA256
    package_version: str = Field(min_length=1, max_length=64)
    package_payload_sha256: SHA256 | None


@cache
def _wheel_payload() -> str | None:
    from judgmentllm.installed_identity import read_managed_installation
    from judgmentllm.lifecycle_models import LifecycleError

    try:
        return read_managed_installation().package_payload_sha256
    except LifecycleError:
        # A source or editable installation still supplies actual runtime facts.
        return None


def _current(repository: AuthorityRepository) -> ManagedRuntimeProvenanceV1:
    profile = require_authority_runtime()
    sqlite_version, sqlite_source_id = repository.connection.execute(
        "SELECT sqlite_version(), sqlite_source_id()"
    ).fetchone()
    options = sorted(
        option for (option,) in repository.connection.execute("PRAGMA compile_options")
    )
    if sys.platform == "win32":
        system, filesystem = "win32", "ntfs"
    elif sys.platform == "darwin":
        system, filesystem = "darwin", "apfs"
    else:
        system, filesystem = "linux", "ext4"
    if isinstance(profile, AuthorityRuntime) and profile.platform == "win32":
        # The exact Windows profile already requires native AMD64 execution.
        architecture = "amd64"
    else:
        architecture = platform.machine().lower()
    # The actual catalog connection has already passed the platform volume checks.
    return ManagedRuntimeProvenanceV1(
        catalog_generation_sha256=bytes_digest(repository.original_generation),
        runtime_profile_id=profile.profile_id,
        runtime_archive_sha256=profile.archive_sha256
        if isinstance(profile, AuthorityRuntime)
        else None,
        runtime_platform=system,
        runtime_architecture=architecture,
        filesystem=filesystem,
        python_implementation=sys.implementation.name,
        python_version=platform.python_version(),
        sqlite_version=sqlite_version,
        sqlite_source_id=sqlite_source_id,
        sqlite_compile_options_sha256=semantic_digest(
            "managed-sqlite-build-options-v1", options
        ),
        package_version=__version__,
        package_payload_sha256=_wheel_payload(),
    )


def _reference(event_seq: int) -> str:
    return f"receipts/managed-runtime/v1/{event_seq}.json"


def record_managed_runtime_provenance(
    catalog: str | Path | ManagedCatalog,
    run_id: str,
    original_generation: bytes,
    *,
    owner_token: str | None = None,
) -> None:
    """Associate a checked environment with an already committed run event."""
    from judgmentllm.persistence.authority import (
        AuthorityBackpressure,
        AuthorityNotReady,
    )
    from judgmentllm.persistence.authority_repository import authority_repository
    from judgmentllm.storage import StorageWriteError

    try:
        with authority_repository(catalog) as repository:
            if repository.original_generation != original_generation:
                raise AuthorityNotReady(
                    "Runtime evidence requires the original managed catalog."
                )
            event = repository.connection.execute(
                "SELECT event_seq FROM events WHERE run_id=? AND entity_kind='run' "
                "AND entity_id=? AND ((? IS NULL AND kind='created') "
                "OR (owner_token=? AND kind IN ('owner_acquired','owner_recovered'))) "
                "ORDER BY event_seq DESC LIMIT 1",
                (run_id, run_id, owner_token, owner_token),
            ).fetchone()
            if event is None:
                raise IntegrityError(
                    "Runtime evidence requires its committed run event."
                )
            raw = canonical_bytes(_current(repository))
            with repository.transaction():
                store = repository.receipt_store(run_id)
                store.publish_reference(store.put(raw, _MEDIA), _reference(event[0]))
    except (AuthorityBackpressure, OwnershipError, StorageWriteError):
        # Optional evidence never spends scientific or recovery reservations.
        # The reader identifies the specific epoch that lacks a receipt.
        return


def iter_managed_runtime_provenance(
    repository: AuthorityRepository,
    run_id: str,
) -> Iterator[tuple[int, str, ManagedRuntimeProvenanceV1 | None]]:
    """Read verified original epoch records, including gaps, without credentials."""
    store = repository.receipt_store(run_id)
    generation = bytes_digest(repository.original_generation)
    for sequence, kind in repository.connection.execute(
        "SELECT event_seq,kind FROM events WHERE run_id=? AND entity_kind='run' "
        "AND entity_id=? AND kind IN ('created','owner_acquired','owner_recovered') "
        "ORDER BY event_seq",
        (run_id, run_id),
    ):
        try:
            raw = store.read_reference(_reference(sequence), max_bytes=_MAX_BYTES)
        except FileNotFoundError:
            yield sequence, kind, None
            continue
        record = ManagedRuntimeProvenanceV1.model_validate_json(raw)
        if (
            raw != canonical_bytes(record)
            or record.catalog_generation_sha256 != generation
        ):
            raise IntegrityError(
                "Runtime provenance differs from the original managed catalog."
            )
        yield sequence, kind, record
