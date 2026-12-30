"""Build metadata for selecting an installed offline Batch audit verifier."""

import base64
import csv
import hashlib
import re
from importlib import metadata
from io import StringIO
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal

from pydantic import Field

from judgmentllm import __version__
from judgmentllm.lifecycle_errors import LifecycleError
from judgmentllm.models import StrictModel, VersionedModel
from judgmentllm.persistence.artifacts import open_regular_file
from judgmentllm.persistence.authority_runtime import (
    AuthorityRuntimeError,
    CompatibleAuthorityRuntime,
    require_authority_runtime,
)
from judgmentllm.persistence.hashing import semantic_digest
from judgmentllm.persistence.models import SHA256, ArtifactIntegrityError

_IDENTITY_PATH = "judgmentllm/installed_identity.py"
_REQUIRED_PATHS = {
    _IDENTITY_PATH,
    "judgmentllm/__init__.py",
    "judgmentllm/cli.py",
    "judgmentllm/execution/batch_exports.py",
}
_SHA256 = re.compile(r"sha256=[A-Za-z0-9_-]{42}[AEIMQUYcgkosw048]")


class NamedBatchAuditVerificationV1(VersionedModel):
    """Compatibility for offline verification with an explicit bundle ID."""

    audit_schema_versions: tuple[int, ...]


class InstalledIdentityV1(StrictModel):
    """Identity of the Python package payload recorded at wheel build time."""

    installed_identity_version: Literal[1] = 1
    package_version: str
    package_payload_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    named_batch_audit_verification: NamedBatchAuditVerificationV1


class ManagedInstallationV1(StrictModel):
    managed_installation_version: Literal[1] = 1
    package_version: str
    package_payload_sha256: SHA256
    managed_runtime_profile_id: SHA256
    runtime_archive_sha256: SHA256
    runtime_platform: str


class ManagedInstallationV2(StrictModel):
    """Verified wheel payload and admitted compatible managed runtime."""

    managed_installation_version: Literal[2] = 2
    managed_runtime_contract_version: Literal[1] = 1
    package_version: str
    package_payload_sha256: SHA256
    managed_runtime_profile_id: SHA256
    runtime_archive_sha256: None = None
    runtime_platform: str
    runtime_architecture: str
    runtime_python_version: str
    runtime_sqlite_version: str
    runtime_filesystem: str


def _package_hashes(record: str) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for name, digest, _size in csv.reader(StringIO(record, newline=""), strict=True):
        if not name.startswith("judgmentllm/"):
            continue
        path = PurePosixPath(name)
        if not digest and path.suffix == ".pyc" and "__pycache__" in path.parts:
            continue  # Installers can append bytecode rows without hashes.
        if (
            path.as_posix() != name
            or ".." in path.parts
            or "\\" in name
            or name in hashes
            or _SHA256.fullmatch(digest) is None
        ):
            raise ValueError("Invalid packaged file record")
        hashes[name] = digest
    if not _REQUIRED_PATHS.issubset(hashes):
        raise ValueError("Missing packaged file records")
    return hashes


def _installed_package() -> tuple[metadata.Distribution, dict[str, str]]:
    try:
        distribution = metadata.distribution("judgmentllm")
        installed_path = distribution.locate_file(_IDENTITY_PATH)
        record = distribution.read_text("RECORD")
        if (
            not record
            or not distribution.read_text("WHEEL")
            or distribution.version != __version__
            or not isinstance(installed_path, Path)
        ):
            raise ValueError("No matching installed wheel metadata")
        try:
            if installed_path.resolve() != Path(__file__).resolve():
                raise ValueError("Installed wheel metadata refers to a different path")
        except RuntimeError as error:
            # Python 3.11 Path.resolve() can raise this for a symlink loop.
            raise ValueError("Cannot resolve installed wheel path") from error
        hashes = _package_hashes(record)
    except (OSError, ValueError, csv.Error, metadata.PackageNotFoundError):
        raise LifecycleError(
            "unsupported_capability",
            "Installed build identity is unavailable. Use a non-editable "
            "JudgmentLLM wheel installation with its build metadata intact.",
        ) from None
    return distribution, hashes


def read_installed_identity() -> InstalledIdentityV1:
    """Read the installed wheel's metadata without hashing checkout or installed code."""
    _, hashes = _installed_package()
    return installed_identity_for_payload(
        semantic_digest("judgmentllm-wheel-payload-v1", hashes)
    )


def installed_identity_for_payload(payload: str) -> InstalledIdentityV1:
    return InstalledIdentityV1(
        package_version=__version__,
        package_payload_sha256=payload,
        named_batch_audit_verification=NamedBatchAuditVerificationV1(
            audit_schema_versions=(1, 2, 3, 4)
        ),
    )


def read_managed_installation() -> ManagedInstallationV1 | ManagedInstallationV2:
    """Verify the installed backend payload and loaded managed runtime together."""
    distribution, hashes = _installed_package()
    try:
        runtime = require_authority_runtime()
    except AuthorityRuntimeError as exc:
        raise LifecycleError("unsupported_capability", str(exc)) from None
    try:
        root = Path(__file__).resolve().parent.parent
        for name, expected in hashes.items():
            path = distribution.locate_file(name)
            if (
                not isinstance(path, Path)
                or path != root / name
                or path.resolve() != path
            ):
                raise ValueError(
                    "Installed payload path differs from its wheel record."
                )
            with open_regular_file(path) as stream:
                digest = hashlib.file_digest(stream, "sha256").digest()
            actual = base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")
            if expected != f"sha256={actual}":
                raise ValueError("Installed payload differs from its wheel record.")
    except (ArtifactIntegrityError, OSError, ValueError):
        raise LifecycleError(
            "unsupported_capability",
            "The installed JudgmentLLM payload failed verification. "
            "Install the reviewed offline wheel bundle in a fresh environment.",
        ) from None
    payload = semantic_digest("judgmentllm-wheel-payload-v1", hashes)
    if isinstance(runtime, CompatibleAuthorityRuntime):
        return ManagedInstallationV2(
            package_version=__version__,
            package_payload_sha256=payload,
            managed_runtime_profile_id=runtime.profile_id,
            runtime_platform=runtime.platform,
            runtime_architecture=runtime.policy.architecture,
            runtime_python_version=runtime.python_version,
            runtime_sqlite_version=runtime.sqlite_version,
            runtime_filesystem=runtime.policy.filesystem,
        )
    return ManagedInstallationV1(
        package_version=__version__,
        package_payload_sha256=payload,
        managed_runtime_profile_id=runtime.profile_id,
        runtime_archive_sha256=runtime.archive_sha256,
        runtime_platform=runtime.platform,
    )
