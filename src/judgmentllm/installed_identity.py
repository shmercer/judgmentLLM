"""Build metadata for selecting an installed offline Batch audit verifier."""

import csv
import re
from importlib import metadata
from io import StringIO
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal

from pydantic import Field

from judgmentllm import __version__
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.models import StrictModel, VersionedModel
from judgmentllm.persistence.hashing import semantic_digest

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


def read_installed_identity() -> InstalledIdentityV1:
    """Read the installed wheel's metadata without hashing checkout or installed code."""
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
    return InstalledIdentityV1(
        package_version=__version__,
        package_payload_sha256=semantic_digest("judgmentllm-wheel-payload-v1", hashes),
        named_batch_audit_verification=NamedBatchAuditVerificationV1(
            audit_schema_versions=(1, 2, 3, 4)
        ),
    )
