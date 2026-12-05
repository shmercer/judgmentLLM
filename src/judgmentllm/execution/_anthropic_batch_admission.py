"""Local study Batch approval for the synthetic Anthropic carrier."""

from __future__ import annotations

import hmac
import os
import secrets
import stat
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import Field

from judgmentllm.anthropic_batch_transport import _STUDY_MODELS, require_anthropic_batch
from judgmentllm.evidence._base import EvidenceModel
from judgmentllm.persistence.hashing import canonical_bytes, semantic_digest
from judgmentllm.persistence.models import SHA256, IntegrityError
from judgmentllm.persistence.native_batch import read_reference
from judgmentllm.preparation import (
    _restore_context,
    _source_discrepancies,
    _verify_metadata,
)
from judgmentllm.providers.anthropic_batch import _CredentialGrant
from judgmentllm.providers.anthropic_batch_response import unsafe

if TYPE_CHECKING:
    from httpx2 import MockTransport

    from judgmentllm.persistence.repository import ReadOnlyRepository
    from judgmentllm.preparation.manifest import ExecutableRunManifestV14

# pyright: reportPrivateUsage=false

APPROVAL_REFERENCE = "batch/anthropic-study-approval.json"
_SELECTOR = "provider=anthropic"
_Tag = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
_Routing = Literal["credential_scoped", "workspace_header"]


class StudyBatchApprovalV1(EvidenceModel):
    selector: Literal["provider=anthropic"] = _SELECTOR
    operation: Literal["submit"] = "submit"
    scope_sha256: SHA256
    item_tag: _Tag
    routing: _Routing
    nonce: SHA256 = Field(repr=False)
    key_mac: SHA256 = Field(repr=False)


def prior_approval(
    repository: ReadOnlyRepository, run_id: str, scope: str, *, approving: bool
) -> StudyBatchApprovalV1 | None:
    prior = read_reference(repository, run_id, APPROVAL_REFERENCE, StudyBatchApprovalV1)
    if approving:
        if prior is not None:
            raise IntegrityError("Anthropic study Batch approval already exists")
    elif prior is None or prior.scope_sha256 != scope:
        raise IntegrityError(
            "Anthropic study Batch requires its original sealed approval"
        )
    return prior


def _store_identity(repository: ReadOnlyRepository) -> str:
    root = repository.root
    try:
        directory = root.lstat()
        registry = (root / "registry.sqlite3").lstat()
    except OSError:
        raise IntegrityError("Anthropic study Batch store is unavailable") from None
    if (
        sys.platform != "linux"
        or not stat.S_ISDIR(directory.st_mode)
        or not stat.S_ISREG(registry.st_mode)
        or directory.st_uid != os.geteuid()
        or registry.st_uid != os.geteuid()
        or directory.st_mode & 0o077
        or registry.st_mode & 0o022
        or registry.st_nlink != 1
    ):
        raise IntegrityError("Anthropic study Batch requires a private Linux store")
    return semantic_digest(
        "anthropic-study-batch-store-v1",
        [
            str(root),
            directory.st_dev,
            directory.st_ino,
            registry.st_dev,
            registry.st_ino,
        ],
    )


@dataclass(frozen=True, slots=True)
class StudyBatchFixtureAdmission:
    """Inject a synthetic item resolver and the only eligible transport."""

    seal: str
    selector: str
    resolve: Callable[[str, str | None], tuple[_CredentialGrant, _Routing]]
    transport: MockTransport

    def scope(
        self,
        repository: ReadOnlyRepository,
        manifest: ExecutableRunManifestV14,
        *,
        verify_originals: bool,
    ) -> str:
        from httpx2 import MockTransport

        run_id = manifest.run_id
        if (
            self.selector != _SELECTOR
            or type(self.transport) is not MockTransport
            or repository.get_manifest(run_id).artifact.sha256 != self.seal
            or manifest.batch_context.model not in _STUDY_MODELS
            or manifest.task_kind != "rubric"
        ):
            raise IntegrityError(
                "Anthropic study Batch requires the exact sealed study route and selector"
            )
        if verify_originals:
            _verify_metadata(repository, manifest)
            if _source_discrepancies(manifest):
                raise IntegrityError(
                    "Anthropic study Batch originals differ from the seal"
                )
            spec, _ = _restore_context(repository, manifest, None)
            if require_anthropic_batch(spec).prompt.structured_output != "native":
                raise IntegrityError(
                    "Anthropic study Batch requires native rubric output"
                )
        return semantic_digest(
            "anthropic-study-batch-submit-v1",
            [
                _store_identity(repository),
                run_id,
                self.seal,
                manifest.batch_context,
                "submit",
                self.selector,
            ],
        )

    def resolve_approval(
        self,
        scope: str,
        prior: StudyBatchApprovalV1 | None,
    ) -> tuple[StudyBatchApprovalV1, _CredentialGrant]:
        try:
            credential, routing = self.resolve(
                self.selector, prior.item_tag if prior else None
            )
        except Exception:
            raise IntegrityError(
                "Anthropic study Batch credential selection failed"
            ) from None
        if (
            type(credential) is not _CredentialGrant
            or not credential.api_key.startswith("synthetic-anthropic-")
            or (
                routing
                != (
                    "credential_scoped"
                    if credential.workspace_id is None
                    else "workspace_header"
                )
            )
            or (
                prior is not None
                and (credential.tag, routing) != (prior.item_tag, prior.routing)
            )
        ):
            raise IntegrityError(
                "Anthropic study Batch credential routing or item differs"
            )

        nonce = prior.nonce if prior else secrets.token_hex(32)
        verifier = hmac.digest(
            credential.api_key.encode("ascii"),
            canonical_bytes(
                [scope, nonce, credential.tag, routing, credential.workspace_id]
            ),
            "sha256",
        ).hex()
        if prior is not None:
            if not hmac.compare_digest(prior.key_mac, verifier):
                raise IntegrityError(
                    "Anthropic study Batch credential differs from its approval"
                )
            return prior, credential
        approved = StudyBatchApprovalV1(
            scope_sha256=scope,
            item_tag=credential.tag,
            routing=routing,
            nonce=nonce,
            key_mac=verifier,
        )
        workspace = (
            () if credential.workspace_id is None else (credential.workspace_id,)
        )
        if unsafe(canonical_bytes(approved), credential.api_key, workspace):
            raise IntegrityError(
                "Anthropic study Batch approval contains credential material"
            )
        return approved, credential
