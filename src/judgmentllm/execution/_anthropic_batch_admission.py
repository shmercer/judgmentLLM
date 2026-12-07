"""Local study Batch approval for the synthetic Anthropic carrier."""

from __future__ import annotations

import hmac
import os
import secrets
import stat
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import AwareDatetime, Field, model_validator

from judgmentllm.anthropic_batch_transport import (
    ANTHROPIC_BATCH_NATIVE_MODELS,
    is_native_comparative,
    require_anthropic_batch,
)
from judgmentllm.evidence._base import EvidenceModel
from judgmentllm.lifecycle_models import LifecycleError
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
    from typing import Self

    from httpx2 import MockTransport

    from judgmentllm.batch_models import AnthropicBatchShardV1
    from judgmentllm.persistence.repository import ReadOnlyRepository
    from judgmentllm.preparation.manifest import ExecutableRunManifestV14

# pyright: reportPrivateUsage=false

APPROVAL_REFERENCE = "batch/anthropic-study-approval.json"
STUDY_CREDENTIAL_SELECTOR = "provider=anthropic"
_Tag = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
_Routing = Literal["credential_scoped", "workspace_header"]


class StudyBatchApprovalV1(EvidenceModel):
    selector: Literal["provider=anthropic"] = STUDY_CREDENTIAL_SELECTOR
    operation: Literal["submit"] = "submit"
    scope_sha256: SHA256
    expires_at: AwareDatetime | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    item_tag: _Tag
    routing: _Routing
    nonce: SHA256 = Field(repr=False)
    key_mac: SHA256 = Field(repr=False)


class StudyBatchFixturePolicyV1(EvidenceModel):
    """Independently supplied limits and service envelope for one synthetic job."""

    provider: Literal["anthropic"]
    endpoint: Literal["messages"]
    model: Literal["claude-haiku-5-5", "claude-sonnet-5-5"]
    jobs: int = Field(ge=1, le=1)
    routing: _Routing
    capture: Literal["full", "minimal"]
    max_members: int = Field(gt=0, le=1000)
    max_request_bytes: int = Field(gt=0, le=16_777_216)
    max_output_tokens_per_member: int = Field(gt=0)
    max_result_record_bytes: int = Field(gt=0, le=1_048_576)
    max_result_source_bytes: int = Field(gt=0, le=8_388_608)
    approved_spend_microusd: int = Field(gt=0)
    bounded_spend_microusd: int = Field(gt=0)
    approved_retention_days: int = Field(gt=0)
    bounded_retention_days: int = Field(gt=0)

    @model_validator(mode="after")
    def within_approval(self) -> Self:
        if (
            self.bounded_spend_microusd > self.approved_spend_microusd
            or self.bounded_retention_days > self.approved_retention_days
            or self.max_result_record_bytes > self.max_result_source_bytes
        ):
            raise ValueError("Anthropic study Batch policy exceeds its approval")
        return self


def prior_approval(
    repository: ReadOnlyRepository,
    run_id: str,
    scope: str,
    *,
    expires_at: datetime,
    approving: bool,
) -> StudyBatchApprovalV1 | None:
    prior = read_reference(repository, run_id, APPROVAL_REFERENCE, StudyBatchApprovalV1)
    if approving:
        if prior is not None:
            raise IntegrityError("Anthropic study Batch approval already exists")
    elif (
        prior is None
        or prior.scope_sha256 != scope
        or prior.expires_at is None
        or _utc_expiry(prior.expires_at) != _utc_expiry(expires_at)
    ):
        raise IntegrityError(
            "Anthropic study Batch requires its original sealed approval"
        )
    return prior


def _utc_expiry(expires_at: datetime) -> datetime:
    if expires_at.utcoffset() is None:
        raise LifecycleError(
            "validation", "Anthropic study Batch expiry requires a UTC offset"
        )
    return expires_at.astimezone(UTC)


def study_seconds_remaining(expires_at: datetime) -> float:
    remaining = (_utc_expiry(expires_at) - datetime.now(UTC)).total_seconds()
    if remaining <= 0:
        raise LifecycleError("validation", "Anthropic study Batch approval has expired")
    return remaining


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
    expires_at: datetime
    policy: StudyBatchFixturePolicyV1 | None = None

    def require_current(self) -> None:
        study_seconds_remaining(self.expires_at)

    def scope(
        self,
        repository: ReadOnlyRepository,
        manifest: ExecutableRunManifestV14,
        shard: AnthropicBatchShardV1,
        *,
        verify_originals: bool,
    ) -> str:
        from httpx2 import MockTransport

        run_id = manifest.run_id
        if (
            self.selector != STUDY_CREDENTIAL_SELECTOR
            or type(self.transport) is not MockTransport
            or repository.get_manifest(run_id).artifact.sha256 != self.seal
            or manifest.batch_context.model not in ANTHROPIC_BATCH_NATIVE_MODELS
            or (manifest.task_kind != "rubric" and not manifest.native_comparative)
        ):
            raise IntegrityError(
                "Anthropic study Batch requires the exact sealed study route and selector"
            )
        policy = (
            None
            if self.policy is None
            else StudyBatchFixturePolicyV1.model_validate(self.policy)
        )
        if policy is not None and (
            (policy.provider, policy.endpoint, policy.model, policy.capture)
            != (
                manifest.generation.provider,
                manifest.batch_context.endpoint,
                manifest.batch_context.model,
                manifest.capture,
            )
            or shard.member_count > policy.max_members
            or shard.input.byte_length > policy.max_request_bytes
        ):
            raise IntegrityError(
                "Anthropic study Batch shard exceeds its approved scope"
            )
        if verify_originals:
            _verify_metadata(repository, manifest)
            if _source_discrepancies(manifest):
                raise IntegrityError(
                    "Anthropic study Batch originals differ from the seal"
                )
            spec, _ = _restore_context(repository, manifest, None)
            checked = require_anthropic_batch(spec)
            if (
                checked.prompt.structured_output != "native"
                or manifest.native_comparative != is_native_comparative(checked)
            ):
                raise IntegrityError(
                    "Anthropic study Batch requires its sealed native output scope"
                )
            if policy is not None:
                tokens = (
                    checked.generation.max_output_tokens if checked.generation else None
                )
                if tokens is None or tokens > policy.max_output_tokens_per_member:
                    raise IntegrityError(
                        "Anthropic study Batch requires an explicit approved output token limit"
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
                *([policy] if policy is not None else []),
            ],
        )

    def resolve_approval(
        self,
        scope: str,
        prior: StudyBatchApprovalV1 | None,
    ) -> tuple[StudyBatchApprovalV1, _CredentialGrant]:
        self.require_current()
        try:
            credential, routing = self.resolve(
                self.selector, prior.item_tag if prior else None
            )
        except Exception:
            raise IntegrityError(
                "Anthropic study Batch credential selection failed"
            ) from None
        self.require_current()
        if (
            type(credential) is not _CredentialGrant
            or not credential.api_key.startswith("synthetic-anthropic-")
            or (self.policy is not None and routing != self.policy.routing)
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
            # JSON datetime offsets have minute precision. Seal the instant in UTC.
            expires_at=_utc_expiry(self.expires_at),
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
