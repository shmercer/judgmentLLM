"""Private credential continuity for an owned original V3 generative run."""

import hmac
import secrets
from typing import Literal

from judgmentllm._auth import OriginalLiveCredentialMismatch
from judgmentllm.persistence.hashing import canonical_bytes
from judgmentllm.persistence.models import (
    SHA256,
    ArtifactIdentity,
    ExecutionModel,
    IntegrityError,
)
from judgmentllm.persistence.receipt_store import ReceiptWriter
from judgmentllm.persistence.repository import Repository

_MEDIA = "application/vnd.judgmentllm.original-live-account+json"
_PROVIDER = Literal["openai", "anthropic", "gemini"]


class _CredentialCommitment(ExecutionModel):
    manifest_sha256: SHA256
    nonce: SHA256
    verifier: SHA256


def _verifier(key: str, provider: _PROVIDER, seal: str, nonce: str) -> str:
    message = canonical_bytes(
        ["judgmentllm-original-live-account-v1", provider, seal, nonce]
    )
    return hmac.digest(key.encode("utf-8"), message, "sha256").hex()


def verify_original_live_credential(
    repository: Repository,
    store: ReceiptWriter[object],
    run_id: str,
    owner_token: str,
    provider: str,
    manifest_sha256: str,
    key: str,
) -> str:
    """Commit the first eligible credential before admission and verify it on continuation."""
    if provider not in ("openai", "anthropic", "gemini"):
        raise IntegrityError("original generative live credential scope differs")
    with repository.execution_transaction(run_id, owner_token):
        rows = repository.connection.execute(
            "SELECT sha256,byte_length,media_type,relative_path FROM artifacts "
            "WHERE run_id=? AND media_type=? LIMIT 2",
            (run_id, _MEDIA),
        ).fetchall()
        if rows:
            if len(rows) != 1:
                raise IntegrityError(
                    "original generative live credential binding is ambiguous"
                )
            artifact = ArtifactIdentity.model_validate(dict(rows[0]))
            raw = store.read(artifact, max_bytes=4096)
            try:
                binding = _CredentialCommitment.model_validate_json(raw)
            except ValueError:
                raise IntegrityError(
                    "original generative live credential binding is invalid"
                ) from None
            if (
                binding.manifest_sha256 != manifest_sha256
                or canonical_bytes(binding) != raw
            ):
                raise IntegrityError(
                    "original generative live credential binding differs from its seal"
                )
            if not hmac.compare_digest(
                binding.verifier,
                _verifier(key, provider, manifest_sha256, binding.nonce),
            ):
                raise OriginalLiveCredentialMismatch()
            return artifact.sha256

        prior_admission = repository.connection.execute(
            "SELECT 1 FROM submissions WHERE run_id=? AND state <> 'prepared' LIMIT 1",
            (run_id,),
        ).fetchone()
        if prior_admission is not None:
            raise IntegrityError(
                "original generative live credential binding is missing after admission"
            )
        nonce = secrets.token_hex(32)
        binding = _CredentialCommitment(
            manifest_sha256=manifest_sha256,
            nonce=nonce,
            verifier=_verifier(key, provider, manifest_sha256, nonce),
        )
        artifact = store.put(canonical_bytes(binding), _MEDIA)
        repository._register_artifact(run_id, artifact)  # pyright: ignore[reportPrivateUsage]
        return artifact.sha256
