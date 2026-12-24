"""Private credential commitments for original native Decisions sends."""

from __future__ import annotations

import hmac
import secrets
from collections.abc import Awaitable, Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Literal, TypeVar

from pydantic import Field

from judgmentllm.decisions._base import DecisionsModel
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import SHA256, IntegrityError, NotFoundError
from judgmentllm.persistence.repository import Repository
from judgmentllm.transport import PhysicalRequestIdentityV1, physical_identity

OPENAI_DECISIONS_URL = "https://api.openai.com/v1/decisions"
_DOMAIN = "openai-decisions-original-credential-v1"
_MEDIA = "application/vnd.judgmentllm.openai-decisions-account+json"
_MAX_BYTES = 8_192


class OpenAIDecisionsAccountProofV1(DecisionsModel):
    """An owned send-boundary commitment, independent of provider acceptance."""

    record_type: Literal["openai_decisions_account_v1"] = "openai_decisions_account_v1"
    manifest_sha256: SHA256
    identity: PhysicalRequestIdentityV1
    payload_sha256: SHA256
    nonce: SHA256 = Field(repr=False)
    key_mac: SHA256 = Field(repr=False)

    @classmethod
    def for_credential(
        cls,
        key: str,
        manifest_sha256: str,
        identity: PhysicalRequestIdentityV1,
        payload_sha256: str,
    ) -> OpenAIDecisionsAccountProofV1:
        nonce = secrets.token_hex(32)
        return cls(
            manifest_sha256=manifest_sha256,
            identity=identity,
            payload_sha256=payload_sha256,
            nonce=nonce,
            key_mac=_key_mac(key, manifest_sha256, identity, payload_sha256, nonce),
        )

    def matches_credential(self, key: str) -> bool:
        return hmac.compare_digest(
            self.key_mac,
            _key_mac(
                key,
                self.manifest_sha256,
                self.identity,
                self.payload_sha256,
                self.nonce,
            ),
        )


_NATIVE_ROUTES = {
    "gemini": (
        "decisions",
        "https://generativelanguage.googleapis.com/v1beta/decisions",
    ),
    "typesafe": ("systemone", "https://api.typesafe.ai/v1/systemone"),
}


class NativeDecisionsAccountProofV1(DecisionsModel):
    record_type: Literal["native_decisions_account_v1"] = "native_decisions_account_v1"
    provider: Literal["gemini", "typesafe"]
    manifest_sha256: SHA256
    identity: PhysicalRequestIdentityV1
    payload_sha256: SHA256
    nonce: SHA256 = Field(repr=False)
    key_mac: SHA256 = Field(repr=False)

    @classmethod
    def for_credential(
        cls,
        provider: Literal["gemini", "typesafe"],
        key: str,
        manifest_sha256: str,
        identity: PhysicalRequestIdentityV1,
        payload_sha256: str,
    ) -> NativeDecisionsAccountProofV1:
        nonce = secrets.token_hex(32)
        return cls(
            provider=provider,
            manifest_sha256=manifest_sha256,
            identity=identity,
            payload_sha256=payload_sha256,
            nonce=nonce,
            key_mac=_native_key_mac(
                provider, key, manifest_sha256, identity, payload_sha256, nonce
            ),
        )

    def matches_credential(self, key: str) -> bool:
        return hmac.compare_digest(
            self.key_mac,
            _native_key_mac(
                self.provider,
                key,
                self.manifest_sha256,
                self.identity,
                self.payload_sha256,
                self.nonce,
            ),
        )


def _native_key_mac(
    provider: Literal["gemini", "typesafe"],
    key: str,
    manifest_sha256: str,
    identity: PhysicalRequestIdentityV1,
    payload_sha256: str,
    nonce: str,
) -> str:
    message = canonical_bytes(
        [
            "native-decisions-original-credential-v1",
            provider,
            *_NATIVE_ROUTES[provider],
            "POST",
            manifest_sha256,
            identity,
            payload_sha256,
            nonce,
        ]
    )
    return hmac.digest(key.encode("utf-8"), message, "sha256").hex()


_NATIVE_DOMAIN = "native-decisions-original-credential-v1"
_NATIVE_MEDIA = "application/vnd.judgmentllm.native-decisions-account+json"
_DecisionsAccountProof = OpenAIDecisionsAccountProofV1 | NativeDecisionsAccountProofV1
_Proof = TypeVar("_Proof", OpenAIDecisionsAccountProofV1, NativeDecisionsAccountProofV1)

_native_recorder: ContextVar[
    tuple[str, Callable[[NativeDecisionsAccountProofV1], None]] | None
] = ContextVar("native_decisions_account_recorder", default=None)


@contextmanager
def recording_native_decisions_account(
    manifest_sha256: str, record: Callable[[NativeDecisionsAccountProofV1], None]
) -> Generator[None]:
    token = _native_recorder.set((manifest_sha256, record))
    try:
        yield
    finally:
        _native_recorder.reset(token)


def capture_native_decisions_account(
    provider: Literal["gemini", "typesafe"],
    key: str,
    identity: PhysicalRequestIdentityV1,
    payload_sha256: str,
) -> None:
    if (recorder := _native_recorder.get()) is not None:
        seal, register = recorder
        register(
            NativeDecisionsAccountProofV1.for_credential(
                provider, key, seal, identity, payload_sha256
            )
        )


def _proof_scope(proof: _DecisionsAccountProof) -> tuple[str, str]:
    if isinstance(proof, NativeDecisionsAccountProofV1):
        return proof.provider, _NATIVE_ROUTES[proof.provider][0]
    return "openai", "decisions"


def _key_mac(
    key: str,
    manifest_sha256: str,
    identity: PhysicalRequestIdentityV1,
    payload_sha256: str,
    nonce: str,
) -> str:
    # As for ordinary OpenAI Batch, use the high-entropy API key as the HMAC
    # key, with a new challenge and a different domain for this route.
    message = canonical_bytes(
        [
            _DOMAIN,
            "OPENAI_API_KEY",
            "POST",
            OPENAI_DECISIONS_URL,
            manifest_sha256,
            identity,
            payload_sha256,
            nonce,
        ]
    )
    return hmac.digest(key.encode("utf-8"), message, "sha256").hex()


_RecordAccount = Callable[
    [OpenAIDecisionsAccountProofV1], Awaitable[OpenAIDecisionsAccountProofV1]
]
decisions_account_recorder: ContextVar[tuple[str, _RecordAccount] | None] = ContextVar(
    "openai_decisions_account_recorder", default=None
)


@contextmanager
def recording_decisions_account(
    manifest_sha256: str, record: _RecordAccount
) -> Generator[None]:
    token = decisions_account_recorder.set((manifest_sha256, record))
    try:
        yield
    finally:
        decisions_account_recorder.reset(token)


def account_proof_reference(submission_id: str) -> str:
    return f"decisions-account/{bytes_digest(submission_id.encode())}.json"


def _verify_original(
    repository: Repository,
    proof: _DecisionsAccountProof,
    *,
    sending: bool = False,
) -> None:
    identity = proof.identity
    run = repository.get_run(identity.run_id)
    attempt = repository.get_attempt(identity.run_id, identity.attempt_id)
    submission = repository.get_submission(identity.run_id, identity.submission_id)
    if (
        (run.provider, run.endpoint) != _proof_scope(proof)
        or proof.manifest_sha256 != run.manifest_sha256
        or attempt.attempt_number != 1
        or attempt.authorization_id is not None
        or identity
        != physical_identity(run.run_id, attempt.request_uid, attempt.attempt_id)
        or submission.attempt_id != attempt.attempt_id
        or submission.correlation_id != identity.correlation_id
        or attempt.payload_sha256 != proof.payload_sha256
        or submission.payload_sha256 != proof.payload_sha256
    ):
        raise IntegrityError("Decisions credential proof differs from its original")
    if sending and (attempt.state != "submitting" or submission.state != "submitting"):
        raise IntegrityError("Decisions original is outside its send boundary")


def register_account_proof(
    repository: Repository,
    store: ArtifactStore | None,
    proof: _DecisionsAccountProof,
    *,
    owner_token: str,
) -> None:
    run_id = proof.identity.run_id
    repository.require_owner(run_id, owner_token)
    native = isinstance(proof, NativeDecisionsAccountProofV1)
    media = _NATIVE_MEDIA if native else _MEDIA
    domain = _NATIVE_DOMAIN if native else _DOMAIN
    if repository.managed_authority:
        from judgmentllm.persistence.authority import ReservedEvidence
        from judgmentllm.persistence.authority_repository import AuthorityRepository

        assert isinstance(repository, AuthorityRepository)
        data = canonical_bytes(proof)

        def register() -> None:
            _verify_original(repository, proof, sending=True)
            receipts = repository.receipt_store(run_id)
            artifact = receipts.put(data, media)
            receipts.publish_reference(
                artifact, account_proof_reference(proof.identity.submission_id)
            )
            repository._register_artifact(  # pyright: ignore[reportPrivateUsage]
                run_id, artifact, event_state=domain
            )

        repository.record_reserved_fact(
            ReservedEvidence(
                run_id,
                proof.identity.submission_id,
                semantic_digest(
                    "managed-native-account-proof-v1"
                    if native
                    else "managed-openai-account-proof-v1",
                    proof,
                ),
                32 * 1024 + 4 * len(data),
            ),
            owner_token,
            register,
        )
        return
    if native or store is None:
        raise IntegrityError("Historical credential proof requires its original store.")
    artifact = store.put(canonical_bytes(proof), _MEDIA)
    store.publish_reference(
        artifact, account_proof_reference(proof.identity.submission_id)
    )
    with repository.execution_transaction(run_id, owner_token):
        _verify_original(repository, proof, sending=True)
        repository._register_artifact(  # pyright: ignore[reportPrivateUsage]
            run_id, artifact, event_state=_DOMAIN
        )


def read_account_proof(
    repository: Repository, store: ArtifactStore | None, run_id: str, submission_id: str
) -> OpenAIDecisionsAccountProofV1 | None:
    """Open the owned commitment. Absence is never proof for a historical send."""
    return _read_proof(
        repository,
        store,
        run_id,
        submission_id,
        OpenAIDecisionsAccountProofV1,
        _MEDIA,
        _DOMAIN,
    )


def read_native_account_proof(
    repository: Repository, run_id: str, submission_id: str
) -> NativeDecisionsAccountProofV1 | None:
    return _read_proof(
        repository,
        None,
        run_id,
        submission_id,
        NativeDecisionsAccountProofV1,
        _NATIVE_MEDIA,
        _NATIVE_DOMAIN,
    )


def _read_proof(
    repository: Repository,
    store: ArtifactStore | None,
    run_id: str,
    submission_id: str,
    proof_type: type[_Proof],
    media: str,
    domain: str,
) -> _Proof | None:
    receipts = (
        repository.receipt_store(run_id) if repository.managed_authority else store
    )
    if receipts is None:
        raise IntegrityError("Historical credential proof requires its original store.")
    try:
        raw = receipts.read_reference(
            account_proof_reference(submission_id), max_bytes=_MAX_BYTES
        )
    except FileNotFoundError:
        return None
    except OSError:
        raise IntegrityError("Decisions credential proof is unavailable") from None
    digest = bytes_digest(raw)
    try:
        proof = proof_type.model_validate_json(raw)
        registered = repository.get_registered_artifact(run_id, digest)
    except (ValueError, NotFoundError):
        raise IntegrityError("Decisions credential proof is invalid") from None
    if (
        len(raw) > _MAX_BYTES
        or canonical_bytes(proof) != raw
        or (proof.identity.run_id, proof.identity.submission_id)
        != (run_id, submission_id)
        or registered.media_type != media
        or registered.byte_length != len(raw)
    ):
        raise IntegrityError("Decisions credential proof is invalid")
    if not repository.managed_authority:
        receipts.verify(registered)
    _verify_original(repository, proof)
    event = repository.connection.execute(
        """SELECT 1 FROM events binding
           JOIN events send ON send.run_id=binding.run_id
                AND send.entity_kind='submission' AND send.entity_id=?
                AND send.kind='transition'
                AND send.new_state IN ('submitting','local_forward_armed')
                AND send.owner_token=binding.owner_token
                AND send.event_seq<binding.event_seq
           WHERE binding.run_id=? AND binding.entity_kind='artifact' AND binding.entity_id=?
                AND binding.kind='artifact_registered' AND binding.new_state=? LIMIT 1""",
        (submission_id, run_id, digest, domain),
    ).fetchone()
    if event is None:
        raise IntegrityError("Decisions credential proof lacks owned registration")
    return proof
