"""Private retry readiness committed with a new managed Decisions seal."""

from typing import Literal

from judgmentllm.models import ID
from judgmentllm.persistence.authority_repository import AuthorityRepository
from judgmentllm.persistence.hashing import bytes_digest, canonical_bytes
from judgmentllm.persistence.models import SHA256, ExecutionModel, IntegrityError

_REFERENCE = "decisions-retry/authority.json"
_MEDIA = "application/vnd.judgmentllm.decisions-retry-authority+json"


class DecisionsRetryAuthorityV1(ExecutionModel):
    authority_version: Literal[1] = 1
    run_id: ID
    manifest_sha256: SHA256
    store_sha256: SHA256
    automatic_retry: Literal[False] = False


def _binding(repository: AuthorityRepository, run_id: str) -> DecisionsRetryAuthorityV1:
    return DecisionsRetryAuthorityV1(
        run_id=run_id,
        manifest_sha256=repository.get_manifest(run_id).artifact.sha256,
        store_sha256=bytes_digest(repository.original_generation),
    )


def bind_decisions_retry_authority(
    repository: AuthorityRepository, run_id: str, owner_token: str
) -> None:
    """Called in the owned transaction that seals the original preparation."""
    repository.require_owner(run_id, owner_token)
    store = repository.receipt_store(run_id)
    artifact = store.put(canonical_bytes(_binding(repository, run_id)), _MEDIA)
    repository.register_artifact(run_id, artifact)
    store.publish_reference(artifact, _REFERENCE)


def has_decisions_retry_authority(
    repository: AuthorityRepository, run_id: str, *, embedded_version: int | None
) -> bool:
    # Keep the exact pre-review candidate seals readable and recoverable.
    if embedded_version == 1:
        return True
    store = repository.receipt_store(run_id)
    try:
        raw = store.read_reference(_REFERENCE, max_bytes=4096)
    except FileNotFoundError:
        return False
    if raw != canonical_bytes(_binding(repository, run_id)):
        raise IntegrityError(
            "Decisions retry authority differs from its original seal or store."
        )
    registered = repository.get_registered_artifact(run_id, bytes_digest(raw))
    if registered.media_type != _MEDIA or registered.byte_length != len(raw):
        raise IntegrityError("Decisions retry authority lacks its registered evidence.")
    sealed_together = repository.connection.execute(
        """SELECT 1 FROM events authority JOIN events seal
             ON seal.run_id=authority.run_id AND seal.event_seq=authority.event_seq-1
             WHERE authority.run_id=? AND authority.kind='artifact_registered'
               AND authority.entity_id=? AND seal.kind='manifest_sealed'
               AND seal.owner_token=authority.owner_token""",
        (run_id, registered.sha256),
    ).fetchone()
    if sealed_together is None:
        raise IntegrityError(
            "Decisions retry authority was not retained with its seal."
        )
    return True
