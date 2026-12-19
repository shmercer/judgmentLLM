"""Private, hash-only evidence for an admitted Anthropic Batch member failure."""

from dataclasses import dataclass
from typing import Literal

from judgmentllm.batch_models import (
    ANTHROPIC_BATCH_ADMISSION_PREFIX,
    AnthropicBatchAdmissionV1,
    AnthropicBatchMemberReceiptV1,
)
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.hashing import bytes_digest, canonical_bytes
from judgmentllm.persistence.models import (
    ArtifactIdentity,
    IntegrityError,
    NotFoundError,
)
from judgmentllm.persistence.native_batch import latest
from judgmentllm.persistence.repository import Repository
from judgmentllm.providers.anthropic_batch_response import AnthropicFailureCategory

_CATEGORIES: tuple[AnthropicFailureCategory, ...] = ("invalid_request", "server_error")
_MEDIA_TYPE = "application/vnd.judgmentllm.anthropic-batch-member-failure+json"


@dataclass(frozen=True)
class MemberFailureBinding:
    receipt: AnthropicBatchMemberReceiptV1
    category: AnthropicFailureCategory


def _commitment(
    receipt: AnthropicBatchMemberReceiptV1,
    fact: AnthropicFailureCategory | Literal["disputed"],
) -> ArtifactIdentity:
    data = canonical_bytes(
        [
            1,
            "anthropic-batch-member-failure",
            receipt.identity.run_id,
            receipt.member_key,
            receipt.identity.attempt_id,
            bytes_digest(canonical_bytes(receipt)),
            receipt.identity.observation_id,
            fact,
        ]
    )
    return ArtifactStore.hash_only(bytes_digest(data), len(data), _MEDIA_TYPE)


def bind_initial(
    repository: Repository,
    receipt: AnthropicBatchMemberReceiptV1,
    category: AnthropicFailureCategory,
) -> None:
    """Called inside the first owned observation write, before response_saved."""
    if (
        receipt.provider_result != "errored"
        or receipt.kind != "provider_error"
        or receipt.original is not None
        or receipt.identity.observation_id is None
        or category not in _CATEGORIES
    ):
        raise IntegrityError("Anthropic Batch failure binding lacks an errored member")
    repository.register_artifact(
        receipt.identity.run_id, _commitment(receipt, category)
    )


def _registration(
    repository: Repository, run_id: str, expected: ArtifactIdentity
) -> tuple[int, str] | None:
    try:
        actual = repository.get_registered_artifact(run_id, expected.sha256)
    except NotFoundError:
        return None
    if actual != expected:
        raise IntegrityError("Anthropic Batch failure artifact identity differs")
    rows = repository.connection.execute(
        "SELECT event_seq,owner_token FROM events "
        "WHERE run_id=? AND entity_kind='artifact' AND entity_id=? "
        "AND kind='artifact_registered' LIMIT 2",
        (run_id, expected.sha256),
    ).fetchall()
    if len(rows) != 1 or rows[0][1] is None:
        raise IntegrityError(
            "Anthropic Batch failure artifact lacks its owned registration"
        )
    return rows[0][0], rows[0][1]


def member_disputed(
    repository: Repository, receipt: AnthropicBatchMemberReceiptV1
) -> bool:
    return (
        _registration(
            repository, receipt.identity.run_id, _commitment(receipt, "disputed")
        )
        is not None
    )


def source_disputed(
    repository: Repository, receipt: AnthropicBatchMemberReceiptV1
) -> bool:
    # A missing or withheld replay row can conflict before member comparison.
    admission = latest(
        repository,
        receipt.identity.run_id,
        "cursor",
        ANTHROPIC_BATCH_ADMISSION_PREFIX + receipt.source_id,
        AnthropicBatchAdmissionV1,
        require_retained=True,
        bounded_reads=True,
    )
    return admission is not None and admission.code == "source_conflict"


def read_binding(
    repository: Repository,
    receipt: AnthropicBatchMemberReceiptV1,
    *,
    through_event: int | None = None,
) -> MemberFailureBinding | None:
    """Read a first-observation binding, withholding absent or disputed evidence."""
    run_id = receipt.identity.run_id
    if receipt.provider_result != "errored" or member_disputed(repository, receipt):
        return None
    found: list[AnthropicFailureCategory] = []
    for category in _CATEGORIES:
        registration = _registration(repository, run_id, _commitment(receipt, category))
        if registration is None:
            continue
        event_seq, owner = registration
        # These events are written on either side of the registration in the same
        # owned member transaction. A later registration cannot backfill a class.
        if (
            repository.connection.execute(
                "SELECT 1 FROM batch_member_receipts b "
                "JOIN observations o USING(run_id,observation_id,attempt_id,submission_id,observation_key) "
                "JOIN events recorded ON recorded.run_id=b.run_id "
                "AND recorded.entity_kind='observation' AND recorded.entity_id=b.observation_id "
                "JOIN events saved ON saved.run_id=b.run_id "
                "AND saved.entity_kind='attempt' AND saved.entity_id=b.attempt_id "
                "WHERE b.run_id=? AND b.observation_id=? AND b.member_key=? AND b.attempt_id=? "
                "AND b.receipt_sha256=? AND o.kind='provider_error' AND o.raw_sha256=? "
                "AND recorded.kind='observation_recorded' AND recorded.event_seq<? AND recorded.owner_token=? "
                "AND saved.kind='transition' AND saved.new_state='response_saved' "
                "AND saved.event_seq>? AND saved.owner_token=? "
                "AND (? IS NULL OR saved.event_seq<=?) LIMIT 1",
                (
                    run_id,
                    receipt.identity.observation_id,
                    receipt.member_key,
                    receipt.identity.attempt_id,
                    bytes_digest(canonical_bytes(receipt)),
                    receipt.retained.sha256,
                    event_seq,
                    owner,
                    event_seq,
                    owner,
                    through_event,
                    through_event,
                ),
            ).fetchone()
            is not None
        ):
            found.append(category)
    if len(found) != 1 or source_disputed(repository, receipt):
        return None
    return MemberFailureBinding(receipt, found[0])


def dispute(repository: Repository, token: str, binding: MemberFailureBinding) -> None:
    """Withhold the original class without recording the replacement category."""
    receipt = binding.receipt
    run_id = receipt.identity.run_id
    identity = _commitment(receipt, "disputed")
    with repository.execution_transaction(run_id, token):
        repository.register_artifact(run_id, identity)
        _registration(repository, run_id, identity)
