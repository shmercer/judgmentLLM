"""Eligibility facts under a versioned, catalog-bound live preparation."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from judgmentllm.execution.retry import RetryPolicy
from judgmentllm.persistence.authority_repository import AuthorityRepository
from judgmentllm.persistence.evidence import evidence_digest
from judgmentllm.persistence.models import SHA256, ExecutionModel, IntegrityError
from judgmentllm.persistence.transport_receipts import read_transport_commitment
from judgmentllm.preparation import _load_manifest  # pyright: ignore[reportPrivateUsage]

LiveRetryReason = Literal[
    "eligible_pacing",
    "eligible_terminal",
    "policy_disabled",
    "scope_unverified",
    "original_pending",
    "original_uncertain",
    "already_admitted",
    "partially_admitted",
    "attempt_reserved",
    "failure_ineligible",
    "production_retry_unqualified",
]


class LiveRetryBasis(ExecutionModel):
    reason: LiveRetryReason
    original_attempt_id: str | None = None
    evidence_sha256: SHA256 | None = None
    next_eligible_at: str | None = None

    @property
    def eligible(self) -> bool:
        return self.reason in {"eligible_pacing", "eligible_terminal"}


_POLICY = RetryPolicy(max_attempts=2)


def live_retry_basis(
    repository: AuthorityRepository,
    run_id: str,
    request_uid: str,
    *,
    automatic: bool = False,
    registered_attempt_id: str | None = None,
) -> LiveRetryBasis:
    """Verify a complete original group and one receipt, without granting a slot."""
    manifest = _load_manifest(repository, run_id, unsealed=False)
    policy = manifest.managed_live_retry
    if policy is None:
        return LiveRetryBasis(reason="scope_unverified")
    if automatic and not policy.automatic_retry:
        return LiveRetryBasis(reason="policy_disabled")
    original = repository.get_attempt_for_request(run_id, request_uid, attempt_number=1)
    if original is None or original.state in {"prepared", "claimed"}:
        return LiveRetryBasis(reason="original_pending")
    reserved = repository.get_attempt_for_request(run_id, request_uid, attempt_number=2)
    if reserved is not None and reserved.attempt_id != registered_attempt_id:
        return LiveRetryBasis(reason="attempt_reserved")
    original_id = original.attempt_id
    if (
        repository.get_attempt_for_request(run_id, request_uid, attempt_number=3)
        is not None
    ):
        raise IntegrityError("Managed live retry exceeds the one-attempt ceiling.")
    members = repository.request_task_ids(run_id, request_uid)
    if not members or repository.attempt_task_ids(run_id, original_id) != members:
        raise IntegrityError("Managed live retry requires the complete original group.")
    rows = repository.get_results_for_attempt(run_id, original_id)
    successful = sum(row.status == "complete" for row in rows)
    if successful:
        return LiveRetryBasis(
            reason="already_admitted"
            if successful == len(members)
            else "partially_admitted",
            original_attempt_id=original_id,
        )
    submission = repository.get_submission_for_attempt(run_id, original_id)
    if submission is None or submission.state in {
        "prepared",
        "submitting",
        "uncertain",
        "acknowledged",
    }:
        return LiveRetryBasis(
            reason="original_uncertain", original_attempt_id=original_id
        )
    if tuple(row.task_id for row in rows) != members:
        return LiveRetryBasis(
            reason="failure_ineligible", original_attempt_id=original_id
        )
    evidence = repository.get_evidence_for_submission(run_id, submission.submission_id)
    commitment = read_transport_commitment(
        repository.receipt_store(run_id), original_id
    )
    if (
        evidence is None
        or commitment is None
        or evidence.identity.attempt_id != original_id
        or evidence.identity.request_uid != request_uid
        or evidence.correlation_id != submission.correlation_id
        or evidence.payload_sha256 != submission.payload_sha256
        or commitment.identity.submission_id != submission.submission_id
        or commitment.payload_sha256 != submission.payload_sha256
        or evidence.invocation_acceptance is not None
    ):
        return LiveRetryBasis(
            reason="failure_ineligible", original_attempt_id=original_id
        )
    if (
        original.state == "not_submitted"
        and submission.state == "confirmed_not_submitted"
        and submission.certainty == "not_submitted"
        and evidence.live_rejection is not None
        and evidence.live_rejection.pacing_supported
    ):
        rejected = repository.connection.execute(
            "SELECT events.occurred_at FROM submission_failures AS failure "
            "JOIN events ON events.run_id=failure.run_id AND events.event_seq=failure.event_seq "
            "WHERE failure.run_id=? AND failure.attempt_id=? AND failure.submission_id=? "
            "AND failure.kind='transport_not_submitted'",
            (run_id, original_id, submission.submission_id),
        ).fetchone()
        if rejected is None:
            raise IntegrityError(
                "Managed live pacing evidence lacks its rejection event."
            )
        return LiveRetryBasis(
            reason="eligible_pacing",
            original_attempt_id=original_id,
            evidence_sha256=evidence_digest(evidence),
            next_eligible_at=_POLICY.eligible_at(
                1,
                now=datetime.fromisoformat(str(rejected[0])),
                retry_after=evidence.live_rejection.retry_after_seconds,
            ),
        )
    if (
        not automatic
        and original.state == "normalized"
        and submission.state == "resolved"
        and evidence.live_terminal_failure is not None
        and evidence.live_terminal_failure.classifier_version == 2
        and evidence.identity.observation_id is not None
        and submission.remote_id == evidence.observation_key
        and all(row.status == "errored" for row in rows)
    ):
        return LiveRetryBasis(
            reason="eligible_terminal",
            original_attempt_id=original_id,
            evidence_sha256=evidence_digest(evidence),
        )
    return LiveRetryBasis(reason="failure_ineligible", original_attempt_id=original_id)
