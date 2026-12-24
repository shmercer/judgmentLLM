"""Evidence classification for the managed native Decisions selector."""

from judgmentllm.execution.live_retry_basis import LiveRetryBasis
from judgmentllm.persistence.authority_repository import AuthorityRepository
from judgmentllm.persistence.evidence import DecisionsEvidenceReceiptV2, evidence_digest
from judgmentllm.persistence.models import IntegrityError


def decisions_retry_basis(
    repository: AuthorityRepository,
    run_id: str,
    request_uid: str,
    *,
    registered_attempt_id: str | None = None,
) -> LiveRetryBasis:
    original = repository.get_attempt_for_request(run_id, request_uid, attempt_number=1)
    if original is None or original.state in {"prepared", "claimed"}:
        return LiveRetryBasis(reason="original_pending")
    members = repository.request_task_ids(run_id, request_uid)
    if (
        not members
        or repository.attempt_task_ids(run_id, original.attempt_id) != members
    ):
        raise IntegrityError(
            "Decisions retry requires the full original physical request."
        )
    rows = repository.get_results_for_attempt(run_id, original.attempt_id)
    successes = sum(row.status == "complete" for row in rows)
    if successes:
        return LiveRetryBasis(
            reason="already_admitted"
            if successes == len(members)
            else "partially_admitted",
            original_attempt_id=original.attempt_id,
        )
    submission = repository.get_submission_for_attempt(run_id, original.attempt_id)
    if submission is None or submission.state in {
        "prepared",
        "submitting",
        "uncertain",
        "acknowledged",
    }:
        return LiveRetryBasis(
            reason="original_uncertain", original_attempt_id=original.attempt_id
        )
    run = repository.get_run(run_id)
    if (run.provider, run.endpoint) != ("mock", "synthetic"):
        # No production Decisions endpoint has an accepted positive class.
        # Generic pacing, a documented rejection, or a scientific refusal cannot open it.
        return LiveRetryBasis(
            reason="production_retry_unqualified",
            original_attempt_id=original.attempt_id,
        )
    if run.state == "cancelled":
        return LiveRetryBasis(
            reason="policy_disabled", original_attempt_id=original.attempt_id
        )
    reserved = repository.get_attempt_for_request(run_id, request_uid, attempt_number=2)
    if reserved is not None and reserved.attempt_id != registered_attempt_id:
        return LiveRetryBasis(
            reason="attempt_reserved", original_attempt_id=original.attempt_id
        )
    if (
        repository.get_attempt_for_request(run_id, request_uid, attempt_number=3)
        is not None
    ):
        raise IntegrityError("Decisions retry exceeds the one-attempt ceiling.")
    evidence = repository.get_evidence_for_submission(run_id, submission.submission_id)
    if (
        original.state == "normalized"
        and submission.certainty == "accepted"
        and type(evidence) is DecisionsEvidenceReceiptV2
        and evidence.identity.observation_id is not None
        and evidence.acknowledgment_sha256 is not None
        and evidence.response_receipt is not None
        and (evidence.identity.request_uid, evidence.identity.attempt_id)
        == (request_uid, original.attempt_id)
        and tuple(row.task_id for row in rows) == members
        and all(
            row.status == "refused" and row.error_kind == "provider_refusal"
            for row in rows
        )
    ):
        return LiveRetryBasis(
            reason="eligible_terminal",
            original_attempt_id=original.attempt_id,
            evidence_sha256=evidence_digest(evidence),
        )
    return LiveRetryBasis(
        reason="failure_ineligible", original_attempt_id=original.attempt_id
    )
