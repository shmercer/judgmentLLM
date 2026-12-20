"""Read-only eligibility and immutable explicit Decisions retry selections."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Literal

from pydantic import Field

from judgmentllm.config import RunSpecification
from judgmentllm.decisions.handoff import (
    DecisionsHandoffReportV5,
    open_decisions_handoff,
)
from judgmentllm.execution.retry import (
    DECISIONS_SELECTION_ATTEMPT_PREFIX,
    DEFAULT_RETRY_POLICY,
    prepare_subset_retry,
    require_additional_attempts,
    run_allows_additional_attempts,
)
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.models import ID, VersionedModel
from judgmentllm.persistence.artifacts import ArtifactStore, open_regular_file
from judgmentllm.persistence.evidence import DecisionsEvidenceReceiptV2
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import SHA256, IntegrityError, RetryAuthorization
from judgmentllm.persistence.ownership import ExecutorOwnership
from judgmentllm.persistence.repository import ReadOnlyRepository, Repository
from judgmentllm.preparation import open_prepared_run
from judgmentllm.providers.decisions_mock import MockDecisionsAdapter

_SELECTION_LIMIT = 1024
_SELECTION_BYTES = 1024 * 1024
_GROUP_PREFIX = "decisions-selection-v1-"


class DecisionsEligibilityMemberV1(VersionedModel):
    task_id: ID
    request_uid: ID
    attempt_id: ID | None
    result_sha256: SHA256 | None
    disposition: Literal["eligible", "ineligible", "unresolved", "unsupported"]
    reason: Literal[
        "verified_synthetic_refusal",
        "successful",
        "untouched",
        "terminal_run",
        "pending_or_uncertain",
        "production_retry_unqualified",
        "no_verified_failure",
        "newer_outcome",
        "attempt_budget_exhausted",
    ]


class DecisionsEligibilityV1(VersionedModel):
    run_id: ID
    handoff_sha256: SHA256
    members: tuple[DecisionsEligibilityMemberV1, ...]
    next_after: ID | None
    eligible_on_page: int = Field(ge=0)


class DecisionsRetrySelectionV1(VersionedModel):
    run_id: ID
    operation_id: ID
    handoff_sha256: SHA256
    source_manifest_sha256: SHA256
    selector: Literal["all", "subset"]
    members: tuple[DecisionsEligibilityMemberV1, ...] = Field(
        min_length=1, max_length=_SELECTION_LIMIT
    )

    def attempt_authorizations(self) -> frozenset[str]:
        return frozenset(
            _attempt_authorization(self.operation_id, member.request_uid)
            for member in self.members
        )


def _attempt_authorization(operation_id: str, request_uid: str) -> str:
    return DECISIONS_SELECTION_ATTEMPT_PREFIX + semantic_digest(
        "decisions-retry-attempt", [operation_id, request_uid]
    )


def _operation(operation_id: str) -> str:
    return _GROUP_PREFIX + semantic_digest("decisions-retry-operation", operation_id)


def _cut(run_id: str, store: Path, digest: str) -> DecisionsHandoffReportV5:
    report = open_decisions_handoff(run_id, store=store, handoff_sha256=digest)
    if not isinstance(report, DecisionsHandoffReportV5):
        raise LifecycleError(
            "validation",
            "publish a verified Decisions snapshot before inspecting retry",
        )
    return report


def _page(
    repository: Repository, run_id: str, mark: int, after: str, size: int
) -> tuple[DecisionsEligibilityMemberV1, ...]:
    run = repository.get_run(run_id)
    synthetic = (run.provider, run.endpoint) == ("mock", "synthetic")
    rows = repository.connection.execute(
        """SELECT t.task_id, rt.request_uid, r.attempt_id, r.status, r.record_sha256,
                  (SELECT COALESCE(MAX(history.attempt_number),0) FROM attempts history
                    WHERE history.run_id=t.run_id AND history.request_uid=rt.request_uid) AS attempts,
                  EXISTS(SELECT 1 FROM results newer WHERE newer.run_id=t.run_id
                    AND newer.task_id=t.task_id AND newer.result_seq>?) AS newer,
                  EXISTS(SELECT 1 FROM attempts a
                    LEFT JOIN submissions s ON s.run_id=a.run_id AND s.attempt_id=a.attempt_id
                    WHERE a.run_id=t.run_id
                    AND a.request_uid=rt.request_uid AND a.state IN
                    ('prepared','claimed','submitting','acknowledged','response_saved','uncertain')
                    AND (a.attempt_number>1 OR (a.state NOT IN ('prepared','claimed')
                      AND (a.state!='submitting' OR COALESCE(
                        (SELECT new_state FROM events WHERE run_id=a.run_id
                          AND entity_kind='submission' AND entity_id=s.submission_id
                          AND kind='transition' ORDER BY event_seq DESC LIMIT 1), ''
                      )!='local_forward_not_started')))) AS pending
           FROM tasks t JOIN request_tasks rt ON rt.run_id=t.run_id AND rt.task_id=t.task_id
           LEFT JOIN results r ON r.result_seq=(SELECT MAX(previous.result_seq) FROM results previous
             WHERE previous.run_id=t.run_id AND previous.task_id=t.task_id AND previous.result_seq<=?)
           WHERE t.run_id=? AND t.task_id>? ORDER BY t.task_id LIMIT ?""",
        (mark, mark, run_id, after, size),
    ).fetchall()
    members: list[DecisionsEligibilityMemberV1] = []
    for row in rows:
        disposition: Literal["eligible", "ineligible", "unresolved", "unsupported"]
        if row["status"] == "complete":
            disposition, reason = "ineligible", "successful"
        elif run.state == "cancelled":
            disposition, reason = "ineligible", "terminal_run"
        elif row["pending"]:
            disposition, reason = "unresolved", "pending_or_uncertain"
        elif row["newer"]:
            disposition, reason = "unresolved", "newer_outcome"
        elif row["status"] is None:
            disposition, reason = "ineligible", "untouched"
        elif not synthetic:
            disposition, reason = "unsupported", "production_retry_unqualified"
        elif row["attempts"] >= DEFAULT_RETRY_POLICY.max_attempts:
            disposition, reason = "ineligible", "attempt_budget_exhausted"
        elif row["status"] == "refused" and _verified_refusal(
            repository, run_id, row["task_id"], row["attempt_id"]
        ):
            disposition, reason = "eligible", "verified_synthetic_refusal"
        else:
            disposition, reason = "ineligible", "no_verified_failure"
        members.append(
            DecisionsEligibilityMemberV1(
                task_id=row["task_id"],
                request_uid=row["request_uid"],
                attempt_id=row["attempt_id"],
                result_sha256=row["record_sha256"],
                disposition=disposition,
                reason=reason,
            )
        )
    return tuple(members)


def _verified_refusal(
    repository: Repository, run_id: str, task_id: str, attempt_id: str
) -> bool:
    attempt = repository.get_attempt(run_id, attempt_id)
    submission = repository.get_submission_for_attempt(run_id, attempt_id)
    if (
        attempt.state != "normalized"
        or submission is None
        or submission.certainty != "accepted"
    ):
        return False
    receipt = repository.get_evidence_for_submission(run_id, submission.submission_id)
    return (
        type(receipt) is DecisionsEvidenceReceiptV2
        and receipt.identity.observation_id is not None
        and receipt.acknowledgment_sha256 is not None
        and receipt.response_receipt is not None
        and any(
            result.task_id == task_id
            and result.status == "refused"
            and result.error_kind == "provider_refusal"
            for result in repository.get_results_for_attempt(run_id, attempt_id)
        )
    )


def inspect_decisions_eligibility(
    run_id: str,
    *,
    store: Path,
    handoff_sha256: str,
    after: str = "",
    limit: int = 100,
) -> DecisionsEligibilityV1:
    if type(limit) is not int or not 1 <= limit <= _SELECTION_LIMIT:
        raise LifecycleError("usage", "invalid Decisions eligibility page size")
    report = _cut(run_id, store, handoff_sha256)
    with ReadOnlyRepository(store) as repository:
        repository.connection.execute("BEGIN")
        try:
            require_additional_attempts(
                run_allows_additional_attempts(repository, repository.get_run(run_id))
            )
            members = _page(
                repository, run_id, report.result_high_water_mark, after, limit + 1
            )
        finally:
            repository.connection.execute("ROLLBACK")
    return DecisionsEligibilityV1(
        run_id=run_id,
        handoff_sha256=report.handoff_sha256,
        members=members[:limit],
        next_after=members[limit - 1].task_id if len(members) > limit else None,
        eligible_on_page=sum(
            member.disposition == "eligible" for member in members[:limit]
        ),
    )


def _recorded(
    repository: Repository,
    run_id: str,
    operation_id: str,
) -> DecisionsRetrySelectionV1 | None:
    row = repository.connection.execute(
        "SELECT selector_sha256 FROM retry_operations WHERE run_id=? AND operation_id=?",
        (run_id, _operation(operation_id)),
    ).fetchone()
    if row is None:
        return None
    artifact = repository.get_registered_artifact(run_id, row[0])
    relative_path = f"objects/{artifact.sha256[:2]}/{artifact.sha256}"
    if artifact.relative_path != relative_path:
        raise IntegrityError("Decisions retry selection is not retained")
    path = repository.run_directory(run_id) / relative_path
    with open_regular_file(
        path, byte_length=artifact.byte_length, max_bytes=_SELECTION_BYTES
    ) as stream:
        raw = stream.read(_SELECTION_BYTES + 1)
    if len(raw) != artifact.byte_length or bytes_digest(raw) != artifact.sha256:
        raise IntegrityError("saved Decisions retry selection failed verification")
    selection = DecisionsRetrySelectionV1.model_validate_json(raw)
    if (selection.run_id, selection.operation_id) != (run_id, operation_id):
        raise IntegrityError("saved Decisions retry selection identity differs")
    return selection


def register_decisions_retry(
    run_id: str,
    *,
    store: Path,
    operation_id: str,
    adapter: MockDecisionsAdapter,
    handoff_sha256: str | None,
    all_eligible: bool,
    task_ids: tuple[str, ...],
    spec: RunSpecification | None,
) -> DecisionsRetrySelectionV1:
    if (all_eligible and task_ids) or (
        handoff_sha256 is None and (all_eligible or task_ids)
    ):
        raise LifecycleError(
            "usage", "choose all eligible or a unique subset from a saved cut"
        )
    if len(set(task_ids)) != len(task_ids) or len(task_ids) > _SELECTION_LIMIT:
        raise LifecycleError(
            "usage", "invalid Decisions retry selection size or duplicate task"
        )

    with (
        Repository(store) as repository,
        ExecutorOwnership(repository, run_id) as owner,
    ):
        assert owner.owner is not None
        owner_token = owner.owner.token
        run = repository.get_run(run_id)
        if (run.provider, run.endpoint) != ("mock", "synthetic"):
            raise LifecycleError(
                "unsupported_capability",
                "exact production Decisions retry is unqualified",
            )
        if run.state == "cancelled":
            raise LifecycleError(
                "validation", "a terminally cancelled run cannot retry"
            )
        seal = run.manifest_sha256
        if seal is None:
            raise LifecycleError("validation", "Decisions retry requires a sealed run")
        require_additional_attempts(run_allows_additional_attempts(repository, run))
        selection = _recorded(repository, run_id, operation_id)
        if selection is not None:
            if selection.source_manifest_sha256 != seal or (
                handoff_sha256 is not None
                and (
                    selection.handoff_sha256 != handoff_sha256
                    or selection.selector != ("all" if all_eligible else "subset")
                    or (
                        not all_eligible
                        and set(task_ids) != {m.task_id for m in selection.members}
                    )
                )
            ):
                raise LifecycleError(
                    "validation", "saved Decisions retry selection conflicts"
                )
        else:
            if handoff_sha256 is None or not (all_eligible or task_ids):
                raise LifecycleError(
                    "validation", "saved Decisions retry selection was not found"
                )
            report = _cut(run_id, store, handoff_sha256)
            selected: list[DecisionsEligibilityMemberV1] = []
            after = ""
            wanted = set(task_ids)
            while page := _page(
                repository, run_id, report.result_high_water_mark, after, 128
            ):
                selected.extend(
                    member
                    for member in page
                    if member.disposition == "eligible"
                    and (all_eligible or member.task_id in wanted)
                )
                if len(selected) > _SELECTION_LIMIT:
                    raise LifecycleError(
                        "validation", "choose a smaller explicit Decisions retry subset"
                    )
                after = page[-1].task_id
            if not selected or (
                not all_eligible and {m.task_id for m in selected} != wanted
            ):
                raise LifecycleError(
                    "validation", "no eligible work or selected work is ineligible"
                )
            selection = DecisionsRetrySelectionV1(
                run_id=run_id,
                operation_id=operation_id,
                handoff_sha256=report.handoff_sha256,
                source_manifest_sha256=seal,
                selector="all" if all_eligible else "subset",
                members=tuple(selected),
            )
            raw = canonical_bytes(selection)
            if len(raw) > _SELECTION_BYTES:
                raise LifecycleError(
                    "validation", "Decisions retry selection exceeds its byte limit"
                )
            with repository.execution_transaction(run_id, owner_token):
                artifact = ArtifactStore(repository.run_directory(run_id)).put(
                    raw, "application/json"
                )
                repository.register_artifact(run_id, artifact)
                repository.authorize_retry(
                    RetryAuthorization(
                        run_id=run_id,
                        operation_id=_operation(operation_id),
                        selector_sha256=artifact.sha256,
                        allow_completed=False,
                    )
                )

        groups: dict[str, list[DecisionsEligibilityMemberV1]] = defaultdict(list)
        for member in selection.members:
            if member.disposition != "eligible":
                raise IntegrityError(
                    "saved Decisions retry selection contains ineligible work"
                )
            groups[member.request_uid].append(member)
        with open_prepared_run(
            run_id,
            store=store,
            spec=spec,
            capability_resolver=adapter.capabilities,
            owner_token=owner_token,
            transport_context=getattr(adapter, "transport_context", None),
        ) as prepared:
            for request_uid, members in groups.items():
                authorization = _attempt_authorization(
                    selection.operation_id, request_uid
                )
                existing = repository.connection.execute(
                    "SELECT 1 FROM attempts WHERE run_id=? AND authorization_id=?",
                    (run_id, authorization),
                ).fetchone()
                if existing is None:
                    # A saved selection is exact even if another operation changes
                    # a prior member's basis before this attempt is registered.
                    for member in members:
                        latest = repository.connection.execute(
                            "SELECT attempt_id,record_sha256 FROM results WHERE run_id=? AND task_id=? "
                            "ORDER BY result_seq DESC LIMIT 1",
                            (run_id, member.task_id),
                        ).fetchone()
                        if latest is None or tuple(latest) != (
                            member.attempt_id,
                            member.result_sha256,
                        ):
                            raise LifecycleError(
                                "validation",
                                "saved Decisions retry failure basis changed",
                            )
                prepare_subset_retry(
                    prepared,
                    adapter,
                    dependency=prepared.dependency_for_request(request_uid),
                    task_ids=tuple(member.task_id for member in members),
                    operation_id=authorization,
                    owner_token=owner_token,
                )
    return selection
