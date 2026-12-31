"""Explicit, provider-free retry authorization and immutable subset preparation.

No function in this module submits or retrieves provider work. Authorization,
the exact attempt subset, and submission intent commit together, so a crash
cannot leave an authorization whose membership must later be guessed.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Literal, TypeGuard, cast

from pydantic import Field

from judgmentllm.config import ORIGINAL_LIVE_ROUTES, RunSpecification
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.authority import directory_uses_authority
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import (
    AttemptRecord,
    ExecutionModel,
    IntegrityError,
    RetryAuthorization,
    RetryAuthorizationError,
    RunRecord,
    SubmissionRecord,
)
from judgmentllm.persistence.ownership import ExecutorOwnership
from judgmentllm.persistence.repository import ReadOnlyRepository, Repository
from judgmentllm.planning import stable_id
from judgmentllm.preparation import (
    PreparedRun,
    RequestDependency,
    _load_manifest,  # pyright: ignore[reportPrivateUsage]
    open_prepared_run,
    preflight_run_write,  # pyright: ignore[reportPrivateUsage]
    sealed_responses_context,
)
from judgmentllm.preparation.manifest import (
    ExecutableManifest,
    ExecutableRunManifestV4,
    ExecutableRunManifestV8,
    ExecutableRunManifestV9,
)
from judgmentllm.prompts import RenderedPrompt, RenderedPromptV2
from judgmentllm.providers import ProviderAdapter
from judgmentllm.providers.batch_protocol import BatchAdapter
from judgmentllm.providers.openai import OpenAIAdapter


class RetryPolicy(ExecutionModel):
    """Bounded physical submissions; backoff is computed once then persisted."""

    max_attempts: int = Field(default=3, ge=1, le=3)
    initial_backoff: float = Field(default=1.0, ge=0, allow_inf_nan=False)
    max_backoff: float = Field(default=30.0, ge=0, le=30, allow_inf_nan=False)
    jitter: Literal["none", "full"] = "none"

    def delay(
        self,
        attempt_number: int,
        *,
        retry_after: float | None = None,
        jitter_fraction: float = 1.0,
    ) -> float:
        """Delay after a failed physical attempt, honoring authoritative retry-after."""
        if type(attempt_number) is not int or attempt_number < 1:
            raise ValueError("attempt number must be positive")
        if not math.isfinite(jitter_fraction) or not 0 <= jitter_fraction <= 1:
            raise ValueError("jitter fraction must lie between zero and one")
        if retry_after is not None and (
            not math.isfinite(retry_after) or retry_after < 0
        ):
            raise ValueError("retry-after must be finite and nonnegative")
        delay = min(
            self.max_backoff, self.initial_backoff * 2 ** min(attempt_number - 1, 32)
        )
        if self.jitter == "full":
            delay *= jitter_fraction
        return max(delay, retry_after or 0.0)

    def eligible_at(
        self,
        attempt_number: int,
        *,
        now: datetime | None = None,
        retry_after: float | None = None,
        jitter_fraction: float = 1.0,
    ) -> str:
        instant = now or datetime.now(UTC)
        if instant.tzinfo is None or instant.utcoffset() is None:
            raise ValueError("retry clock must have a timezone")
        return (
            instant.astimezone(UTC)
            + timedelta(
                seconds=self.delay(
                    attempt_number,
                    retry_after=retry_after,
                    jitter_fraction=jitter_fraction,
                )
            )
        ).isoformat()


def automatic_retry_id(attempt: AttemptRecord) -> str:
    """One authorization identity for each definitively unaccepted prior attempt."""
    return stable_id("automatic-retry", attempt.run_id, attempt.attempt_id)


DEFAULT_RETRY_POLICY = RetryPolicy()
DECISIONS_SELECTION_ATTEMPT_PREFIX = "decisions-selection-attempt-v1-"


def explicit_retry_account_unverified(
    manifest: ExecutableManifest,
) -> TypeGuard[ExecutableRunManifestV9]:
    """Identify the sealed route without authoritative explicit retry account proof."""
    return type(manifest) is ExecutableRunManifestV9 or (
        isinstance(manifest, ExecutableRunManifestV9) and manifest.requires_bound_seal
    )


def unsent_explicit_retry(attempt: AttemptRecord) -> bool:
    return (
        attempt.state in {"prepared", "claimed"}
        and attempt.attempt_number > 1
        and attempt.next_eligible_at is None
    )


def pending_attempt_counts(repository: Repository, run_id: str) -> tuple[int, int]:
    """Count pending attempts and the subset that are unsent explicit retries."""
    pending, explicit = repository.connection.execute(
        """
        SELECT COUNT(*), COUNT(CASE WHEN state IN ('prepared', 'claimed')
              AND attempt_number > 1 AND next_eligible_at IS NULL THEN 1 END)
        FROM attempts
        WHERE run_id=? AND state IN (
            'prepared', 'claimed', 'submitting', 'acknowledged', 'response_saved', 'uncertain'
        )
        """,
        (run_id,),
    ).fetchone()
    return int(pending), int(explicit)


def require_explicit_retry_account(manifest: ExecutableManifest) -> None:
    """Enforce the account-proof boundary before authorizing explicit retries."""
    if explicit_retry_account_unverified(manifest):
        provider = {"typesafe": "TypeSafe Jev", "gemini": "Gemini", "openai": "OpenAI"}[
            manifest.generation.provider
        ]
        raise LifecycleError(
            "retry_account_unverified",
            f"The original {provider} Decisions account cannot be verified for explicit retry.",
        )


def allows_additional_attempts(manifest: ExecutableManifest) -> bool:
    """Check whether the verified preparation permits attempts beyond the originals."""
    return not (
        manifest.original_live_store_sha256 is not None
        or type(manifest) is ExecutableRunManifestV8
        and manifest.task_kind == "pairwise"
        and manifest.requires_bound_seal
    )


def run_allows_additional_attempts(repository: Repository, run: RunRecord) -> bool:
    """Resolve the sealed capability for callers without an open preparation."""
    route = (run.provider, run.endpoint)
    if run.manifest_sha256 is None or (
        route not in ORIGINAL_LIVE_ROUTES
        and (run.task_kind, *route) != ("pairwise", "mock", "synthetic")
    ):
        return True
    return allows_additional_attempts(
        _load_manifest(repository, run.run_id, unsealed=False)
    )


def require_additional_attempts(allowed: bool) -> None:
    if not allowed:
        raise LifecycleError(
            "unsupported_capability",
            "This sealed run supports original continuation only.",
        )


def _no_checkpoint(_stage: str, _request: str) -> None:
    pass


def subset_dependency(
    dependency: RequestDependency, task_ids: Sequence[str]
) -> RequestDependency:
    """Keep the logical request identity and select its original ordered members."""
    selected = tuple(task_ids)
    if not selected or len(set(selected)) != len(selected):
        raise RetryAuthorizationError("retry selection requires unique task IDs")
    membership = tuple(t.task_id for t in dependency.request.tasks)
    if any(task_id not in membership for task_id in selected):
        raise RetryAuthorizationError("retry task is outside the original request")
    tasks = tuple(t for t in dependency.request.tasks if t.task_id in selected)
    # Callers may supply IDs in arbitrary order; wire membership always follows
    # the immutable original request, never selector or response array order.
    from judgmentllm.decisions.transport import DecisionsDependencyV1

    if isinstance(dependency, DecisionsDependencyV1):
        questions = tuple(q for q in dependency.questions if q.task_id in selected)
        return DecisionsDependencyV1.model_validate_json(
            canonical_bytes(
                dependency.model_copy(
                    update={
                        "questions": questions,
                        "request": dependency.request.model_copy(
                            update={
                                "tasks": tasks,
                                "trait_ids": tuple(t.trait_id for t in tasks),
                                "pair": questions[0].pair,
                            }
                        ),
                    }
                )
            )
        )
    return RequestDependency.model_validate(
        dependency.model_copy(
            update={
                "request": dependency.request.model_copy(
                    update={
                        "tasks": tasks,
                        "trait_ids": tuple(t.trait_id for t in tasks),
                    }
                )
            }
        ).model_dump()
    )


class PriorOutcome(ExecutionModel):
    """Content-free exact prior evidence committed by an authorization digest."""

    task_id: str
    attempt_id: str
    result_sha256: str
    status: str


def _prior_outcomes(
    repository: Repository,
    run_id: str,
    request_uid: str,
    task_ids: tuple[str, ...],
    before_attempt: int,
) -> tuple[PriorOutcome, ...]:
    outcomes: list[PriorOutcome] = []
    for task_id in task_ids:
        row = repository.connection.execute(
            "SELECT r.attempt_id,r.record_sha256,r.status FROM results r JOIN attempts a "
            "ON a.run_id=r.run_id AND a.attempt_id=r.attempt_id "
            "WHERE r.run_id=? AND r.request_uid=? AND r.task_id=? AND a.attempt_number<? "
            "ORDER BY a.attempt_number DESC LIMIT 1",
            (run_id, request_uid, task_id, before_attempt),
        ).fetchone()
        if row is None:
            raise RetryAuthorizationError(
                "retry member requires an established prior outcome"
            )
        outcomes.append(
            PriorOutcome(
                task_id=task_id,
                attempt_id=cast(str, row["attempt_id"]),
                result_sha256=cast(str, row["record_sha256"]),
                status=cast(str, row["status"]),
            )
        )
    return tuple(outcomes)


def _authorization(
    run_id: str,
    operation_id: str,
    request_uid: str,
    task_ids: tuple[str, ...],
    prior: tuple[PriorOutcome, ...],
    allow_completed: bool,
    policy: RetryPolicy,
) -> RetryAuthorization:
    return RetryAuthorization(
        run_id=run_id,
        operation_id=operation_id,
        allow_completed=allow_completed,
        selector_sha256=semantic_digest(
            "retry-selection",
            {
                "request_uid": request_uid,
                "task_ids": list(task_ids),
                "prior_outcomes": [p.model_dump() for p in prior],
                "allow_completed": allow_completed,
                "policy": policy.model_dump(),
            },
        ),
    )


def authorize_automatic_retry(
    repository: Repository,
    prior_attempt: AttemptRecord,
    *,
    owner_token: str,
    policy: RetryPolicy = DEFAULT_RETRY_POLICY,
    retry_after: float | None = None,
    now: datetime | None = None,
) -> str | None:
    """Freeze auto eligibility after *authoritative transient* nonacceptance.

    The executor calls this only when its adapter supplies typed transient
    nonacceptance evidence. Durable definitive failure evidence is independently
    checked here. Authorization may compose with the failure/result
    transaction. Rendering and creation of retry artifacts happen later.
    """
    policy = RetryPolicy.model_validate_json(canonical_bytes(policy))
    run_id = prior_attempt.run_id
    with repository.execution_transaction(run_id, owner_token):
        current = repository.get_attempt(run_id, prior_attempt.attempt_id)
        submission = repository.get_submission_for_attempt(run_id, current.attempt_id)
        failure = repository.connection.execute(
            "SELECT kind FROM submission_failures WHERE run_id=? AND attempt_id=?",
            (run_id, current.attempt_id),
        ).fetchone()
        if (
            current.state != "not_submitted"
            or submission is None
            or submission.certainty != "not_submitted"
            or failure is None
            or failure[0] != "transport_not_submitted"
        ):
            raise IntegrityError(
                "automatic retry lacks definitive nonacceptance evidence"
            )
        if (
            current.attempt_number >= policy.max_attempts
            or not run_allows_additional_attempts(
                repository, repository.get_run(run_id)
            )
        ):
            return None
        selected = repository.attempt_task_ids(run_id, current.attempt_id)
        for task_id in selected:
            if (
                repository.connection.execute(
                    "SELECT 1 FROM results WHERE run_id=? AND task_id=? AND status='complete' LIMIT 1",
                    (run_id, task_id),
                ).fetchone()
                is not None
            ):
                # Retrying an already successful member requires a fresh
                # explicit authorization; a transport retry cannot grant it.
                return None
        prior = _prior_outcomes(
            repository,
            run_id,
            current.request_uid,
            selected,
            current.attempt_number + 1,
        )
        if any(
            p.attempt_id != current.attempt_id or p.status == "complete" for p in prior
        ):
            raise IntegrityError("automatic retry basis differs from failed attempt")
        operation_id = automatic_retry_id(current)
        repository.authorize_retry(
            _authorization(
                run_id,
                operation_id,
                current.request_uid,
                selected,
                prior,
                False,
                policy,
            )
        )
        if current.next_eligible_at is None:
            # Hash-derived jitter is independent of assessment content and is
            # computed once. Recovery retains the persisted timestamp unchanged.
            fraction = int(bytes_digest(current.attempt_id.encode())[:13], 16) / (
                16**13 - 1
            )
            eligible = policy.eligible_at(
                current.attempt_number,
                now=now,
                retry_after=retry_after,
                jitter_fraction=fraction,
            )
            repository.connection.execute(
                "UPDATE attempts SET next_eligible_at=? WHERE run_id=? AND attempt_id=? AND next_eligible_at IS NULL",
                (eligible, run_id, current.attempt_id),
            )
        return operation_id


def prepare_subset_retry(
    prepared_run: PreparedRun,
    adapter: ProviderAdapter | BatchAdapter,
    *,
    dependency: RequestDependency,
    task_ids: Sequence[str],
    operation_id: str,
    owner_token: str,
    allow_completed: bool = False,
    policy: RetryPolicy = DEFAULT_RETRY_POLICY,
    next_eligible_at: str | None = None,
    fault: Callable[[str, str], None] | None = None,
) -> AttemptRecord:
    """Authorize and prepare one exact subset, without provider operations.

    The caller must hold ExecutorOwnership throughout this operation. Only one
    request's bounded trait group is held in memory; no retry candidate scan is
    performed. The operation ID resumes its original attempt even after later
    results have arrived.
    """
    require_additional_attempts(allows_additional_attempts(prepared_run.manifest))
    policy = RetryPolicy.model_validate_json(canonical_bytes(policy))
    run_id = prepared_run.manifest.run_id
    repository = prepared_run.repository
    managed = repository.managed_authority
    if managed and type(prepared_run.manifest) is not ExecutableRunManifestV8:
        raise RetryAuthorizationError(
            "Managed retry requires its qualified Decisions route."
        )
    request_uid = dependency.request.request_uid
    subset = subset_dependency(dependency, task_ids)
    selected = tuple(t.task_id for t in subset.request.tasks)
    checkpoint = fault or _no_checkpoint
    with repository.execution_transaction(run_id, owner_token):
        existing_rows = repository.connection.execute(
            "SELECT attempt_id FROM attempts WHERE run_id=? AND authorization_id=? LIMIT 2",
            (run_id, operation_id),
        ).fetchall()
        if len(existing_rows) > 1:
            raise IntegrityError("retry authorization has conflicting attempts")
        existing = (
            repository.get_attempt(run_id, cast(str, existing_rows[0][0]))
            if existing_rows
            else None
        )
    if existing is not None:
        if (
            existing.request_uid != request_uid
            or repository.attempt_task_ids(run_id, existing.attempt_id) != selected
        ):
            raise RetryAuthorizationError("retry operation selection conflicts")
        # Rendering and artifact verification stay outside write transactions.
        if prepared_run.manifest.schema_version in (3, 4, 5, 6, 7, 8, 9, 10, 11):
            from judgmentllm.transport import physical_identity

            wire = prepared_run.prepare_transport_attempt(
                subset,
                physical_identity(run_id, request_uid, existing.attempt_id),
                frozen=prepared_run.transport_for_attempt(existing.attempt_id),
            )
            if (wire.prompt_sha256, wire.payload_sha256) != (
                existing.prompt_sha256,
                existing.payload_sha256,
            ):
                raise IntegrityError("existing retry transport commitment differs")
        if prepared_run.manifest.schema_version in (13, 14):
            wire = adapter.prepare(
                prepared_run.spec, subset, prepared_run.render_attempt(subset)
            )
            if (wire.prompt_sha256, wire.payload_sha256) != (
                existing.prompt_sha256,
                existing.payload_sha256,
            ):
                raise IntegrityError("existing Batch retry wire differs")
        with repository.execution_transaction(run_id, owner_token):
            if repository.get_attempt(run_id, existing.attempt_id) != existing:
                raise IntegrityError("existing retry changed during verification")
            prior = _prior_outcomes(
                repository, run_id, request_uid, selected, existing.attempt_number
            )
            repository.authorize_retry(
                _authorization(
                    run_id,
                    operation_id,
                    request_uid,
                    selected,
                    prior,
                    allow_completed,
                    policy,
                )
            )
        return existing
    with repository.execution_transaction(run_id, owner_token):
        row = repository.connection.execute(
            "SELECT COALESCE(MAX(attempt_number),0) FROM attempts WHERE run_id=? AND request_uid=?",
            (run_id, request_uid),
        ).fetchone()
        attempt_number = cast(int, row[0]) + 1
        if attempt_number < 2 or attempt_number > policy.max_attempts:
            raise RetryAuthorizationError("retry submission budget is exhausted")
        previous = repository.get_attempt_for_request(
            run_id, request_uid, attempt_number=attempt_number - 1
        )
        if previous is not None and previous.next_eligible_at is not None:
            reserved_id = automatic_retry_id(previous)
            reserved = repository.connection.execute(
                "SELECT 1 FROM retry_operations r WHERE r.run_id=? AND r.operation_id=? "
                "AND NOT EXISTS(SELECT 1 FROM attempts a WHERE a.run_id=r.run_id AND a.authorization_id=r.operation_id)",
                (run_id, reserved_id),
            ).fetchone()
            if reserved is not None and reserved_id != operation_id:
                raise RetryAuthorizationError(
                    "a durable retry authorization already reserves this prior basis"
                )
        unresolved = repository.connection.execute(
            "SELECT 1 FROM attempts WHERE run_id=? AND request_uid=? "
            "AND state NOT IN ('normalized','not_submitted','errored','cancelled') LIMIT 1",
            (run_id, request_uid),
        ).fetchone()
        if unresolved is not None:
            raise RetryAuthorizationError("retry cannot replace unresolved prior work")
        prior = _prior_outcomes(
            repository, run_id, request_uid, selected, attempt_number
        )
        if not allow_completed:
            for task_id in selected:
                completed = repository.connection.execute(
                    "SELECT 1 FROM results WHERE run_id=? AND task_id=? AND status='complete' LIMIT 1",
                    (run_id, task_id),
                ).fetchone()
                if completed is not None:
                    raise RetryAuthorizationError(
                        "retry of completed tasks requires explicit permission"
                    )
    if prepared_run.manifest.schema_version in (10, 11):
        from judgmentllm.decisions.records import question_key
        from judgmentllm.persistence.evidence import (
            DecisionsEvidenceReceiptV4,
            DecisionsEvidenceReceiptV5,
        )
        from judgmentllm.persistence.receipts import (
            AcknowledgmentReceiptV5,
            read_acknowledgment,
        )

        is_gemini = prepared_run.manifest.schema_version == 11
        receipt_type = (
            DecisionsEvidenceReceiptV5 if is_gemini else DecisionsEvidenceReceiptV4
        )
        message = (
            "Gemini Decisions retry requires a response-backed failed member"
            if is_gemini
            else "Jev retry requires a response-backed failed member"
        )

        checked: dict[str, tuple[bool, set[str]]] = {}
        for outcome in prior:
            if outcome.status != "invalid" and not (
                is_gemini and outcome.status == "refused"
            ):
                raise RetryAuthorizationError(message)
            if outcome.attempt_id not in checked:
                submission = repository.get_submission_for_attempt(
                    run_id, outcome.attempt_id
                )
                receipt = (
                    repository.get_evidence_for_submission(
                        run_id, submission.submission_id
                    )
                    if submission is not None
                    else None
                )
                if (
                    submission is None
                    or not isinstance(receipt, receipt_type)
                    or receipt.validation is None
                ):
                    raise RetryAuthorizationError(message)
                validation = receipt.validation
                refused: set[str] = set()
                if (
                    is_gemini
                    and submission.certainty == "accepted"
                    and receipt.response_receipt is not None
                    and receipt.response_receipt.kind == "refusal"
                    and isinstance(
                        read_acknowledgment(
                            prepared_run.store, submission.submission_id
                        ),
                        AcknowledgmentReceiptV5,
                    )
                ):
                    refused = {
                        member.key
                        for member in validation.members
                        if member.answer_type == "refusal"
                        and member.failure == "provider_refusal"
                    }
                checked[outcome.attempt_id] = validation.recognizable, refused
            recognizable, refused = checked[outcome.attempt_id]
            if (
                not recognizable
                if outcome.status == "invalid"
                else question_key(outcome.task_id) not in refused
            ):
                raise RetryAuthorizationError(message)
    checkpoint("before_retry_preparation", request_uid)
    capabilities = adapter.capabilities
    validate = adapter.validate
    manifest = prepared_run.manifest
    if isinstance(adapter, OpenAIAdapter) and isinstance(
        manifest, ExecutableRunManifestV4
    ):
        original = manifest.transport_context_sha256
        capabilities = partial(adapter.capabilities, original_context_sha256=original)
        validate = partial(adapter.validate, original_context_sha256=original)
    prepared_run.verify_compatibility(capabilities=capabilities(prepared_run.spec))
    validate(prepared_run.spec)
    attempt_id = stable_id("attempt", run_id, request_uid, attempt_number)
    version = prepared_run.manifest.schema_version
    native_artifacts = ()
    if version in (3, 4, 5, 6, 7, 8, 9, 10, 11):
        from judgmentllm.transport import physical_identity

        original = repository.get_attempt_for_request(
            run_id, request_uid, attempt_number=1
        )
        if original is None:
            raise IntegrityError("native retry lacks its original attempt")
        wire = prepared_run.prepare_transport_attempt(
            subset,
            physical_identity(run_id, request_uid, attempt_id),
            parent=prepared_run.transport_for_attempt(original.attempt_id),
        )
        prompt_bytes = wire.rendered_text.encode("utf-8")
        if version in (8, 9):
            from judgmentllm.decisions.transport import PreparedDecisionsRequestV1
            from judgmentllm.preparation.decisions import publish_decisions_request

            assert isinstance(wire, PreparedDecisionsRequestV1)
            if not managed:
                native_artifacts = publish_decisions_request(
                    repository, prepared_run.store, wire, prepared_run.spec.capture
                )
        elif version not in (10, 11):
            from judgmentllm.decisions.transport import PreparedDecisionsRequestV1
            from judgmentllm.preparation.native import publish_prepared_transport

            if isinstance(wire, PreparedDecisionsRequestV1):
                raise IntegrityError(
                    "historical retry cannot acquire Decisions transport"
                )
            native_artifacts = publish_prepared_transport(
                repository, prepared_run.store, wire, prepared_run.spec.capture
            )
    elif version in (13, 14):
        rendered = prepared_run.render_attempt(subset)
        wire = adapter.prepare(prepared_run.spec, subset, rendered)
        prompt_bytes = rendered.text.encode("utf-8")
    else:
        rendered = prepared_run.render_attempt(subset)
        if type(rendered) not in (RenderedPrompt, RenderedPromptV2):
            raise IntegrityError("historical retry acquired native rendering")
        wire = adapter.prepare(prepared_run.spec, subset, rendered)
        prompt_bytes = rendered.text.encode("utf-8")
    if (
        wire.request_uid != request_uid
        or wire.task_ids != selected
        or wire.dependency_sha256 != dependency.dependency_sha256
        or bytes_digest(prompt_bytes) != wire.prompt_sha256
        or bytes_digest(wire.payload) != wire.payload_sha256
        or (wire.provider, wire.endpoint, wire.model)
        != (
            prepared_run.spec.provider,
            prepared_run.spec.endpoint,
            prepared_run.spec.model,
        )
        or wire.generation != prepared_run.spec.generation
    ):
        raise IntegrityError("retry preparation differs from its frozen subset")
    store = None if managed else prepared_run.store
    if version in (10, 11):
        assert store is not None
        from judgmentllm.decisions.transport import (
            PreparedDecisionsRequestV3,
            PreparedDecisionsRequestV4,
        )
        from judgmentllm.preparation.decisions import publish_decisions_request
        from judgmentllm.providers.gemini_decisions import GeminiDecisionsAdapter
        from judgmentllm.providers.typesafe_decisions import TypeSafeDecisionsAdapter

        if not (
            version == 10
            and isinstance(wire, PreparedDecisionsRequestV3)
            and isinstance(adapter, TypeSafeDecisionsAdapter)
            or version == 11
            and isinstance(wire, PreparedDecisionsRequestV4)
            and isinstance(adapter, GeminiDecisionsAdapter)
        ):
            provider = "TypeSafe" if version == 10 else "Gemini Decisions"
            raise IntegrityError(
                f"{provider} retry lacks its sealed request or adapter"
            )
        adapter.validate_credentials()
        native_artifacts = publish_decisions_request(
            repository, store, wire, prepared_run.spec.capture
        )
    prompt = (
        store.put(prompt_bytes, "text/plain")
        if prepared_run.spec.capture == "full" and store is not None
        else ArtifactStore.hash_only(
            wire.prompt_sha256, len(prompt_bytes), "text/plain"
        )
    )
    payload = (
        store.put(wire.payload, "application/json")
        if prepared_run.spec.capture == "full" and store is not None
        else ArtifactStore.hash_only(
            wire.payload_sha256, len(wire.payload), "application/json"
        )
    )
    checkpoint("after_retry_preparation_artifacts", request_uid)
    attempt = AttemptRecord(
        run_id=run_id,
        attempt_id=attempt_id,
        request_uid=request_uid,
        attempt_number=attempt_number,
        prompt_sha256=wire.prompt_sha256,
        payload_sha256=wire.payload_sha256,
        membership_sha256=semantic_digest("attempt-membership", list(selected)),
        authorization_id=operation_id,
        next_eligible_at=next_eligible_at,
    )
    with repository.execution_transaction(run_id, owner_token):
        # Freeze the exact prior-result basis under the same owner and reject
        # unexpected changes rather than silently selecting newer outcomes.
        if (
            _prior_outcomes(repository, run_id, request_uid, selected, attempt_number)
            != prior
        ):
            raise IntegrityError("retry prior outcome basis changed")
        repository.authorize_retry(
            _authorization(
                run_id,
                operation_id,
                request_uid,
                selected,
                prior,
                allow_completed,
                policy,
            )
        )
        checkpoint("during_retry_authorization", request_uid)
        if managed:
            from judgmentllm.decisions.transport import PreparedDecisionsRequestV1
            from judgmentllm.persistence.transport_receipts import (
                publish_transport_commitment,
            )

            assert isinstance(wire, PreparedDecisionsRequestV1)
            retained = repository.receipt_store(run_id)
            if prepared_run.spec.capture == "full":
                prompt = retained.put(prompt_bytes, "text/plain")
                payload = retained.put(wire.payload, "application/json")
            native_artifacts = (
                publish_transport_commitment(retained, wire.transport_commitment),
            )
        repository._register_artifact(run_id, prompt)  # pyright: ignore[reportPrivateUsage]
        repository._register_artifact(run_id, payload)  # pyright: ignore[reportPrivateUsage]
        for artifact in native_artifacts:
            repository._register_artifact(run_id, artifact)  # pyright: ignore[reportPrivateUsage]
        repository.create_attempt(attempt, selected)
        checkpoint("during_retry_preparation", request_uid)
        if version not in (12, 13, 14):
            submission_id = stable_id("submission", run_id, attempt_id)
            repository.create_submission(
                SubmissionRecord(
                    run_id=run_id,
                    submission_id=submission_id,
                    correlation_id=stable_id("correlation", run_id, submission_id),
                    payload_sha256=wire.payload_sha256,
                    attempt_id=attempt_id,
                )
            )
        if repository.get_run(run_id).state == "completed":
            repository.transition(
                "run", run_id, run_id, "running", authorization_id=operation_id
            )
            repository.transition("run", run_id, run_id, "partial")
    if prepared_run.manifest.cache_policy_version == 3:
        from judgmentllm.cache_advisory import publish_retry_cache_advisory
        from judgmentllm.production_transport import PreparedRequestV4

        if isinstance(wire, PreparedRequestV4):
            publish_retry_cache_advisory(prepared_run, wire, dependency, attempt_number)
    checkpoint("after_retry_preparation", request_uid)
    return attempt


def authorize_subset_retry(
    run_id: str,
    *,
    store: str | Path,
    adapter: ProviderAdapter,
    task_ids: Sequence[str],
    operation_id: str,
    spec: RunSpecification | None = None,
    allow_completed: bool = False,
    policy: RetryPolicy = DEFAULT_RETRY_POLICY,
    use_frozen_snapshot: bool = False,
    fault: Callable[[str, str], None] | None = None,
) -> AttemptRecord:
    """Provider-free owned operation selecting tasks from one logical request."""
    selected = tuple(task_ids)
    if operation_id.startswith(DECISIONS_SELECTION_ATTEMPT_PREFIX):
        raise RetryAuthorizationError(
            "operation ID is reserved for saved Decisions retry"
        )
    if not selected or len(set(selected)) != len(selected):
        raise RetryAuthorizationError("retry selection requires unique task IDs")
    if directory_uses_authority(Path(store)):
        from judgmentllm.persistence.authority_execution import managed_executor
        from judgmentllm.preparation import _reopen_prepared_run  # pyright: ignore[reportPrivateUsage]
        from judgmentllm.preparation.decisions import DecisionsPreparedRun
        from judgmentllm.providers.decisions_mock import MockDecisionsAdapter

        if use_frozen_snapshot or not isinstance(adapter, MockDecisionsAdapter):
            raise RetryAuthorizationError(
                "Managed retry requires its original synthetic preparation and service."
            )
        with (
            managed_executor(store, run_id) as executor,
            executor.repository() as repository,
            _reopen_prepared_run(
                repository,
                run_id,
                scope=None,
                spec=spec,
                capability_resolver=adapter.capabilities,
                owner_token=executor.owner.token,
            ) as prepared,
        ):
            if (
                not isinstance(prepared, DecisionsPreparedRun)
                or prepared.context() != adapter.transport_context
            ):
                raise RetryAuthorizationError(
                    "Managed retry requires its original Decisions service."
                )
            return prepare_subset_retry(
                prepared,
                adapter,
                dependency=_selected_dependency(prepared, selected),
                task_ids=selected,
                operation_id=operation_id,
                owner_token=executor.owner.token,
                allow_completed=allow_completed,
                policy=policy,
                fault=fault,
            )
    with ReadOnlyRepository(store) as inspection:
        preflight_run_write(inspection, run_id)
    with Repository(store) as bootstrap, ExecutorOwnership(bootstrap, run_id) as owner:
        assert owner.owner is not None
        owner_token = owner.owner.token
        capability_resolver = adapter.capabilities
        if isinstance(adapter, OpenAIAdapter):
            capability_resolver = partial(
                adapter.capabilities,
                original_context_sha256=sealed_responses_context(
                    bootstrap, bootstrap.get_run(run_id)
                ),
            )
        with open_prepared_run(
            run_id,
            store=store,
            spec=spec,
            capability_resolver=capability_resolver,
            use_frozen_snapshot=use_frozen_snapshot,
            owner_token=owner_token,
            transport_context=getattr(adapter, "transport_context", None),
        ) as prepared:
            require_explicit_retry_account(prepared.manifest)
            return prepare_subset_retry(
                prepared,
                adapter,
                dependency=_selected_dependency(prepared, selected),
                task_ids=selected,
                operation_id=operation_id,
                owner_token=owner_token,
                allow_completed=allow_completed,
                policy=policy,
                fault=fault,
            )


def _selected_dependency(
    prepared: PreparedRun, selected: tuple[str, ...]
) -> RequestDependency:
    request_uid: str | None = None
    for task_id in selected:
        rows = prepared.repository.connection.execute(
            "SELECT request_uid FROM request_tasks WHERE run_id=? AND task_id=? LIMIT 2",
            (prepared.manifest.run_id, task_id),
        ).fetchall()
        if len(rows) != 1:
            raise RetryAuthorizationError("retry task has no unique original request")
        parent = cast(str, rows[0][0])
        if request_uid is not None and parent != request_uid:
            raise RetryAuthorizationError(
                "retry operation must select one original request"
            )
        request_uid = parent
    assert request_uid is not None
    return prepared.dependency_for_request(request_uid)
