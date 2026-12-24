"""Public saved-run selectors over the checked Responses and Messages retry plans."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import Field

from judgmentllm._lifecycle_store import status_repository
from judgmentllm.batch_models import (
    BatchMemberReceiptV1,
    BatchRetryOutcomeV1,
    BatchRunStatusV1,
    BatchShardV1,
    GeminiStudyExecutionContextV1,
)
from judgmentllm.evidence._base import EvidenceModel
from judgmentllm.execution._openai_batch_retry_dispatch import (
    RegisteredRetryPreparation,
    _read_selection_page,  # pyright: ignore[reportPrivateUsage]
    retry_jobs,
)
from judgmentllm.execution._openai_batch_retry_dispatch import (
    read_plan as read_openai_plan,
)
from judgmentllm.execution.anthropic_batch_retry import (
    AnthropicBatchRetryRequestV1,
    AnthropicBatchRetrySelectionV1,
)
from judgmentllm.execution.anthropic_batch_retry import (
    read_plan as read_anthropic_plan,
)
from judgmentllm.execution.batch_retry_selection import (
    EMPTY_RETRY_SELECTOR,
    verified_essay_subset,
)
from judgmentllm.execution.gemini_cache import gemini_cache_usage
from judgmentllm.execution.managed_batch_exports import (
    export_managed_batch_audit,
    find_managed_original_audit,
)
from judgmentllm.execution.native_retry_disposition import partition_disposition
from judgmentllm.execution.openai_batch_retry import (
    OpenAIBatchRetryRequest,
    OpenAIBatchRetrySelection,
)
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.models import ID
from judgmentllm.persistence.authority import ManagedCatalog
from judgmentllm.persistence.authority_execution import managed_executor
from judgmentllm.persistence.authority_repository import AuthorityRepository
from judgmentllm.persistence.models import SHA256, IntegrityError
from judgmentllm.persistence.native_batch import fact, latest, read_reference
from judgmentllm.persistence.repository import Repository
from judgmentllm.preparation.manifest import (
    ExecutableRunManifestV13,
    ExecutableRunManifestV14,
    ExecutableRunManifestV20,
)

SavedRetryAction = Literal["retry", "new", "resume", "outcome"]
SupportedSeal = ExecutableRunManifestV13 | ExecutableRunManifestV14


class NativeRetryUnsettledV1(EvidenceModel):
    run_id: ID
    reason: Literal["original_evidence_unsettled", "no_verified_failures"]
    eligible_requests: int = Field(default=0, ge=0)


_FIRST_EXPLICIT_ONLY = ContextVar("batch_retry_first_explicit_only", default=False)
_ESSAY_SCOPE = ContextVar[tuple[str, tuple[str, ...]] | None](
    "batch_retry_essay_scope", default=None
)


def _read_essay_subset(
    repository: AuthorityRepository,
    root: Path,
    manifest: SupportedSeal,
    bundle_id: str,
    scope: Sequence[str],
) -> tuple[str, ...]:
    """Use the provider's checked original audit and current dispositions."""
    from judgmentllm.execution._anthropic_batch_failure import read_binding
    from judgmentllm.execution._anthropic_batch_retry_evidence import (
        committed_member_receipt,
    )
    from judgmentllm.execution.anthropic_batch_retry import inspect
    from judgmentllm.execution.openai_batch_retry import (
        select_managed_openai_batch_retry,
    )

    run = manifest.run_id
    dispositions: dict[str, bool] = {}
    if isinstance(manifest, ExecutableRunManifestV14):
        messages, _ = inspect(
            repository,
            manifest,
            root=root,
            scratch=None,
            bundle_id=bundle_id,
            request_uids=scope,
        )
        if messages.sources_settled:
            for row in messages.requests:
                if row.eligible:
                    dispositions[row.request_uid] = True
                elif row.reason in ("successful", "other_provider_outcome"):
                    receipt = committed_member_receipt(
                        repository,
                        run,
                        attempt_id=row.original_attempt_id,
                        member_key=row.member_key,
                    )
                    if (
                        receipt is not None
                        and receipt.disposition != "withheld"
                        and (
                            row.reason == "successful"
                            and receipt.provider_result == "succeeded"
                            or row.reason == "other_provider_outcome"
                            and (binding := read_binding(repository, receipt))
                            is not None
                            and binding.category == "invalid_request"
                        )
                    ):
                        dispositions[row.request_uid] = False
    else:
        responses = select_managed_openai_batch_retry(
            repository,
            run,
            bundle_id=bundle_id,
            request_uids=scope,
            require_settled_sources=True,
        )
        for row in responses.requests:
            if row.reason == "verified_expiration":
                dispositions[row.request_uid] = True
            elif row.reason in ("successful", "invalid_json_line"):
                receipt = read_reference(
                    repository,
                    run,
                    f"batch/members/{row.member_key}.json",
                    BatchMemberReceiptV1,
                    registered=True,
                )
                if (
                    receipt is not None
                    and receipt.disposition != "withheld"
                    and receipt.kind
                    == ("response" if row.reason == "successful" else "provider_error")
                    and (
                        receipt.identity.run_id,
                        receipt.identity.request_uid,
                        receipt.identity.attempt_id,
                        receipt.identity.submission_id,
                        receipt.member_key,
                    )
                    == (
                        run,
                        row.request_uid,
                        row.original_attempt_id,
                        row.submission_id,
                        row.member_key,
                    )
                ):
                    dispositions[row.request_uid] = False
    return verified_essay_subset(scope, dispositions)


def recheck_new_essay_selection(
    repository: AuthorityRepository,
    root: Path,
    manifest: SupportedSeal,
    operation_id: str,
    bundle_id: str,
    requested: Sequence[str] | None,
) -> None:
    """Recheck the whole research scope under the registration owner's lock."""
    scope = _ESSAY_SCOPE.get()
    if (
        scope is not None
        and scope[0] == operation_id
        and (
            _read_essay_subset(repository, root, manifest, bundle_id, scope[1])
            != requested
        )
    ):
        raise LifecycleError(
            "validation", "The retry evidence changed. Repeat the selection."
        )


def require_new_for_later_selection(
    repository: AuthorityRepository, run_id: str, *, has_explicit: bool
) -> None:
    """Apply the public first-selection rule under the run's executor lock."""
    if _FIRST_EXPLICIT_ONLY.get() and (
        has_explicit or _empty_selection(repository, run_id, None) is not None
    ):
        raise LifecycleError(
            "validation",
            "Use the new action to start a later disjoint retry selection.",
        )


def _dispatch_selection(
    root: Path,
    manifest: SupportedSeal,
    operation_id: str,
    action: SavedRetryAction,
    dispatch: Callable[[], BatchRunStatusV1],
    *,
    essay_scope: tuple[str, ...] | None,
) -> BatchRunStatusV1:
    token = _FIRST_EXPLICIT_ONLY.set(action == "retry")
    essay_token = _ESSAY_SCOPE.set(
        (operation_id, essay_scope) if essay_scope is not None else None
    )
    try:
        status = dispatch()
    finally:
        _ESSAY_SCOPE.reset(essay_token)
        _FIRST_EXPLICIT_ONLY.reset(token)
    with status_repository(root) as repository:
        assert isinstance(repository, AuthorityRepository)
        saved = read_selection(repository, manifest, operation_id, restore_uids=False)
        if saved is None:
            return status
        return retry_disposition(
            repository,
            status,
            operation_id,
            saved.bundle_id,
            automatic=saved.automatic,
            partitions=saved.shards,
            settled=selection_settled(repository, saved),
        )


class NativeRetryEmptyV1(EvidenceModel):
    operation_id: ID
    original_bundle_id: SHA256
    source_manifest_sha256: SHA256


def _empty_selection(
    repository: AuthorityRepository, run_id: str, operation_id: str | None
) -> NativeRetryEmptyV1 | None:
    if operation_id is None:
        found = repository.connection.execute(
            "SELECT entity_id FROM batch_facts WHERE run_id=? AND kind='cursor' "
            "AND entity_id LIKE ? ORDER BY fact_seq DESC LIMIT 1",
            (run_id, EMPTY_RETRY_SELECTOR + "%"),
        ).fetchone()
        if found is None:
            return None
        operation_id = str(found[0]).removeprefix(EMPTY_RETRY_SELECTOR)
    record = latest(
        repository,
        run_id,
        "cursor",
        EMPTY_RETRY_SELECTOR + operation_id,
        NativeRetryEmptyV1,
        require_retained=True,
    )
    if record is not None and (record.operation_id, record.source_manifest_sha256) != (
        operation_id,
        repository.get_manifest(run_id).artifact.sha256,
    ):
        raise IntegrityError("Empty Batch retry selection differs from the saved run.")
    return record


def retry_disposition(
    repository: AuthorityRepository,
    status: BatchRunStatusV1,
    operation_id: str,
    bundle_id: str,
    *,
    automatic: bool,
    partitions: Sequence[BatchShardV1],
    settled: bool,
    empty: bool = False,
) -> BatchRunStatusV1:
    """Return this operation's evidence, even after a later selection."""
    # Batch projects usage into a verified member receipt. The attempt table
    # need not carry those counters, including for accepted Gemini retries.
    counts = repository.connection.execute(
        """SELECT count(*),count(r.attempt_id),
          sum(json_extract(r.record_json,'$.usage.input_tokens')),
          sum(json_extract(r.record_json,'$.usage.output_tokens')),
          sum(json_extract(r.record_json,'$.usage.cache_read_tokens')),
          sum(json_extract(r.record_json,'$.usage.cache_write_tokens')),
          sum(r.attempt_id IS NOT NULL AND (json_extract(r.record_json,'$.kind')<>'response'
            OR EXISTS (
              SELECT 1 FROM attempt_tasks t JOIN results s ON s.run_id=t.run_id
                AND s.attempt_id=t.attempt_id AND s.task_id=t.task_id
              WHERE t.run_id=a.run_id AND t.attempt_id=a.attempt_id AND s.status<>'complete'
            ))),
          sum((json_extract(r.record_json,'$.usage.input_tokens') IS NULL
            OR json_extract(r.record_json,'$.usage.output_tokens') IS NULL) AND EXISTS (
              SELECT 1 FROM batch_members m JOIN submissions s ON s.run_id=m.run_id
                AND s.batch_uid=m.batch_uid
              WHERE m.run_id=a.run_id AND m.attempt_id=a.attempt_id AND s.certainty IN ('accepted','unknown')
            ))
        FROM attempts a LEFT JOIN batch_member_receipts r
          ON r.run_id=a.run_id AND r.attempt_id=a.attempt_id
        WHERE a.run_id=? AND a.authorization_id=?""",
        (status.run_id, operation_id),
    ).fetchone()
    science = repository.connection.execute(
        "SELECT count(DISTINCT coalesce(t.pair_uid,t.item_id)) "
        "FROM attempts a JOIN results r ON r.run_id=a.run_id AND r.attempt_id=a.attempt_id "
        "JOIN tasks t ON t.run_id=r.run_id AND t.task_id=r.task_id "
        "WHERE a.run_id=? AND a.authorization_id=? AND r.status='complete'",
        (status.run_id, operation_id),
    ).fetchone()[0]
    states = [partition_disposition(repository, shard) for shard in partitions]
    accepted = sum(
        p.members for p in states if p.state in ("accepted", "settled", "failed")
    )
    uncertain = sum(p.members for p in states if p.state == "uncertain")
    cache_usage = None
    bound = reused = unused = 0
    if partitions and isinstance(partitions[0].context, GeminiStudyExecutionContextV1):
        from judgmentllm.execution._managed_gemini_cache import retry_cache_bindings
        from judgmentllm.preparation import _load_manifest  # pyright: ignore[reportPrivateUsage]

        manifest = _load_manifest(repository, status.run_id, unsealed=False)
        if (
            isinstance(manifest, ExecutableRunManifestV20)
            and manifest.execution.cache_policy == "explicit"
        ):
            cache_usage = gemini_cache_usage(
                repository,
                status.run_id,
                retry_partitions=tuple(shard.shard_id for shard in partitions),
            )
            bound, reused, unused = retry_cache_bindings(
                repository, manifest, partitions
            )
    failed_without_members = sum(p.members for p in states if p.state == "failed")
    fence_reasons: Counter[str] = Counter()
    for partition in states:
        if partition.state == "fenced" and partition.reason is not None:
            fence_reasons[partition.reason] += partition.members
    outcome = BatchRetryOutcomeV1(
        operation_id=operation_id,
        original_bundle_id=bundle_id,
        origin="automatic" if automatic else "explicit",
        disposition="no_eligible_members"
        if empty
        else "settled"
        if settled
        else "pending",
        authorized_requests=counts[0],
        settled_requests=(counts[1] or 0) + failed_without_members,
        verified_member_receipts=counts[1] or 0,
        complete_scientific_units=science,
        accepted_requests=accepted,
        unsent_requests=max(0, counts[0] - accepted - uncertain),
        failed_requests=(counts[6] or 0) + failed_without_members,
        uncertain_requests=uncertain,
        fenced_requests=sum(p.members for p in states if p.state == "fenced"),
        fence_reasons=dict(fence_reasons),
        unknown_usage_requests=counts[7] or 0,
        planned_partitions=len(partitions),
        cache_resources=cache_usage,
        bound_cache_resources=bound,
        reused_cache_resources=reused,
        unused_cache_resources=unused,
        known_input_tokens=counts[2],
        known_output_tokens=counts[3],
        known_cache_read_tokens=counts[4],
        known_cache_write_tokens=counts[5],
    )
    return status.model_copy(update={"retry_operation": outcome})


@dataclass(frozen=True)
class SavedSelection:
    operation_id: str
    bundle_id: str
    uids: tuple[str, ...] | None
    shards: tuple[BatchShardV1, ...]
    complete: bool
    automatic: bool
    concurrent_partitions: bool
    create_proof_sha256: str | None = None


def read_selection(
    repository: AuthorityRepository,
    manifest: SupportedSeal,
    operation_id: str,
    *,
    restore_uids: bool = True,
) -> SavedSelection | None:
    run = manifest.run_id
    if isinstance(manifest, ExecutableRunManifestV14):
        messages = read_anthropic_plan(repository, run, operation_id)
        if messages is None:
            return None
        return SavedSelection(
            operation_id,
            messages.command.bundle_id,
            messages.command.request_uids,
            messages.shards,
            True,
            messages.command.automatic,
            messages.command.concurrent_partitions,
            messages.command.create_proof_sha256,
        )
    responses = read_openai_plan(repository, run, operation_id)
    if responses is None:
        return None
    uids = responses.command.request_uids
    complete = True
    if isinstance(responses, RegisteredRetryPreparation):
        complete = responses.complete
        if restore_uids and responses.preparation.explicit_selection_sha256 is not None:
            uids = tuple(
                sorted(
                    row.request_uid
                    for index, job in enumerate(responses.preparation.selections)
                    for page in range(len(job.pages))
                    for row in _read_selection_page(
                        repository, responses.preparation, index, page
                    ).candidates
                )
            )
    return SavedSelection(
        operation_id,
        responses.command.bundle_id,
        uids,
        tuple(job.shard for job in retry_jobs(responses)),
        complete,
        responses.command.automatic,
        responses.command.concurrent_partitions,
    )


def selection_settled(
    repository: AuthorityRepository, operation: SavedSelection
) -> bool:
    return operation.complete and all(
        partition_disposition(repository, shard).closed for shard in operation.shards
    )


def read_active_selection(
    repository: AuthorityRepository, manifest: SupportedSeal
) -> SavedSelection | None:
    run = manifest.run_id
    active = None
    for (operation_id,) in repository.connection.execute(
        "SELECT operation_id FROM retry_operations WHERE run_id=? ORDER BY rowid",
        (run,),
    ):
        selection = read_selection(
            repository, manifest, operation_id, restore_uids=False
        )
        if selection is None:
            raise IntegrityError(
                "Active retry authorization lacks its saved selection."
            )
        if not selection_settled(repository, selection):
            if active is not None:
                raise IntegrityError(
                    "Multiple live retry operations claim the same saved run."
                )
            active = operation_id
    return read_selection(repository, manifest, active) if active is not None else None


def _record_empty_selection(
    root: Path,
    manifest: SupportedSeal,
    operation_id: str,
    bundle_id: str,
    *,
    first_only: bool,
    essay_scope: tuple[str, ...] | None,
) -> NativeRetryEmptyV1:
    """Commit a verified no-op while excluding a competing retry operation."""
    from judgmentllm.execution.anthropic_batch_retry import inspect
    from judgmentllm.execution.openai_batch_retry import (
        select_managed_openai_batch_retry,
    )

    run_id = manifest.run_id
    catalog = ManagedCatalog(root, wait_for_scope=True)
    with managed_executor(catalog, run_id) as owner:
        with owner.repository(read_only=True) as repository:
            existing = _empty_selection(repository, run_id, operation_id)
            if existing is not None:
                return existing
            if first_only and _empty_selection(repository, run_id, None) is not None:
                raise LifecycleError(
                    "validation",
                    "Use the new action to start a later disjoint retry selection.",
                )
            for (prior_id,) in repository.connection.execute(
                "SELECT operation_id FROM retry_operations WHERE run_id=?", (run_id,)
            ):
                prior = read_selection(repository, manifest, prior_id)
                if first_only and prior is not None and not prior.automatic:
                    raise LifecycleError(
                        "validation",
                        "Use the new action to start a later disjoint retry selection.",
                    )
                if prior is None or not selection_settled(repository, prior):
                    raise LifecycleError(
                        "validation", "Resume the active Batch retry selection."
                    )
            seal = repository.get_manifest(run_id).artifact.sha256
            if essay_scope is not None:
                eligible = bool(
                    _read_essay_subset(
                        repository, root, manifest, bundle_id, essay_scope
                    )
                )
            elif isinstance(manifest, ExecutableRunManifestV14):
                messages, _ = inspect(
                    repository, manifest, root=root, scratch=None, bundle_id=bundle_id
                )
                if not messages.sources_settled:
                    raise LifecycleError(
                        "validation",
                        "Collect and verify the original Anthropic Batch sources.",
                    )
                eligible = any(row.eligible for row in messages.requests)
            else:
                responses = select_managed_openai_batch_retry(
                    repository,
                    run_id,
                    bundle_id=bundle_id,
                    request_uids=None,
                    require_settled_sources=True,
                )
                eligible = bool(responses.candidates)
        if eligible:
            raise LifecycleError(
                "validation", "The retry evidence changed. Repeat the selection."
            )
        record = NativeRetryEmptyV1(
            operation_id=operation_id,
            original_bundle_id=bundle_id,
            source_manifest_sha256=seal,
        )
        with owner.repository() as repository:
            fact(
                repository,
                run_id,
                owner.owner.token,
                "cursor",
                EMPTY_RETRY_SELECTOR + operation_id,
                record,
            )
        return record


def managed_responses_or_messages_retry(
    root: Path,
    manifest: SupportedSeal,
    operation_id: str,
    *,
    action: SavedRetryAction,
    inspect: bool,
    request_uids: Sequence[str] | None,
    wait_seconds: float | None,
    essay_scope: bool = False,
    visit: Callable[
        [Repository, OpenAIBatchRetryRequest | AnthropicBatchRetryRequestV1], None
    ]
    | None = None,
) -> (
    BatchRunStatusV1
    | NativeRetryUnsettledV1
    | OpenAIBatchRetrySelection
    | AnthropicBatchRetrySelectionV1
):
    from judgmentllm.native_batch import (
        get_batch_status,
        inspect_anthropic_batch_retry,
        inspect_openai_batch_retry,
        retry_anthropic_batch,
        retry_openai_batch,
    )

    run_id = manifest.run_id
    partition = manifest.ordinary_partition
    expected_version = 3 if isinstance(manifest, ExecutableRunManifestV13) else 2
    if (
        partition is None
        or partition.original_admission != "provider_capacity"
        or partition.envelope_version != expected_version
    ):
        raise LifecycleError(
            "unsupported_capability",
            "This saved seal uses the historical Batch retry interface.",
        )
    status = get_batch_status(run_id, store=root)
    with status_repository(root) as repository:
        assert isinstance(repository, AuthorityRepository)
        operation_ids = [
            row[0]
            for row in repository.connection.execute(
                "SELECT operation_id FROM retry_operations WHERE run_id=? ORDER BY rowid DESC",
                (run_id,),
            )
        ]
        if action in ("resume", "outcome"):
            marker = repository.connection.execute(
                "SELECT entity FROM ("
                "SELECT e.entity_id AS entity,e.event_seq FROM events e "
                "WHERE e.run_id=? AND e.entity_kind='retry' AND e.kind='retry_authorized' "
                "UNION ALL "
                "SELECT substr(f.entity_id,?),e.event_seq FROM batch_facts f JOIN events e "
                "ON e.run_id=f.run_id AND e.entity_id=f.receipt_sha256 "
                "AND e.kind='artifact_registered' WHERE f.run_id=? "
                "AND f.kind='cursor' AND f.entity_id LIKE ?"
                ") ORDER BY event_seq DESC LIMIT 1",
                (
                    run_id,
                    len(EMPTY_RETRY_SELECTOR) + 1,
                    run_id,
                    EMPTY_RETRY_SELECTOR + "%",
                ),
            ).fetchone()
            if marker is not None:
                operation_id = str(marker[0])
            elif operation_ids:
                operation_id = operation_ids[0]
        saved = read_selection(repository, manifest, operation_id)
        prior_empty = _empty_selection(repository, run_id, operation_id)
        if not inspect:
            if prior_empty is not None and saved is None:
                return retry_disposition(
                    repository,
                    status,
                    prior_empty.operation_id,
                    prior_empty.original_bundle_id,
                    automatic=False,
                    partitions=(),
                    settled=True,
                    empty=True,
                )
            if saved is not None:
                settled = selection_settled(repository, saved)
                if action == "outcome" or settled:
                    return retry_disposition(
                        repository,
                        status,
                        saved.operation_id,
                        saved.bundle_id,
                        automatic=saved.automatic,
                        partitions=saved.shards,
                        settled=settled,
                    )
            if saved is None and action in ("resume", "outcome"):
                return status
            if action == "retry" and saved is None:
                has_explicit = _empty_selection(
                    repository, run_id, None
                ) is not None or any(
                    prior is not None and not prior.automatic
                    for prior in (
                        read_selection(repository, manifest, prior_id)
                        for prior_id in operation_ids
                    )
                )
                if has_explicit:
                    raise LifecycleError(
                        "validation",
                        "Use the new action to start a later disjoint retry selection.",
                    )
        audit = find_managed_original_audit(
            repository, manifest, newest=saved is None and not inspect
        )
    if saved is None and audit is None:
        if inspect:
            return NativeRetryUnsettledV1(
                run_id=run_id,
                reason="original_evidence_unsettled"
                if status.batch.recovery_required
                else "no_verified_failures",
            )
        if (
            status.batch.recovery_required
            or status.batch.jobs != manifest.batch_shard_count
        ):
            raise LifecycleError(
                "validation",
                "Collect and verify the original Batch results before retrying.",
            )
        audit = export_managed_batch_audit(run_id, root, bundle_id=None).manifest
    bundle_id = (
        saved.bundle_id
        if saved is not None
        else audit.bundle_id
        if audit is not None
        else None
    )
    assert bundle_id is not None
    selected = saved.uids if saved is not None else request_uids
    scope = (
        tuple(selected)
        if saved is None and essay_scope and selected is not None
        else None
    )
    if scope is not None:
        with status_repository(root) as repository:
            assert isinstance(repository, AuthorityRepository)
            selected = _read_essay_subset(repository, root, manifest, bundle_id, scope)
        if not selected:
            _record_empty_selection(
                root,
                manifest,
                operation_id,
                bundle_id,
                first_only=action == "retry",
                essay_scope=scope,
            )
            return managed_responses_or_messages_retry(
                root,
                manifest,
                operation_id,
                action=action,
                inspect=False,
                request_uids=None,
                wait_seconds=None,
            )
    if isinstance(manifest, ExecutableRunManifestV14):
        selection = inspect_anthropic_batch_retry(
            run_id,
            store=root,
            bundle_id=bundle_id,
            request_uids=None if inspect else selected,
            _visit=visit,
        )
        if inspect:
            return selection
        if (
            saved is None
            and selected is None
            and not any(row.eligible for row in selection.requests)
        ):
            _record_empty_selection(
                root,
                manifest,
                operation_id,
                bundle_id,
                first_only=action == "retry",
                essay_scope=None,
            )
            return managed_responses_or_messages_retry(
                root,
                manifest,
                operation_id,
                action=action,
                inspect=False,
                request_uids=None,
                wait_seconds=None,
            )
        return _dispatch_selection(
            root,
            manifest,
            operation_id,
            action,
            lambda: retry_anthropic_batch(
                run_id,
                store=root,
                bundle_id=bundle_id,
                retry_id=operation_id,
                request_uids=selected,
                wait_seconds=wait_seconds,
                expected_create_proof_sha256=saved.create_proof_sha256
                if saved
                else None,
                _resume=saved is not None,
                _automatic=saved.automatic if saved else False,
                _concurrent_partitions=saved.concurrent_partitions
                if saved is not None
                else True,
            ),
            essay_scope=scope,
        )
    responses = inspect_openai_batch_retry(
        run_id,
        store=root,
        bundle_id=bundle_id,
        request_uids=None if inspect else selected,
        _visit=visit,
    )
    if inspect:
        return responses
    if saved is None and selected is None and not responses.candidates:
        _record_empty_selection(
            root,
            manifest,
            operation_id,
            bundle_id,
            first_only=action == "retry",
            essay_scope=None,
        )
        return managed_responses_or_messages_retry(
            root,
            manifest,
            operation_id,
            action=action,
            inspect=False,
            request_uids=None,
            wait_seconds=None,
        )
    return _dispatch_selection(
        root,
        manifest,
        operation_id,
        action,
        lambda: retry_openai_batch(
            run_id,
            store=root,
            bundle_id=bundle_id,
            retry_id=operation_id,
            request_uids=selected,
            wait_seconds=wait_seconds,
            _resume=saved is not None,
            _automatic=saved.automatic if saved else False,
            _concurrent_partitions=saved.concurrent_partitions
            if saved is not None
            else True,
        ),
        essay_scope=scope,
    )
