"""Public saved-run selectors over the checked Responses and Messages retry plans."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import Field

from judgmentllm._lifecycle_store import status_repository
from judgmentllm.batch_models import BatchRetryOutcomeV1, BatchRunStatusV1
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
from judgmentllm.execution.managed_batch_exports import (
    export_managed_batch_audit,
    find_managed_original_audit,
)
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
from judgmentllm.persistence.native_batch import fact, latest
from judgmentllm.persistence.repository import Repository
from judgmentllm.preparation.manifest import (
    ExecutableRunManifestV13,
    ExecutableRunManifestV14,
)

SavedRetryAction = Literal["retry", "new", "resume", "outcome"]
SupportedSeal = ExecutableRunManifestV13 | ExecutableRunManifestV14


class NativeRetryUnsettledV1(EvidenceModel):
    run_id: ID
    reason: Literal["original_evidence_unsettled", "no_verified_failures"]
    eligible_requests: int = Field(default=0, ge=0)


_EMPTY_PREFIX = "native-batch-retry-empty:"
_FIRST_EXPLICIT_ONLY = ContextVar("batch_retry_first_explicit_only", default=False)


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
    action: SavedRetryAction, dispatch: Callable[[], BatchRunStatusV1]
) -> BatchRunStatusV1:
    token = _FIRST_EXPLICIT_ONLY.set(action == "retry")
    try:
        return dispatch()
    finally:
        _FIRST_EXPLICIT_ONLY.reset(token)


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
            (run_id, _EMPTY_PREFIX + "%"),
        ).fetchone()
        if found is None:
            return None
        operation_id = str(found[0]).removeprefix(_EMPTY_PREFIX)
    record = latest(
        repository,
        run_id,
        "cursor",
        _EMPTY_PREFIX + operation_id,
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
    partitions: int,
    settled: bool,
    empty: bool = False,
) -> BatchRunStatusV1:
    """Return this operation's evidence, even after a later selection."""
    counts = repository.connection.execute(
        "SELECT count(*),sum(EXISTS (SELECT 1 FROM batch_member_receipts r "
        "WHERE r.run_id=a.run_id AND r.attempt_id=a.attempt_id)), "
        "sum(a.input_tokens),sum(a.output_tokens),"
        "sum(a.cache_read_tokens),sum(a.cache_write_tokens) "
        "FROM attempts a WHERE a.run_id=? AND a.authorization_id=?",
        (status.run_id, operation_id),
    ).fetchone()
    science = repository.connection.execute(
        "SELECT count(DISTINCT coalesce(t.pair_uid,t.item_id)) "
        "FROM attempts a JOIN results r ON r.run_id=a.run_id AND r.attempt_id=a.attempt_id "
        "JOIN tasks t ON t.run_id=r.run_id AND t.task_id=r.task_id "
        "WHERE a.run_id=? AND a.authorization_id=? AND r.status='complete'",
        (status.run_id, operation_id),
    ).fetchone()[0]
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
        settled_requests=counts[1] or 0,
        complete_scientific_units=science,
        planned_partitions=partitions,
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
    shards: tuple[str, ...]
    complete: bool
    automatic: bool
    concurrent_partitions: bool


def read_selection(
    repository: AuthorityRepository,
    manifest: SupportedSeal,
    operation_id: str,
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
            tuple(shard.shard_id for shard in messages.shards),
            True,
            messages.command.automatic,
            messages.command.concurrent_partitions,
        )
    responses = read_openai_plan(repository, run, operation_id)
    if responses is None:
        return None
    uids = responses.command.request_uids
    complete = True
    if isinstance(responses, RegisteredRetryPreparation):
        complete = responses.complete
        if responses.preparation.explicit_selection_sha256 is not None:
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
        tuple(job.shard.shard_id for job in retry_jobs(responses)),
        complete,
        responses.command.automatic,
        responses.command.concurrent_partitions,
    )


def _settled(
    repository: AuthorityRepository, run_id: str, operation: SavedSelection
) -> bool:
    if not operation.complete:
        return False
    for shard_id in operation.shards:
        if (
            repository.connection.execute(
                "SELECT 1 FROM submissions s JOIN batch_operations i "
                "ON i.run_id=s.run_id AND i.instance_id=s.submission_id AND i.kind='create' "
                "WHERE s.run_id=? AND s.batch_uid=? AND s.certainty='accepted' "
                "AND (SELECT count(*) FROM batch_member_receipts m WHERE m.run_id=s.run_id "
                "AND m.submission_id=s.submission_id)=(SELECT count(*) FROM batch_prepared_members m "
                "WHERE m.run_id=s.run_id AND m.shard_id=s.batch_uid) "
                "AND NOT EXISTS (SELECT 1 FROM batch_facts f WHERE f.run_id=s.run_id AND f.kind='conflict' "
                "AND (f.entity_id=s.submission_id OR f.entity_id IN "
                "(SELECT m.member_key FROM batch_prepared_members m WHERE m.run_id=s.run_id "
                "AND m.shard_id=s.batch_uid))) AND NOT EXISTS "
                "(SELECT 1 FROM authority_reservations r WHERE r.run_id=s.run_id "
                "AND r.operation_id=s.submission_id AND r.remaining>0)",
                (run_id, shard_id),
            ).fetchone()
            is None
        ):
            return False
    return True


def _record_empty_selection(
    root: Path,
    manifest: SupportedSeal,
    operation_id: str,
    bundle_id: str,
    *,
    first_only: bool,
) -> NativeRetryEmptyV1:
    """Commit a verified no-op while excluding a competing retry operation."""
    from judgmentllm.native_batch import (
        inspect_anthropic_batch_retry,
        inspect_openai_batch_retry,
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
                if prior is None or not _settled(repository, run_id, prior):
                    raise LifecycleError(
                        "validation", "Resume the active Batch retry selection."
                    )
            seal = repository.get_manifest(run_id).artifact.sha256
        if isinstance(manifest, ExecutableRunManifestV14):
            messages = inspect_anthropic_batch_retry(
                run_id, store=root, bundle_id=bundle_id
            )
            eligible = any(row.eligible for row in messages.requests)
        else:
            responses = inspect_openai_batch_retry(
                run_id, store=root, bundle_id=bundle_id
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
                _EMPTY_PREFIX + operation_id,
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
        collect_batch,
        get_batch_status,
        inspect_anthropic_batch_retry,
        inspect_openai_batch_retry,
        resume_batch,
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
                (run_id, len(_EMPTY_PREFIX) + 1, run_id, _EMPTY_PREFIX + "%"),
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
                    partitions=0,
                    settled=True,
                    empty=True,
                )
            if saved is not None:
                settled = _settled(repository, run_id, saved)
                if action == "outcome" or settled:
                    return retry_disposition(
                        repository,
                        status,
                        saved.operation_id,
                        saved.bundle_id,
                        automatic=saved.automatic,
                        partitions=len(saved.shards),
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
        audit = find_managed_original_audit(repository, manifest)
    if saved is not None and saved.automatic and not inspect:
        if wait_seconds is None:
            return resume_batch(run_id, store=root)
        return collect_batch(
            run_id, store=root, wait=True, wait_seconds=wait_seconds, advance_waves=True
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
                root, manifest, operation_id, bundle_id, first_only=action == "retry"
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
            action,
            lambda: retry_anthropic_batch(
                run_id,
                store=root,
                bundle_id=bundle_id,
                retry_id=operation_id,
                request_uids=selected,
                wait_seconds=wait_seconds,
                _concurrent_partitions=saved.concurrent_partitions
                if saved is not None
                else True,
            ),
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
            root, manifest, operation_id, bundle_id, first_only=action == "retry"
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
        action,
        lambda: retry_openai_batch(
            run_id,
            store=root,
            bundle_id=bundle_id,
            retry_id=operation_id,
            request_uids=selected,
            wait_seconds=wait_seconds,
            _concurrent_partitions=saved.concurrent_partitions
            if saved is not None
            else True,
        ),
    )
