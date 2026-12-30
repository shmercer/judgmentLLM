"""Owned original Messages Batch jobs in sealed order."""

from __future__ import annotations

import asyncio
import secrets
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, replace
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypeVar

from pydantic import Field, ValidationError

from judgmentllm._batch_wave_reservation import require_wave_run_open
from judgmentllm.anthropic_batch_transport import (
    ORDINARY_RETRY_MAX_REQUESTS,
    batch_source_id,
    ordinary_result_limits,
    require_anthropic_batch,
)
from judgmentllm.batch_models import (
    AnthropicBatchCreateIdentityV1,
    AnthropicBatchCreateProofV1,
    AnthropicBatchCreateReceiptV1,
    AnthropicBatchReadyV1,
    AnthropicBatchShardV1,
    AnthropicBatchStatusV1,
    AnthropicOriginalJobV1,
    BatchCredentialSenderV1,
    BatchCursorV1,
    BatchMemberV1,
    BatchOperationIntentV1,
    BatchOriginalAuditV1,
    BatchRunStatusV1,
    BatchSubmitLimitsV1,
)
from judgmentllm.config import RunSpecification, RunSpecV3
from judgmentllm.evidence._base import EvidenceModel
from judgmentllm.execution._anthropic_batch_retry_evidence import (
    committed_member_receipt,
)
from judgmentllm.execution._batch_processing import was_capacity_deferred
from judgmentllm.execution._openai_batch_admission import _direct_store_identity
from judgmentllm.execution._original_batch_operation import operation_is_unsent
from judgmentllm.execution.anthropic_batch import (
    _READY,
    CHUNK_BYTES,
    AnthropicBatchSession,
    BoundBatchOutcome,
    OrdinaryBatchScope,
    _authenticate_ordinary_batch,
    _bound_ordinary_receipt,
    _close_fixture_adapter,
    _dispatch_ordinary_retry,
    _fixture_create,
    _has_other_carrier,
    _inspect_retry_authorization,
    _ordinary_retry_plan,
    _ordinary_sender,
    _project_retry_create,
    _read_retry_create,
    _read_retry_creates,
    _study_stopped,
    collector_eof_event,
    ordinary_batch_scope,
)
from judgmentllm.execution.batch_settled import require_create_at_cut
from judgmentllm.execution.native_batch import (
    BudgetExhausted,
    CollectWaitScope,
    Fault,
    InvocationBudget,
    members_for_manifest,
)
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.models import ID
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import SHA256, IntegrityError, NotFoundError
from judgmentllm.persistence.native_batch import detail, latest, read_reference
from judgmentllm.persistence.repository import Repository
from judgmentllm.preparation.batch import (
    initial_batch_member_ids,
    iter_verified_batch_shards,
    verified_shard_rows,
)
from judgmentllm.preparation.manifest import ExecutableRunManifestV14
from judgmentllm.providers.anthropic_batch import AnthropicBatchAdapter
from judgmentllm.providers.batch_protocol import BatchEvidenceWithheld

if TYPE_CHECKING:
    from judgmentllm.execution.anthropic_batch_retry import (
        RetryAuthorizationPlan,
        RetryCommand,
    )

# pyright: reportPrivateUsage=false

_LEGACY_WAVE_INPUT_BYTES = 4 * 1024**2
_ACCOUNT = "anthropic-original-wave-account"
_CLAIM = "anthropic-original-wave:"
_SENDER = "anthropic-wave-sender:"
_T = TypeVar("_T", bound=EvidenceModel)
_Outcome = Literal["ok", "partial", "error", "release_unverified"]


class WaveAccount(BatchCredentialSenderV1):
    store_sha256: SHA256


class ReleasedJob(EvidenceModel):
    create_sha256: SHA256
    ready_sha256: SHA256
    cursor_sha256: SHA256


class OriginalWaveClaim(EvidenceModel):
    source_manifest_sha256: SHA256
    shard_id: ID
    account_sha256: SHA256
    requests: int = Field(gt=0)
    previous_release: ReleasedJob | None


def wave_record_type(entity: str) -> type[EvidenceModel] | None:
    if entity == _ACCOUNT:
        return WaveAccount
    if entity.startswith(_CLAIM):
        return OriginalWaveClaim
    return BatchCredentialSenderV1 if entity.startswith(_SENDER) else None


@dataclass(frozen=True)
class OriginalJob:
    shard: AnthropicBatchShardV1
    scope: OrdinaryBatchScope
    claim: OriginalWaveClaim | None
    intent: BatchOperationIntentV1 | None
    receipt: AnthropicBatchCreateReceiptV1 | None
    projected: bool

    def acceptance(self, seal: str) -> AnthropicBatchCreateIdentityV1 | None:
        if self.receipt is None:
            return None
        return AnthropicBatchCreateIdentityV1(
            run_id=self.shard.run_id,
            source_manifest_sha256=seal,
            shard_id=self.shard.shard_id,
            submission_id=self.receipt.instance_id,
            create_receipt=self.receipt,
        )


def _digest(record: EvidenceModel) -> str:
    return bytes_digest(canonical_bytes(record))


def _owned_fact(
    repository: Repository, run_id: str, entity: str, model: type[_T]
) -> _T | None:
    result = latest(
        repository,
        run_id,
        "cursor",
        entity,
        model,
        require_retained=True,
        bounded_reads=True,
    )
    if result is not None and (
        repository.connection.execute(
            "SELECT count(*) FROM batch_facts WHERE run_id=? AND kind='cursor' AND entity_id=?",
            (run_id, entity),
        ).fetchone()[0]
        != 1
        or _owned_event(repository, run_id, _digest(result)) is None
    ):
        raise IntegrityError("Anthropic original Batch lacks an unambiguous owned fact")
    return result


def _owned_event(
    repository: Repository, run_id: str, digest: str, owner: str | None = None
) -> int | None:
    row = repository.connection.execute(
        "SELECT event_seq FROM events WHERE run_id=? AND kind='artifact_registered' "
        "AND entity_kind='artifact' AND entity_id=? AND owner_token IS NOT NULL "
        "AND (? IS NULL OR owner_token=?)",
        (run_id, digest, owner, owner),
    ).fetchone()
    return row[0] if row is not None else None


def _account(repository: Repository, run_id: str) -> WaveAccount | None:
    account = _owned_fact(repository, run_id, _ACCOUNT, WaveAccount)
    if account is not None and (
        account.store_sha256 != _direct_store_identity(repository)
        or _owned_event(repository, run_id, _digest(account), account.owner_token)
        is None
    ):
        raise IntegrityError("Anthropic original Batch requires its owned store")
    return account


def _iter_jobs(
    repository: Repository,
    manifest: ExecutableRunManifestV14,
    seal: str,
    account: WaveAccount | None,
    adapter: AnthropicBatchAdapter,
    *,
    before_ordinal: int | None = None,
    acknowledged_events: tuple[int, ...] | None = None,
) -> Iterator[OriginalJob]:
    run_id = manifest.run_id
    partition = manifest.ordinary_partition
    scope = ordinary_batch_scope(manifest)
    if (
        scope is None
        or partition is None
        or _has_other_carrier(
            ArtifactStore(repository.run_directory(run_id), create=False)
        )
    ):
        raise IntegrityError("Anthropic Batch lacks ordinary original wave authority")
    # A historical read verifies only the original accepted prefix. The
    # caller separately pins the retry authorization visible at that boundary.
    plan = (
        _ordinary_retry_plan(repository, manifest)
        if acknowledged_events is None
        else None
    )
    if plan is not None and before_ordinal is not None:
        raise IntegrityError("Anthropic original wave has a registered retry")
    if plan is not None and len(plan.originals) != manifest.batch_shard_count:
        raise IntegrityError(
            "Anthropic Batch retry differs from the original wave count"
        )
    occupied: set[str] = set()
    unsent = False
    remote_ids: set[str] = set()
    shards = iter_verified_batch_shards(
        repository, manifest, through=manifest.batch_shard_count - 1, bounded_reads=True
    )
    # At forward, the caller compares this prefix with the full sealed read.
    # The current create intent is outside the predecessor proof.
    limit = (
        len(acknowledged_events) if acknowledged_events is not None else before_ordinal
    )
    for shard, members in islice(shards, limit):
        if (
            not isinstance(shard, AnthropicBatchShardV1)
            or shard.member_count > partition.max_requests
            or shard.input.byte_length > partition.max_input_bytes
            or any(
                member.parent_receipt_sha256 is not None
                or (member.attempt_id, member.member_key)
                != initial_batch_member_ids(run_id, member.request_uid)
                for member in members
            )
        ):
            raise IntegrityError(
                "Anthropic original Batch job differs from its sealed partition"
            )
        batch = repository.connection.execute(
            "SELECT provider,membership_sha256,state,remote_id FROM batches WHERE run_id=? AND batch_uid=?",
            (run_id, shard.shard_id),
        ).fetchone()
        if batch is None or tuple(batch[:2]) != ("anthropic", shard.membership_sha256):
            raise IntegrityError("Anthropic original Batch shard lacks its projection")
        job_scope = replace(
            scope,
            sender_entity=_SENDER + shard.shard_id,
            create_binding=f"batch/anthropic-original-create/{shard.shard_id}.json",
        )
        claim = _owned_fact(
            repository, run_id, _CLAIM + shard.shard_id, OriginalWaveClaim
        )
        slots = partition.original_job_limit
        needs_release = slots is not None and shard.ordinal >= slots
        if claim is not None and (
            account is None
            or unsent
            or (
                claim.source_manifest_sha256,
                claim.shard_id,
                claim.account_sha256,
                claim.requests,
            )
            != (seal, shard.shard_id, _digest(account), shard.member_count)
            or needs_release != (claim.previous_release is not None)
            or (
                claim.previous_release is not None
                and claim.previous_release.create_sha256 not in occupied
            )
        ):
            raise IntegrityError(
                "Anthropic wave claim differs from its original job or prior release"
            )
        sender = _ordinary_sender(repository, run_id, job_scope)
        has_operation = (
            repository.connection.execute(
                "SELECT 1 FROM batch_operations WHERE run_id=? AND shard_id=? LIMIT 1",
                (run_id, shard.shard_id),
            ).fetchone()
            is not None
        )
        create = _fixture_create(
            repository,
            seal,
            shard,
            batch["remote_id"],
            adapter,
            waiting=has_operation,
            bound=sender is not None,
            scoped=True,
        )
        if sender is not None:
            if (
                account is None
                or claim is None
                or create is None
                or sender.shard_id != (shard.shard_id if slots is None else None)
                or ((sender.nonce, sender.key_mac) != (account.nonce, account.key_mac))
            ):
                raise IntegrityError("Anthropic wave sender lacks its account or claim")
            account_event = _owned_event(
                repository, run_id, _digest(account), account.owner_token
            )
            claim_event = _owned_event(repository, run_id, _digest(claim))
            sender_event = _owned_event(
                repository, run_id, _digest(sender), sender.owner_token
            )
            intent_event = _owned_event(
                repository, run_id, _digest(create.intent), sender.owner_token
            )
            if not (
                account_event is not None
                and claim_event is not None
                and intent_event is not None
                and sender_event is not None
                and account_event < claim_event < intent_event < sender_event
            ):
                raise IntegrityError(
                    "Anthropic wave intent lacks its owned account and claim"
                )
            if claim.previous_release is not None:
                for digest in (
                    claim.previous_release.create_sha256,
                    claim.previous_release.ready_sha256,
                    claim.previous_release.cursor_sha256,
                ):
                    release_event = _owned_event(repository, run_id, digest)
                    if release_event is None or release_event >= claim_event:
                        raise IntegrityError(
                            "Anthropic wave claim lacks its prior release evidence"
                        )
        receipt = _bound_ordinary_receipt(
            repository,
            run_id,
            sender,
            create,
            adapter,
            job_scope,
            acknowledged_event=acknowledged_events[shard.ordinal]
            if acknowledged_events is not None
            else None,
        )
        if receipt is not None:
            if receipt.remote_id in remote_ids:
                raise IntegrityError("Anthropic original jobs share a provider job ID")
            remote_ids.add(receipt.remote_id)
            if claim is not None and claim.previous_release is not None:
                occupied.remove(claim.previous_release.create_sha256)
            if create is not None and create.projected:
                occupied.add(_digest(receipt))
        elif create is None and batch["state"] != "prepared":
            raise IntegrityError("Anthropic unsent wave has a changed job state")
        job = OriginalJob(
            shard,
            job_scope,
            claim,
            create.intent if create else None,
            receipt,
            create.projected if create else False,
        )
        if plan is not None and (
            not job.projected or plan.originals[shard.ordinal] != job.acceptance(seal)
        ):
            raise IntegrityError(
                "Anthropic Batch retry differs from the original wave creates"
            )
        unsent |= receipt is None
        yield job


def _read_jobs(
    repository: Repository,
    manifest: ExecutableRunManifestV14,
    seal: str,
    account: WaveAccount | None,
    adapter: AnthropicBatchAdapter,
    *,
    before_ordinal: int | None = None,
    acknowledged_events: tuple[int, ...] | None = None,
) -> tuple[OriginalJob, ...]:
    return tuple(
        _iter_jobs(
            repository,
            manifest,
            seal,
            account,
            adapter,
            before_ordinal=before_ordinal,
            acknowledged_events=acknowledged_events,
        )
    )


def retry_create_receipts(
    repository: Repository,
    manifest: ExecutableRunManifestV14,
    seal: str,
    *,
    projected_only: bool = False,
) -> tuple[AnthropicBatchCreateReceiptV1, ...]:
    from judgmentllm.execution.anthropic_batch_retry import read_plans

    if _ordinary_retry_plan(repository, manifest) is None:
        return ()
    account = _account(repository, manifest.run_id)
    scope = ordinary_batch_scope(manifest)
    if account is None or scope is None:
        raise IntegrityError("Anthropic Batch retry lacks its original wave account")
    adapter = AnthropicBatchAdapter(manifest.batch_context)
    return tuple(
        create.receipt
        for plan in read_plans(repository, manifest.run_id)
        for create in _read_retry_creates(
            repository, plan, account, scope, adapter, seal
        )
        if create is not None
        and create.receipt is not None
        and (not projected_only or create.projected)
    )


def wave_create_receipts_at_cut(
    repository: Repository,
    manifest: ExecutableRunManifestV14,
    seal: str,
    *,
    event_cut: int,
    plans: tuple[RetryAuthorizationPlan, ...],
) -> dict[str, AnthropicBatchCreateReceiptV1]:
    """Reopen the committed original and retry bindings acknowledged at the cut."""
    run_id = manifest.run_id
    acknowledgments = repository.connection.execute(
        "SELECT p.ordinal,p.shard_id,s.submission_id,min(e.event_seq) FROM submissions s "
        "JOIN batch_preparations p ON p.run_id=s.run_id AND p.shard_id=s.batch_uid "
        "JOIN events e ON e.run_id=s.run_id AND e.entity_id=s.submission_id "
        "AND e.entity_kind='submission' AND e.kind='transition' AND e.new_state='acknowledged' "
        "WHERE s.run_id=? AND s.certainty='accepted' AND e.event_seq<=? "
        "GROUP BY p.ordinal,p.shard_id,s.submission_id ORDER BY p.ordinal",
        (run_id, event_cut),
    ).fetchall()
    originals = manifest.batch_shard_count
    children = tuple((plan, shard) for plan in plans for shard in plan.shards)
    retry_count = len(children)
    if len(acknowledgments) > originals + retry_count or [
        row[0] for row in acknowledgments
    ] != list(range(len(acknowledgments))):
        raise IntegrityError(
            "Anthropic Batch accepted jobs differ from the sealed wave order"
        )
    if not acknowledgments:
        return {}
    scope = ordinary_batch_scope(manifest)
    account = _account(repository, run_id)
    if scope is None or account is None:
        raise IntegrityError(
            "Anthropic Batch accepted waves lack their original authority"
        )
    adapter = AnthropicBatchAdapter(manifest.batch_context)
    jobs = _read_jobs(
        repository,
        manifest,
        seal,
        account,
        adapter,
        acknowledged_events=tuple(row[3] for row in acknowledgments[:originals]),
    )
    if plans and any(
        tuple(job.acceptance(seal) for job in jobs) != plan.originals for plan in plans
    ):
        raise IntegrityError(
            "Anthropic Batch retry authorization differs from the original creates"
        )
    receipts: dict[str, AnthropicBatchCreateReceiptV1] = {}
    for job, row in zip(jobs, acknowledgments[:originals], strict=True):
        if (
            not job.projected
            or job.receipt is None
            or (job.shard.shard_id, job.receipt.instance_id) != (row[1], row[2])
        ):
            raise IntegrityError(
                "Anthropic Batch original acceptance differs from its binding"
            )
        receipts[job.shard.shard_id] = job.receipt
    for index, row in enumerate(acknowledgments[originals:]):
        plan, shard = children[index]
        create = _read_retry_create(
            repository,
            plan,
            shard,
            account,
            scope,
            adapter,
            seal,
            acknowledged_event=row[3],
        )
        if (
            create is None
            or not create.projected
            or create.receipt is None
            or (shard.shard_id, create.receipt.instance_id) != (row[1], row[2])
        ):
            raise IntegrityError(
                "Anthropic Batch retry acceptance differs from its binding"
            )
        receipts[shard.shard_id] = create.receipt
    if len({receipt.remote_id for receipt in receipts.values()}) != len(receipts):
        raise IntegrityError("Anthropic Batch accepted waves share a provider job ID")
    return receipts


STUDY_STATUS_PAGE_SIZE = 128


def _original_job_report(
    repository: Repository, job: OriginalJob, seal: str, max_in_flight_jobs: int | None
) -> AnthropicOriginalJobV1:
    acceptance = job.acceptance(seal)
    return AnthropicOriginalJobV1(
        ordinal=job.shard.ordinal,
        shard_id=job.shard.shard_id,
        state="accepted"
        if acceptance is not None
        else "acceptance_uncertain"
        if job.intent is not None
        else "capacity_waiting"
        if was_capacity_deferred(repository, job.shard.run_id, job.shard.shard_id)
        else "ready"
        if (
            job.claim is not None
            or max_in_flight_jobs is None
            or job.shard.ordinal < max_in_flight_jobs
        )
        else "capacity_waiting",
        acceptance=acceptance,
        create_proof_sha256=acceptance.sha256 if acceptance is not None else None,
    )


def original_jobs(
    repository: Repository, manifest: ExecutableRunManifestV14, seal: str
) -> tuple[AnthropicOriginalJobV1, ...]:
    partition = manifest.ordinary_partition
    assert partition is not None
    return tuple(
        _original_job_report(repository, job, seal, partition.original_job_limit)
        for job in _iter_jobs(
            repository,
            manifest,
            seal,
            _account(repository, manifest.run_id),
            AnthropicBatchAdapter(manifest.batch_context),
        )
    )


def original_job_page(
    repository: Repository,
    manifest: ExecutableRunManifestV14,
    seal: str,
    offset: int,
) -> tuple[tuple[AnthropicOriginalJobV1, ...], int]:
    """Verify the whole directory but retain only one page and its aggregate."""
    if manifest.cache_policy_version == 3 and (
        manifest.ordinary_partition is None
        or manifest.ordinary_partition.original_admission != "provider_capacity"
    ):
        # The unqualified explicit-cache run has a sealed schedule but no
        # authority to issue a create. Inspect its original plan without
        # acquiring a sender or deriving ordinary wave authority.
        if (
            any(repository.iter_submissions(manifest.run_id))
            or repository.connection.execute(
                "SELECT 1 FROM batch_operations WHERE run_id=? LIMIT 1",
                (manifest.run_id,),
            ).fetchone()
            is not None
        ):
            raise IntegrityError(
                "Offline explicit-cache Batch contains remote operation evidence"
            )
        return (
            tuple(
                AnthropicOriginalJobV1(
                    ordinal=shard.ordinal,
                    shard_id=shard.shard_id,
                    state="ready" if shard.ordinal == 0 else "capacity_waiting",
                )
                for shard, _ in iter_verified_batch_shards(
                    repository, manifest, bounded_reads=True
                )
                if offset <= shard.ordinal < offset + STUDY_STATUS_PAGE_SIZE
            ),
            0,
        )
    accepted = 0
    report: list[AnthropicOriginalJobV1] = []
    partition = manifest.ordinary_partition
    assert partition is not None
    for job in _iter_jobs(
        repository,
        manifest,
        seal,
        _account(repository, manifest.run_id),
        AnthropicBatchAdapter(manifest.batch_context),
    ):
        accepted += job.receipt is not None
        if offset <= job.shard.ordinal < offset + STUDY_STATUS_PAGE_SIZE:
            report.append(
                _original_job_report(
                    repository, job, seal, partition.original_job_limit
                )
            )
    return tuple(report), accepted


def read_wave_create_proof(
    repository: Repository,
    manifest: ExecutableRunManifestV14,
    seal: str,
    shard_id: str,
    expected_sha256: str | None,
) -> AnthropicBatchCreateProofV1:
    run_id = manifest.run_id
    proof = AnthropicBatchCreateProofV1(
        run_id=run_id, source_manifest_sha256=seal, state="unresolved"
    )
    if repository.get_run(run_id).manifest_sha256 != seal:
        return proof.model_copy(update={"state": "mismatch"})
    try:
        jobs = original_jobs(repository, manifest, seal)
    except (IntegrityError, NotFoundError, ValidationError, BatchEvidenceWithheld):
        return proof.model_copy(update={"state": "mismatch"})
    job = next((job for job in jobs if job.shard_id == shard_id), None)
    if job is None or (
        expected_sha256 is not None and job.create_proof_sha256 != expected_sha256
    ):
        return proof.model_copy(update={"state": "mismatch"})
    if job.acceptance is None:
        return proof
    return AnthropicBatchCreateProofV1(
        run_id=run_id,
        source_manifest_sha256=seal,
        state="accepted",
        acceptance=job.acceptance,
        create_proof_sha256=job.create_proof_sha256,
    )


def _release(session: AnthropicBatchSession, job: OriginalJob) -> ReleasedJob | None:
    receipt = job.receipt
    assert receipt is not None
    return _release_job(
        session,
        job.shard,
        tuple(
            members_for_manifest(session.repository, session.run_id, job.shard.shard_id)
        ),
        receipt,
    )


def _release_job(
    session: AnthropicBatchSession,
    shard: AnthropicBatchShardV1,
    members: tuple[BatchMemberV1, ...],
    receipt: AnthropicBatchCreateReceiptV1,
    *,
    attempt_number: Literal[1, 2] = 1,
) -> ReleasedJob | None:
    repository, run_id = session.repository, session.run_id
    source = batch_source_id(
        session.manifest_sha256, shard.shard_id, receipt.instance_id
    )
    session.budget.read_ready()

    cursor = latest(
        repository,
        run_id,
        "cursor",
        source,
        BatchCursorV1,
        require_retained=True,
        bounded_reads=True,
    )
    if cursor is None or not cursor.exhausted:
        return None
    ready = latest(
        repository,
        run_id,
        "cursor",
        _READY + receipt.instance_id,
        AnthropicBatchReadyV1,
        require_retained=True,
        bounded_reads=True,
    )
    status = latest(
        repository,
        run_id,
        "status",
        receipt.instance_id,
        AnthropicBatchStatusV1,
        require_retained=True,
        bounded_reads=True,
    )
    if (
        ready is None
        or status is None
        or (
            (cursor.run_id, cursor.submission_id, cursor.source_id)
            != (run_id, receipt.instance_id, source)
            or ready.source_id != source
            or ready
            != read_reference(
                repository,
                run_id,
                f"batch/anthropic-terminal/{receipt.instance_id}.json",
                AnthropicBatchReadyV1,
                registered=True,
                bounded_reads=True,
            )
        )
    ):
        raise IntegrityError(
            "Anthropic wave release lacks the retained original source"
        )
    _, submission, _ = session._verify_ready(ready, terminal_status=status)
    if (
        status.provider_state != "ended"
        or session.wait_sources(shard, submission, status) != "settled"
        or cursor.position != shard.member_count
        or repository.connection.execute(
            "SELECT 1 FROM batch_facts WHERE run_id=? AND "
            "(kind='conflict' OR (kind='withheld' AND entity_id LIKE ?)) LIMIT 1",
            (run_id, source + ":%"),
        ).fetchone()
    ):
        return None
    eof_digest = _digest(cursor)
    eof = repository.connection.execute(
        "SELECT event_seq FROM events WHERE run_id=? AND kind='artifact_registered' "
        "AND entity_kind='artifact' AND entity_id=? AND owner_token IS NOT NULL AND new_state=?",
        (run_id, eof_digest, collector_eof_event(ready)),
    ).fetchone()
    if eof is None:
        raise IntegrityError(
            "Anthropic wave lacks collector-owned EOF and final metadata verification"
        )
    fact_cut = repository.connection.execute(
        "SELECT max(fact_seq) FROM batch_facts WHERE run_id=?", (run_id,)
    ).fetchone()[0]
    require_create_at_cut(
        repository, run_id, fact_cut, (receipt.instance_id, _digest(receipt))
    )

    store = ArtifactStore(session.store.root, create=False, bounded_reads=True)
    counts: Counter[str] = Counter()
    positions: dict[int, str] = {}
    messages: set[str] = set()
    for member in members:
        session.budget.read_ready()
        linked = committed_member_receipt(
            repository,
            run_id,
            attempt_id=member.attempt_id,
            member_key=member.member_key,
            attempt_number=attempt_number,
        )
        if linked is None:
            return None
        tasks = repository.attempt_task_ids(run_id, member.attempt_id)
        results = repository.get_results_for_attempt(run_id, member.attempt_id)
        if (
            linked.identity.submission_id != receipt.instance_id
            or linked.source_id != source
            or linked.source_position in positions
            or linked.capture != session.manifest.capture
            or (linked.retained.relative_path is not None) != (linked.capture == "full")
            or not tasks
            or tuple(row.task_id for row in results) != tasks
            or any(
                (
                    row.run_id,
                    row.request_uid,
                    row.attempt_id,
                    row.manifest_sha256,
                    row.raw_response_path,
                )
                != (
                    run_id,
                    member.request_uid,
                    member.attempt_id,
                    session.manifest_sha256,
                    linked.retained.relative_path,
                )
                for row in results
            )
        ):
            raise IntegrityError(
                "Anthropic wave result differs from its original member evidence"
            )
        if linked.provider_result == "succeeded":
            message_id = linked.usage.remote_response_id
            if (
                not message_id
                or message_id in messages
                or linked.usage.reported_model != session.manifest.generation.model
            ):
                raise IntegrityError(
                    "Anthropic wave usage differs from its physical response"
                )
            messages.add(message_id)
        retained = repository.get_registered_artifact(run_id, linked.retained.sha256)
        if retained != linked.retained or (store.verify(retained) is not None) != (
            linked.capture == "full"
        ):
            raise IntegrityError("Anthropic wave release lacks its retained response")
        counts[linked.provider_result] += 1
        positions[linked.source_position] = linked.retained.sha256

    if not verify_wave_result_prefix(ready, cursor, counts, positions):
        return None
    return ReleasedJob(
        create_sha256=_digest(receipt),
        ready_sha256=_digest(ready),
        cursor_sha256=eof_digest,
    )


def verify_wave_result_prefix(
    ready: AnthropicBatchReadyV1,
    cursor: BatchCursorV1,
    counts: Counter[str],
    positions: dict[int, str],
) -> bool:
    """Verify complete physical member accounting and the exhausted prefix."""
    if any(
        counts[kind] != getattr(ready.status.counts, kind)
        for kind in ("succeeded", "errored", "expired", "canceled")
    ):
        return False
    if positions.keys() != set(range(cursor.position)):
        return False
    prefix = semantic_digest("anthropic-batch-prefix-v1", [ready.source_id])
    for position in range(cursor.position):
        prefix = semantic_digest(
            "batch-result-prefix-step-v1", [prefix, position, positions[position]]
        )
    if prefix != cursor.prefix_sha256:
        raise IntegrityError(
            "Anthropic wave release differs from the exhausted result prefix"
        )
    return True


def _verify_released_prefix(
    session: AnthropicBatchSession, jobs: tuple[OriginalJob, ...]
) -> list[ReleasedJob] | None:
    """Recheck each claimed release under the current run owner."""
    releases: list[ReleasedJob] = []
    for job, successor in zip(jobs, jobs[1:], strict=False):
        if successor.claim is None:
            break
        release = _release(session, job)
        if release is None:
            return None
        if release != successor.claim.previous_release:
            raise IntegrityError(
                "Anthropic Batch wave differs from its earlier release"
            )
        releases.append(release)
    return releases


async def _dispatch(
    session: AnthropicBatchSession,
    jobs: tuple[OriginalJob, ...],
    candidate: OriginalJob,
    account: WaveAccount,
    spec: RunSpecification | None,
    *,
    previous_release: ReleasedJob | None,
) -> AnthropicBatchCreateReceiptV1 | None:
    repository, run_id, seal = (
        session.repository,
        session.run_id,
        session.manifest_sha256,
    )
    manifest = session.manifest
    assert isinstance(manifest, ExecutableRunManifestV14)
    if candidate.intent is not None:
        return None
    if not operation_is_unsent(
        session,
        candidate.shard,
        kind="create",
        remote_id=None,
        payload_sha256=candidate.shard.input.sha256,
        diagnostic_kind="status",
        diagnostic_entities="anthropic-http:%",
        diagnostic_binding="$.intent_id",
    ):
        raise IntegrityError(
            "Anthropic original wave cannot prove the create is unsent"
        )
    previous_index = candidate.shard.ordinal - 1
    previous = jobs[previous_index] if previous_index >= 0 else None
    release = previous_release
    if previous is not None and release is None:
        release = _release(session, previous)
        if release is None:
            return None

    if session.prepared is None:
        session.open_sources(spec, False)
    assert session.prepared is not None
    authored = session.prepared.spec
    managed_default_rubric = (
        isinstance(authored, RunSpecV3)
        and authored.execution.cache_policy == "off"
        and authored.prompt.structured_output == "native"
        and authored.generation is not None
        and authored.generation.reasoning is None
    )
    frozen = require_anthropic_batch(
        authored,
        for_dispatch=(
            candidate.shard.context.model == "claude-haiku-5-5"
            and manifest.task_kind == "rubric"
            and not managed_default_rubric
        ),
    )
    if (
        frozen.prompt.structured_output != "native"
        or frozen.prompt.native_mechanism != "anthropic.messages.output_config.format"
    ):
        raise IntegrityError(
            "Anthropic original waves require their sealed native output"
        )
    if manifest.capture == "full":
        verified_shard_rows(
            ArtifactStore(session.store.root, create=False, bounded_reads=True),
            candidate.shard,
            members_for_manifest(repository, run_id, candidate.shard.shard_id),
        )
    if (
        session.budget.options.max_io_steps - session.budget.steps
        < session.budget.payload_steps(candidate.shard.input.byte_length) + 5
    ):
        raise LifecycleError(
            "validation",
            "Anthropic original Batch needs more I/O steps to send its wave",
        )
    with session.wave_payload(candidate.shard) as payload:
        session.budget.read_ready()
        require_wave_run_open(repository, run_id, seal)
        claim = OriginalWaveClaim(
            source_manifest_sha256=seal,
            shard_id=candidate.shard.shard_id,
            account_sha256=_digest(account),
            requests=candidate.shard.member_count,
            previous_release=release,
        )
        entity = _CLAIM + candidate.shard.shard_id
        if candidate.claim is None:
            session.write_fact("cursor", entity, claim)
            session.checkpoint(
                "after_anthropic_original_wave", candidate.shard.shard_id
            )
        elif candidate.claim != claim:
            raise IntegrityError(
                "Anthropic reserved wave differs from its original release"
            )
        session._ordinary_scope = candidate.scope
        session.ordinary_sender = BatchCredentialSenderV1(
            owner_token=session.token, nonce=account.nonce, key_mac=account.key_mac
        )

        def guard(intent: BatchOperationIntentV1) -> None:
            require_wave_run_open(repository, run_id, seal)
            if (
                intent.shard_id != candidate.shard.shard_id
                or _account(repository, run_id) != account
                or _owned_fact(repository, run_id, entity, OriginalWaveClaim) != claim
            ):
                raise IntegrityError(
                    "Anthropic wave release or authority changed before create"
                )
            if previous is not None:
                if session.budget.advances_original_waves:
                    session.budget.read_ready()
                    predecessors = _read_jobs(
                        repository,
                        manifest,
                        seal,
                        account,
                        session.adapter,
                        before_ordinal=candidate.shard.ordinal,
                    )
                    if (
                        predecessors != jobs[: candidate.shard.ordinal]
                        or _verify_released_prefix(
                            session, (*predecessors, replace(candidate, claim=claim))
                        )
                        is None
                    ):
                        raise IntegrityError(
                            "Anthropic wave predecessor evidence changed before create"
                        )
                elif _release(session, previous) != release:
                    raise IntegrityError(
                        "Anthropic wave release or authority changed before create"
                    )
            session.budget.read_ready()

        session.wave_forward_guard = guard
        received = await session.submit_shard(candidate.shard, payload)
        return received if isinstance(received, AnthropicBatchCreateReceiptV1) else None


def _authenticate_wave(
    session: AnthropicBatchSession,
    manifest: ExecutableRunManifestV14,
    anchor: OriginalJob,
    account: WaveAccount | None,
) -> tuple[AnthropicBatchAdapter, str, str]:
    repository, budget, seal = (
        session.repository,
        session.budget,
        session.manifest_sha256,
    )
    # Use the same configured-key admission as one-job execution. The binding
    # uses the first sealed shard and the stable store for the whole run.
    account_scope = replace(
        anchor.scope, sender_entity=_ACCOUNT + ":" + _direct_store_identity(repository)
    )
    nonce = account.nonce if account is not None else secrets.token_hex(32)
    adapter, key_mac = _authenticate_ordinary_batch(
        account_scope,
        budget,
        seal,
        anchor.shard,
        nonce,
        account,
        None,
        None,
        native_comparative=manifest.native_comparative,
        result_limits=ordinary_result_limits(
            native_comparative=manifest.native_comparative,
            partition=manifest.ordinary_partition,
        ),
    )
    return adapter, nonce, key_mac


async def _retry(
    session: AnthropicBatchSession,
    manifest: ExecutableRunManifestV14,
    command: RetryCommand,
    scratch: Path,
    spec: RunSpecification | None,
    scope: OrdinaryBatchScope,
) -> BoundBatchOutcome:
    repository, run_id, seal = (
        session.repository,
        session.run_id,
        session.manifest_sha256,
    )
    scheduled = session.budget.scheduled
    partition = manifest.ordinary_partition
    assert partition is not None
    plan = None
    if session.budget.advances_retry_jobs:
        plan = _ordinary_retry_plan(repository, manifest)
        if partition.envelope_version == 1 and (
            plan is None
            or (
                len(plan.shards) == 1
                and (
                    plan.command.request_uids is None
                    or partition.max_input_bytes <= _LEGACY_WAVE_INPUT_BYTES
                )
            )
        ):
            raise LifecycleError(
                "validation",
                "Retry wait requires a registered multi-job retry selection or an "
                "explicit registered selection on an expanded Anthropic wave seal",
            )
        if plan is not None and plan.command != command:
            raise LifecycleError(
                "validation",
                "Anthropic Batch retry slot already belongs to a different retry command",
            )
    account = _account(repository, run_id)
    if account is None:
        raise LifecycleError(
            "validation", "Anthropic Batch retry requires the original wave account"
        )
    jobs = _read_jobs(repository, manifest, seal, account, session.adapter)
    if partition.envelope_version == 1 and any(
        job.shard.member_count > ORDINARY_RETRY_MAX_REQUESTS for job in jobs
    ):
        raise LifecycleError(
            "validation",
            f"Anthropic Batch retry requires at most {ORDINARY_RETRY_MAX_REQUESTS} "
            "requests in each original job",
        )
    if any(not job.projected for job in jobs):
        raise LifecycleError(
            "validation",
            "Collect and verify all original Anthropic Batch jobs before retrying",
        )
    adapter, _, _ = _authenticate_wave(session, manifest, jobs[0], account)
    session.use_adapter(adapter)

    def require_originals(
        *, settled_retry: bool = False
    ) -> tuple[AnthropicBatchCreateIdentityV1, ...]:
        run = repository.get_run(run_id)
        if not (settled_retry and run.state == "completed"):
            require_wave_run_open(repository, run_id, seal)
        elif run.manifest_sha256 != seal or _study_stopped(repository, run_id):
            raise IntegrityError("Anthropic Batch retry scope changed after completion")
        if _account(repository, run_id) != account:
            raise IntegrityError(
                "Anthropic Batch retry account changed under ownership"
            )
        current = _read_jobs(repository, manifest, seal, account, session.adapter)
        releases = _verify_released_prefix(session, current)
        if (
            any(not job.projected for job in current)
            or releases is None
            or len(releases) != len(current) - 1
            or _release(session, current[-1]) is None
        ):
            raise LifecycleError(
                "validation",
                "Collect and verify all original Anthropic Batch jobs before retrying",
            )
        return tuple(
            job
            for original in current
            if (job := original.acceptance(seal)) is not None
        )

    def require_previous(
        shard: AnthropicBatchShardV1, receipt: AnthropicBatchCreateReceiptV1
    ) -> bool:
        from judgmentllm.execution.anthropic_batch_retry import verify_retry_members

        members = tuple(members_for_manifest(repository, run_id, shard.shard_id))
        verify_retry_members(repository, manifest, shard, members)
        return (
            _release_job(session, shard, members, receipt, attempt_number=2) is not None
        )

    if plan is not None:
        assert scheduled is not None
        creates = _read_retry_creates(repository, plan, account, scope, adapter, seal)
        all_projected = all(
            create is not None and create.projected for create in creates
        )
        if require_originals(settled_retry=all_projected) != plan.originals:
            raise IntegrityError("Anthropic Batch originals changed under ownership")
        receipts = {
            job.receipt.instance_id: _digest(job.receipt)
            for job in jobs
            if job.receipt is not None
        }
        accepted: list[AnthropicBatchCreateReceiptV1] = []
        for create in creates:
            if create is None:
                break
            if create.receipt is None:
                return BoundBatchOutcome("partial")
            _project_retry_create(session, create)
            receipt = create.receipt
            accepted.append(receipt)
            receipts[receipt.instance_id] = _digest(receipt)
        wait_scope = CollectWaitScope(seal, receipts)
        if scheduled.scope is not None and scheduled.scope != wait_scope:
            raise IntegrityError(
                "Anthropic Batch accepted retry scope changed during wait"
            )
        scheduled.scope = wait_scope
        outcome = await session.wait_collect(spec, False)
        if outcome != "ok" or scheduled.interrupted:
            return BoundBatchOutcome(
                "partial" if outcome == "ok" else outcome,
                session.selection_pending,
                session.collection_budget_unfit,
            )
        if not all(
            require_previous(shard, receipt)
            for shard, receipt in zip(
                plan.shards[: len(accepted)], accepted, strict=True
            )
        ):
            return BoundBatchOutcome("partial")
        if len(accepted) == len(plan.shards):
            _inspect_retry_authorization(session, manifest, command, scratch, plan)
            session.budget.read_ready()
            return BoundBatchOutcome("ok")
        if scheduled.local_progress:
            scheduled.pending = True
            return BoundBatchOutcome("partial")

    result = await _dispatch_ordinary_retry(
        session,
        manifest,
        scope,
        command,
        account,
        scratch,
        spec,
        require_originals=require_originals,
        require_previous=require_previous,
        saved_plan=plan,
    )
    if session.budget.advances_retry_jobs:
        assert scheduled is not None
        if scheduled.scope is None:
            scheduled.scope = CollectWaitScope(
                seal,
                {
                    job.receipt.instance_id: _digest(job.receipt)
                    for job in jobs
                    if job.receipt is not None
                },
            )
        receipt = result.create_receipt
        if receipt is not None and receipt.instance_id not in scheduled.scope.receipts:
            scheduled.scope = CollectWaitScope(
                seal,
                {**scheduled.scope.receipts, receipt.instance_id: _digest(receipt)},
            )
            scheduled.pending = scheduled.local_progress = True
        return BoundBatchOutcome("partial")
    return result


async def _drive(
    session: AnthropicBatchSession,
    manifest: ExecutableRunManifestV14,
    *,
    action: str,
    spec: RunSpecification | None,
    limits: BatchSubmitLimitsV1 | None,
    original_only: bool,
) -> _Outcome:
    repository, run_id, seal = (
        session.repository,
        session.run_id,
        session.manifest_sha256,
    )
    budget = session.budget
    account = _account(repository, run_id)
    jobs = _read_jobs(repository, manifest, seal, account, session.adapter)
    if limits is not None:
        settings = manifest.generation.settings
        cap = settings.max_output_tokens if settings else None
        if (
            (
                limits.max_members is not None
                and manifest.batch_member_count > limits.max_members
            )
            or (
                limits.max_input_bytes is not None
                and sum(job.shard.input.byte_length for job in jobs)
                > limits.max_input_bytes
            )
            or (
                limits.max_output_tokens is not None
                and (cap is None or cap > limits.max_output_tokens)
            )
        ):
            raise LifecycleError(
                "validation",
                "Anthropic Messages Batch exceeds its run submission limits",
            )
    if spec is not None:
        session.open_sources(spec, False)

    scheduled = budget.scheduled
    advances = budget.advances_original_waves
    stopped = _study_stopped(repository, run_id)
    initial = action == "submit" or advances
    candidate = next((job for job in jobs if job.receipt is None), None)
    sending = (
        (initial or action == "resume")
        and not stopped
        and candidate is not None
        and candidate.intent is None
    )
    if action == "submit" and candidate is not jobs[0]:
        sending = False
    if account is None and not (initial and sending):
        return "partial"
    accepted = [job for job in jobs if job.receipt is not None]
    if not accepted and not sending:
        return "partial"

    settling = action in ("wait", "resume", "collect")
    verified_releases: list[ReleasedJob] = []
    if settling:
        releases = _verify_released_prefix(session, jobs)
        if releases is None:
            return "release_unverified"
        verified_releases = releases

    adapter, nonce, key_mac = _authenticate_wave(session, manifest, jobs[0], account)
    session.use_adapter(adapter)
    if account is None:
        require_wave_run_open(repository, run_id, seal)
        account = WaveAccount(
            owner_token=session.token,
            nonce=nonce,
            key_mac=key_mac,
            store_sha256=_direct_store_identity(repository),
        )
        session.write_fact("cursor", _ACCOUNT, account)

    for job in accepted:
        assert job.intent is not None and job.receipt is not None
        adapter._screen_control_evidence(canonical_bytes(job.intent))
        adapter.decode_receipt(canonical_bytes(job.receipt), job.intent)
        if not job.projected:
            budget.reconcile_step()
            session.accept_receipt(job.intent, job.receipt)

    plan = None if original_only else _ordinary_retry_plan(repository, manifest)
    if plan is not None and action != "submit":
        creates = _read_retry_creates(
            repository, plan, account, jobs[0].scope, adapter, seal
        )
        first = creates[0]
        if first is None or first.receipt is None:
            return "partial"
        for create in creates:
            if create is not None:
                _project_retry_create(session, create)

    outcome: _Outcome = "ok"
    if action == "poll":
        await session.poll()
    elif action == "collect":
        await session.collect_ready(spec, False)
    elif action in ("wait", "resume"):
        outcome = await session.wait_collect(spec, False)
    if outcome != "ok":
        return outcome
    if sending and candidate is not None:
        if scheduled is not None and scheduled.local_progress:
            scheduled.pending = True
            return "partial"
        previous_index = candidate.shard.ordinal - 1
        if previous_index > len(verified_releases):
            return "release_unverified"
        previous_release = (
            verified_releases[previous_index]
            if 0 <= previous_index < len(verified_releases)
            else None
        )
        if advances and previous_index >= 0 and previous_release is None:
            previous_release = _release(session, jobs[previous_index])
            if previous_release is None:
                return "release_unverified"
        receipt = await _dispatch(
            session,
            jobs,
            candidate,
            account,
            spec,
            previous_release=previous_release,
        )
        if receipt is not None and scheduled is not None:
            scope = scheduled.scope
            assert scope is not None
            scheduled.scope = CollectWaitScope(
                seal, {**scope.receipts, receipt.instance_id: _digest(receipt)}
            )
            scheduled.local_progress = scheduled.pending = True
        return "partial"
    if (
        candidate is not None
        or detail(repository, run_id, manifest.batch_shard_count).recovery_required
    ):
        return "partial"
    if settling and (
        len(verified_releases) != len(jobs) - 1 or _release(session, jobs[-1]) is None
    ):
        return "release_unverified"
    return "ok"


def _finish_original_anthropic_pass(
    identifier: str, root: Path, budget: InvocationBudget, result: BoundBatchOutcome
) -> BatchRunStatusV1:
    from judgmentllm.execution.batch_exports import (
        BatchAuditReportV3,
        export_batch_audit,
    )
    from judgmentllm.native_batch import (
        _MIN_COLLECT_PASS_INTERVAL,
        _anthropic_control_status,
        _batch_verification_scratch,
        _batch_wait_pending,
    )

    status = _anthropic_control_status(
        identifier, root, budget, result, under_ownership=True
    )
    scheduled = budget.scheduled
    assert status.original_jobs is not None and status.collection is not None
    # Wave proof can verify a retained create receipt before its submission is
    # projected. The V3 jobs companion reads acceptance from that projection.
    verified_acceptances = (
        status.anthropic_capacity.accepted_original_jobs
        if status.anthropic_capacity is not None
        else sum(job.acceptance is not None for job in status.original_jobs)
    )
    if verified_acceptances > status.batch.accepted_jobs:
        if scheduled is not None:
            scheduled.interrupted = True
        codes = {*status.collection.codes, "original_wave_create_recovery_required"}
        return status.model_copy(
            update={
                "outcome": "error" if status.outcome == "error" else "partial",
                "collection": status.collection.model_copy(
                    update={"codes": tuple(sorted(codes))}
                ),
            }
        )
    if scheduled is not None and _batch_wait_pending(status, scheduled):
        interval = max(_MIN_COLLECT_PASS_INTERVAL, budget.options.poll_interval_seconds)
        next_poll = asyncio.get_running_loop().time()
        if not scheduled.local_progress:
            next_poll += interval
        if next_poll < scheduled.deadline:
            scheduled.original_next_poll_at = next_poll
            return status
    if not status.batch.accepted_jobs or status.outcome == "error":
        return status

    audit = export_batch_audit(
        identifier, root, scratch_directory=_batch_verification_scratch(root)
    )
    if (
        not isinstance(audit, BatchAuditReportV3)
        or audit.manifest.cut.source_manifest_sha256 != status.source_manifest_sha256
    ):
        raise IntegrityError("Original-only Batch audit differs from the owned pass")
    return status.model_copy(
        update={
            "original_audit": BatchOriginalAuditV1(
                bundle_id=audit.manifest.bundle_id,
                audit_manifest_sha256=bytes_digest(canonical_bytes(audit.manifest)),
            )
        }
    )


async def control_original_waves(
    action: str,
    run_id: str,
    root: Path,
    manifest: ExecutableRunManifestV14,
    budget: InvocationBudget,
    *,
    spec: RunSpecification | None,
    limits: BatchSubmitLimitsV1 | None,
    fault: Fault | None,
    unsupported: bool,
    retry: RetryCommand | None = None,
    retry_scratch: Path | None = None,
    original_only: bool = False,
) -> BoundBatchOutcome:
    if unsupported or action == "cancel" or limits is not None and action != "submit":
        raise LifecycleError(
            "unsupported_capability",
            "Anthropic original waves require ordinary controls and the sealed route",
        )
    partition = manifest.ordinary_partition
    assert partition is not None
    if partition.original_job_limit != 1:
        raise LifecycleError(
            "unsupported_capability",
            "Parallel original Anthropic Batch requires its managed store.",
        )
    options = budget.options
    source_bytes = partition.max_result_source_bytes
    max_steps, max_rows = 1024, 128
    if source_bytes is not None:
        # Budget both the transport read and collector step, including
        # fragmentation and replay of the saved prefix. The transport still
        # enforces the sealed source byte ceiling independently.
        source_blocks = (source_bytes + CHUNK_BYTES - 1) // CHUNK_BYTES
        max_steps = 128 + 64 * source_blocks
        if partition.envelope_version == 2:
            max_steps = max(
                max_steps, 128 + budget.payload_steps(partition.max_input_bytes)
            )
        max_rows = max(max_rows, partition.max_requests + 1)
        defaults = {
            name: value
            for name, value in (
                ("max_io_steps", max_steps),
                ("max_result_rows", max_rows),
            )
            if name not in options.model_fields_set
        }
        options = budget.options = options.model_copy(update=defaults)
    if (
        (
            partition.envelope_version == 1
            and (options.deadline_seconds > 30 or options.max_polls > 30)
        )
        or options.max_io_steps > max_steps
        or options.max_result_rows > max_rows
    ):
        raise LifecycleError(
            "validation",
            "Anthropic original Batch control exceeds its invocation bounds",
        )
    scope = ordinary_batch_scope(manifest)
    if scope is None:
        raise IntegrityError("Anthropic original Batch scope differs from its seal")

    def admit_original_only(repository: Repository) -> None:
        if _ordinary_retry_plan(repository, manifest) is not None:
            raise LifecycleError(
                "validation",
                "Original-only Anthropic Batch operation refused: a retry is registered",
            )

    adapter = AnthropicBatchAdapter(manifest.batch_context)
    session = AnthropicBatchSession(
        run_id,
        root,
        adapter,
        budget,
        fault,
        _ordinary_scope=scope,
        original_waves=True,
        admit=admit_original_only if original_only else None,
    )
    with session:
        if session.manifest != manifest:
            raise IntegrityError(
                "Anthropic original Batch seal changed under ownership"
            )
        retry_result = None
        try:
            if action == "stop":
                session.stop(remote=False)
                return BoundBatchOutcome("ok")
            if action == "retry":
                assert retry is not None and retry_scratch is not None
                retry_result = await _retry(
                    session, manifest, retry, retry_scratch, spec, scope
                )
                if not budget.advances_retry_jobs:
                    return retry_result
                outcome = retry_result.outcome
                if outcome == "ok":
                    session.finish()
            else:
                if original_only:
                    budget.read_ready()
                outcome = await _drive(
                    session,
                    manifest,
                    action=action,
                    spec=spec,
                    limits=limits,
                    original_only=original_only,
                )
                if outcome == "ok" and action in ("wait", "resume", "collect"):
                    session.finish()
        except asyncio.CancelledError as error:
            budget.latch_wait_cancellation(error)
            raise
        except (BatchEvidenceWithheld, BudgetExhausted, TimeoutError, OSError):
            if budget.external_cancelled():
                raise asyncio.CancelledError from None
            if budget.scheduled is not None:
                budget.scheduled.interrupted = True
            outcome = "partial"
        finally:
            await _close_fixture_adapter(session)
        if budget.advances_retry_jobs:
            assert outcome != "release_unverified"
            result = BoundBatchOutcome(
                outcome, session.selection_pending, session.collection_budget_unfit
            )
            try:
                receipts = retry_create_receipts(
                    session.repository,
                    manifest,
                    session.manifest_sha256,
                    projected_only=True,
                )
            except BatchEvidenceWithheld:
                return replace(result, outcome="partial")
            return replace(result, create_receipt=receipts[-1] if receipts else None)
        collection_codes: tuple[str, ...] = ()
        if outcome == "release_unverified":
            outcome = "partial"
            if budget.advances_original_waves:
                collection_codes = ("original_wave_release_unverified",)
        result = BoundBatchOutcome(
            outcome,
            session.selection_pending,
            session.collection_budget_unfit,
            collection_codes=collection_codes,
        )
        if original_only:
            status = _finish_original_anthropic_pass(run_id, root, budget, result)
            return replace(result, owned_status=status)
        return result
