"""Owned replay of whole, verified-expired Responses Batch members."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import Field, TypeAdapter

from judgmentllm.batch_models import (
    OPENAI_ORDINARY_RESULT_RECORD_BYTES,
    OPENAI_ORDINARY_RETRY_MAX_INPUT_BYTES,
    OPENAI_ORDINARY_RETRY_MAX_REQUESTS,
    BatchLimitsV1,
    BatchMemberReceiptV1,
    BatchMemberV1,
    BatchOperationIntentV1,
    BatchOperationReceiptV1,
    BatchRunStatusV1,
    BatchShardV1,
    OpenAIBatchShardV1,
    padded_input_tokens,
)
from judgmentllm.evidence._base import EvidenceModel
from judgmentllm.execution._openai_batch_admission import _require_single_fact
from judgmentllm.execution._openai_batch_wave import _untouched
from judgmentllm.execution.openai_batch_retry import (
    OpenAIBatchRetryRequest,
    OpenAIBatchRetrySelection,
    _has_stop_command,
    _select,
    read_retry_cut,
    verify_registered_expirations,
)
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.models import ID
from judgmentllm.openai_batch_transport import row_framing
from judgmentllm.persistence.artifacts import ArtifactStore, open_regular_file
from judgmentllm.persistence.authority_repository import AuthorityRepository
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import (
    SHA256,
    ArtifactIdentity,
    AttemptRecord,
    IntegrityError,
    NotFoundError,
    RetryAuthorization,
    utc_now,
)
from judgmentllm.persistence.native_batch import (
    BATCH_METADATA_MAX_BYTES,
    latest,
    put,
    read_reference,
    read_registered_metadata,
    register,
)
from judgmentllm.planning import stable_id
from judgmentllm.preparation.batch import (
    encode_row,
    frame_shard,
    reconstruct,
    starts_shard,
)
from judgmentllm.preparation.freezing import FileGenerationWitnesses

if TYPE_CHECKING:
    from judgmentllm.config import RunSpecification
    from judgmentllm.execution.native_batch import InvocationBudget
    from judgmentllm.execution.openai_batch import OpenAIBatchSession
    from judgmentllm.persistence.repository import Repository
    from judgmentllm.preparation.manifest import ExecutableRunManifestV13
    from judgmentllm.preparation.session import PreparedRun
    from judgmentllm.providers.openai_batch import OpenAIBatchAdapter

# pyright: reportPrivateUsage=false


class OpenAIBatchRetryCommand(EvidenceModel):
    retry_id: ID
    bundle_id: SHA256
    request_uids: tuple[ID, ...] | None
    automatic: bool = Field(default=False, exclude_if=lambda value: not value)
    concurrent_partitions: bool = Field(
        default=False, exclude_if=lambda value: not value
    )


class OpenAIBatchRetryStatusV1(BatchRunStatusV1):
    retry_id: ID
    bundle_id: SHA256
    audit_manifest_sha256: SHA256
    retry_shard_id: ID
    retry_shard_ids: tuple[ID, ...] = Field(
        default=(), exclude_if=lambda value: not value
    )
    eligible_requests: int
    selected_requests: int
    retried_requests: int
    successful_requests: int
    remaining_failed_requests: int


class RetrySelectionPlan(EvidenceModel):
    run_id: ID
    command: OpenAIBatchRetryCommand
    source_manifest_sha256: SHA256
    audit_manifest_sha256: SHA256
    eligible_requests: int = Field(gt=0)

    @property
    def retry_id(self) -> str:
        return self.command.retry_id


class RetryJob(EvidenceModel):
    request_uids: tuple[ID, ...] = Field(min_length=1)
    eligibility_sha256: SHA256
    shard: OpenAIBatchShardV1


class RetryPlan(RetrySelectionPlan, RetryJob):
    record_type: Literal["openai_batch_retry_v1"] = "openai_batch_retry_v1"


class RetryWavePlan(RetrySelectionPlan):
    record_type: Literal["openai_batch_retry_waves_v1"] = "openai_batch_retry_waves_v1"
    jobs: tuple[RetryJob, ...] = Field(min_length=2)


class RetrySelectionPage(EvidenceModel):
    record_type: Literal["openai_batch_retry_selection_page_v2"] = (
        "openai_batch_retry_selection_page_v2"
    )
    run_id: ID
    retry_id: ID
    shard_index: int = Field(ge=0)
    page_index: int = Field(ge=0)
    candidates: tuple[OpenAIBatchRetryRequest, ...] = Field(min_length=1)


class RetrySelectionPageIdentity(EvidenceModel):
    sha256: SHA256
    count: int = Field(gt=0)


class RetryJobSelection(EvidenceModel):
    pages: tuple[RetrySelectionPageIdentity, ...] = Field(min_length=1)
    eligibility_sha256: SHA256

    @property
    def count(self) -> int:
        return sum(page.count for page in self.pages)


class RetryPreparedPage(EvidenceModel):
    record_type: Literal["openai_batch_retry_prepared_page_v2"] = (
        "openai_batch_retry_prepared_page_v2"
    )
    selection_sha256: SHA256
    members: tuple[BatchMemberV1, ...] = Field(min_length=1)


class RetryPreparation(EvidenceModel):
    record_type: Literal["openai_batch_retry_preparation_v2"] = (
        "openai_batch_retry_preparation_v2"
    )
    run_id: ID
    retry_id: ID
    bundle_id: SHA256
    source_manifest_sha256: SHA256
    audit_manifest_sha256: SHA256
    explicit_selection_sha256: SHA256 | None
    automatic: bool = Field(default=False, exclude_if=lambda value: not value)
    concurrent_partitions: bool = Field(
        default=False, exclude_if=lambda value: not value
    )
    eligible_requests: int = Field(gt=0)
    first_ordinal: int = Field(ge=0)
    first_position: int = Field(ge=0)
    selections: tuple[RetryJobSelection, ...] = Field(min_length=1)


@dataclass(frozen=True)
class RegisteredRetryPreparation:
    preparation: RetryPreparation
    jobs: tuple[RetryPlan, ...]

    @property
    def retry_id(self) -> str:
        return self.preparation.retry_id

    @property
    def command(self) -> OpenAIBatchRetryCommand:
        return OpenAIBatchRetryCommand(
            retry_id=self.retry_id,
            bundle_id=self.preparation.bundle_id,
            request_uids=None,
            automatic=self.preparation.automatic,
            concurrent_partitions=self.preparation.concurrent_partitions,
        )

    @property
    def audit_manifest_sha256(self) -> str:
        return self.preparation.audit_manifest_sha256

    @property
    def complete(self) -> bool:
        return len(self.jobs) == len(self.preparation.selections)


RetryAuthorizationPlan = RetryPlan | RetryWavePlan | RegisteredRetryPreparation
_PLAN = TypeAdapter(RetryPlan | RetryWavePlan | RetryPreparation)


def _selection_digest(command: OpenAIBatchRetryCommand) -> str | None:
    if command.request_uids is None:
        return None
    return semantic_digest(
        "openai-batch-retry-explicit-selection-v2", list(command.request_uids)
    )


def matches_retry_command(
    plan: RetryAuthorizationPlan, command: OpenAIBatchRetryCommand
) -> bool:
    if isinstance(plan, RegisteredRetryPreparation):
        return (
            command.retry_id,
            command.bundle_id,
            _selection_digest(command),
            command.automatic,
            command.concurrent_partitions,
        ) == (
            plan.retry_id,
            plan.preparation.bundle_id,
            plan.preparation.explicit_selection_sha256,
            plan.preparation.automatic,
            plan.preparation.concurrent_partitions,
        )
    return plan.command == command


def retry_jobs(plan: RetryAuthorizationPlan) -> tuple[RetryPlan, ...]:
    if isinstance(plan, RetryPlan):
        return (plan,)
    if isinstance(plan, RegisteredRetryPreparation):
        return plan.jobs
    return tuple(
        RetryPlan(
            run_id=plan.run_id,
            command=plan.command,
            source_manifest_sha256=plan.source_manifest_sha256,
            audit_manifest_sha256=plan.audit_manifest_sha256,
            eligible_requests=plan.eligible_requests,
            request_uids=job.request_uids,
            eligibility_sha256=job.eligibility_sha256,
            shard=job.shard,
        )
        for job in plan.jobs
    )


def _retry_shard_id(run_id: str, retry_id: str, index: int) -> str:
    parts = (run_id, retry_id, index) if index else (run_id, retry_id)
    return stable_id("native-batch-retry-shard", *parts)


def retry_shard_ids(plan: RetryAuthorizationPlan) -> tuple[str, ...]:
    if isinstance(plan, RegisteredRetryPreparation):
        preparation = plan.preparation
        return tuple(
            _retry_shard_id(preparation.run_id, plan.retry_id, index)
            for index in range(len(preparation.selections))
        )
    return tuple(job.shard.shard_id for job in retry_jobs(plan))


def read_plan(
    repository: Repository,
    run_id: str,
    retry_id: str,
    *,
    shard: BatchShardV1 | None = None,
) -> RetryAuthorizationPlan | None:
    row = repository.connection.execute(
        "SELECT selector_sha256,allow_completed FROM retry_operations "
        "WHERE run_id=? AND operation_id=?",
        (run_id, retry_id),
    ).fetchone()
    if row is None:
        return None
    raw = read_registered_metadata(repository, run_id, row["selector_sha256"])
    plan = _PLAN.validate_json(raw)
    if row["allow_completed"] or canonical_bytes(plan) != raw:
        raise IntegrityError("OpenAI Batch retry authorization differs from its plan")
    if isinstance(plan, RetryPreparation):
        if (plan.run_id, plan.retry_id) != (run_id, retry_id) or (
            sum(selection.count for selection in plan.selections)
            > plan.eligible_requests
        ):
            raise IntegrityError(
                "OpenAI Batch retry preparation differs from its authorization"
            )
        return _read_registration(repository, plan, shard)
    jobs = retry_jobs(plan)
    first = jobs[0]
    requests = {uid for job in jobs for uid in job.request_uids}
    if (
        len(requests) != sum(job.shard.member_count for job in jobs)
        or len(requests) > first.eligible_requests
        or any(
            (job.run_id, job.retry_id, job.shard.run_id) != (run_id, retry_id, run_id)
            or job.shard.shard_id != _retry_shard_id(run_id, retry_id, index)
            or job.shard.ordinal != first.shard.ordinal + index
            or len(job.request_uids) != job.shard.member_count
            for index, job in enumerate(jobs)
        )
        or (
            first.command.request_uids is not None
            and requests != set(first.command.request_uids)
        )
    ):
        raise IntegrityError("OpenAI Batch retry authorization differs from its plan")
    return plan


def _read_selection_page(
    repository: Repository, preparation: RetryPreparation, index: int, page_index: int
) -> RetrySelectionPage:
    expected = preparation.selections[index].pages[page_index]
    raw = read_registered_metadata(repository, preparation.run_id, expected.sha256)
    page = RetrySelectionPage.model_validate_json(raw)
    if canonical_bytes(page) != raw or (
        page.run_id,
        page.retry_id,
        page.shard_index,
        page.page_index,
        len(page.candidates),
    ) != (preparation.run_id, preparation.retry_id, index, page_index, expected.count):
        raise IntegrityError("OpenAI Batch retry selection page differs from its plan")
    return page


def _read_registration(
    repository: Repository, preparation: RetryPreparation, shard: BatchShardV1 | None
) -> RegisteredRetryPreparation:
    run_id, retry_id = preparation.run_id, preparation.retry_id
    jobs: list[RetryPlan] = []
    pending = False
    indexes = range(len(preparation.selections))
    if shard is not None:
        index = shard.ordinal - preparation.first_ordinal
        if index not in indexes:
            raise IntegrityError("OpenAI Batch retry shard is outside its selection")
        indexes = range(index, index + 1)
    registration = RegisteredRetryPreparation(preparation, ())
    for index in indexes:
        shard_id = _retry_shard_id(run_id, retry_id, index)
        row = repository.connection.execute(
            "SELECT record_json,receipt_sha256 FROM batch_preparations WHERE run_id=? AND shard_id=?",
            (run_id, shard_id),
        ).fetchone()
        if row is None:
            pending = True
            continue
        prepared = OpenAIBatchShardV1.model_validate_json(row["record_json"])
        selection = preparation.selections[index]
        if (
            pending
            or (
                prepared.run_id,
                prepared.shard_id,
                prepared.ordinal,
                prepared.member_count,
            )
            != (run_id, shard_id, preparation.first_ordinal + index, selection.count)
            or (
                canonical_bytes(prepared)
                != read_registered_metadata(repository, run_id, row["receipt_sha256"])
            )
            or (shard is not None and prepared != shard)
        ):
            raise IntegrityError(
                "OpenAI Batch retry registration differs from its selection"
            )
        jobs.append(
            RetryPlan(
                run_id=run_id,
                command=registration.command,
                source_manifest_sha256=preparation.source_manifest_sha256,
                audit_manifest_sha256=preparation.audit_manifest_sha256,
                eligible_requests=preparation.eligible_requests,
                request_uids=tuple(
                    candidate.request_uid
                    for page_index in range(len(selection.pages))
                    for candidate in _read_selection_page(
                        repository, preparation, index, page_index
                    ).candidates
                ),
                eligibility_sha256=selection.eligibility_sha256,
                shard=prepared,
            )
        )
    if shard is None and len(jobs) == len(preparation.selections):
        request_uids = tuple(sorted(uid for job in jobs for uid in job.request_uids))
        if (
            len(set(request_uids)) != len(request_uids)
            or (
                preparation.explicit_selection_sha256 is None
                and len(request_uids) != preparation.eligible_requests
            )
            or (
                preparation.explicit_selection_sha256 is not None
                and semantic_digest(
                    "openai-batch-retry-explicit-selection-v2", list(request_uids)
                )
                != preparation.explicit_selection_sha256
            )
        ):
            raise IntegrityError(
                "OpenAI Batch retry staged requests differ from its selection"
            )
    return RegisteredRetryPreparation(preparation, tuple(jobs))


def has_legacy_retry_authorization(
    repository: Repository,
    manifest: ExecutableRunManifestV13,
    shard: BatchShardV1,
    members: tuple[BatchMemberV1, ...],
) -> bool:
    """Recognize legacy preparation for reads without granting dispatch authority."""
    from judgmentllm.execution.retry import (
        DEFAULT_RETRY_POLICY,
        _authorization,
        _prior_outcomes,
    )

    if (
        not isinstance(shard, OpenAIBatchShardV1)
        or shard.member_count != 1
        or len(members) != 1
    ):
        return False
    run_id = manifest.run_id
    attempt = repository.get_attempt(run_id, members[0].attempt_id)
    operation_id = attempt.authorization_id
    if (
        attempt.attempt_number <= 1
        or attempt.request_uid != members[0].request_uid
        or operation_id is None
        or shard.shard_id != _retry_shard_id(run_id, operation_id, 0)
    ):
        return False
    row = repository.connection.execute(
        "SELECT r.selector_sha256,r.allow_completed FROM retry_operations r "
        "WHERE r.run_id=? AND r.operation_id=? AND NOT EXISTS ("
        "SELECT 1 FROM artifacts a WHERE a.run_id=r.run_id AND a.sha256=r.selector_sha256)",
        (run_id, operation_id),
    ).fetchone()
    if row is None:
        return False
    context = read_reference(
        repository,
        run_id,
        f"batch/retry-contexts/{bytes_digest(operation_id.encode('utf-8'))}.json",
        type(manifest.batch_context),
        bounded_reads=True,
    )
    if context != shard.context:
        return False

    tasks = repository.attempt_task_ids(run_id, attempt.attempt_id)
    prior = _prior_outcomes(
        repository, run_id, attempt.request_uid, tasks, attempt.attempt_number
    )
    legacy = _authorization(
        run_id,
        operation_id,
        attempt.request_uid,
        tasks,
        prior,
        bool(row["allow_completed"]),
        DEFAULT_RETRY_POLICY,
    )
    return legacy.selector_sha256 == row["selector_sha256"]


def verify_retry_members(
    repository: Repository,
    manifest: ExecutableRunManifestV13,
    shard: BatchShardV1,
    members: tuple[BatchMemberV1, ...],
) -> RetryPlan:
    run_id = manifest.run_id
    if not members:
        raise IntegrityError("OpenAI Batch retry lacks its attempts")
    leader = repository.get_attempt(run_id, members[0].attempt_id)
    authorization = read_plan(
        repository, run_id, leader.authorization_id or "", shard=shard
    )
    if authorization is None or (
        not isinstance(authorization, RetryPlan) and manifest.ordinary_partition is None
    ):
        raise IntegrityError("OpenAI Batch retry lacks its authorization")
    plan = next((job for job in retry_jobs(authorization) if job.shard == shard), None)
    if (
        plan is None
        or plan.source_manifest_sha256 != repository.get_run(run_id).manifest_sha256
        or plan.shard.context != manifest.batch_context
        or plan.request_uids != tuple(m.request_uid for m in members)
        or len(set(plan.request_uids)) != shard.member_count
        or shard.membership_sha256
        != semantic_digest("batch-shard-members-v1", [m.member_key for m in members])
        or not repository.connection.execute(
            "SELECT 1 FROM batches WHERE run_id=? AND batch_uid=? AND membership_sha256=?",
            (run_id, shard.shard_id, shard.membership_sha256),
        ).fetchone()
    ):
        raise IntegrityError("OpenAI Batch retry shard differs from its authorization")
    if not isinstance(authorization, RetryPlan):
        _verify_job_size(manifest, shard.input.byte_length, members)
    for member in members:
        attempt = repository.get_attempt(run_id, member.attempt_id)
        parent = repository.get_attempt_for_request(
            run_id, member.request_uid, attempt_number=1
        )
        request = repository.get_request(run_id, member.request_uid)
        tasks = repository.request_task_ids(run_id, member.request_uid)
        if (
            parent is None
            or (attempt.attempt_number, attempt.authorization_id, attempt.request_uid)
            != (2, plan.retry_id, request.request_uid)
            or attempt.attempt_id
            != stable_id("attempt", run_id, request.request_uid, 2)
            or repository.attempt_task_ids(run_id, attempt.attempt_id) != tasks
            or (
                attempt.prompt_sha256,
                attempt.payload_sha256,
                attempt.membership_sha256,
            )
            != (parent.prompt_sha256, parent.payload_sha256, parent.membership_sha256)
            or (member.prompt.sha256, member.payload.sha256, member.membership_sha256)
            != (
                attempt.prompt_sha256,
                attempt.payload_sha256,
                attempt.membership_sha256,
            )
            or member.dependency_sha256 != request.dependency_sha256
            or member.member_key
            != semantic_digest(
                "batch-member-key-v1", [run_id, member.request_uid, member.attempt_id]
            )
            or not repository.connection.execute(
                "SELECT 1 FROM batch_member_receipts WHERE run_id=? AND attempt_id=? AND receipt_sha256=?",
                (run_id, parent.attempt_id, member.parent_receipt_sha256),
            ).fetchone()
        ):
            raise IntegrityError(
                "OpenAI Batch retry member differs from its original attempt"
            )
    return plan


def _retry_limits(manifest: ExecutableRunManifestV13) -> BatchLimitsV1:
    limits = manifest.batch_context.limits
    partition = manifest.ordinary_partition
    if partition is None:
        return limits
    if partition.envelope_version >= 3:
        return limits.model_copy(
            update={
                "max_members": partition.max_requests,
                "max_input_bytes": partition.max_input_bytes,
            }
        )
    return limits.model_copy(
        update={
            "max_members": min(
                limits.max_members,
                partition.max_requests,
                OPENAI_ORDINARY_RETRY_MAX_REQUESTS,
            ),
            "max_input_bytes": min(
                limits.max_input_bytes,
                partition.max_input_bytes,
                OPENAI_ORDINARY_RETRY_MAX_INPUT_BYTES,
            ),
        }
    )


def _verify_job_size(
    manifest: ExecutableRunManifestV13,
    byte_length: int,
    members: tuple[BatchMemberV1, ...],
) -> None:
    limits = _retry_limits(manifest)
    partition = manifest.ordinary_partition
    queue = partition.queue_budget if partition is not None else None
    if (
        byte_length != sum(member.row_bytes for member in members)
        or byte_length > limits.max_input_bytes
        or len(members) > limits.max_members
        or (
            queue is not None
            and sum(padded_input_tokens(member.row_bytes) for member in members) > queue
        )
    ):
        raise IntegrityError("OpenAI Batch retry exceeds the saved job limits")


@dataclass(frozen=True)
class ManagedRetryPreparation:
    repository: AuthorityRepository
    run_id: str
    token: str
    manifest: ExecutableRunManifestV13
    prepared: PreparedRun
    adapter: OpenAIBatchAdapter
    budget: InvocationBudget
    checkpoint: Callable[[str, str], None]


if TYPE_CHECKING:
    RetryPreparationSession = OpenAIBatchSession | ManagedRetryPreparation


def prepare_managed_retry(
    session: ManagedRetryPreparation,
    command: OpenAIBatchRetryCommand,
    selection: OpenAIBatchRetrySelection,
    candidates: tuple[OpenAIBatchRetryRequest, ...],
    prior: RetryAuthorizationPlan | None,
) -> RetryAuthorizationPlan:
    plan = prior
    if plan is None:
        partition = session.manifest.ordinary_partition
        if partition is None or partition.envelope_version < 3:
            return _prepare(session, command, selection, candidates)
        plan = _begin_registration(session, command, selection, candidates)
    if isinstance(plan, RegisteredRetryPreparation) and not plan.complete:
        return _continue_registration(session, plan)
    return plan


def _original_member(
    session: RetryPreparationSession, candidate: OpenAIBatchRetryRequest
) -> BatchMemberV1:
    repository, run_id = session.repository, session.run_id
    indexed = repository.connection.execute(
        "SELECT receipt_sha256,record_json FROM batch_prepared_members "
        "WHERE run_id=? AND member_key=?",
        (run_id, candidate.member_key),
    ).fetchone()
    if indexed is None:
        raise IntegrityError("OpenAI Batch retry lacks its original preparation")
    raw = read_registered_metadata(repository, run_id, indexed["receipt_sha256"])
    original = BatchMemberV1.model_validate_json(indexed["record_json"])
    if canonical_bytes(original) != raw or (
        original.run_id,
        original.shard_id,
        original.request_uid,
        original.attempt_id,
        original.member_key,
        original.parent_receipt_sha256,
    ) != (
        run_id,
        candidate.shard_id,
        candidate.request_uid,
        candidate.original_attempt_id,
        candidate.member_key,
        None,
    ):
        raise IntegrityError("OpenAI Batch retry preparation differs from its receipt")
    return original


def _partition_retry_inputs(
    session: RetryPreparationSession,
    candidates: tuple[OpenAIBatchRetryRequest, ...],
) -> Iterator[list[tuple[OpenAIBatchRetryRequest, BatchMemberV1]]]:
    """Use sealed row lengths to pack contiguous jobs before rebuilding bodies."""
    context = session.manifest.batch_context
    partition = session.manifest.ordinary_partition
    limits = _retry_limits(session.manifest)
    queue = partition.queue_budget if partition is not None else None
    originals: list[tuple[OpenAIBatchRetryRequest, BatchMemberV1]] = []
    input_bytes = estimated_tokens = 0
    for candidate in candidates:
        session.budget.remaining()
        original = _original_member(session, candidate)

        # Both custom IDs are SHA-256 hex strings, so swapping them preserves
        # the exact UTF-8 JSONL framing length, including its newline.
        prefix, suffix = row_framing(original.member_key, context.endpoint)
        row_bytes = len(prefix) + original.payload.byte_length + len(suffix)
        if row_bytes != original.row_bytes:
            raise IntegrityError("OpenAI Batch retry row differs from its sealed size")
        demand = padded_input_tokens(row_bytes) if queue is not None else 0
        if row_bytes > limits.max_input_bytes or (queue is not None and demand > queue):
            raise LifecycleError(
                "unsupported_capability",
                "One selected request exceeds the sealed OpenAI Batch retry job limits",
            )
        if starts_shard(limits, len(originals), input_bytes, row_bytes) or (
            queue is not None and estimated_tokens + demand > queue
        ):
            if partition is None:
                raise IntegrityError("OpenAI Batch retry exceeds the saved job limits")
            yield originals
            originals = []
            input_bytes = estimated_tokens = 0
        input_bytes += row_bytes
        estimated_tokens += demand
        originals.append((candidate, original))
    if originals:
        yield originals


def _retry_rows(
    session: RetryPreparationSession,
    command: OpenAIBatchRetryCommand,
    originals: list[tuple[OpenAIBatchRetryRequest, BatchMemberV1]],
    shard_id: str,
    position: int,
    members: list[tuple[AttemptRecord, BatchMemberV1, tuple[str, ...]]],
) -> Iterator[bytes]:
    prepared = session.prepared
    assert prepared is not None
    repository, run_id = session.repository, session.run_id
    for candidate, original in originals:
        session.budget.remaining()
        parent = read_reference(
            repository,
            run_id,
            f"batch/members/{candidate.member_key}.json",
            BatchMemberReceiptV1,
            registered=True,
        )
        if parent is None or (
            parent.identity.attempt_id,
            parent.identity.request_uid,
        ) != (
            original.attempt_id,
            original.request_uid,
        ):
            raise IntegrityError("OpenAI Batch retry lacks its original member receipt")
        _, wire = reconstruct(prepared, session.adapter, original)
        attempt_id = stable_id("attempt", run_id, candidate.request_uid, 2)
        attempt = AttemptRecord(
            run_id=run_id,
            attempt_id=attempt_id,
            request_uid=candidate.request_uid,
            attempt_number=2,
            authorization_id=command.retry_id,
            prompt_sha256=original.prompt.sha256,
            payload_sha256=original.payload.sha256,
            membership_sha256=original.membership_sha256,
        )
        key = semantic_digest(
            "batch-member-key-v1", [run_id, candidate.request_uid, attempt_id]
        )
        row = encode_row(key, wire)
        if len(row) != original.row_bytes:
            raise IntegrityError("OpenAI Batch retry row differs from its sealed size")
        member = original.model_copy(
            update={
                "shard_id": shard_id,
                "member_key": key,
                "attempt_id": attempt_id,
                "position": position + len(members),
                "row_sha256": bytes_digest(row),
                "row_bytes": len(row),
                "parent_receipt_sha256": bytes_digest(canonical_bytes(parent)),
            }
        )
        members.append((attempt, member, candidate.task_ids))
        yield row


def _prepare_job(
    session: RetryPreparationSession,
    command: OpenAIBatchRetryCommand,
    selection: OpenAIBatchRetrySelection,
    eligible_requests: int,
    originals: list[tuple[OpenAIBatchRetryRequest, BatchMemberV1]],
    shard_id: str,
    ordinal: int,
    position: int,
) -> tuple[RetryPlan, list[tuple[AttemptRecord, BatchMemberV1, tuple[str, ...]]]]:
    prepared = session.prepared
    assert prepared is not None
    run_id = session.run_id
    members: list[tuple[AttemptRecord, BatchMemberV1, tuple[str, ...]]] = []
    rows = _retry_rows(session, command, originals, shard_id, position, members)
    context = session.manifest.batch_context
    if isinstance(session, ManagedRetryPreparation):
        size = sum(original.row_bytes for _, original in originals)
        _verify_job_size(
            session.manifest, size, tuple(original for _, original in originals)
        )
        media = "application/x-ndjson"
        if session.manifest.capture == "full":
            source = session.repository.stage_batch_retry_content(
                run_id, rows, media, size, owner_token=session.token
            )
        else:
            digest = sha256()
            for row in rows:
                digest.update(row)
            source = ArtifactStore.hash_only(digest.hexdigest(), size, media)
    else:
        body, media = frame_shard(context, rows)
        _verify_job_size(
            session.manifest, len(body), tuple(original for _, original in originals)
        )
        source = (
            prepared.store.put(body, media)
            if session.manifest.capture == "full"
            else prepared.store.hash_only(bytes_digest(body), len(body), media)
        )
    shard = OpenAIBatchShardV1(
        run_id=run_id,
        shard_id=shard_id,
        ordinal=ordinal,
        context=context,
        member_count=len(members),
        membership_sha256=semantic_digest(
            "batch-shard-members-v1", [m.member_key for _, m, _ in members]
        ),
        input=source,
    )
    candidates = [candidate for candidate, _ in originals]
    plan = RetryPlan(
        run_id=run_id,
        command=command,
        shard=shard,
        source_manifest_sha256=selection.source_manifest_sha256,
        audit_manifest_sha256=selection.audit_manifest_sha256,
        request_uids=tuple(c.request_uid for c in candidates),
        eligibility_sha256=bytes_digest(canonical_bytes(list(candidates))),
        eligible_requests=eligible_requests,
    )
    return plan, members


def _prepare(
    session: RetryPreparationSession,
    command: OpenAIBatchRetryCommand,
    selection: OpenAIBatchRetrySelection,
    candidates: tuple[OpenAIBatchRetryRequest, ...],
) -> RetryAuthorizationPlan:
    repository, run_id = session.repository, session.run_id
    ordinal, position = repository.connection.execute(
        "SELECT (SELECT coalesce(max(ordinal),-1)+1 FROM batch_preparations WHERE run_id=?), "
        "(SELECT coalesce(max(position),-1)+1 FROM batch_prepared_members WHERE run_id=?)",
        (run_id, run_id),
    ).fetchone()
    jobs: list[
        tuple[
            RetryPlan,
            ArtifactIdentity,
            list[
                tuple[AttemptRecord, BatchMemberV1, tuple[str, ...], ArtifactIdentity]
            ],
        ]
    ] = []
    eligible_requests = len(selection.candidates)
    for index, originals in enumerate(_partition_retry_inputs(session, candidates)):
        job, members = _prepare_job(
            session,
            command,
            selection,
            eligible_requests,
            originals,
            _retry_shard_id(run_id, command.retry_id, index),
            ordinal + index,
            position,
        )
        position += len(members)
        jobs.append(
            (
                job,
                put(repository, run_id, job.shard),
                [
                    (attempt, member, tasks, put(repository, run_id, member))
                    for attempt, member, tasks in members
                ],
            )
        )
    first = jobs[0][0]
    plan: RetryAuthorizationPlan = first
    if len(jobs) > 1:
        plan = RetryWavePlan(
            run_id=run_id,
            command=command,
            source_manifest_sha256=first.source_manifest_sha256,
            audit_manifest_sha256=first.audit_manifest_sha256,
            eligible_requests=first.eligible_requests,
            jobs=tuple(
                RetryJob(
                    request_uids=job.request_uids,
                    eligibility_sha256=job.eligibility_sha256,
                    shard=job.shard,
                )
                for job, _, _ in jobs
            ),
        )
    if len(canonical_bytes(plan)) > BATCH_METADATA_MAX_BYTES:
        raise LifecycleError(
            "validation", "OpenAI Batch retry plan exceeds its metadata bound"
        )
    plan_artifact = put(repository, run_id, plan)
    with repository.execution_transaction(run_id, session.token):
        if _has_stop_command(repository, run_id):
            raise LifecycleError("validation", "OpenAI Batch retry is stopped")
        register(repository, run_id, plan_artifact)
        repository.authorize_retry(
            RetryAuthorization(
                run_id=run_id,
                operation_id=command.retry_id,
                allow_completed=False,
                selector_sha256=plan_artifact.sha256,
            )
        )
        for job, shard_artifact, members in jobs:
            session.budget.remaining()
            _project_prepared_job(session, job, shard_artifact, members)
    session.checkpoint("after_openai_retry_attempts", command.retry_id)
    return plan


def _project_prepared_job(
    session: RetryPreparationSession,
    job: RetryPlan,
    shard_artifact: ArtifactIdentity,
    members: list[
        tuple[AttemptRecord, BatchMemberV1, tuple[str, ...], ArtifactIdentity]
    ],
) -> None:
    _project_retry_shard(session, job.shard, shard_artifact)
    for offset, (attempt, member, tasks, artifact) in enumerate(members):
        session.budget.remaining()
        register(session.repository, session.run_id, artifact)
        session.repository.create_attempt(attempt, tasks)
        _project_retry_member(session, member, artifact.sha256, offset)


def _project_retry_shard(
    session: RetryPreparationSession,
    shard: OpenAIBatchShardV1,
    artifact: ArtifactIdentity,
) -> None:
    repository, run_id = session.repository, session.run_id
    shard_id = shard.shard_id
    register(repository, run_id, shard.input)
    register(repository, run_id, artifact)
    repository.connection.execute(
        "INSERT INTO batches(run_id,batch_uid,state,provider,mode,membership_sha256,created_at) "
        "VALUES (?,?,'prepared','openai','batch_native',?,?)",
        (run_id, shard_id, shard.membership_sha256, utc_now()),
    )
    repository.connection.execute(
        "INSERT INTO batch_preparations VALUES (?,?,?,?,?)",
        (
            run_id,
            shard_id,
            shard.ordinal,
            artifact.sha256,
            canonical_bytes(shard).decode(),
        ),
    )


def _project_retry_member(
    session: RetryPreparationSession, member: BatchMemberV1, digest: str, offset: int
) -> None:
    repository, run_id = session.repository, session.run_id
    repository.connection.execute(
        "INSERT INTO batch_members VALUES (?,?,?,?)",
        (run_id, member.shard_id, member.attempt_id, offset),
    )
    repository.connection.execute(
        "INSERT INTO batch_prepared_members VALUES (?,?,?,?,?,?,?)",
        (
            run_id,
            member.shard_id,
            member.member_key,
            member.attempt_id,
            member.position,
            digest,
            canonical_bytes(member).decode(),
        ),
    )


def _candidate_pages(
    candidates: Iterator[OpenAIBatchRetryRequest],
) -> Iterator[tuple[OpenAIBatchRetryRequest, ...]]:
    page: list[OpenAIBatchRetryRequest] = []
    page_bytes = 0
    for candidate in candidates:
        size = len(canonical_bytes(candidate)) + 1
        if size > BATCH_METADATA_MAX_BYTES // 2:
            raise IntegrityError(
                "OpenAI Batch retry candidate exceeds its metadata bound"
            )
        if len(page) == 256 or page_bytes + size > BATCH_METADATA_MAX_BYTES // 2:
            yield tuple(page)
            page, page_bytes = [], 0
        page.append(candidate)
        page_bytes += size
    if page:
        yield tuple(page)


def _begin_registration(
    session: RetryPreparationSession,
    command: OpenAIBatchRetryCommand,
    selection: OpenAIBatchRetrySelection,
    candidates: tuple[OpenAIBatchRetryRequest, ...],
) -> RegisteredRetryPreparation:
    repository, run_id = session.repository, session.run_id
    prior = repository.connection.execute(
        "SELECT operation_id FROM retry_operations WHERE run_id=? ORDER BY rowid DESC LIMIT 1",
        (run_id,),
    ).fetchone()
    if prior is not None:
        previous = read_plan(repository, run_id, prior["operation_id"])
        if isinstance(previous, RegisteredRetryPreparation) and not previous.complete:
            raise LifecycleError(
                "validation",
                "Continue registering the existing OpenAI Batch retry first",
            )
    ordinal, position = repository.connection.execute(
        "SELECT (SELECT coalesce(max(ordinal),-1)+1 FROM batch_preparations WHERE run_id=?), "
        "(SELECT coalesce(max(position),-1)+1 FROM batch_prepared_members WHERE run_id=?)",
        (run_id, run_id),
    ).fetchone()
    selections: list[RetryJobSelection] = []
    page_artifacts: list[ArtifactIdentity] = []
    for index, job in enumerate(_partition_retry_inputs(session, candidates)):
        selected = [candidate for candidate, _ in job]
        references: list[RetrySelectionPageIdentity] = []
        for page_index, subset in enumerate(_candidate_pages(iter(selected))):
            page = RetrySelectionPage(
                run_id=run_id,
                retry_id=command.retry_id,
                shard_index=index,
                page_index=page_index,
                candidates=subset,
            )
            artifact = put(repository, run_id, page)
            page_artifacts.append(artifact)
            references.append(
                RetrySelectionPageIdentity(sha256=artifact.sha256, count=len(subset))
            )
        selections.append(
            RetryJobSelection(
                pages=tuple(references),
                eligibility_sha256=bytes_digest(canonical_bytes(selected)),
            )
        )
    preparation = RetryPreparation(
        run_id=run_id,
        retry_id=command.retry_id,
        bundle_id=command.bundle_id,
        source_manifest_sha256=selection.source_manifest_sha256,
        audit_manifest_sha256=selection.audit_manifest_sha256,
        explicit_selection_sha256=_selection_digest(command),
        automatic=command.automatic,
        concurrent_partitions=command.concurrent_partitions,
        eligible_requests=len(selection.candidates),
        first_ordinal=ordinal,
        first_position=position,
        selections=tuple(selections),
    )
    artifact = put(repository, run_id, preparation)
    if artifact.byte_length > BATCH_METADATA_MAX_BYTES:
        raise LifecycleError(
            "validation", "OpenAI Batch retry job index exceeds its bound"
        )
    with repository.execution_transaction(run_id, session.token):
        if _has_stop_command(repository, run_id):
            raise LifecycleError("validation", "OpenAI Batch retry is stopped")
        for page_artifact in page_artifacts:
            session.budget.remaining()
            register(repository, run_id, page_artifact)
        register(repository, run_id, artifact)
        repository.authorize_retry(
            RetryAuthorization(
                run_id=run_id,
                operation_id=command.retry_id,
                allow_completed=False,
                selector_sha256=artifact.sha256,
            )
        )
    if session.budget.scheduled is not None:
        session.budget.scheduled.pending = session.budget.scheduled.local_progress = (
            True
        )
    session.checkpoint("after_openai_retry_registration", command.retry_id)
    return RegisteredRetryPreparation(preparation, ())


def _stage_retry_page(
    session: RetryPreparationSession,
    registered: RegisteredRetryPreparation,
    page: RetrySelectionPage,
    shard_id: str,
    position: int,
) -> RetryPreparedPage:
    repository, run_id = session.repository, session.run_id
    selection = registered.preparation.selections[page.shard_index].pages[
        page.page_index
    ]
    reference = f"batch/retry-pages/{shard_id}/{page.page_index}.json"
    existing = read_reference(
        repository, run_id, reference, RetryPreparedPage, bounded_reads=True
    )
    if existing is not None:
        if (
            existing.selection_sha256 != selection.sha256
            or len(existing.members) != selection.count
        ):
            raise IntegrityError(
                "OpenAI Batch retry staging differs from its selection"
            )
        try:
            repository.get_registered_artifact(
                run_id, bytes_digest(canonical_bytes(existing))
            )
        except NotFoundError:
            pass  # A crash can leave the same inert reference before registration.
        else:
            for index, (candidate, member) in enumerate(
                zip(page.candidates, existing.members, strict=True)
            ):
                if (member.shard_id, member.position, member.request_uid) != (
                    shard_id,
                    position + index,
                    candidate.request_uid,
                ):
                    raise IntegrityError(
                        "OpenAI Batch retry staged member differs from selection"
                    )
            return existing

    originals = [
        (candidate, _original_member(session, candidate))
        for candidate in page.candidates
    ]
    members: list[tuple[AttemptRecord, BatchMemberV1, tuple[str, ...]]] = []
    for _ in _retry_rows(
        session, registered.command, originals, shard_id, position, members
    ):
        pass
    staged = RetryPreparedPage(
        selection_sha256=selection.sha256,
        members=tuple(member for _, member, _ in members),
    )
    artifact = put(repository, run_id, staged, reference=reference)
    if artifact.byte_length > BATCH_METADATA_MAX_BYTES:
        raise IntegrityError("OpenAI Batch staged retry metadata exceeds its bound")
    member_artifacts = [put(repository, run_id, member) for _, member, _ in members]
    with repository.execution_transaction(run_id, session.token):
        if _has_stop_command(repository, run_id):
            raise LifecycleError("validation", "OpenAI Batch retry is stopped")
        for (attempt, _, tasks), member_artifact in zip(
            members, member_artifacts, strict=True
        ):
            session.budget.remaining()
            register(repository, run_id, member_artifact)
            repository.create_attempt(attempt, tasks)
        register(repository, run_id, artifact)
    if session.budget.scheduled is not None:
        session.budget.scheduled.pending = session.budget.scheduled.local_progress = (
            True
        )
    session.checkpoint("after_openai_retry_prepared_page", shard_id)
    return staged


def _staged_retry_payload(
    session: RetryPreparationSession,
    members: list[BatchMemberV1],
    store: ArtifactStore | None,
) -> Iterator[bytes]:
    for member in members:
        session.budget.remaining()
        prefix, suffix = row_framing(
            member.member_key, session.manifest.batch_context.endpoint
        )
        if isinstance(session, ManagedRetryPreparation):
            media = session.repository.open_retained_artifact(
                session.run_id, member.payload, max_bytes=member.payload.byte_length
            )
        else:
            assert store is not None
            path = store.verify(member.payload)
            if path is None:
                raise IntegrityError("OpenAI Batch retry input was not retained")
            media = open_regular_file(path, max_bytes=member.payload.byte_length)
        digest = sha256(prefix)
        wire_digest = sha256()
        length = len(prefix) + len(suffix)
        with media as stream:
            yield prefix
            while chunk := stream.read(65_536):
                session.budget.remaining()
                digest.update(chunk)
                wire_digest.update(chunk)
                length += len(chunk)
                yield chunk
        digest.update(suffix)
        if (length, digest.hexdigest(), wire_digest.hexdigest()) != (
            member.row_bytes,
            member.row_sha256,
            member.payload.sha256,
        ):
            raise IntegrityError(
                "OpenAI Batch staged retry input differs from its member"
            )
        yield suffix


def _continue_registration(
    session: RetryPreparationSession, registered: RegisteredRetryPreparation
) -> RegisteredRetryPreparation:
    repository, run_id = session.repository, session.run_id
    preparation = registered.preparation
    jobs = list(registered.jobs)
    first = len(jobs)
    position = preparation.first_position + sum(
        selection.count for selection in preparation.selections[:first]
    )
    store = (
        None
        if isinstance(session, ManagedRetryPreparation)
        else ArtifactStore(session.store.root, create=False, bounded_reads=True)
    )
    for index in range(first, len(preparation.selections)):
        selection = preparation.selections[index]
        shard_id = _retry_shard_id(run_id, preparation.retry_id, index)
        members: list[BatchMemberV1] = []
        for page_index in range(len(selection.pages)):
            session.budget.remaining()
            page = _read_selection_page(repository, preparation, index, page_index)
            staged = _stage_retry_page(
                session, registered, page, shard_id, position + len(members)
            )
            members.extend(staged.members)
        size = sum(member.row_bytes for member in members)
        _verify_job_size(session.manifest, size, tuple(members))
        pieces = _staged_retry_payload(session, members, store)
        if isinstance(session, ManagedRetryPreparation):
            source = session.repository.stage_batch_retry_content(
                run_id, pieces, "application/x-ndjson", size, owner_token=session.token
            )
        else:
            assert store is not None
            source = store.put_stream(
                pieces, "application/x-ndjson", expected_length=size
            )
        shard = OpenAIBatchShardV1(
            run_id=run_id,
            shard_id=shard_id,
            ordinal=preparation.first_ordinal + index,
            context=session.manifest.batch_context,
            member_count=len(members),
            membership_sha256=semantic_digest(
                "batch-shard-members-v1", [m.member_key for m in members]
            ),
            input=source,
        )
        artifact = put(repository, run_id, shard)
        records = [
            (member, bytes_digest(canonical_bytes(member))) for member in members
        ]
        with repository.execution_transaction(run_id, session.token):
            if _has_stop_command(repository, run_id):
                raise LifecycleError("validation", "OpenAI Batch retry is stopped")
            _project_retry_shard(session, shard, artifact)
            for offset, (member, digest) in enumerate(records):
                session.budget.remaining()
                _project_retry_member(session, member, digest, offset)
        jobs.append(
            RetryPlan(
                run_id=run_id,
                command=registered.command,
                shard=shard,
                source_manifest_sha256=preparation.source_manifest_sha256,
                audit_manifest_sha256=preparation.audit_manifest_sha256,
                request_uids=tuple(member.request_uid for member in members),
                eligibility_sha256=selection.eligibility_sha256,
                eligible_requests=preparation.eligible_requests,
            )
        )
        position += len(members)
        if session.budget.scheduled is not None:
            session.budget.scheduled.pending = (
                session.budget.scheduled.local_progress
            ) = True
        session.checkpoint("after_openai_retry_prepared_job", shard_id)
    session.checkpoint("after_openai_retry_attempts", preparation.retry_id)
    return RegisteredRetryPreparation(preparation, tuple(jobs))


def _eligibility(
    session: OpenAIBatchSession,
    command: OpenAIBatchRetryCommand,
    scratch: Path,
    plan: RetryPlan | None = None,
) -> tuple[OpenAIBatchRetrySelection, tuple[OpenAIBatchRetryRequest, ...]]:
    repository, run_id = session.repository, session.run_id
    repository.require_owner(run_id, session.token)
    if _has_stop_command(repository, run_id):
        raise LifecycleError("validation", "OpenAI Batch retry is stopped")
    session.budget.remaining()
    selection = _select(
        session.root,
        run_id,
        bundle_id=command.bundle_id,
        scratch_directory=scratch,
        request_uids=plan.request_uids if plan is not None else None,
        operation_id=plan.retry_id if plan is not None else None,
    )
    requested = plan.request_uids if plan is not None else command.request_uids
    requested_set = set(requested or ())
    candidates = tuple(
        row
        for row in selection.candidates
        if requested is None or row.request_uid in requested_set
    )
    if (
        selection.source_manifest_sha256 != session.manifest_sha256
        or not candidates
        or (requested is not None and len(candidates) != len(requested))
        or (
            plan is not None
            and (
                selection.audit_manifest_sha256 != plan.audit_manifest_sha256
                or bytes_digest(canonical_bytes(list(candidates)))
                != plan.eligibility_sha256
            )
        )
    ):
        raise LifecycleError(
            "validation",
            "OpenAI Batch retry requires verified expiration for every selected request",
        )
    session.budget.remaining()
    return selection, candidates


def retry_journal(
    repository: Repository, plan: RetryPlan, *, through_event: int | None = None
) -> list[BatchOperationIntentV1]:
    """Load only the two sequence-one identities permitted for the retry shard."""
    rows = repository.connection.execute(
        "SELECT record_json,intent_sha256 FROM batch_operations o "
        "WHERE run_id=? AND shard_id=? AND (? IS NULL OR EXISTS ("
        "SELECT 1 FROM events e WHERE e.run_id=o.run_id AND e.kind='artifact_registered' "
        "AND e.entity_kind='artifact' AND e.entity_id=o.intent_sha256 AND e.event_seq<=?)) "
        "ORDER BY rowid LIMIT 3",
        (plan.run_id, plan.shard.shard_id, through_event, through_event),
    ).fetchall()
    if len(rows) > 2:
        raise IntegrityError("OpenAI Batch retry has conflicting operation intents")
    intents = [BatchOperationIntentV1.model_validate_json(row[0]) for row in rows]
    for offset, intent in enumerate(intents):
        logical = semantic_digest(
            "batch-logical-operation-v1",
            [plan.run_id, plan.shard.shard_id, intent.kind, intent.remote_id],
        )
        if (
            intent.kind != ("upload", "create")[offset]
            or (
                intent.run_id,
                intent.shard_id,
                intent.manifest_sha256,
                intent.service_id,
                intent.sequence,
            )
            != (
                plan.run_id,
                plan.shard.shard_id,
                plan.source_manifest_sha256,
                plan.shard.context.service_id,
                1,
            )
            or intent.predecessor_sha256 is not None
            or (intent.logical_id, intent.instance_id)
            != (logical, semantic_digest("batch-operation-instance-v1", [logical, 1]))
            or bytes_digest(canonical_bytes(intent)) != rows[offset][1]
            or read_registered_metadata(repository, plan.run_id, rows[offset][1])
            != canonical_bytes(intent)
        ):
            raise IntegrityError("OpenAI Batch retry intent differs from its journal")
    if intents and (
        intents[0].remote_id is not None
        or intents[0].payload_sha256 != plan.shard.input.sha256
    ):
        raise IntegrityError("OpenAI Batch retry upload intent differs from its plan")
    return intents


def retry_receipt(
    session: OpenAIBatchSession,
    intent: BatchOperationIntentV1,
    *,
    projected_required: bool = False,
) -> BatchOperationReceiptV1 | None:
    _require_single_fact(
        session.repository, session.run_id, intent.instance_id, kind="operation"
    )
    receipt = read_reference(
        session.repository,
        session.run_id,
        session.receipt_reference(intent.instance_id),
        BatchOperationReceiptV1,
        bounded_reads=True,
    )
    projected = latest(
        session.repository,
        session.run_id,
        "operation",
        intent.instance_id,
        BatchOperationReceiptV1,
        require_retained=True,
        bounded_reads=True,
    )
    if (projected_required and projected is None) or (
        projected is not None and projected != receipt
    ):
        raise IntegrityError("OpenAI Batch retry receipt differs from its projection")
    if receipt is not None:
        receipt = session.adapter.decode_receipt(canonical_bytes(receipt), intent)
        if receipt.outcome != "accepted":
            raise IntegrityError("OpenAI Batch retry has no accepted receipt")
    return receipt


def verify_retry_create(
    session: OpenAIBatchSession, plan: RetryPlan, intent: BatchOperationIntentV1
) -> BatchOperationReceiptV1 | None:
    intents = retry_journal(session.repository, plan)
    if len(intents) != 2 or intents[1] != intent:
        raise IntegrityError("OpenAI Batch retry lacks its create intent")
    upload = retry_receipt(session, intents[0], projected_required=True)
    if (
        upload is None
        or intent.remote_id != upload.remote_id
        or intent.payload_sha256
        != bytes_digest(
            session.adapter.create_payload(session.manifest_sha256, plan.shard, upload)
        )
    ):
        raise IntegrityError(
            "OpenAI Batch retry create differs from its accepted upload"
        )

    submission = session.repository.get_submission(session.run_id, intent.instance_id)
    if (submission.batch_uid, submission.correlation_id, submission.payload_sha256) != (
        plan.shard.shard_id,
        intent.instance_id,
        intent.payload_sha256,
    ):
        raise IntegrityError(
            "OpenAI Batch retry submission differs from its create intent"
        )
    if submission.certainty != "accepted":
        return None
    receipt = retry_receipt(session, intent, projected_required=True)
    if receipt is None or receipt.remote_id != submission.remote_id:
        raise IntegrityError("OpenAI Batch retry accepted job differs from its receipt")
    return receipt


async def _recover(
    session: OpenAIBatchSession, intent: BatchOperationIntentV1
) -> BatchOperationReceiptV1 | None:
    receipt = retry_receipt(session, intent)
    if receipt is None:
        raw = await session.budget.call(
            lambda: session.adapter.reconcile_operation(intent)
        )
        if raw is None:
            return None
        receipt = session.adapter.decode_receipt(raw, intent)
        if receipt.outcome != "accepted":
            return None
        if retry_receipt(session, intent) is not None:
            raise IntegrityError("OpenAI Batch retry receipt appeared during recovery")
        if intent.kind == "create":
            session.assert_create_projection_consistent(intent, receipt)
        session.accept_receipt(intent, receipt)
    elif not session.repository.connection.execute(
        "SELECT 1 FROM batch_facts WHERE run_id=? AND kind='operation' AND entity_id=?",
        (session.run_id, intent.instance_id),
    ).fetchone():
        if intent.kind == "create":
            submission = session.repository.get_submission(
                session.run_id, intent.instance_id
            )
            session._project_recovered_create(submission, intent, receipt)
        else:
            session.budget.reconcile_step()
            session.accept_receipt(intent, receipt)
    return receipt


async def dispatch_retry(
    session: OpenAIBatchSession,
    command: OpenAIBatchRetryCommand,
    scratch: Path,
    *,
    require_capacity: Callable[[OpenAIBatchShardV1 | None], bool] | None = None,
    saved_plan: RetryAuthorizationPlan | None = None,
    preparing_only: bool = False,
) -> RetryAuthorizationPlan:
    repository, run_id = session.repository, session.run_id
    authorization = read_plan(repository, run_id, command.retry_id)
    if saved_plan is not None and authorization != saved_plan:
        raise IntegrityError("OpenAI Batch retry authorization changed")
    if authorization is None:
        selection, candidates = _eligibility(session, command, scratch)
        if require_capacity is not None:
            require_capacity(None)
        partition = session.manifest.ordinary_partition
        authorization = (
            _begin_registration(session, command, selection, candidates)
            if partition is not None and partition.envelope_version >= 3
            else _prepare(session, command, selection, candidates)
        )
        if preparing_only:
            return authorization
    if saved_plan is None and not matches_retry_command(authorization, command):
        raise LifecycleError(
            "validation", "OpenAI Batch retry ID is bound to a different selection"
        )
    if (
        isinstance(authorization, RegisteredRetryPreparation)
        and not authorization.complete
    ):
        authorization = _continue_registration(session, authorization)
    if preparing_only:
        return authorization
    jobs = retry_jobs(authorization)
    previous = None
    for job in jobs:
        if job.shard.shard_id not in session.wave_creates:
            break
        previous = job.shard
    else:
        return authorization
    if any(
        later.shard.ordinal > job.shard.ordinal
        and later.shard.shard_id in session.wave_creates
        for later in jobs
    ):
        raise IntegrityError("OpenAI Batch retry jobs were accepted out of order")
    if (
        previous is not None
        and require_capacity is not None
        and not require_capacity(previous)
    ):
        return authorization
    await _dispatch_job(
        session, authorization, job, scratch, require_capacity, previous
    )
    return authorization


async def wait_retry_pass(
    session: OpenAIBatchSession,
    plan: RetryAuthorizationPlan,
    spec: RunSpecification | None,
    scratch: Path,
    require_capacity: Callable[[OpenAIBatchShardV1 | None], bool],
) -> Literal["ok", "partial", "error"]:
    from judgmentllm.execution._openai_original_waves import (
        allow_study_wave_verification,
    )
    from judgmentllm.execution.native_batch import CollectWaitScope

    scheduled = session.budget.scheduled
    assert scheduled is not None and scheduled.advance_retry
    if _has_stop_command(session.repository, session.run_id):
        raise LifecycleError("validation", "OpenAI Batch retry is stopped")
    jobs = retry_jobs(plan)
    receipts: dict[str, str] = {}
    pending_job = False
    for job in jobs:
        accepted = session.wave_creates.get(job.shard.shard_id)
        if accepted is None:
            pending_job = True
            continue
        if pending_job:
            raise IntegrityError("OpenAI Batch retry jobs were accepted out of order")
        receipt = accepted[1]
        receipts[receipt.instance_id] = bytes_digest(canonical_bytes(receipt))
    scope = CollectWaitScope(session.manifest_sha256, receipts)
    if scheduled.scope is not None and scheduled.scope != scope:
        raise IntegrityError("OpenAI Batch accepted retry scope changed during wait")
    scheduled.scope = scope
    outcome = await session.wait_collect(spec, False)
    if session.collection_budget_unfit:
        scheduled.interrupted = True
    if outcome != "ok" or scheduled.interrupted:
        return "partial" if outcome == "ok" else outcome
    settled = len(receipts) == len(jobs)
    expanded = isinstance(plan, RegisteredRetryPreparation)
    if scheduled.local_progress and (
        not settled
        or (expanded and asyncio.get_running_loop().time() >= session.budget.deadline)
    ):
        # Use a fresh owned pass for another send or a proof after long collection.
        scheduled.pending = True
        return "partial"
    if expanded:
        candidate = None if settled else jobs[len(receipts)].shard
        members = session.manifest.batch_member_count + sum(
            job.shard.member_count for job in jobs[: len(receipts) + 1]
        )
        # Release can verify all original and accepted retry members. Allow
        # for their maximum encoded frames and for staging the next input.
        allow_study_wave_verification(
            session.budget,
            members=members,
            bytes_to_read=members * OPENAI_ORDINARY_RESULT_RECORD_BYTES
            + (candidate.input.byte_length if candidate is not None else 0),
        )
    if settled:
        return "ok" if require_capacity(jobs[-1].shard) else "partial"
    await dispatch_retry(
        session,
        plan.command,
        scratch,
        require_capacity=require_capacity,
        saved_plan=plan,
    )
    return "partial"


async def _dispatch_job(
    session: OpenAIBatchSession,
    authorization: RetryAuthorizationPlan,
    plan: RetryPlan,
    scratch: Path,
    require_capacity: Callable[[OpenAIBatchShardV1 | None], bool] | None,
    previous: OpenAIBatchShardV1 | None,
) -> None:
    from judgmentllm.execution.native_batch import members_for_manifest

    repository, run_id = session.repository, session.run_id
    command = plan.command
    members = tuple(members_for_manifest(repository, run_id, plan.shard.shard_id))
    verify_retry_members(
        repository,
        session.manifest,
        plan.shard,
        members,
    )

    intents = retry_journal(repository, plan)
    if len(intents) == 2:
        verify_retry_create(session, plan, intents[1])
        await _recover(session, intents[1])
        return

    registered_digest = None
    expiration_files = None
    dispute_digests_json = "[]"
    if isinstance(authorization, RegisteredRetryPreparation):
        expiration_files = FileGenerationWitnesses()
        preparation = authorization.preparation
        registered_digest = bytes_digest(canonical_bytes(preparation))
        index = plan.shard.ordinal - preparation.first_ordinal
        audit = read_retry_cut(
            repository,
            run_id,
            command.bundle_id,
            plan.audit_manifest_sha256,
            plan.source_manifest_sha256,
        )
        candidates = (
            candidate
            for page_index in range(len(preparation.selections[index].pages))
            for candidate in _read_selection_page(
                repository, preparation, index, page_index
            ).candidates
        )
        disputes = verify_registered_expirations(
            repository,
            audit,
            command.retry_id,
            (
                (candidate, _original_member(session, candidate), member)
                for candidate, member in zip(candidates, members, strict=True)
            ),
            session.budget.remaining,
            expiration_files,
        )
        dispute_digests_json = canonical_bytes(list(disputes)).decode()

    def guard() -> None:
        if registered_digest is None:
            if read_plan(repository, run_id, command.retry_id) != authorization:
                raise IntegrityError("OpenAI Batch retry authorization changed")
            _eligibility(session, command, scratch, plan)
        else:
            # The exact candidate and source checks above ran under this same
            # owner. Recheck the bindings and current disputes at each send.
            if not repository.connection.execute(
                "SELECT 1 FROM retry_operations WHERE run_id=? AND operation_id=? "
                "AND selector_sha256=? AND allow_completed=0",
                (run_id, command.retry_id, registered_digest),
            ).fetchone():
                raise IntegrityError("OpenAI Batch retry authorization changed")
            read_registered_metadata(repository, run_id, registered_digest)
            read_retry_cut(
                repository,
                run_id,
                command.bundle_id,
                plan.audit_manifest_sha256,
                plan.source_manifest_sha256,
            )
            if (
                _has_stop_command(repository, run_id)
                or repository.connection.execute(
                    "SELECT 1 FROM batch_facts WHERE run_id=? AND kind='conflict' "
                    "UNION ALL SELECT 1 FROM json_each(?) AS d JOIN artifacts a "
                    "ON a.run_id=? AND a.sha256=d.value LIMIT 1",
                    (run_id, dispute_digests_json, run_id),
                ).fetchone()
            ):
                raise LifecycleError(
                    "validation",
                    "OpenAI Batch retry requires verified expiration for every selected request",
                )
        if require_capacity is not None and not require_capacity(previous):
            raise IntegrityError("OpenAI Batch retry lost its verified wave capacity")

    def forward(intent: BatchOperationIntentV1) -> None:
        guard()
        journal = retry_journal(repository, plan)
        if (
            not journal
            or journal[-1] != intent
            or retry_receipt(session, intent) is not None
        ):
            raise IntegrityError(
                "OpenAI Batch retry forward differs from its pending intent"
            )
        if intent.kind == "create":
            verify_retry_create(session, plan, intent)
        if expiration_files is not None:
            expiration_files.require_unchanged()
            session.budget.remaining()

    session.retry_forward = (plan.shard.shard_id, forward)
    guard()
    with ExitStack() as stack:
        if intents:
            uploaded = await _recover(session, intents[0])
        else:
            if not _untouched(session, plan.shard):
                raise IntegrityError(
                    "OpenAI Batch cannot prove the retry upload is unsent"
                )
            payload = stack.enter_context(session.upload_payload(plan.shard))
            uploaded = await session.mutate(plan.shard, "upload", payload)
        if uploaded is None:
            return
        guard()
        if not _untouched(session, plan.shard, uploaded=uploaded):
            raise IntegrityError("OpenAI Batch cannot prove the retry create is unsent")
        await session.mutate(
            plan.shard,
            "create",
            session.adapter.create_payload(
                session.manifest_sha256, plan.shard, uploaded
            ),
            uploaded.remote_id,
        )


def retry_status_snapshot(
    session: OpenAIBatchSession, plan: RetryAuthorizationPlan
) -> tuple[dict[str, int], tuple[BatchOperationReceiptV1, ...]]:
    """Read committed acceptance and results together under the current owner."""
    repository = session.repository
    repository.require_owner(session.run_id, session.token)
    jobs = retry_jobs(plan)
    selected = (
        sum(selection.count for selection in plan.preparation.selections)
        if isinstance(plan, RegisteredRetryPreparation)
        else sum(len(job.request_uids) for job in jobs)
    )
    eligible = (
        plan.preparation.eligible_requests
        if isinstance(plan, RegisteredRetryPreparation)
        else jobs[0].eligible_requests
    )
    accepted = successful = 0
    receipts: list[BatchOperationReceiptV1] = []
    pending = False
    for job in jobs:
        counts = repository.connection.execute(
            "SELECT count(*) AS members, sum(NOT EXISTS ("
            "SELECT 1 FROM attempt_tasks t WHERE t.run_id=m.run_id AND t.attempt_id=m.attempt_id "
            "AND NOT EXISTS (SELECT 1 FROM results r WHERE r.run_id=t.run_id AND r.attempt_id=t.attempt_id "
            "AND r.task_id=t.task_id AND r.status='complete'))) AS successful "
            "FROM batch_prepared_members m WHERE m.run_id=? AND m.shard_id=? GROUP BY m.shard_id",
            (job.run_id, job.shard.shard_id),
        ).fetchone()
        if counts is None or counts["members"] != len(job.request_uids):
            raise IntegrityError("OpenAI Batch retry counts differ from preparation")
        submissions = repository.connection.execute(
            "SELECT s.submission_id,b.remote_id FROM submissions s LEFT JOIN batches b "
            "ON b.run_id=s.run_id AND b.batch_uid=s.batch_uid "
            "WHERE s.run_id=? AND s.batch_uid=? AND s.certainty='accepted' LIMIT 2",
            (job.run_id, job.shard.shard_id),
        ).fetchall()
        if not submissions:
            if counts["successful"]:
                raise IntegrityError("OpenAI Batch retry results lack accepted work")
            pending = True
            continue
        if pending or len(submissions) != 1:
            raise IntegrityError(
                "OpenAI Batch retry acceptance differs from its partition"
            )
        submission_id, remote_id = submissions[0]
        submission = repository.get_submission(job.run_id, submission_id)
        intent = session.create_intent(submission)
        receipt = verify_retry_create(session, job, intent)
        if receipt is None or receipt.remote_id != remote_id:
            raise IntegrityError(
                "OpenAI Batch retry acceptance differs from its projection"
            )
        session.assert_create_projection_consistent(intent, receipt)
        receipts.append(receipt)
        accepted += counts["members"]
        successful += counts["successful"]
    return {
        "eligible_requests": eligible,
        "selected_requests": selected,
        "retried_requests": accepted,
        "successful_requests": successful,
        "remaining_failed_requests": selected - successful,
    }, tuple(receipts)


def retry_command(
    retry_id: str, bundle_id: str, request_uids: Sequence[str] | None
) -> OpenAIBatchRetryCommand:
    if isinstance(request_uids, str) or (
        request_uids is not None
        and (not request_uids or len(set(request_uids)) != len(request_uids))
    ):
        raise LifecycleError(
            "validation", "Select distinct original OpenAI Batch request UIDs"
        )
    return OpenAIBatchRetryCommand(
        retry_id=retry_id,
        bundle_id=bundle_id,
        request_uids=tuple(sorted(request_uids)) if request_uids is not None else None,
    )
