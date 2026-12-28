"""Offline job sizing and input-token estimates over sealed Batch members."""

from collections.abc import Generator, Iterable
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Literal, overload

from pydantic import ConfigDict, Field, field_validator

from judgmentllm._lifecycle_store import discover_store, resolve_run, status_repository
from judgmentllm.anthropic_batch_transport import (
    ORDINARY_COMPARATIVE_MAX_MEMBERS,
    ORDINARY_MAX_INPUT_BYTES,
    ORDINARY_RUBRIC_MAX_MEMBERS,
    ordinary_result_limits,
)
from judgmentllm.batch_models import (
    OPENAI_ORDINARY_RESULT_RECORD_BYTES,
    BatchLimitsV1,
    GeminiBatchExecutionContextV1,
)
from judgmentllm.batch_models import padded_input_tokens as _padded_input_tokens
from judgmentllm.lifecycle import _errors  # pyright: ignore[reportPrivateUsage]
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.models import ID, StrictModel, VersionedModel
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.authority import directory_uses_authority
from judgmentllm.persistence.authority_content import ManagedReceiptStore
from judgmentllm.persistence.models import SHA256, IntegrityError
from judgmentllm.persistence.repository import ReadOnlyRepository, Repository
from judgmentllm.preparation import _load_manifest  # pyright: ignore[reportPrivateUsage]
from judgmentllm.preparation.batch import (
    initial_batch_member_ids,
    iter_verified_batch_shards,
    shard_framing,
    starts_shard,
    verified_shard_rows,
)
from judgmentllm.preparation.manifest import (
    ExecutableRunManifestV13,
    ExecutableRunManifestV14,
    ExecutableRunManifestV15,
    ExecutableRunManifestV17,
    ExecutableRunManifestV18,
    ExecutableRunManifestV19,
    ExecutableRunManifestV20,
    ExecutableRunManifestV21,
    NativeBatchManifest,
)
from judgmentllm.project_runs import pinned_operation, saved_directory_run


class BatchJobSizeV1(StrictModel):
    """Positive per-job limits for physical requests and serialized input bytes."""

    model_config = ConfigDict(frozen=True, revalidate_instances="always")

    max_requests: int = Field(gt=0)
    max_input_bytes: int = Field(gt=0)


class BatchProviderJobLimitsV1(StrictModel):
    max_requests: int | None = Field(gt=0)
    max_input_bytes: int | None = Field(gt=0)


class BatchJobRouteLimitsV1(StrictModel):
    input: BatchJobSizeV1
    max_result_record_bytes: int = Field(gt=0)
    max_result_source_bytes: int = Field(gt=0)


class BatchQueueAllowanceV1(StrictModel):
    unit: Literal["model_input_tokens", "shared_queued_requests"]
    model: ID | None
    available: int | None = Field(ge=0)
    demand: int | None = Field(ge=0)


class BatchJobMemberV1(StrictModel):
    source_shard_id: ID
    request_uid: ID
    attempt_id: ID
    member_key: SHA256
    position: int = Field(ge=0)
    row_bytes: int = Field(gt=0)
    row_sha256: SHA256


class _BatchPlannedJob(StrictModel):
    ordinal: int = Field(ge=0)
    input_bytes: int = Field(gt=0)


class BatchPlannedJobV1(_BatchPlannedJob):
    members: tuple[BatchJobMemberV1, ...] = Field(min_length=1)


class _BatchJobPlan(StrictModel):
    execution_readiness: Literal["not_assessed"] = "not_assessed"
    run_id: ID
    source_manifest_sha256: SHA256
    provider: ID
    endpoint: ID
    model: ID
    provider_limits: BatchProviderJobLimitsV1 | None
    preparation_limits: BatchJobSizeV1
    route_limits: BatchJobRouteLimitsV1 | None
    targets: BatchJobSizeV1
    effective_limits: BatchJobSizeV1


class BatchJobPlanV1(_BatchJobPlan, VersionedModel):
    """A partition estimate tied to a local seal, with no execution authority."""

    queue: BatchQueueAllowanceV1 | None
    jobs: tuple[BatchPlannedJobV1, ...]


_TokenEstimate = Annotated[int, Field(ge=0)] | None


class BatchQueueAllowanceV2(BatchQueueAllowanceV1):
    estimated_input_tokens: _TokenEstimate


class BatchJobMemberV2(BatchJobMemberV1):
    estimated_input_tokens: _TokenEstimate


class BatchPlannedJobV2(_BatchPlannedJob):
    members: tuple[BatchJobMemberV2, ...] = Field(min_length=1)
    estimated_input_tokens: _TokenEstimate


class BatchJobPlanV2(_BatchJobPlan):
    """Candidate partitions and padded input-token estimates when applicable."""

    schema_version: Literal[2] = 2
    input_token_estimate_method: Literal["padded_wire_bytes_v1"] | None
    queue: BatchQueueAllowanceV2 | None
    jobs: tuple[BatchPlannedJobV2, ...]

    @field_validator("schema_version", mode="before")
    @classmethod
    def _version(cls, value: object) -> object:
        if type(value) is not int or value != 2:
            raise ValueError("schema_version must be the supported integer 2")
        return value


_DEFAULT_TARGETS = BatchJobSizeV1(max_requests=5_000, max_input_bytes=32 * 1024**2)


def _sum_estimates(estimates: Iterable[_TokenEstimate]) -> _TokenEstimate:
    total = 0
    for estimate in estimates:
        if estimate is None:
            return None
        total += estimate
    return total


def _estimate_job(job: BatchPlannedJobV1, *, estimate_input: bool) -> BatchPlannedJobV2:
    members = tuple(
        BatchJobMemberV2(
            **member.model_dump(),
            estimated_input_tokens=_padded_input_tokens(member.row_bytes)
            if estimate_input
            else None,
        )
        for member in job.members
    )
    return BatchPlannedJobV2(
        ordinal=job.ordinal,
        input_bytes=job.input_bytes,
        members=members,
        estimated_input_tokens=_sum_estimates(
            m.estimated_input_tokens for m in members
        ),
    )


def _with_token_estimates(
    plan: BatchJobPlanV1, *, estimate_input: bool
) -> BatchJobPlanV2:
    jobs = tuple(_estimate_job(job, estimate_input=estimate_input) for job in plan.jobs)
    queue = None
    if plan.queue is not None:
        queue = BatchQueueAllowanceV2(
            **plan.queue.model_dump(),
            estimated_input_tokens=_sum_estimates(
                job.estimated_input_tokens for job in jobs
            )
            if estimate_input
            else None,
        )
    return BatchJobPlanV2(
        **plan.model_dump(exclude={"schema_version", "queue", "jobs"}),
        input_token_estimate_method="padded_wire_bytes_v1" if estimate_input else None,
        queue=queue,
        jobs=jobs,
    )


def _job_limits(
    manifest: NativeBatchManifest | ExecutableRunManifestV15,
) -> tuple[BatchProviderJobLimitsV1 | None, BatchJobRouteLimitsV1 | None]:
    # Public per-job limits use decimal MB/GB. Local result ceilings apply
    # independently of the size of the input file or request.
    if isinstance(manifest, ExecutableRunManifestV13):
        provider = BatchProviderJobLimitsV1(
            max_requests=50_000, max_input_bytes=200_000_000
        )
        partition = manifest.ordinary_partition
        if partition is not None:
            return provider, BatchJobRouteLimitsV1(
                input=BatchJobSizeV1(
                    max_requests=partition.max_requests,
                    max_input_bytes=partition.max_input_bytes,
                ),
                max_result_record_bytes=OPENAI_ORDINARY_RESULT_RECORD_BYTES,
                max_result_source_bytes=partition.source_bytes,
            )
        limits, source_bytes = (
            manifest.batch_context.limits,
            manifest.batch_context.max_source_bytes,
        )
    elif isinstance(manifest, ExecutableRunManifestV14):
        partition = manifest.ordinary_partition
        record_bytes, source_bytes = ordinary_result_limits(
            native_comparative=manifest.native_comparative, partition=partition
        )
        if manifest.task_kind == "pairwise" and not manifest.native_comparative:
            # Text comparisons are offline preparations outside ordinary collection.
            source_bytes = 1_048_576
        return BatchProviderJobLimitsV1(
            max_requests=100_000, max_input_bytes=256_000_000
        ), BatchJobRouteLimitsV1(
            input=BatchJobSizeV1(
                max_requests=(
                    partition.max_requests
                    if partition is not None
                    else ORDINARY_COMPARATIVE_MAX_MEMBERS
                    if manifest.task_kind == "pairwise"
                    else ORDINARY_RUBRIC_MAX_MEMBERS
                ),
                max_input_bytes=partition.max_input_bytes
                if partition is not None
                else ORDINARY_MAX_INPUT_BYTES,
            ),
            max_result_record_bytes=record_bytes,
            max_result_source_bytes=source_bytes,
        )
    elif isinstance(manifest, (ExecutableRunManifestV20, ExecutableRunManifestV21)):
        provider = BatchProviderJobLimitsV1(
            max_requests=200_000
            if isinstance(manifest, ExecutableRunManifestV21)
            else None,
            max_input_bytes=None
            if isinstance(manifest, ExecutableRunManifestV21)
            else 2_000_000_000,
        )
        limits, source_bytes = (
            manifest.batch_context.limits,
            manifest.batch_context.max_source_bytes,
        )
    elif isinstance(manifest, ExecutableRunManifestV15):
        provider = BatchProviderJobLimitsV1(
            max_requests=None, max_input_bytes=2_000_000_000
        )
        execution = GeminiBatchExecutionContextV1(model=manifest.batch_context.model)
        limits, source_bytes = execution.limits, execution.max_source_bytes
        if isinstance(manifest, ExecutableRunManifestV19):
            from judgmentllm.batch_models import GEMINI_STREAM_RESULT_RECORD_BYTES

            limits = limits.model_copy(
                update={"max_record_bytes": GEMINI_STREAM_RESULT_RECORD_BYTES}
            )
        if isinstance(manifest, (ExecutableRunManifestV17, ExecutableRunManifestV18)):
            source_bytes = manifest.max_result_file_bytes
    else:
        return None, None
    return provider, BatchJobRouteLimitsV1(
        input=BatchJobSizeV1(
            max_requests=limits.max_members, max_input_bytes=limits.max_input_bytes
        ),
        max_result_record_bytes=limits.max_record_bytes,
        max_result_source_bytes=source_bytes,
    )


def _plan_jobs(
    repository: Repository,
    manifest: NativeBatchManifest | ExecutableRunManifestV15,
    limits: BatchLimitsV1,
    *,
    bounded_reads: bool = False,
) -> tuple[BatchPlannedJobV1, ...]:
    if manifest.capture == "minimal" and manifest.batch_member_count:
        raise LifecycleError(
            "unsupported_capability",
            "Exact Batch job sizing requires retained shard input from full capture",
        )
    prefix, separator, suffix, _ = shard_framing(manifest.batch_context)
    overhead = len(prefix) + len(suffix)
    if repository.managed_authority:
        store = repository.receipt_store(manifest.run_id)
        if not isinstance(store, ManagedReceiptStore):
            raise IntegrityError(
                "Batch plan requires the checked managed content reader"
            )
    else:
        store = ArtifactStore(
            repository.run_directory(manifest.run_id), create=False, bounded_reads=True
        )
    jobs: list[BatchPlannedJobV1] = []
    job_members: list[BatchJobMemberV1] = []
    size = overhead
    queue_budget = None
    if isinstance(manifest, ExecutableRunManifestV13) and manifest.ordinary_partition:
        queue_budget = manifest.ordinary_partition.queue_budget
    queued_tokens = 0
    # Historical or later scientific retries are outside this initial plan.
    for shard, members in iter_verified_batch_shards(
        repository,
        manifest,
        through=manifest.batch_shard_count - 1,
        bounded_reads=bounded_reads,
    ):
        fingerprints = verified_shard_rows(store, shard, members)
        for member, (row_bytes, row_sha256) in zip(members, fingerprints, strict=True):
            if member.parent_receipt_sha256 is not None or (
                member.attempt_id,
                member.member_key,
            ) != initial_batch_member_ids(manifest.run_id, member.request_uid):
                raise IntegrityError("Batch member differs from its initial identity")
            if overhead + row_bytes > limits.max_input_bytes:
                raise LifecycleError(
                    "validation",
                    f"Physical Batch member at position {member.position} needs "
                    f"{overhead + row_bytes} input bytes including framing, "
                    f"above the effective {limits.max_input_bytes}-byte limit",
                )
            demand = _padded_input_tokens(row_bytes) if queue_budget is not None else 0
            if queue_budget is not None and demand > queue_budget:
                raise IntegrityError(
                    "Prepared OpenAI request exceeds its queue planning allowance"
                )
            if starts_shard(
                limits, len(job_members), size, len(separator) + row_bytes
            ) or (queue_budget is not None and queued_tokens + demand > queue_budget):
                jobs.append(
                    BatchPlannedJobV1(
                        ordinal=len(jobs), input_bytes=size, members=tuple(job_members)
                    )
                )
                job_members, size, queued_tokens = [], overhead, 0
            queued_tokens += demand
            if job_members:
                size += len(separator)
            size += row_bytes
            job_members.append(
                BatchJobMemberV1(
                    source_shard_id=shard.shard_id,
                    request_uid=member.request_uid,
                    attempt_id=member.attempt_id,
                    member_key=member.member_key,
                    position=member.position,
                    row_bytes=row_bytes,
                    row_sha256=row_sha256,
                )
            )
    if job_members:
        jobs.append(
            BatchPlannedJobV1(
                ordinal=len(jobs), input_bytes=size, members=tuple(job_members)
            )
        )
    return tuple(jobs)


@overload
def plan_batch_jobs(
    run_id: str | Path,
    *,
    store: str | Path | None = None,
    targets: BatchJobSizeV1 = _DEFAULT_TARGETS,
    available_queue: int | None = None,
    schema_version: Literal[1] = 1,
) -> BatchJobPlanV1: ...


@overload
def plan_batch_jobs(
    run_id: str | Path,
    *,
    store: str | Path | None = None,
    targets: BatchJobSizeV1 = _DEFAULT_TARGETS,
    available_queue: int | None = None,
    schema_version: Literal[2],
) -> BatchJobPlanV2: ...


def plan_batch_jobs(
    run_id: str | Path,
    *,
    store: str | Path | None = None,
    targets: BatchJobSizeV1 = _DEFAULT_TARGETS,
    available_queue: int | None = None,
    schema_version: Literal[1, 2] = 1,
) -> BatchJobPlanV1 | BatchJobPlanV2:
    """Size candidate jobs from a sealed run without preparing or dispatching them.

    Pass `schema_version=2` for optional input-token estimates. The default
    returns the V1 sizing report. Queue availability is caller-supplied
    remaining capacity in the route's queue unit.
    """
    return _plan_batch_jobs(
        run_id, store, targets, available_queue, schema_version, scratch_directory=None
    )


@contextmanager
def _planning_repository(
    run_id: str | Path, store: str | Path | None, scratch_directory: Path | None
) -> Generator[tuple[str, Repository]]:
    directory = Path(run_id)
    default_root = discover_store(store)
    selected = (
        saved_directory_run(
            directory.resolve(), Path(store) if store is not None else None
        )
        if directory.is_absolute()
        else None
    )
    public, identifier = selected or (default_root, str(run_id))
    with pinned_operation(public, identifier, sends=False) as root:
        if directory_uses_authority(root):
            with status_repository(root) as repository:
                yield identifier, repository
            return
    identifier, root = resolve_run(
        run_id,
        store,
        allow_v12_posix_read=True,
        preserve_files=True,
        scratch_directory=scratch_directory,
    )
    with ReadOnlyRepository(
        root, preserve_files=True, scratch_directory=scratch_directory
    ) as repository:
        repository.connection.execute("BEGIN")
        yield identifier, repository


def _plan_batch_jobs(
    run_id: str | Path,
    store: str | Path | None,
    targets: BatchJobSizeV1,
    available_queue: int | None,
    schema_version: Literal[1, 2],
    *,
    scratch_directory: Path | None,
) -> BatchJobPlanV1 | BatchJobPlanV2:
    bounded = scratch_directory is not None
    with (
        _errors(),
        _planning_repository(run_id, store, scratch_directory) as (
            identifier,
            repository,
        ),
    ):
        targets = BatchJobSizeV1.model_validate(targets)
        if type(schema_version) is not int or schema_version not in (1, 2):
            raise LifecycleError(
                "validation", "Batch job plan schema_version must be 1 or 2"
            )
        manifest = _load_manifest(
            repository,
            identifier,
            unsealed=False,
            allow_v12_posix_read=True,
            registered_manifest=bounded,
        )
        if not isinstance(manifest, NativeBatchManifest | ExecutableRunManifestV15):
            raise LifecycleError(
                "validation", "Job planning requires a sealed Batch run"
            )
        if available_queue is not None and (
            type(available_queue) is not int or available_queue < 0
        ):
            raise LifecycleError(
                "validation", "Available queue must be a nonnegative integer"
            )
        provider, route = _job_limits(manifest)
        sealed = manifest.batch_context.limits
        preparation = BatchJobSizeV1(
            max_requests=sealed.max_members, max_input_bytes=sealed.max_input_bytes
        )
        route_input = route.input if route else preparation
        if (
            isinstance(manifest, ExecutableRunManifestV14)
            and manifest.ordinary_partition is not None
        ):
            if manifest.ordinary_partition.envelope_version == 2:
                preparation = route_input
            elif route_input.max_input_bytes > preparation.max_input_bytes:
                preparation = preparation.model_copy(
                    update={"max_input_bytes": route_input.max_input_bytes}
                )
        if (
            isinstance(manifest, ExecutableRunManifestV13)
            and manifest.ordinary_partition is not None
            and manifest.ordinary_partition.envelope_version >= 2
        ):
            preparation = route_input
        provider_requests = provider.max_requests if provider else None
        provider_bytes = provider.max_input_bytes if provider else None
        effective = BatchJobSizeV1(
            max_requests=min(
                targets.max_requests,
                preparation.max_requests,
                route_input.max_requests,
                provider_requests or preparation.max_requests,
            ),
            max_input_bytes=min(
                targets.max_input_bytes,
                preparation.max_input_bytes,
                route_input.max_input_bytes,
                provider_bytes or preparation.max_input_bytes,
            ),
        )
        generation = manifest.generation
        queue = None
        if isinstance(manifest, ExecutableRunManifestV14):
            queue = BatchQueueAllowanceV1(
                unit="shared_queued_requests",
                model=None,
                available=available_queue,
                demand=manifest.batch_member_count,
            )
        elif provider is not None:
            queue = BatchQueueAllowanceV1(
                unit="model_input_tokens",
                model=generation.model,
                available=available_queue,
                demand=None,
            )
        elif available_queue is not None:
            raise LifecycleError(
                "validation", "The mock Batch route has no account queue"
            )
        seal = (
            repository.get_run(identifier).manifest_sha256
            if bounded
            else repository.get_manifest(identifier).artifact.sha256
        )
        if seal is None:
            raise IntegrityError("Batch job planning requires a registered seal")
        plan = BatchJobPlanV1(
            run_id=identifier,
            source_manifest_sha256=seal,
            provider=generation.provider,
            endpoint=generation.endpoint,
            model=generation.model,
            provider_limits=provider,
            preparation_limits=preparation,
            route_limits=route,
            targets=targets,
            effective_limits=effective,
            queue=queue,
            jobs=_plan_jobs(
                repository,
                manifest,
                BatchLimitsV1(
                    max_members=effective.max_requests,
                    max_input_bytes=effective.max_input_bytes,
                ),
                bounded_reads=bounded,
            ),
        )
        if schema_version == 1:
            return plan
        return _with_token_estimates(
            plan,
            estimate_input=(
                isinstance(
                    manifest, (ExecutableRunManifestV13, ExecutableRunManifestV15)
                )
                and manifest.execution.cache_policy == "off"
            ),
        )
