"""Offline job sizing over the original physical Batch member receipts."""

from pathlib import Path
from typing import Literal

from pydantic import ConfigDict, Field

from judgmentllm._lifecycle_store import resolve_run
from judgmentllm.anthropic_batch_transport import (
    ORDINARY_COMPARATIVE_MAX_MEMBERS,
    ORDINARY_MAX_INPUT_BYTES,
    ORDINARY_RUBRIC_MAX_MEMBERS,
    ordinary_result_limits,
)
from judgmentllm.batch_models import BatchLimitsV1, GeminiBatchExecutionContextV1
from judgmentllm.lifecycle import _errors  # pyright: ignore[reportPrivateUsage]
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.models import ID, StrictModel, VersionedModel
from judgmentllm.persistence.artifacts import ArtifactStore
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
    NativeBatchManifest,
)


class BatchJobSizeV1(StrictModel):
    """Positive per-job limits for physical requests and serialized input bytes."""

    model_config = ConfigDict(frozen=True, revalidate_instances="always")

    max_requests: int = Field(gt=0)
    max_input_bytes: int = Field(gt=0)


class BatchProviderJobLimitsV1(StrictModel):
    max_requests: int | None = Field(gt=0)
    max_input_bytes: int = Field(gt=0)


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


class BatchPlannedJobV1(StrictModel):
    ordinal: int = Field(ge=0)
    input_bytes: int = Field(gt=0)
    members: tuple[BatchJobMemberV1, ...] = Field(min_length=1)


class BatchJobPlanV1(VersionedModel):
    """A partition estimate tied to a local seal, with no execution authority."""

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
    queue: BatchQueueAllowanceV1 | None
    jobs: tuple[BatchPlannedJobV1, ...]


_DEFAULT_TARGETS = BatchJobSizeV1(max_requests=5_000, max_input_bytes=32 * 1024**2)


def _job_limits(
    manifest: NativeBatchManifest | ExecutableRunManifestV15,
) -> tuple[BatchProviderJobLimitsV1 | None, BatchJobRouteLimitsV1 | None]:
    # Public per-job limits use decimal MB/GB. Local result ceilings apply
    # independently of the size of the input file or request.
    if isinstance(manifest, ExecutableRunManifestV13):
        provider = BatchProviderJobLimitsV1(
            max_requests=50_000, max_input_bytes=200_000_000
        )
        limits, source_bytes = (
            manifest.batch_context.limits,
            manifest.batch_context.max_source_bytes,
        )
    elif isinstance(manifest, ExecutableRunManifestV14):
        record_bytes, source_bytes = ordinary_result_limits(
            native_comparative=manifest.native_comparative
        )
        return BatchProviderJobLimitsV1(
            max_requests=100_000, max_input_bytes=256_000_000
        ), BatchJobRouteLimitsV1(
            input=BatchJobSizeV1(
                max_requests=(
                    ORDINARY_COMPARATIVE_MAX_MEMBERS
                    if manifest.task_kind == "pairwise"
                    else ORDINARY_RUBRIC_MAX_MEMBERS
                ),
                max_input_bytes=ORDINARY_MAX_INPUT_BYTES,
            ),
            max_result_record_bytes=record_bytes,
            max_result_source_bytes=source_bytes,
        )
    elif isinstance(manifest, ExecutableRunManifestV15):
        provider = BatchProviderJobLimitsV1(
            max_requests=None, max_input_bytes=2_000_000_000
        )
        execution = GeminiBatchExecutionContextV1(model=manifest.batch_context.model)
        limits, source_bytes = execution.limits, execution.max_source_bytes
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
) -> tuple[BatchPlannedJobV1, ...]:
    if manifest.capture == "minimal" and manifest.batch_member_count:
        raise LifecycleError(
            "unsupported_capability",
            "Exact Batch job sizing requires retained shard input from full capture",
        )
    prefix, separator, suffix, _ = shard_framing(manifest.batch_context)
    overhead = len(prefix) + len(suffix)
    store = ArtifactStore(
        repository.run_directory(manifest.run_id), create=False, bounded_reads=True
    )
    jobs: list[BatchPlannedJobV1] = []
    job_members: list[BatchJobMemberV1] = []
    size = overhead
    # Historical or later scientific retries are outside this initial plan.
    for shard, members in iter_verified_batch_shards(
        repository, manifest, through=manifest.batch_shard_count - 1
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
            if starts_shard(limits, len(job_members), size, len(separator) + row_bytes):
                jobs.append(
                    BatchPlannedJobV1(
                        ordinal=len(jobs), input_bytes=size, members=tuple(job_members)
                    )
                )
                job_members, size = [], overhead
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


def plan_batch_jobs(
    run_id: str | Path,
    *,
    store: str | Path | None = None,
    targets: BatchJobSizeV1 = _DEFAULT_TARGETS,
    available_queue: int | None = None,
) -> BatchJobPlanV1:
    """Size candidate jobs from a sealed run without preparing or dispatching them.

    Queue availability is caller-supplied remaining capacity, in the route's
    queue unit. It is reported separately from per-job sizing.
    """
    with _errors():
        identifier, root = resolve_run(
            run_id, store, allow_v12_posix_read=True, preserve_files=True
        )
        targets = BatchJobSizeV1.model_validate(targets)
    with (
        _errors(identifier, root),
        ReadOnlyRepository(root, preserve_files=True) as repository,
    ):
        repository.connection.execute("BEGIN")
        manifest = _load_manifest(
            repository, identifier, unsealed=False, allow_v12_posix_read=True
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
        provider_requests = provider.max_requests if provider else None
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
                provider.max_input_bytes if provider else preparation.max_input_bytes,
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
        return BatchJobPlanV1(
            run_id=identifier,
            source_manifest_sha256=repository.get_manifest(identifier).artifact.sha256,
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
            ),
        )
