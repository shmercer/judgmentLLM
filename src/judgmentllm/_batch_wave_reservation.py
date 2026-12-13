"""Private, run-local reservation for the first offline Batch wave."""

from typing import Literal

from pydantic import Field

from judgmentllm._batch_wave_policy import (
    _job_key,  # pyright: ignore[reportPrivateUsage]
    _JobKey,  # pyright: ignore[reportPrivateUsage]
    _JobState,  # pyright: ignore[reportPrivateUsage]
    _QueueUnit,  # pyright: ignore[reportPrivateUsage]
    select_capacity_wave,
)
from judgmentllm.batch_job_plan import (
    BatchJobPlanV2,
    BatchPlannedJobV2,
    _plan_batch_jobs,  # pyright: ignore[reportPrivateUsage]
)
from judgmentllm.batch_models import BatchStopV1
from judgmentllm.evidence._base import EvidenceModel
from judgmentllm.models import ID
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.hashing import canonical_bytes
from judgmentllm.persistence.models import SHA256, IntegrityError, OwnershipError
from judgmentllm.persistence.native_batch import (
    BATCH_METADATA_MAX_BYTES,
    read_reference,
    require_storage,
    stopped,
)
from judgmentllm.persistence.ownership import ExecutorOwnership
from judgmentllm.persistence.repository import Repository

_MEDIA_TYPE = "application/vnd.judgmentllm.batch-initial-wave-reservation+json"


class _InitialWaveReservation(EvidenceModel):
    record_type: Literal["batch_initial_wave_reservation"] = (
        "batch_initial_wave_reservation"
    )
    run_id: ID
    source_manifest_sha256: SHA256
    job: BatchPlannedJobV2
    unit: _QueueUnit
    planned_demand: int | None = Field(ge=0)
    input_token_estimate_method: Literal["padded_wire_bytes_v1"] | None


def read_initial_wave_reservation(
    repository: Repository, run_id: str
) -> _InitialWaveReservation | None:
    """Only a registered artifact debits the run, even after ownership changes."""
    require_storage(repository)
    rows = repository.connection.execute(
        "SELECT sha256 FROM artifacts WHERE run_id=? AND media_type=? LIMIT 2",
        (run_id, _MEDIA_TYPE),
    ).fetchall()
    if not rows:
        return None
    if len(rows) != 1:
        raise IntegrityError("Batch run has conflicting initial wave registrations")
    identity = repository.get_registered_artifact(run_id, rows[0][0])
    if not repository.connection.execute(
        "SELECT 1 FROM events WHERE run_id=? AND kind='artifact_registered' "
        "AND entity_kind='artifact' AND entity_id=? AND owner_token IS NOT NULL",
        (run_id, identity.sha256),
    ).fetchone():
        raise IntegrityError("Batch initial wave reservation has no owned registration")
    if (
        identity.relative_path is None
        or identity.byte_length > BATCH_METADATA_MAX_BYTES
    ):
        raise IntegrityError("Batch initial wave reservation has invalid retention")
    store = ArtifactStore(
        repository.run_directory(run_id), create=False, bounded_reads=True
    )
    raw = store.read(identity)
    try:
        reservation = _InitialWaveReservation.model_validate_json(raw)
    except ValueError:
        raise IntegrityError("Batch initial wave reservation is invalid") from None
    if (
        canonical_bytes(reservation) != raw
        or reservation.run_id != run_id
        or reservation.source_manifest_sha256
        != repository.get_run(run_id).manifest_sha256
    ):
        raise IntegrityError("Batch initial wave reservation differs from its run seal")
    return reservation


def verify_owned_wave_plan(
    ownership: ExecutorOwnership, plan: BatchJobPlanV2
) -> BatchJobPlanV2:
    """Recheck the saved plan while the executor holds the original run."""
    from judgmentllm.native_batch import _batch_verification_scratch  # pyright: ignore[reportPrivateUsage]

    ownership._require_owner()  # pyright: ignore[reportPrivateUsage]
    owner = ownership.owner
    run_id = ownership.run_id
    if owner is None or run_id != plan.run_id:
        raise OwnershipError("Batch reservation requires the plan's run owner")
    repository = ownership.repository
    repository.require_owner(run_id, owner.token)
    require_storage(repository)
    if repository.connection.in_transaction:
        raise IntegrityError("Batch reservation requires its own commit boundary")

    # Verify the saved plan against the actual prepared member bytes while the
    # run is owned. Keep these reads outside the short SQLite write transaction.
    verified = _plan_batch_jobs(
        run_id,
        repository.root,
        plan.targets,
        plan.queue.available if plan.queue is not None else None,
        2,
        scratch_directory=_batch_verification_scratch(repository.root),
    )
    if not isinstance(verified, BatchJobPlanV2) or verified != plan:
        raise IntegrityError("Batch reservation plan differs from sealed preparation")
    return verified


def require_wave_run_open(repository: Repository, run_id: str, seal: str) -> None:
    run = repository.get_run(run_id)
    if run.manifest_sha256 != seal or run.state not in (
        "submitted",
        "running",
        "partial",
    ):
        raise IntegrityError("Batch run is no longer eligible for a wave")
    # A stop reference can precede its SQL projection.
    for kind in ("stop", "cancel_all"):
        if (
            stopped(repository, run_id, kind)
            or read_reference(
                repository,
                run_id,
                f"batch/{kind}.json",
                BatchStopV1,
                bounded_reads=True,
            )
            is not None
        ):
            raise IntegrityError("Batch run has a durable stop command")


def reserve_initial_wave(
    ownership: ExecutorOwnership, plan: BatchJobPlanV2
) -> _InitialWaveReservation | None:
    """Claim one advisory wave for a sealed, untouched run with unknown quota."""
    verified = verify_owned_wave_plan(ownership, plan)
    repository, run_id, owner = ownership.repository, ownership.run_id, ownership.owner
    assert owner is not None
    if verified.queue is None or not verified.jobs:
        return None
    states: dict[_JobKey, _JobState] = {
        _job_key(verified, job): "eligible_unsent" for job in verified.jobs
    }
    wave = select_capacity_wave(verified, states)
    first = verified.jobs[0]
    if wave.job_ordinals != (first.ordinal,):
        raise IntegrityError("Batch initial wave must select the first prepared job")
    reservation = _InitialWaveReservation(
        run_id=run_id,
        source_manifest_sha256=verified.source_manifest_sha256,
        job=first,
        unit=verified.queue.unit,
        planned_demand=wave.planned_demand,
        input_token_estimate_method=verified.input_token_estimate_method,
    )
    raw = canonical_bytes(reservation)
    if len(raw) > BATCH_METADATA_MAX_BYTES:
        raise IntegrityError(
            "Batch initial wave reservation exceeds its metadata bound"
        )

    with repository.execution_transaction(run_id, owner.token):
        if repository.get_run(run_id).state != "submitted":
            raise IntegrityError("Batch run is no longer eligible for an initial wave")
        require_wave_run_open(repository, run_id, reservation.source_manifest_sha256)
        # An intent can survive a forward with no acknowledgement or receipt.
        if repository.connection.execute(
            "SELECT 1 FROM batch_operations WHERE run_id=? "
            "UNION ALL SELECT 1 FROM submissions WHERE run_id=? LIMIT 1",
            (run_id, run_id),
        ).fetchone():
            raise IntegrityError(
                "Batch run already has an operation intent or submission"
            )
        existing = read_initial_wave_reservation(repository, run_id)
        if existing is not None:
            if existing != reservation:
                raise IntegrityError("Batch run already holds a different initial wave")
            return existing
        store = ArtifactStore(
            repository.run_directory(run_id), create=False, bounded_reads=True
        )
        repository._register_artifact(run_id, store.put(raw, _MEDIA_TYPE))  # pyright: ignore[reportPrivateUsage]
    return reservation
