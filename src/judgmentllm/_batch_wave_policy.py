"""Offline candidate selection over a verified Batch plan and synthetic state."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal
from uuid import UUID

from judgmentllm.batch_job_plan import BatchJobPlanV2, BatchPlannedJobV2

_QueueUnit = Literal["model_input_tokens", "shared_queued_requests"]
_JobState = Literal[
    "eligible_unsent",
    "ineligible_unsent",
    "pending",
    "accepted",
    "uncertain",
    "verified_terminal",
    "definitive_rejection",
]
_JobKey = tuple[str, tuple[str, ...]]


@dataclass(frozen=True, slots=True)
class _PoolScope:
    """Non-secret handles supplied by an independent account and pool binding."""

    provider: str
    unit: _QueueUnit
    model: str | None
    account: UUID = field(repr=False)
    pool: UUID = field(repr=False)

    def __post_init__(self) -> None:
        if type(self.account) is not UUID or type(self.pool) is not UUID:
            raise ValueError("Batch account and pool require opaque UUID handles")


@dataclass(frozen=True, slots=True)
class _VerifiedPoolSnapshot:
    """Scoped fixture facts in queue units, excluding duplicate occupancy."""

    scope: _PoolScope
    account_limit: int | None = None
    # Outside the supplied plan, including unconfirmed local forwards.
    other_retained_demand: int | None = None
    # Outside the retained workload, including other work that shares the pool.
    external_demand: int | None = None

    def __post_init__(self) -> None:
        for value in (
            self.account_limit,
            self.other_retained_demand,
            self.external_demand,
        ):
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError("Batch pool quantities must be nonnegative integers")


@dataclass(frozen=True, slots=True)
class _CapacityWave:
    job_ordinals: tuple[int, ...]
    planned_demand: int | None
    # A utilization target after scoped debits, never a free-capacity claim.
    planning_budget: int | None


def _job_key(plan: BatchJobPlanV2, job: BatchPlannedJobV2) -> _JobKey:
    # Different partitions can reuse the same ordinals under the same seal.
    return plan.source_manifest_sha256, tuple(
        member.member_key for member in job.members
    )


def select_capacity_wave(
    plan: BatchJobPlanV2,
    states: Mapping[_JobKey, _JobState],
    *,
    scope: _PoolScope | None = None,
    verified_pool: _VerifiedPoolSnapshot | None = None,
    utilization_percent: int = 80,
) -> _CapacityWave:
    """Select in plan order using a single snapshot of already classified jobs."""
    if type(utilization_percent) is not int or not 1 <= utilization_percent <= 100:
        raise ValueError("Batch utilization must be an integer percent from 1 to 100")
    queue = plan.queue
    if queue is None:
        return _CapacityWave((), 0, None)
    if (
        scope is None
        or verified_pool is None
        or verified_pool.scope != scope
        or (scope.provider, scope.unit, scope.model)
        != (plan.provider, queue.unit, queue.model)
    ):
        verified_pool = None

    # Work absent from the fixture is unresolved. Every possibly forwarded job
    # keeps its demand until the fixture supplies an authoritative disposition.
    eligible: list[tuple[int, int | None]] = []
    held: list[int | None] = []
    for job in plan.jobs:
        demand = (
            len(job.members)
            if queue.unit == "shared_queued_requests"
            else job.estimated_input_tokens
        )
        state = states.get(_job_key(plan, job), "uncertain")
        if state == "eligible_unsent":
            eligible.append((job.ordinal, demand))
        elif state not in (
            "ineligible_unsent",
            "verified_terminal",
            "definitive_rejection",
        ):
            held.append(demand)

    budget = ceiling = None
    if verified_pool is not None and verified_pool.account_limit is not None:
        occupied = [
            *held,
            verified_pool.other_retained_demand,
            verified_pool.external_demand,
        ]
        target = verified_pool.account_limit * utilization_percent // 100
        ceiling = max(
            0, target - sum(demand for demand in occupied if demand is not None)
        )
        if None not in occupied:
            budget = ceiling

    selected: list[int] = []
    total = 0
    remaining = ceiling
    for ordinal, demand in eligible:
        if remaining == 0:
            break
        if demand is not None and remaining is not None and demand > remaining:
            continue
        if budget is None or demand is None:
            # Incomplete evidence allows a single candidate with no numeric
            # admission claim. Finish any already selected known-demand wave.
            if not selected:
                return _CapacityWave((ordinal,), demand, budget)
            break
        selected.append(ordinal)
        total += demand
        assert remaining is not None
        remaining -= demand
    return _CapacityWave(tuple(selected), total, budget)
