"""Synthetic Batch wave decisions and their live-independent boundaries."""

# pyright: reportPrivateUsage=false
from dataclasses import replace
from pathlib import Path
from uuid import UUID

import pytest
from gemini_fixture import batch_preparation_case

from judgmentllm import BatchJobPlanV2, BatchJobSizeV1, plan_batch_jobs, prepare_batch
from judgmentllm._batch_wave_policy import (
    _CapacityWave,
    _job_key,
    _JobKey,
    _JobState,
    _PoolScope,
    _VerifiedPoolSnapshot,
    select_capacity_wave,
)
from judgmentllm.batch_job_plan import (
    BatchJobMemberV2,
    BatchPlannedJobV2,
    BatchQueueAllowanceV2,
)

_LIMITS = BatchJobSizeV1(max_requests=100, max_input_bytes=100_000)
_OPENAI = _PoolScope("openai", "model_input_tokens", "text-a", UUID(int=1), UUID(int=2))
_ANTHROPIC = _PoolScope(
    "anthropic", "shared_queued_requests", None, UUID(int=1), UUID(int=3)
)


def _plan(
    *demands: int | None, scope: _PoolScope = _OPENAI, model: str = "text-a"
) -> BatchJobPlanV2:
    requests = scope.unit == "shared_queued_requests"
    jobs: list[BatchPlannedJobV2] = []
    position = 0
    for ordinal, demand in enumerate(demands):
        count = demand if requests else 1
        assert count is not None and count > 0
        members: list[BatchJobMemberV2] = []
        for _ in range(count):
            members.append(
                BatchJobMemberV2(
                    source_shard_id=f"shard-{ordinal}",
                    request_uid=f"request-{position}",
                    attempt_id=f"attempt-{position}",
                    member_key=f"{position + 1:064x}",
                    position=position,
                    row_bytes=32,
                    row_sha256="a" * 64,
                    estimated_input_tokens=None if requests else demand,
                )
            )
            position += 1
        jobs.append(
            BatchPlannedJobV2(
                ordinal=ordinal,
                input_bytes=count * 32,
                members=tuple(members),
                estimated_input_tokens=None if requests else demand,
            )
        )
    return BatchJobPlanV2(
        run_id="001",
        source_manifest_sha256="b" * 64,
        provider=scope.provider,
        endpoint="messages" if requests else "responses",
        model=model,
        provider_limits=None,
        preparation_limits=_LIMITS,
        route_limits=None,
        targets=_LIMITS,
        effective_limits=_LIMITS,
        input_token_estimate_method=None if requests else "padded_wire_bytes_v1",
        queue=BatchQueueAllowanceV2(
            unit=scope.unit,
            model=None if requests else model,
            available=90_000,
            demand=position if requests else None,
            estimated_input_tokens=(
                None
                if requests or None in demands
                else sum(demand for demand in demands if demand is not None)
            ),
        ),
        jobs=tuple(jobs),
    )


def _states(plan: BatchJobPlanV2, *values: _JobState) -> dict[_JobKey, _JobState]:
    return {
        _job_key(plan, job): state
        for job, state in reversed(tuple(zip(plan.jobs, values, strict=True)))
    }


def test_sealed_plan_with_unknown_pool_selects_one_and_binds_exact_members(
    tmp_path: Path,
) -> None:
    spec = batch_preparation_case(tmp_path)
    store = tmp_path / "store"
    prepare_batch(spec, store=store, run_id="001")
    plan = plan_batch_jobs(
        "001",
        store=store,
        targets=BatchJobSizeV1(max_requests=1, max_input_bytes=100_000),
        available_queue=90_000,
        schema_version=2,
    )
    first, _ = plan.jobs
    assert first.estimated_input_tokens is not None
    states = _states(plan, "eligible_unsent", "eligible_unsent")
    assert select_capacity_wave(plan, states) == _CapacityWave(
        (0,), first.estimated_input_tokens, None
    )
    combined = plan_batch_jobs("001", store=store, schema_version=2)
    assert len(combined.jobs) == 1
    assert select_capacity_wave(combined, states).job_ordinals == ()


def test_scoped_target_uses_retained_demand_and_stable_first_fit() -> None:
    plan = _plan(34, 15, 1_000, 14, 9, 6, 1_000, 18, 1, 400)
    states = _states(
        plan,
        "eligible_unsent",
        "accepted",
        "verified_terminal",
        "eligible_unsent",
        "pending",
        "uncertain",
        "definitive_rejection",
        "eligible_unsent",
        "eligible_unsent",
        "ineligible_unsent",
    )
    pool = _VerifiedPoolSnapshot(
        _OPENAI, account_limit=100, other_retained_demand=5, external_demand=13
    )
    assert select_capacity_wave(
        plan, states, scope=_OPENAI, verified_pool=pool
    ) == _CapacityWave((3, 7), 32, 32)
    assert select_capacity_wave(
        plan, states, scope=_OPENAI, verified_pool=pool, utilization_percent=79
    ) == _CapacityWave((3, 8), 15, 31)
    assert select_capacity_wave(
        plan, states, scope=_OPENAI, verified_pool=replace(pool, account_limit=59)
    ) == _CapacityWave((), 0, 0)


def test_missing_acknowledgement_holds_demand_and_known_jobs_can_fail_to_fit() -> None:
    plan = _plan(9, 7)
    # The only fixture entry is the unsent sibling. The omitted job cannot be
    # assumed unsent or released.
    states: dict[_JobKey, _JobState] = {_job_key(plan, plan.jobs[1]): "eligible_unsent"}
    pool = _VerifiedPoolSnapshot(
        _OPENAI, account_limit=19, other_retained_demand=0, external_demand=0
    )
    assert select_capacity_wave(
        plan, states, scope=_OPENAI, verified_pool=pool
    ) == _CapacityWave((), 0, 6)


@pytest.mark.parametrize("state", ["eligible_unsent", "uncertain"])
def test_unknown_token_demand_allows_one_candidate(state: _JobState) -> None:
    plan = _plan(None, 20, 20)
    states = _states(plan, state, "eligible_unsent", "eligible_unsent")
    pool = _VerifiedPoolSnapshot(
        _OPENAI, account_limit=100, other_retained_demand=0, external_demand=0
    )
    wave = select_capacity_wave(plan, states, scope=_OPENAI, verified_pool=pool)
    expected = (
        _CapacityWave((0,), None, 80)
        if state == "eligible_unsent"
        else _CapacityWave((1,), 20, None)
    )
    assert wave == expected


def test_unknown_demand_does_not_join_a_known_demand_wave() -> None:
    plan = _plan(20, None, 20)
    states = _states(plan, "eligible_unsent", "eligible_unsent", "eligible_unsent")
    pool = _VerifiedPoolSnapshot(
        _OPENAI, account_limit=100, other_retained_demand=0, external_demand=0
    )
    assert select_capacity_wave(
        plan, states, scope=_OPENAI, verified_pool=pool
    ) == _CapacityWave((0,), 20, 80)


@pytest.mark.parametrize(
    "unknown", ["account_limit", "other_retained_demand", "external_demand"]
)
def test_partial_pool_evidence_keeps_known_ceiling_and_caps_wave(unknown: str) -> None:
    plan = _plan(81, 35, 40)
    states = _states(plan, "eligible_unsent", "eligible_unsent", "eligible_unsent")
    pool = _VerifiedPoolSnapshot(
        _OPENAI, account_limit=100, other_retained_demand=0, external_demand=0
    )
    partial = replace(pool, **{unknown: None})
    expected = (0, 81) if unknown == "account_limit" else (1, 35)
    assert select_capacity_wave(
        plan, states, scope=_OPENAI, verified_pool=partial
    ) == _CapacityWave((expected[0],), expected[1], None)
    assert select_capacity_wave(
        plan, states, scope=_OPENAI, verified_pool=pool
    ) == _CapacityWave((1, 2), 75, 80)


@pytest.mark.parametrize(
    "wrong_scope",
    [
        replace(_OPENAI, account=UUID(int=4)),
        replace(_OPENAI, pool=UUID(int=4)),
        replace(_OPENAI, provider="gemini"),
        replace(_OPENAI, unit="shared_queued_requests", model=None),
        replace(_OPENAI, model="text-b"),
    ],
)
def test_other_scope_does_not_supply_capacity(wrong_scope: _PoolScope) -> None:
    plan = _plan(20, 20)
    states = _states(plan, "eligible_unsent", "eligible_unsent")
    pool = _VerifiedPoolSnapshot(
        wrong_scope, account_limit=0, other_retained_demand=0, external_demand=0
    )
    # Test the evidence-to-binding match and the binding-to-plan route match.
    scope = (
        _OPENAI
        if (wrong_scope.account, wrong_scope.pool) != (_OPENAI.account, _OPENAI.pool)
        else wrong_scope
    )
    assert select_capacity_wave(
        plan, states, scope=scope, verified_pool=pool
    ) == _CapacityWave((0,), 20, None)


@pytest.mark.parametrize("model", ["messages-a", "messages-b"])
def test_anthropic_counts_physical_members_in_shared_pool(model: str) -> None:
    plan = _plan(2, 3, 2, 1, scope=_ANTHROPIC, model=model)
    states = _states(
        plan, "accepted", "eligible_unsent", "eligible_unsent", "eligible_unsent"
    )
    pool = _VerifiedPoolSnapshot(
        _ANTHROPIC, account_limit=8, other_retained_demand=1, external_demand=0
    )
    assert select_capacity_wave(
        plan, states, scope=_ANTHROPIC, verified_pool=pool
    ) == _CapacityWave((1,), 3, 3)


@pytest.mark.parametrize("utilization", [0, 101, True])
def test_utilization_is_bounded(utilization: int) -> None:
    with pytest.raises(ValueError, match="utilization"):
        select_capacity_wave(_plan(20), {}, utilization_percent=utilization)
