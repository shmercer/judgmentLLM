"""Two waves through the existing OpenAI SDK fixture and owned Batch registry.

The driver is fixture-only. The public direct sender and create-proof reader
still require one shard. No new local record here confers provider authority.
"""

# The fixture exercises the private lifecycle seams directly.
# pyright: reportPrivateUsage=false
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from uuid import UUID

import httpx2
import pytest
from openai_batch_fixture import Service, child, specification
from test_batch_exports_retry import file_path

from judgmentllm import native_batch, plan_batch_jobs
from judgmentllm._batch_wave_policy import (
    _job_key,
    _JobState,
    _PoolScope,
    _VerifiedPoolSnapshot,
    select_capacity_wave,
)
from judgmentllm._batch_wave_reservation import (
    read_initial_wave_reservation,
    reserve_initial_wave,
)
from judgmentllm.batch_job_plan import BatchJobPlanV2, BatchJobSizeV1, BatchPlannedJobV2
from judgmentllm.batch_models import (
    BatchControlOptionsV1,
    BatchOperationIntentV1,
    BatchOperationReceiptV1,
    OpenAIBatchShardV1,
)
from judgmentllm.config import RunSpecification, load_run_spec
from judgmentllm.evidence._base import EvidenceModel
from judgmentllm.execution._openai_batch_admission import (
    _original_create_receipt,
    _sender_intents,
)
from judgmentllm.execution.batch_exports import BatchAuditReportV1
from judgmentllm.execution.native_batch import (
    CollectWaitPass,
    CollectWaitScope,
    Fault,
    InvocationBudget,
)
from judgmentllm.execution.openai_batch import OpenAIBatchSession
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.persistence.hashing import bytes_digest, canonical_bytes
from judgmentllm.persistence.models import SHA256
from judgmentllm.persistence.native_batch import read_reference
from judgmentllm.persistence.repository import ReadOnlyRepository, Repository
from judgmentllm.preparation import _load_manifest
from judgmentllm.preparation.batch import iter_verified_batch_shards
from judgmentllm.preparation.manifest import ExecutableRunManifestV13
from judgmentllm.providers.openai_batch import OpenAIBatchAdapter
from judgmentllm.results import RubricResult

# These are deliberately reduced local fixture targets. The provider and
# collector ceilings continue to come from the original context.
_TARGETS = BatchJobSizeV1(max_requests=2, max_input_bytes=32_768)
_RUN = "001"
_MEDIA = "application/vnd.judgmentllm.synthetic-followup-wave+json"


class _FollowupWave(EvidenceModel):
    source_manifest_sha256: SHA256
    job: BatchPlannedJobV2
    previous_create_sha256: SHA256
    previous_bundle_id: SHA256


async def fixture_pass(
    root: Path,
    spec: RunSpecification,
    service: Any,
    options: BatchControlOptionsV1,
    fault: Fault,
) -> dict[str, object]:
    """Advance one bounded pass over two original, executable fixture shards."""
    plan = BatchJobPlanV2.model_validate_json((root.parent / "plan.json").read_bytes())
    assert plan == plan_batch_jobs(_RUN, store=root, targets=_TARGETS, schema_version=2)
    first, second = plan.jobs
    assert plan.queue is not None and plan.queue.unit == "model_input_tokens"
    first_demand, second_demand = (
        first.estimated_input_tokens,
        second.estimated_input_tokens,
    )
    assert first_demand is not None and second_demand is not None
    assert first_demand > 0 and second_demand > 0
    demand = max(first_demand, second_demand)
    scope = _PoolScope(
        "openai", plan.queue.unit, plan.queue.model, UUID(int=1), UUID(int=2)
    )
    # A declared synthetic pool with room for one job at the 80% target.
    pool = _VerifiedPoolSnapshot(scope, (demand * 100 + 79) // 80, 0, 0)
    keys = [_job_key(plan, job) for job in plan.jobs]
    states: dict[tuple[str, tuple[str, ...]], _JobState] = dict.fromkeys(
        keys, "eligible_unsent"
    )
    with ReadOnlyRepository(root) as inspection:
        manifest = _load_manifest(inspection, _RUN, unsealed=False)
        assert isinstance(manifest, ExecutableRunManifestV13)
    budget = InvocationBudget(options)
    adapter = OpenAIBatchAdapter(
        manifest.batch_context,
        budget=budget,
        http_transport=httpx2.MockTransport(service.request),
    )
    adapter.bind_key("synthetic-batch-key")
    try:
        session = OpenAIBatchSession(_RUN, root, adapter, budget, fault)
        with session:
            session.open_sources(spec, False)
            repository = session.repository
            assert session.manifest_sha256 == plan.source_manifest_sha256
            shards: list[OpenAIBatchShardV1] = []
            for job, (shard, members) in zip(
                plan.jobs,
                iter_verified_batch_shards(repository, session.manifest),
                strict=True,
            ):
                assert isinstance(shard, OpenAIBatchShardV1)
                assert (job.ordinal, job.input_bytes) == (
                    shard.ordinal,
                    shard.input.byte_length,
                )
                assert [
                    (
                        member.source_shard_id,
                        member.member_key,
                        member.request_uid,
                        member.attempt_id,
                    )
                    for member in job.members
                ] == [
                    (
                        shard.shard_id,
                        member.member_key,
                        member.request_uid,
                        member.attempt_id,
                    )
                    for member in members
                ]
                shards.append(shard)
            first_shard, second_shard = shards

            async def submit(shard: OpenAIBatchShardV1) -> dict[str, object]:
                # Authority comes only from this injected fixture call. The
                # existing session writes upload/create intents and receipts.
                session.ordinary_can_send = True
                receipt = await session.submit_shard(
                    shard, session.shard_payload(shard)
                )
                return {"submitted": shard.ordinal, "accepted": receipt is not None}

            initial = read_initial_wave_reservation(repository, _RUN)
            if initial is None:
                wave = select_capacity_wave(
                    plan, states, scope=scope, verified_pool=pool
                )
                assert (
                    wave.job_ordinals == (first.ordinal,)
                    and wave.planning_budget == demand
                )
                claim = reserve_initial_wave(session.ownership, plan)
                assert claim is not None and claim.job == first
                return await submit(first_shard)
            assert initial.job == first
            followup = _followup_wave(repository)
            terminal: list[str] = []
            for job, shard, key in zip(plan.jobs, shards, keys, strict=True):
                if job == second and followup is None:
                    break
                operations = repository.connection.execute(
                    "SELECT record_json,intent_sha256 FROM batch_operations "
                    "WHERE run_id=? AND shard_id=? ORDER BY rowid",
                    (_RUN, shard.shard_id),
                ).fetchall()
                owner = (
                    BatchOperationIntentV1.model_validate_json(
                        operations[0][0]
                    ).owner_token
                    if operations
                    else None
                )
                intents = _sender_intents(
                    repository, session.manifest_sha256, shard, owner, operations
                )
                receipt = _original_create_receipt(
                    session, shard, intents, allow_missing=True
                )
                if receipt is None:
                    # Even a fixture listing could expose this remote job. A
                    # missing named receipt grants no resend or local release.
                    states[key] = "uncertain"
                    wave = select_capacity_wave(
                        plan, states, scope=scope, verified_pool=pool
                    )
                    assert job.estimated_input_tokens is not None
                    assert wave.job_ordinals == ()
                    assert wave.planning_budget == demand - job.estimated_input_tokens
                    return {"held": job.ordinal}

                if job == second:
                    assert followup is not None and followup.job == second
                    assert (
                        followup.source_manifest_sha256 == plan.source_manifest_sha256
                    )
                    assert followup.previous_create_sha256 == terminal[0]
                    previous = native_batch.export_batch_provenance(
                        _RUN, store=root, bundle_id=followup.previous_bundle_id
                    )
                    assert previous.manifest.cut.member_receipt_count == len(
                        first.members
                    )

                # Scope the ordinary reference guard to this original create.
                # Only this active job may need a read in the current pass.
                receipt_sha256 = bytes_digest(canonical_bytes(receipt))
                budget.schedule_pass(
                    CollectWaitPass(
                        budget.deadline,
                        scope=CollectWaitScope(
                            session.manifest_sha256,
                            {receipt.instance_id: receipt_sha256},
                        ),
                    )
                )
                session.recover_verified_create(intents[-1], receipt)
                submission = session.accepted_submission(shard.shard_id)
                assert submission is not None
                status = session.wait_status(submission)
                if status is None or status.state == "running":
                    await session.poll_job(shard, submission)
                    status = session.wait_status(submission)
                if status is not None and status.state == "completed":
                    if session.wait_sources(shard, submission, status) == "ready":
                        await session.collect_ready(spec, False)
                    if session.wait_sources(
                        shard, submission, status
                    ) == "settled" and all(
                        repository.get_results_for_attempt(_RUN, m.attempt_id)
                        for m in job.members
                    ):
                        terminal.append(receipt_sha256)
                        states[key] = "verified_terminal"
                        session.verified_direct_create = None
                        continue
                states[key] = "accepted"
                assert (
                    select_capacity_wave(
                        plan, states, scope=scope, verified_pool=pool
                    ).job_ordinals
                    == ()
                )
                return {"held": job.ordinal}

            if followup is not None:
                return {"complete": True}
            wave = select_capacity_wave(plan, states, scope=scope, verified_pool=pool)
            assert (
                wave.job_ordinals == (second.ordinal,)
                and wave.planning_budget == demand
            )
            cut = native_batch.export_batch_provenance(_RUN, store=root)
            assert cut.manifest.cut.member_receipt_count == len(first.members)
            native_batch.export_batch_provenance(
                _RUN, store=root, bundle_id=cut.manifest.bundle_id
            )
            claim = _FollowupWave(
                source_manifest_sha256=plan.source_manifest_sha256,
                job=second,
                previous_create_sha256=terminal[0],
                previous_bundle_id=cut.manifest.bundle_id,
            )
            with repository.execution_transaction(_RUN, session.token):
                assert (
                    repository.connection.execute(
                        "SELECT 1 FROM batch_operations WHERE run_id=? AND shard_id=?",
                        (_RUN, second_shard.shard_id),
                    ).fetchone()
                    is None
                )
                artifact = session.store.put(canonical_bytes(claim), _MEDIA)
                repository.register_artifact(_RUN, artifact)
            return await submit(second_shard)
    finally:
        await adapter.aclose()


def _followup_wave(repository: Repository) -> _FollowupWave | None:
    from judgmentllm.persistence.artifacts import ArtifactStore

    identities = repository.connection.execute(
        "SELECT sha256 FROM artifacts WHERE run_id=? AND media_type=? LIMIT 2",
        (_RUN, _MEDIA),
    ).fetchall()
    if not identities:
        return None
    (identity,) = identities
    registered = repository.get_registered_artifact(_RUN, identity[0])
    assert (
        repository.connection.execute(
            "SELECT 1 FROM events WHERE run_id=? AND kind='artifact_registered' "
            "AND entity_id=? AND owner_token IS NOT NULL",
            (_RUN, registered.sha256),
        ).fetchone()
        is not None
    )
    store = ArtifactStore(
        repository.run_directory(_RUN), create=False, bounded_reads=True
    )
    raw = store.read(registered)
    claim = _FollowupWave.model_validate_json(raw)
    assert canonical_bytes(claim) == raw
    return claim


def _case(root: Path) -> tuple[Path, Any]:
    spec = specification(root, responses=4, traits=2)
    data = spec.model_dump(mode="json")
    data.pop("account_scope")
    data["prompt"].update(
        structured_output="native", native_mechanism="openai.responses.text.format"
    )
    data["generation"] = {"max_output_tokens": 256}
    path = root / "spec.json"
    path.write_bytes(canonical_bytes(data))
    checked = load_run_spec(path)
    service = Service(root / "service.sqlite")
    store = root / "store"
    child(root, "prepare", small_shards=2, timeout=30)
    service.configure(store, checked)
    plan = plan_batch_jobs(_RUN, store=store, targets=_TARGETS, schema_version=2)
    (root / "plan.json").write_bytes(canonical_bytes(plan))
    return store, service


def _audit_rows(report: BatchAuditReportV1, name: str) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in file_path(report, name).read_bytes().splitlines()
    ]


@pytest.mark.serial
def test_openai_fixture_automatically_advances_the_second_wave(tmp_path: Path) -> None:
    store, service = _case(tmp_path)
    plan = plan_batch_jobs(_RUN, store=store, targets=_TARGETS, schema_version=2)
    with pytest.raises(
        LifecycleError, match="requires ordinary OpenAI direct rubric Batch"
    ):
        native_batch.get_batch_create_proof(
            _RUN, store=store, manifest_sha256=plan.source_manifest_sha256
        )

    def advance(rows: int = 128, fault: str | None = None) -> Any:
        return child(
            tmp_path,
            "capacity-wave",
            options={"max_result_rows": rows},
            small_shards=2,
            fault=fault,
            timeout=30,
        )

    assert advance() == {"submitted": 0, "accepted": True}
    assert advance(1) == {"held": 0}
    partial = native_batch.export_batch_provenance(_RUN, store=store)
    assert partial.manifest.cut.member_receipt_count == 1
    traffic = [(m, p) for m, p in service.events() if m == "POST"]
    assert traffic == [("POST", "/v1/files"), ("POST", "/v1/batches")]
    # The error source reaches EOF while the output still has one member left.
    assert advance() == {"held": 0}
    assert [(m, p) for m, p in service.events() if m == "POST"] == traffic

    # In the first pass allowed to submit wave two, the SDK has created it,
    # but the child exits after writing its original create receipt.
    advance(fault="after_batch_operation_receipt")
    with ReadOnlyRepository(store) as repo:
        first_create, second_create = repo.connection.execute(
            "SELECT submission_id,remote_id FROM submissions ORDER BY rowid"
        ).fetchall()
        assert first_create[1] == "batch_1" and second_create[1] is None
        receipt = read_reference(
            repo,
            _RUN,
            OpenAIBatchSession.receipt_reference(second_create[0]),
            BatchOperationReceiptV1,
            bounded_reads=True,
        )
        assert receipt is not None and receipt.remote_id == "batch_2"
        followup = _followup_wave(repo)
        assert followup is not None and followup.job == plan.jobs[1]
    assert advance() == {"held": 1}
    assert advance() == {"complete": True}
    final = native_batch.export_batch_provenance(_RUN, store=store)
    assert (
        native_batch.export_batch_provenance(
            _RUN, store=store, bundle_id=partial.manifest.bundle_id
        ).manifest
        == partial.manifest
    )
    assert (
        native_batch.export_batch_provenance(
            _RUN, store=store, bundle_id=final.manifest.bundle_id
        ).manifest
        == final.manifest
    )
    assert (
        final.manifest.cut.source_manifest_sha256
        == partial.manifest.cut.source_manifest_sha256
        == plan.source_manifest_sha256
    )
    members = _audit_rows(final, "members.jsonl")
    partial_members = _audit_rows(partial, "members.jsonl")
    assert [row for row in partial_members if row["evidence"] is not None] == [
        members[1]
    ]
    planned = [m for job in plan.jobs for m in job.members]
    assert [
        (
            m["preparation"]["member_key"],
            m["evidence"]["identity"]["request_uid"],
            m["evidence"]["identity"]["attempt_id"],
        )
        for m in members
    ] == [(m.member_key, m.request_uid, m.attempt_id) for m in planned]
    assert all(len(m["result_ids"]) == 2 for m in members)
    assert len({m["evidence"]["identity"]["observation_id"] for m in members}) == 4
    for member in members:
        usage = member["evidence"]["usage"]
        assert (
            usage["input_tokens"],
            usage["output_tokens"],
            usage["total_tokens"],
        ) == (20, 10, 30)
    jobs = _audit_rows(final, "jobs.jsonl")
    assert [job["remote_id"] for job in jobs] == ["batch_1", "batch_2"]
    assert [(m, p) for m, p in service.events() if m == "POST"] == traffic * 2
    for ordinal, job in enumerate(plan.jobs, start=1):
        payload, declared = service.file(f"file-input_{ordinal}")
        assert len(payload) == declared == job.input_bytes
        assert (
            bytes_digest(payload) == jobs[ordinal - 1]["preparation"]["input"]["sha256"]
        )
        assert [json.loads(row)["custom_id"] for row in payload.splitlines()] == [
            member.member_key for member in job.members
        ]
    with ReadOnlyRepository(store) as repo:
        results = [
            result
            for result in repo.iter_results(_RUN)
            if isinstance(result, RubricResult)
        ]
        assert repo.get_submission(_RUN, receipt.instance_id).remote_id == "batch_2"
        assert (
            read_reference(
                repo,
                _RUN,
                OpenAIBatchSession.receipt_reference(receipt.instance_id),
                BatchOperationReceiptV1,
                bounded_reads=True,
            )
            == receipt
        )
        assert [
            (result.item_id, result.trait_id)
            for result in sorted(results, key=lambda r: (r.item_id, r.trait_id))
        ] == [(f"{item:03}", f"{trait:03}") for item in range(4) for trait in range(2)]
        assert all(
            result.status == "complete"
            and result.category_label == "low"
            and result.probabilities is None
            for result in results
        )


@pytest.mark.serial
def test_openai_fixture_keeps_wave_demand_after_lost_create_ack(tmp_path: Path) -> None:
    store, service = _case(tmp_path)
    service.set("lose_create_ack", True)
    assert child(tmp_path, "capacity-wave", small_shards=2, timeout=30) == {
        "submitted": 0,
        "accepted": False,
    }
    before = service.events()
    assert child(tmp_path, "capacity-wave", small_shards=2, timeout=30) == {"held": 0}
    assert service.events() == before
    with ReadOnlyRepository(store) as repo:
        held = read_initial_wave_reservation(repo, _RUN)
        assert held is not None and held.planned_demand
        assert repo.summary(_RUN).results == 0
        assert (
            repo.connection.execute("SELECT count(*) FROM batch_operations").fetchone()[
                0
            ]
            == 2
        )
        assert _followup_wave(repo) is None
    with service.connect() as db:
        assert db.execute("SELECT id FROM jobs").fetchall() == [("batch_1",)]
